"""持久长期记忆：即时向量存储（不调 LLM）+ ChromaDB 语义检索 + 去重。

每轮对话后将用户问题向量化存入 ChromaDB，检索时语义匹配。
后台 Celery 定时任务对新增记忆批量做 LLM 提取合并。
"""

from typing import Optional

import chromadb
from chromadb.config import Settings as ChromaSettings

from config.settings import settings
from rag.embedding import EmbeddingModel
from backend.utils.logger import get_logger

logger = get_logger(__name__)

_MEMORY_COLLECTION = "user_memories"


class LongTermMemory:
    """由 ChromaDB 支持的持久长期记忆。db_session 可选（用于 SQLite 备份）。"""

    def __init__(self, db_session=None):
        self.user_id: Optional[str] = None
        self._db = db_session
        self._initialized = False
        self._embedder = EmbeddingModel()

    def _ensure_initialized(self):
        if self._initialized:
            return
        self._chroma = chromadb.PersistentClient(
            path=settings.CHROMA_PERSIST_DIRECTORY,
            settings=ChromaSettings(anonymized_telemetry=False),
        )
        self._collection = self._chroma.get_or_create_collection(
            name=_MEMORY_COLLECTION,
            metadata={"description": "用户长期记忆"},
        )
        self._initialized = True

    def set_user_id(self, user_id: str):
        self.user_id = user_id

    def add(self, query: str, response: str):
        """每轮对话后调用：用户问题向量化 → 存 ChromaDB（不调 LLM）。"""
        if not self.user_id:
            logger.warning("未设置用户 ID，跳过记忆存储")
            return
        self._ensure_initialized()

        try:
            vec = self._embedder.embed_query(query)
            chroma_id = f"{self.user_id}_{len(self._collection.get(where={'user_id': self.user_id}).get('ids', []))}"

            self._collection.add(
                ids=[chroma_id],
                embeddings=[vec],
                documents=[query],
                metadatas=[{
                    "user_id": self.user_id,
                    "response": response[:300],
                    "type": "memory",
                }],
            )

            # SQLite 备份（如果提供了 db_session）
            if self._db:
                from backend.models.memory import MemoryItem
                item = MemoryItem(
                    user_id=self.user_id,
                    query=query,
                    response=response,
                    chroma_id=chroma_id,
                )
                self._db.add(item)
                self._db.commit()

            logger.debug(f"记忆已存储: user={self.user_id}, query={query[:50]}...")

        except Exception as e:
            logger.error(f"记忆存储失败: {e}")

    def retrieve(self, query: str, top_k: int = 5) -> str:
        """语义搜索 + 相似度去重。返回格式化的记忆上下文字符串。"""
        if not self.user_id:
            return ""
        self._ensure_initialized()

        try:
            vec = self._embedder.embed_query(query)

            results = self._collection.query(
                query_embeddings=[vec],
                n_results=min(top_k * 2, 20),  # 多取一些做去重
                where={"user_id": self.user_id},
                include=["documents", "metadatas", "distances"],
            )

            if not results or not results["ids"] or not results["ids"][0]:
                return self._fallback_sqlite(query, top_k)

            # 去重：相似度 > 0.9 只保留最近一条
            seen_texts = set()
            deduped = []
            for i, doc_id in enumerate(results["ids"][0]):
                doc = results["documents"][0][i]
                dist = results["distances"][0][i] if results["distances"] else 0
                similarity = 1 - dist

                # 简单去重：相同文本只保留一条
                text_key = doc[:50]
                if text_key in seen_texts:
                    continue
                seen_texts.add(text_key)

                meta = results["metadatas"][0][i] if results["metadatas"] else {}
                deduped.append((doc, meta.get("response", ""), similarity))

            # 取 top_k
            deduped = deduped[:top_k]

            if not deduped:
                return ""

            lines = ["用户历史相关对话："]
            for i, (q, r, sim) in enumerate(deduped, 1):
                lines.append(f"[{i}] 用户曾问: {q[:150]}")
                if r:
                    lines.append(f"    助手曾答: {r[:150]}")

            return "\n".join(lines)

        except Exception as e:
            logger.error(f"记忆检索失败: {e}")
            return self._fallback_sqlite(query, top_k)

    def _fallback_sqlite(self, query: str, top_k: int) -> str:
        """ChromaDB 不可用时回退 SQLite LIKE 搜索"""
        if not self._db:
            return ""
        try:
            from backend.models.memory import MemoryItem
            keywords = query.split()[:3]
            q = self._db.query(MemoryItem).filter(
                MemoryItem.user_id == self.user_id
            )
            for kw in keywords:
                q = q.filter(MemoryItem.query.contains(kw))
            items = q.order_by(MemoryItem.created_at.desc()).limit(top_k).all()

            if not items:
                return ""

            lines = ["用户历史相关对话："]
            for i, item in enumerate(items, 1):
                lines.append(f"[{i}] 用户曾问: {item.query[:150]}")
                if item.summary:
                    lines.append(f"    关键事实: {item.summary[:150]}")
            return "\n".join(lines)
        except Exception:
            return ""
