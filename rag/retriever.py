import chromadb
import re
from chromadb.config import Settings as ChromaSettings
from rank_bm25 import BM25Okapi
from langchain_core.documents import Document
from config.settings import settings
from backend.utils.logger import get_logger
from backend.utils.monitoring import duration_ms, increment, log_event, now_ms, observe_latency
from rag.embedding import EmbeddingModel

logger = get_logger(__name__)

class HybridRetriever:
    """混合检索器（向量检索 + BM25关键词检索）—— 懒加载 ChromaDB"""

    _instance = None

    def __new__(cls):
        if cls._instance is None:
            cls._instance = super().__new__(cls)
            cls._instance._initialized = False
        return cls._instance

    def _ensure_initialized(self):
        if self._initialized:
            return
        logger.info(f"初始化向量数据库，持久化目录: {settings.CHROMA_PERSIST_DIRECTORY}")
        self.client = chromadb.PersistentClient(
            path=settings.CHROMA_PERSIST_DIRECTORY,
            settings=ChromaSettings(anonymized_telemetry=False),
        )
        self.collection = self.client.get_or_create_collection(
            name="literature_chunks",
            metadata={"description": "学术文献文本块"},
        )
        self.embedding_model = EmbeddingModel()
        self.bm25_indexes = {}  # literature_id -> {"index": BM25Okapi, "doc_ids": [...]}
        self.bm25_documents = {}  # doc_id -> Document
        self.global_bm25_index = None
        self.global_bm25_doc_ids = []
        self._bm25_loaded = False
        self._initialized = True

    @staticmethod
    def _tokenize(text: str) -> list[str]:
        """适配中英文论文问答的轻量 BM25 tokenizer。"""
        if not text:
            return []
        return re.findall(r"[a-zA-Z0-9_]+|[\u4e00-\u9fff]", text.lower())

    def _build_bm25_index(self, docs: list[tuple[str, Document]]) -> tuple[BM25Okapi | None, list[str]]:
        tokenized_corpus = [self._tokenize(doc.page_content) for _, doc in docs]
        filtered = [
            (doc_id, tokens)
            for (doc_id, _), tokens in zip(docs, tokenized_corpus)
            if tokens
        ]
        if not filtered:
            return None, []
        doc_ids = [doc_id for doc_id, _ in filtered]
        corpus = [tokens for _, tokens in filtered]
        return BM25Okapi(corpus), doc_ids

    def _rebuild_bm25_indexes(self):
        """从 ChromaDB 持久化数据重建 BM25，避免服务重启后退化为纯向量检索。"""
        self._ensure_initialized()
        if self._bm25_loaded:
            return

        try:
            stored = self.collection.get(include=["documents", "metadatas"])
        except Exception as e:
            logger.warning(f"重建 BM25 索引失败，跳过关键词检索: {e}")
            self._bm25_loaded = True
            return

        if not isinstance(stored, dict):
            self._bm25_loaded = True
            return

        self.bm25_indexes = {}
        self.bm25_documents = {}
        self.global_bm25_index = None
        self.global_bm25_doc_ids = []

        ids = stored.get("ids") or []
        documents = stored.get("documents") or []
        metadatas = stored.get("metadatas") or []

        by_literature: dict[int, list[tuple[str, Document]]] = {}
        all_docs: list[tuple[str, Document]] = []
        for doc_id, content, metadata in zip(ids, documents, metadatas):
            if not content:
                continue
            metadata = metadata or {}
            metadata = {**metadata, "doc_id": metadata.get("doc_id") or doc_id}
            doc = Document(page_content=content, metadata=metadata)
            self.bm25_documents[doc_id] = doc
            all_docs.append((doc_id, doc))
            lit_id = metadata.get("literature_id")
            if lit_id is not None:
                by_literature.setdefault(lit_id, []).append((doc_id, doc))

        for lit_id, docs in by_literature.items():
            index, doc_ids = self._build_bm25_index(docs)
            if index:
                self.bm25_indexes[lit_id] = {"index": index, "doc_ids": doc_ids}

        self.global_bm25_index, self.global_bm25_doc_ids = self._build_bm25_index(all_docs)
        self._bm25_loaded = True
        logger.info(
            f"BM25 索引重建完成: 文献数={len(self.bm25_indexes)}, chunk数={len(self.bm25_documents)}"
        )
    
    def add_documents(
        self,
        documents: list[Document],
        embeddings: list[list[float]],
        literature_id: int,
    ):
        """添加文档到向量数据库"""
        self._ensure_initialized()
        ids = [f"{literature_id}_{i}" for i in range(len(documents))]
        metadatas = []
        for i, doc in enumerate(documents):
            metadatas.append({
                **(doc.metadata or {}),
                "doc_id": ids[i],
                "prev_chunk_id": ids[i - 1] if i > 0 else "",
                "next_chunk_id": ids[i + 1] if i < len(ids) - 1 else "",
                "literature_id": literature_id,
                "chunk_index": i,
                "page_content": doc.page_content[:100]  # 存储前100个字符用于BM25
            })
        documents_text = [doc.page_content for doc in documents]
        
        self.collection.add(
            ids=ids,
            embeddings=embeddings,
            documents=documents_text,
            metadatas=metadatas
        )
        
        # 更新 BM25 索引。ChromaDB 是持久化的，内存索引用于当前进程快速关键词检索。
        docs_with_ids = [
            (
                doc_id,
                Document(page_content=text, metadata=metadata),
            )
            for doc_id, text, metadata in zip(ids, documents_text, metadatas)
        ]
        for doc_id, doc in docs_with_ids:
            self.bm25_documents[doc_id] = doc
        index, doc_ids = self._build_bm25_index(docs_with_ids)
        if index:
            self.bm25_indexes[literature_id] = {"index": index, "doc_ids": doc_ids}
        self._bm25_loaded = False
        
        logger.info(f"添加了{len(documents)}个文档块到文献{literature_id}")

    def delete_documents(self, literature_id: int) -> int:
        """删除指定文献的向量 chunk，并同步清理 BM25 内存索引。"""
        self._ensure_initialized()
        try:
            existing = self.collection.get(
                where={"literature_id": literature_id},
                include=["metadatas"],
            )
            ids = existing.get("ids", []) if isinstance(existing, dict) else []
            if ids:
                self.collection.delete(ids=ids)

            for doc_id in ids:
                self.bm25_documents.pop(doc_id, None)
            self.bm25_indexes.pop(literature_id, None)
            self.global_bm25_index = None
            self.global_bm25_doc_ids = []
            self._bm25_loaded = False
            logger.info(f"删除文献 {literature_id} 的向量 chunk: {len(ids)} 个")
            return len(ids)
        except Exception as e:
            logger.error(f"删除文献 {literature_id} 的向量 chunk 失败: {e}", exc_info=True)
            raise

    def _bm25_rank(self, query: str, literature_id: int | None, limit: int) -> list[str]:
        self._rebuild_bm25_indexes()
        tokens = self._tokenize(query)
        if not tokens:
            return []

        if literature_id:
            payload = self.bm25_indexes.get(literature_id)
            if not payload:
                return []
            index = payload["index"]
            doc_ids = payload["doc_ids"]
        else:
            index = self.global_bm25_index
            doc_ids = self.global_bm25_doc_ids

        if not index or not doc_ids:
            return []

        scores = index.get_scores(tokens)
        ranked = sorted(
            zip(doc_ids, scores),
            key=lambda item: item[1],
            reverse=True,
        )
        return [doc_id for doc_id, score in ranked[:limit] if score > 0]

    @staticmethod
    def _rrf_score(rank: int, k: int = 60) -> float:
        return 1.0 / (k + rank)

    def _document_by_id(self, doc_id: str) -> Document | None:
        """从内存 BM25 或 Chroma 中按 doc_id 取回 chunk。"""
        self._ensure_initialized()
        doc = self.bm25_documents.get(doc_id)
        if doc:
            return doc

        try:
            stored = self.collection.get(ids=[doc_id], include=["documents", "metadatas"])
        except Exception as e:
            logger.warning(f"读取相邻 chunk 失败: {doc_id}, {e}")
            return None

        documents = stored.get("documents") or []
        metadatas = stored.get("metadatas") or []
        if not documents:
            return None
        metadata = (metadatas[0] if metadatas else {}) or {}
        metadata = {**metadata, "doc_id": metadata.get("doc_id") or doc_id}
        return Document(page_content=documents[0], metadata=metadata)

    def _expand_with_neighbors(self, doc: Document) -> Document:
        """将命中 chunk 的前后邻接 chunk 合并为一个上下文窗口。"""
        metadata = doc.metadata or {}
        doc_id = metadata.get("doc_id")
        ordered: list[tuple[str, Document]] = []
        for neighbor_id in [metadata.get("prev_chunk_id"), doc_id, metadata.get("next_chunk_id")]:
            if not neighbor_id:
                continue
            neighbor_doc = doc if neighbor_id == doc_id else self._document_by_id(str(neighbor_id))
            if not neighbor_doc:
                continue
            if any(existing_id == neighbor_id for existing_id, _ in ordered):
                continue
            ordered.append((str(neighbor_id), neighbor_doc))

        if len(ordered) <= 1:
            return doc

        expanded_text = "\n\n".join(item.page_content for _, item in ordered)
        return Document(
            page_content=expanded_text,
            metadata={
                **metadata,
                "expanded_chunk_ids": [item_id for item_id, _ in ordered],
                "expanded": True,
            },
        )
    
    def retrieve(
        self,
        query: str,
        literature_id: int = None,
        top_k: int = 5,
    ) -> list[Document]:
        """检索相关文档"""
        start = now_ms()
        self._ensure_initialized()
        logger.info(f"开始检索: {query}, 文献ID: {literature_id}")
        
        # 生成查询嵌入
        query_embedding = self.embedding_model.embed_query(query)
        
        # 构建查询条件
        where = {"literature_id": literature_id} if literature_id else None
        
        vector_results = self.collection.query(
            query_embeddings=[query_embedding],
            n_results=top_k * 2,
            where=where,
        )

        vector_docs: dict[str, Document] = {}
        vector_ids = (vector_results.get("ids") or [[]])[0]
        vector_documents = (vector_results.get("documents") or [[]])[0]
        vector_metadatas = (vector_results.get("metadatas") or [[]])[0]
        for doc_id, content, metadata in zip(vector_ids, vector_documents, vector_metadatas):
            metadata = {**(metadata or {}), "doc_id": doc_id}
            vector_docs[doc_id] = Document(
                page_content=content,
                metadata=metadata,
            )

        bm25_ids = self._bm25_rank(query, literature_id, limit=top_k * 2)

        combined_scores: dict[str, float] = {}
        for rank, doc_id in enumerate(vector_ids, 1):
            combined_scores[doc_id] = combined_scores.get(doc_id, 0.0) + 0.7 * self._rrf_score(rank)
        for rank, doc_id in enumerate(bm25_ids, 1):
            combined_scores[doc_id] = combined_scores.get(doc_id, 0.0) + 0.3 * self._rrf_score(rank)

        sorted_docs = sorted(combined_scores.items(), key=lambda x: x[1], reverse=True)[:top_k]

        results = []
        for doc_id, score in sorted_docs:
            doc = vector_docs.get(doc_id) or self.bm25_documents.get(doc_id)
            if not doc:
                continue
            scored_doc = Document(
                page_content=doc.page_content,
                metadata={
                    **doc.metadata,
                    "score": score,
                },
            )
            results.append(self._expand_with_neighbors(scored_doc))
        
        logger.info(f"检索完成，返回{len(results)}个相关文档块")
        elapsed = duration_ms(start)
        increment("rag_retrieval_total", literature_id=literature_id or "all")
        observe_latency("rag_retrieval_duration_ms", elapsed, literature_id=literature_id or "all")
        log_event(
            "rag_retrieval",
            query=query[:200],
            literature_id=literature_id,
            top_k=top_k,
            returned=len(results),
            duration_ms=elapsed,
            vector_candidates=len(vector_ids),
            bm25_candidates=len(bm25_ids),
            chunks=[
                {
                    "literature_id": doc.metadata.get("literature_id"),
                    "chunk_index": doc.metadata.get("chunk_index"),
                    "page_num": doc.metadata.get("page_num"),
                    "score": doc.metadata.get("score"),
                }
                for doc in results
            ],
        )
        return results  
