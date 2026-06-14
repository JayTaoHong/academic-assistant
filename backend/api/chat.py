import json
import re
import uuid

from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy.orm import Session
from sqlalchemy.sql import func

from backend.database import get_db
from backend.models.chat import ConversationSession, ChatMessage
from backend.models.literature import Literature
from backend.utils.logger import get_logger
from agent.literature_agent import LiteratureAgent
from rag.retriever import HybridRetriever
from rag.reranker import Reranker
from backend.schemas.chat import ChatRequest, ChatResponse
from config.settings import settings
from backend.utils.monitoring import duration_ms, increment, log_event, now_ms, observe_latency

logger = get_logger(__name__)
router = APIRouter()

TOP_K = 5
RAG_MIN_TOP_K = 2
RAG_CONTEXT_TOKEN_BUDGET = 12_000
RAG_AVG_SOURCE_TOKENS = 700
RAG_MIN_EVIDENCE_TOKEN_OVERLAP = 0.15
RAG_MIN_EVIDENCE_MATCHED_TERMS = 1

_RAG_STOPWORDS = {
    "什么", "怎么", "如何", "为什么", "哪些", "一下", "这个", "这篇", "论文",
    "文章", "主要", "请", "帮我", "分析", "解释", "总结", "概括", "the", "and",
    "for", "with", "that", "this", "from", "what", "how", "why", "paper", "please",
}


def _is_model_identity_query(message: str) -> bool:
    """判断用户是否在询问当前助手使用的底层模型。"""
    text = re.sub(r"\s+", "", message.lower())
    exact_patterns = [
        "你是什么模型",
        "你是啥模型",
        "你现在是什么模型",
        "你用的什么模型",
        "你当前用什么模型",
        "现在用什么模型",
        "实际用什么模型",
        "用的什么模型",
        "底层模型",
        "模型版本",
        "具体是哪个版本",
    ]
    if any(pattern in text for pattern in exact_patterns):
        return True

    return ("版本" in text and len(text) <= 20) and any(
        marker in text for marker in ["你", "当前", "现在", "具体"]
    )


def _build_model_identity_response() -> str:
    display_name = settings.LLM_MODEL_DISPLAY_NAME
    model_id = settings.LLM_MODEL
    if display_name == model_id:
        return f"当前项目实际调用的模型 API 标识是 {model_id}，服务商是 DeepSeek。"
    return (
        f"当前项目实际调用的是 {display_name}，"
        f"API 标识是 {model_id}，服务商是 DeepSeek。"
    )


def _generate_session_title(message: str) -> str:
    """从首条用户消息生成简短会话标题，不额外调用 LLM。"""
    title = re.sub(r"\s+", " ", message).strip()
    title = re.sub(r"^(你好|您好|哈喽|hello|hi)[，,。\s]*", "", title, flags=re.IGNORECASE)
    title = re.sub(r"^(请|帮我|麻烦|能否|可以)?(帮我)?", "", title).strip()
    title = re.sub(r"(一下|吗|呢|吧)[？?。!！]*$", "", title).strip()
    title = title.strip("「」“”\"'`，,。！？?：:；;、 ")
    if not title:
        return "新对话"
    return title[:24]


def _maybe_update_session_title(session: ConversationSession, message: str, history: list) -> None:
    if history:
        return
    if (session.title or "新对话") != "新对话":
        return
    session.title = _generate_session_title(message)


def _wrap_math(text: str) -> str:
    """给公式加 $：纯公式行包 $$，混排行包内联 $"""
    import re

    lines = text.split('\n')
    result = []
    for line in lines:
        stripped = line.strip()
        single_line_display = re.match(r"^\$\$\s*(.+?)\s*\$\$$", stripped)
        if single_line_display:
            result.extend(["$$", single_line_display.group(1), "$$"])
            continue
        # 已有 $，不动；表格行不动
        if '$' in stripped or stripped.startswith('|'):
            result.append(line)
            continue
        # 包含 LaTeX 命令
        if re.search(r'\\[a-zA-Z]', stripped):
            # 以 \ 或字母+_{ 开头 → 纯公式行，包 $$
            if re.match(r'^[\\a-zA-Z]', stripped):
                clean = re.sub(r'^[>\-\*]\s*', '', stripped)
                result.extend(["$$", clean, "$$"])
            else:
                # 混排行：给每个 \cmd{...} 包 $...$
                wrapped = re.sub(
                    r'(\\[a-zA-Z]+(?:\\[a-zA-Z]+)?(?:\{[^}]*\})?(?:_\{[^}]*\})?(?:\^\{[^}]*\})?)',
                    r'$\1$', stripped
                )
                result.append(wrapped)
        else:
            result.append(line)
    return '\n'.join(result)


def _is_noise_chunk(text: str) -> bool:
    """过滤表格、乱码等低质量文本块"""
    if len(text) < 50:
        return True
    # 非字母数字比例过高 → 可能是表格
    alpha_ratio = sum(c.isalpha() for c in text) / len(text)
    if alpha_ratio < 0.3:
        return True
    # 空格/制表符比例过高
    space_ratio = sum(c.isspace() for c in text) / len(text)
    if space_ratio > 0.3:
        return True
    return False


def _estimate_tokens(text: str) -> int:
    """粗略估算中英文混合文本 token 数，用于动态控制 RAG 片段数量。"""
    if not text:
        return 0
    return max(1, len(text) // 3)


def _select_rag_top_k(message: str, history: list, library_info: str = "") -> int:
    """根据已有上下文长度选择 RAG top_k，避免长对话继续塞满上下文。"""
    history_text = "\n".join(
        f"{item.message}\n{item.response}"
        for item in history
        if getattr(item, "message", None) or getattr(item, "response", None)
    )
    used_tokens = (
        _estimate_tokens(message)
        + _estimate_tokens(history_text)
        + _estimate_tokens(library_info)
    )
    remaining = RAG_CONTEXT_TOKEN_BUDGET - used_tokens
    if remaining <= RAG_AVG_SOURCE_TOKENS * RAG_MIN_TOP_K:
        return RAG_MIN_TOP_K

    dynamic_top_k = remaining // RAG_AVG_SOURCE_TOKENS
    return max(RAG_MIN_TOP_K, min(TOP_K, dynamic_top_k))


def _evidence_terms(text: str) -> list[str]:
    """抽取用于判断证据相关性的轻量关键词。"""
    raw_terms = re.findall(r"[a-zA-Z][a-zA-Z0-9_-]{2,}|[\u4e00-\u9fff]{2,}", (text or "").lower())
    terms = []
    seen = set()
    for term in raw_terms:
        if term in _RAG_STOPWORDS or len(term) < 2:
            continue
        if term not in seen:
            terms.append(term)
            seen.add(term)
    return terms


def _has_sufficient_evidence(query: str, docs: list) -> bool:
    """判断检索片段是否至少覆盖了问题中的核心词。"""
    if not docs:
        return False
    terms = _evidence_terms(query)
    if not terms:
        return True

    evidence_text = "\n".join(getattr(doc, "page_content", "") for doc in docs).lower()
    matched = [term for term in terms if term in evidence_text]
    coverage = len(matched) / max(len(terms), 1)
    return (
        len(matched) >= RAG_MIN_EVIDENCE_MATCHED_TERMS
        and coverage >= RAG_MIN_EVIDENCE_TOKEN_OVERLAP
    )


def _build_insufficient_evidence_response(active_literature: Literature | None = None) -> str:
    target = f"《{active_literature.title}》" if active_literature else "当前文献库"
    return (
        f"我在{target}中没有检索到足够直接的原文依据来回答这个问题。"
        "为了避免编造结论，我先不硬答。你可以换一个更具体的问题，"
        "或确认是否需要我扩大到全部文献库检索。"
    )


def _parse_citations(output: str, source_map: dict) -> dict:
    """从回答中解析 [N] 标记，映射回来源信息"""
    found = set(re.findall(r"\[(\d+)\]", output))
    return {n: source_map[n] for n in found if n in source_map}


def _citation_sort_key(item: tuple[str, dict]) -> int:
    try:
        return int(item[0])
    except ValueError:
        return 0


def _citation_dict_to_list(citations: dict) -> list[dict]:
    return [
        {"ref": ref, **source}
        for ref, source in sorted(citations.items(), key=_citation_sort_key)
    ]


def _ensure_minimum_citation(output: str, source_map: dict) -> str:
    """LLM 漏标时追加最相关来源，确保回答正文至少含一个来源标记。"""
    if not source_map or _parse_citations(output, source_map):
        return output

    first_ref = sorted(source_map.keys(), key=lambda x: int(x) if x.isdigit() else 0)[0]
    lines = output.rstrip().split("\n")
    for idx in range(len(lines) - 1, -1, -1):
        stripped = lines[idx].strip()
        if not stripped:
            continue
        if stripped.startswith(("#", "|", "$$", "```")):
            continue
        if re.match(r"^[-*]\s+", stripped):
            continue
        lines[idx] = f"{lines[idx]} [{first_ref}]"
        return "\n".join(lines)

    return f"{output.rstrip()} [{first_ref}]"


def _build_citation_context(docs: list) -> tuple[str, dict]:
    """构建带编号的 RAG 上下文 + 来源映射表"""
    source_map = {}
    parts = []
    for i, doc in enumerate(docs, 1):
        ref = f"[{i}]"
        section = doc.metadata.get("section")
        location = f"page {doc.metadata.get('page_num')}" if doc.metadata.get("page_num") else ""
        header = " · ".join(part for part in [section, location] if part)
        prefix = f"{ref} ({header})" if header else ref
        parts.append(f"{prefix} {doc.page_content}")
        source_map[str(i)] = {
            "ref": str(i),
            "literature_id": doc.metadata.get("literature_id", "?"),
            "chunk_index": doc.metadata.get("chunk_index", 0),
            "page_num": doc.metadata.get("page_num"),
            "highlight_x": doc.metadata.get("highlight_x"),
            "highlight_y": doc.metadata.get("highlight_y"),
            "highlight_w": doc.metadata.get("highlight_w"),
            "highlight_h": doc.metadata.get("highlight_h"),
            "content": doc.page_content[:500],
        }
    return "\n\n".join(parts), source_map


def _enrich_source_map(source_map: dict, lit_map: dict) -> dict:
    enriched = {}
    for ref, source in source_map.items():
        item = dict(source)
        lit = lit_map.get(item.get("literature_id"))
        if lit:
            item["title"] = lit.title
            item["authors"] = lit.authors
            item["year"] = lit.year
            item["venue"] = lit.venue
        enriched[ref] = item
    return enriched


@router.post("", response_model=ChatResponse)
async def chat(
    request: ChatRequest,
    db: Session = Depends(get_db),
):
    """智能问答（支持多轮对话、来源引用）"""
    start = now_ms()
    try:
        logger.info(
            f"收到聊天请求: {request.message[:100]}, "
            f"session={request.session_id}, user={request.user_id}"
        )

        # ---- 1. 会话生命周期 ----
        session_id = request.session_id
        if not session_id:
            # 未指定 session → 自动续上用户最近一次对话（24 小时内）
            recent = (
                db.query(ConversationSession)
                .filter(
                    ConversationSession.user_id == request.user_id,
                    ConversationSession.is_deleted == False,
                )
                .order_by(ConversationSession.created_at.desc())
                .first()
            )
            if recent:
                session = recent
                session_id = session.id
            else:
                session = ConversationSession(
                    id=str(uuid.uuid4()),
                    user_id=request.user_id,
                    literature_id=request.literature_id,
                )
                db.add(session)
                db.commit()
                session_id = session.id
        else:
            session = db.query(ConversationSession).filter(
                ConversationSession.id == session_id,
                ConversationSession.is_deleted == False,
            ).first()
            if not session:
                raise HTTPException(status_code=404, detail="会话不存在")

        # ---- 2. 加载历史 ----
        history = (
            db.query(ChatMessage)
            .filter(ChatMessage.session_id == session_id)
            .order_by(ChatMessage.created_at.desc())
            .limit(10)
            .all()
        )
        history.reverse()

        # ---- 3. 模型身份问题直接由后端配置回答 ----
        if _is_model_identity_query(request.message):
            output = _build_model_identity_response()
            msg = ChatMessage(
                session_id=session_id,
                user_id=request.user_id,
                literature_id=request.literature_id or session.literature_id,
                message=request.message,
                response=output,
                sources=json.dumps([], ensure_ascii=False),
            )
            db.add(msg)
            _maybe_update_session_title(session, request.message, history)
            session.updated_at = func.now()
            db.commit()
            elapsed = duration_ms(start)
            increment("chat_requests_total", kind="model_identity")
            observe_latency("chat_request_duration_ms", elapsed, kind="model_identity")
            log_event(
                "chat_request",
                kind="model_identity",
                session_id=session_id,
                user_id=request.user_id,
                duration_ms=elapsed,
                source_count=0,
            )

            logger.info(
                f"模型身份问题直接返回: model={settings.LLM_MODEL}, "
                f"session={session_id}, msg={msg.id}"
            )
            return ChatResponse(
                response=output,
                sources=[],
                referenced_papers=[],
                session_id=session_id,
                message_id=msg.id,
            )

        # ---- 4. 初始化 Agent + 注入历史 ----
        agent = LiteratureAgent(db_session=db)
        agent.set_user_id(request.user_id)
        history_pairs = []
        for msg in history:
            history_pairs.append({"role": "user", "content": msg.message})
            history_pairs.append({"role": "assistant", "content": msg.response})
        agent.load_history(history_pairs)

        # ---- 5. 判断是否需要 RAG 检索 ----
        library_keywords = [
            "文献库", "有哪些论文", "几篇论文", "论文列表", "文献列表",
            "list papers", "what papers", "my library", "上传了哪些", "上传了几篇",
            "有多少篇", "有哪些文献", "几篇文献",
        ]
        is_library_query = any(kw in request.message for kw in library_keywords)
        # 短问候/闲聊不需要 RAG
        is_small_talk = len(request.message) < 15 and not any(
            kw in request.message for kw in ["贡献", "方法", "结果", "对比", "区别", "分析", "总结", "解释"]
        )
        skip_rag = is_library_query or is_small_talk

        active_literature_id = request.literature_id or session.literature_id

        # 文献库清单会进入上下文，也参与动态 top_k 估算。
        all_literatures = db.query(Literature).all()
        library_info = ""
        active_literature = None
        if not all_literatures:
            skip_rag = True
        else:
            active_literature = next(
                (lit for lit in all_literatures if lit.id == active_literature_id),
                None,
            )
            if is_library_query:
                parts = [f"用户文献库共有 {len(all_literatures)} 篇论文：\n"]
                for lit in all_literatures:
                    abstract_preview = (lit.abstract or "无摘要")[:300]
                    parts.append(
                        f"### [{lit.id}] {lit.title}\n"
                        f"- 作者: {lit.authors}\n"
                        f"- 摘要: {abstract_preview}\n"
                    )
                library_info = "\n".join(parts)
            else:
                parts = [f"用户文献库中共 {len(all_literatures)} 篇论文："]
                for lit in all_literatures:
                    parts.append(f"- [ID:{lit.id}] {lit.title}（{lit.authors}）")
                library_info = "\n".join(parts)

        dynamic_top_k = _select_rag_top_k(request.message, history, library_info)

        # ---- 6. RAG 检索 + 重排 ----
        docs = []
        if not skip_rag:
            retriever = HybridRetriever()
            docs = retriever.retrieve(
                request.message,
                literature_id=active_literature_id,
                top_k=dynamic_top_k * 2,
            )
            # 过滤表格/乱码块
            docs = [d for d in docs if not _is_noise_chunk(d.page_content)]
            if docs:
                reranker = Reranker()
                contents = [doc.page_content for doc in docs]
                ranked = reranker.rerank(request.message, contents, top_k=dynamic_top_k)
                content_to_doc = {doc.page_content: doc for doc in docs}
                docs = [
                    content_to_doc[content]
                    for content, _ in ranked
                    if content in content_to_doc
                ]

            if not _has_sufficient_evidence(request.message, docs):
                output = _build_insufficient_evidence_response(active_literature)
                msg = ChatMessage(
                    session_id=session_id,
                    user_id=request.user_id,
                    literature_id=request.literature_id or session.literature_id,
                    message=request.message,
                    response=output,
                    sources=json.dumps([], ensure_ascii=False),
                    citations=json.dumps({}, ensure_ascii=False),
                )
                db.add(msg)
                _maybe_update_session_title(session, request.message, history)
                session.updated_at = func.now()
                db.commit()

                elapsed = duration_ms(start)
                increment("chat_requests_total", kind="rag_no_evidence")
                observe_latency("chat_request_duration_ms", elapsed, kind="rag_no_evidence")
                log_event(
                    "chat_request",
                    kind="rag_no_evidence",
                    session_id=session_id,
                    user_id=request.user_id,
                    literature_id=request.literature_id or session.literature_id,
                    duration_ms=elapsed,
                    retrieved_docs=len(docs),
                    rag_top_k=dynamic_top_k,
                )
                return ChatResponse(
                    response=output,
                    sources=[],
                    referenced_papers=[],
                    session_id=session_id,
                    message_id=msg.id,
                )

        # ---- 7. 构建上下文 ----
        rag_context, source_map = _build_citation_context(docs)

        # 从检索到的 docs 中提取引用的论文
        referenced_papers = {}
        for doc in docs:
            lit_id = doc.metadata.get("literature_id")
            if lit_id and lit_id not in referenced_papers:
                referenced_papers[lit_id] = {
                    "literature_id": lit_id,
                    "content_preview": doc.page_content[:200],
                }

        context_parts = []
        if not skip_rag:
            context_parts.append(
                "来源引用规则：下方文献原文片段已按 [1]、[2] 编号。"
                "凡是基于片段给出的事实、结论、公式、实验结果或图表解读，"
                "必须在同一句或同一段末尾标注对应来源编号，如 [1] 或 [1][3]。"
                "只能使用下方实际存在的编号，不要编造编号，不要只写论文标题替代编号。"
                "回答前先核对证据；没有被片段支持的信息必须明确说没有找到依据。"
            )
        if active_literature and active_literature.file_path:
            context_parts.append(
                "当前选中文献可用于 graph_extractor 的 PDF 路径："
                f"{active_literature.file_path}\n"
                "当用户要求提取或查看某页图表时，使用这个 file_path。"
            )
        if library_info:
            context_parts.append(library_info)
        if rag_context:
            # 标注这是哪篇论文的原文
            paper_refs = {}
            for lit_id, info in referenced_papers.items():
                title = info.get("title", f"文献{lit_id}")
                paper_refs[lit_id] = title
            paper_label = "、".join(paper_refs.values()) if paper_refs else "已上传论文"
            context_parts.append(
                f"以下是你已上传的论文《{paper_label}》的原文内容，"
                f"你直接基于这些内容回答，不要说你无法解析PDF：\n{rag_context}"
            )
        full_context = "\n\n".join(context_parts)

        # 用数据库里的论文信息丰富 referenced_papers
        lit_map = {lit.id: lit for lit in all_literatures}
        source_map = _enrich_source_map(source_map, lit_map)
        for lit_id in referenced_papers:
            lit = lit_map.get(lit_id)
            if lit:
                referenced_papers[lit_id]["title"] = lit.title
                referenced_papers[lit_id]["authors"] = lit.authors

        # ---- 8. 运行 Agent ----
        # LTM 由 arun 内部检索注入 context，不污染记忆
        result = await agent.arun(
            user_input=request.message,
            context=full_context,
        )
        output = _ensure_minimum_citation(
            _wrap_math(result["output"]),
            source_map if not is_small_talk else {},
        )

        # ---- 9. 解析引用 ----
        citations = {}
        if source_map:
            citations = _parse_citations(output, source_map)
        cited_sources = _citation_dict_to_list(citations)

        # ---- 10. 持久化 ----
        msg = ChatMessage(
            session_id=session_id,
            user_id=request.user_id,
            literature_id=request.literature_id or session.literature_id,
            message=request.message,
            response=output,
            sources=json.dumps(
                cited_sources, ensure_ascii=False
            ),
            citations=json.dumps(citations, ensure_ascii=False),
        )
        db.add(msg)
        _maybe_update_session_title(session, request.message, history)
        session.updated_at = func.now()
        db.commit()

        logger.info(f"聊天处理完成: session={session_id}, msg={msg.id}")
        elapsed = duration_ms(start)
        increment("chat_requests_total", kind="rag" if not skip_rag else "no_rag")
        observe_latency("chat_request_duration_ms", elapsed, kind="rag" if not skip_rag else "no_rag")
        log_event(
            "chat_request",
            kind="rag" if not skip_rag else "no_rag",
            session_id=session_id,
            user_id=request.user_id,
            literature_id=request.literature_id or session.literature_id,
            duration_ms=elapsed,
            retrieved_docs=len(docs),
            rag_top_k=dynamic_top_k,
            cited_sources=len(cited_sources),
            response_chars=len(output),
        )

        return ChatResponse(
            response=output,
            sources=[] if is_small_talk else cited_sources,
            referenced_papers=[] if is_small_talk else list(referenced_papers.values()),
            session_id=session_id,
            message_id=msg.id,
        )

    except HTTPException:
        raise
    except Exception as e:
        increment("chat_errors_total")
        logger.error(f"聊天处理失败: {str(e)}", exc_info=True)
        log_event("chat_request_error", level="error", user_id=request.user_id, error=str(e))
        raise HTTPException(status_code=500, detail=f"处理请求失败: {str(e)}")
