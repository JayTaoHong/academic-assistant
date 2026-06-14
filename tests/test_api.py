import pytest
from unittest.mock import patch, AsyncMock
from types import SimpleNamespace
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from backend.main import app
from backend.database import Base
import os
import tempfile

client = TestClient(app)


@pytest.fixture(scope="function")
def test_db():
    """创建临时测试数据库，隔离测试环境"""
    import backend.database as db_module

    db_fd, db_path = tempfile.mkstemp(suffix=".db")
    test_url = f"sqlite:///{db_path}"

    test_engine = create_engine(test_url, connect_args={"check_same_thread": False})
    TestSessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=test_engine)

    old_engine = db_module.engine
    old_session = db_module.SessionLocal

    db_module.engine = test_engine
    db_module.SessionLocal = TestSessionLocal

    Base.metadata.create_all(bind=test_engine)

    yield

    Base.metadata.drop_all(bind=test_engine)
    db_module.engine = old_engine
    db_module.SessionLocal = old_session
    os.close(db_fd)
    os.unlink(db_path)


def test_root():
    response = client.get("/")
    assert response.status_code == 200
    assert "欢迎使用" in response.json()["message"]


def test_health_and_metrics(test_db):
    health_response = client.get("/health")
    assert health_response.status_code == 200
    health = health_response.json()
    assert health["status"] in {"ok", "degraded"}
    assert "database" in health["checks"]
    assert "llm_config" in health["checks"]

    metrics_response = client.get("/metrics")
    assert metrics_response.status_code == 200
    metrics = metrics_response.json()
    assert "counters" in metrics
    assert "latencies_ms" in metrics


def test_create_session_has_display_time(test_db):
    response = client.post(
        "/api/v1/sessions",
        json={"user_id": "test_user", "title": "时间测试"},
    )

    assert response.status_code == 200
    data = response.json()
    assert data["created_at"]
    assert data["updated_at"]

    list_response = client.get("/api/v1/sessions", params={"user_id": "test_user"})
    assert list_response.status_code == 200
    sessions = list_response.json()
    assert sessions[0]["created_at"]
    assert sessions[0]["updated_at"]


def test_create_session_reuses_empty_untitled_session(test_db):
    first = client.post("/api/v1/sessions", json={"user_id": "test_user"})
    second = client.post("/api/v1/sessions", json={"user_id": "test_user"})

    assert first.status_code == 200
    assert second.status_code == 200
    assert second.json()["id"] == first.json()["id"]

    list_response = client.get("/api/v1/sessions", params={"user_id": "test_user"})
    assert list_response.status_code == 200
    assert len(list_response.json()) == 1


def test_literature_management_search_and_metadata(test_db):
    from backend.database import SessionLocal
    from backend.models.literature import Literature

    db = SessionLocal()
    try:
        lit = Literature(
            title="Latent Diffusion Models",
            authors="Robin Rombach",
            abstract="High resolution image synthesis",
            year="2022",
            venue="CVPR",
            tags="diffusion,generation",
            category="生成模型",
            notes="重点关注潜空间扩散",
            file_name="ldm.pdf",
            file_path="/tmp/ldm.pdf",
        )
        db.add(lit)
        db.commit()
        literature_id = lit.id
    finally:
        db.close()

    search_response = client.get("/api/v1/literature", params={"q": "潜空间"})
    assert search_response.status_code == 200
    assert len(search_response.json()) == 1
    assert search_response.json()[0]["venue"] == "CVPR"

    filter_response = client.get("/api/v1/literature", params={"tag": "diffusion", "category": "生成模型"})
    assert filter_response.status_code == 200
    assert len(filter_response.json()) == 1

    update_response = client.patch(
        f"/api/v1/literature/{literature_id}",
        json={"tags": "diffusion,ldm", "category": "图像生成", "notes": "已精读"},
    )
    assert update_response.status_code == 200
    data = update_response.json()
    assert data["tags"] == "diffusion,ldm"
    assert data["category"] == "图像生成"
    assert data["structured_notes"]["personal_thoughts"] == "已精读"


def test_literature_structured_notes_roundtrip(test_db):
    from backend.database import SessionLocal
    from backend.models.literature import Literature

    db = SessionLocal()
    try:
        lit = Literature(
            title="Structured Notes Paper",
            authors="Author",
            abstract="Abstract",
            notes="旧版纯文本笔记",
            file_name="notes.pdf",
            file_path="/tmp/notes.pdf",
        )
        db.add(lit)
        db.commit()
        literature_id = lit.id
    finally:
        db.close()

    detail = client.get(f"/api/v1/literature/{literature_id}")
    assert detail.status_code == 200
    assert detail.json()["structured_notes"]["personal_thoughts"] == "旧版纯文本笔记"

    update = client.patch(
        f"/api/v1/literature/{literature_id}",
        json={
            "structured_notes": {
                "core_contribution": "提出潜空间扩散框架",
                "method_summary": "先压缩再扩散",
                "experiment_findings": "FID 表现较好",
                "limitations": "依赖压缩模型",
                "personal_thoughts": "适合综述",
                "open_questions": "如何改进条件控制",
            }
        },
    )
    assert update.status_code == 200
    data = update.json()
    assert data["structured_notes"]["core_contribution"] == "提出潜空间扩散框架"
    assert data["structured_notes"]["open_questions"] == "如何改进条件控制"


def test_literature_pdf_preview_returns_file(test_db, tmp_path):
    from backend.database import SessionLocal
    from backend.models.literature import Literature

    pdf_path = tmp_path / "paper.pdf"
    pdf_path.write_bytes(b"%PDF-1.4\n%%EOF")

    db = SessionLocal()
    try:
        lit = Literature(
            title="PDF Preview Paper",
            authors="Author",
            abstract="Abstract",
            file_name="paper.pdf",
            file_path=str(pdf_path),
        )
        db.add(lit)
        db.commit()
        literature_id = lit.id
    finally:
        db.close()

    response = client.get(f"/api/v1/literature/{literature_id}/pdf")

    assert response.status_code == 200
    assert response.headers["content-type"].startswith("application/pdf")
    assert response.content.startswith(b"%PDF")


def test_literature_pdf_page_preview_returns_png(test_db, tmp_path):
    import fitz
    from backend.database import SessionLocal
    from backend.models.literature import Literature

    pdf_path = tmp_path / "paper-page.pdf"
    doc = fitz.open()
    page = doc.new_page()
    page.insert_text((72, 72), "Highlighted source text for preview.")
    doc.save(pdf_path)
    doc.close()

    db = SessionLocal()
    try:
        lit = Literature(
            title="PDF Page Preview Paper",
            authors="Author",
            abstract="Abstract",
            file_name="paper-page.pdf",
            file_path=str(pdf_path),
        )
        db.add(lit)
        db.commit()
        literature_id = lit.id
    finally:
        db.close()

    response = client.get(f"/api/v1/literature/{literature_id}/pdf/pages/1")

    assert response.status_code == 200
    assert response.headers["content-type"].startswith("image/png")
    assert response.content.startswith(b"\x89PNG")


def test_literature_pdf_highlight_returns_full_pdf(test_db, tmp_path):
    import fitz
    from backend.database import SessionLocal
    from backend.models.literature import Literature

    pdf_path = tmp_path / "highlight-source.pdf"
    doc = fitz.open()
    page = doc.new_page()
    page.insert_text((72, 72), "Highlighted source text for full PDF preview.")
    doc.save(pdf_path)
    doc.close()

    db = SessionLocal()
    try:
        lit = Literature(
            title="Highlighted PDF",
            authors="Author",
            abstract="Abstract",
            file_name="highlight-source.pdf",
            file_path=str(pdf_path),
        )
        db.add(lit)
        db.commit()
        literature_id = lit.id
    finally:
        db.close()

    response = client.get(
        f"/api/v1/literature/{literature_id}/pdf/highlight",
        params={"page_num": 1, "x": 0.1, "y": 0.1, "w": 0.3, "h": 0.1},
    )

    assert response.status_code == 200
    assert response.headers["content-type"].startswith("application/pdf")
    assert response.content.startswith(b"%PDF")


def test_literature_pdf_preview_missing_file_returns_404(test_db):
    from backend.database import SessionLocal
    from backend.models.literature import Literature

    db = SessionLocal()
    try:
        lit = Literature(
            title="Missing PDF Preview Paper",
            authors="Author",
            abstract="Abstract",
            file_name="missing.pdf",
            file_path="/tmp/not-exist-academic-assistant-preview.pdf",
        )
        db.add(lit)
        db.commit()
        literature_id = lit.id
    finally:
        db.close()

    response = client.get(f"/api/v1/literature/{literature_id}/pdf")

    assert response.status_code == 404
    assert "PDF 文件不存在" in response.json()["detail"]


@patch("backend.api.review.BaseAgent")
@patch("backend.api.review.AcademicSearchTool")
def test_review_external_uses_academic_search(mock_search_cls, mock_agent_cls, test_db):
    mock_search_cls.return_value.arun = AsyncMock(return_value={
        "papers": [{
            "title": "External Paper",
            "authors": ["Author One"],
            "abstract": "External abstract",
            "year": 2024,
            "source": "arXiv",
            "url": "https://example.com",
        }]
    })
    mock_agent_cls.return_value.arun = AsyncMock(return_value={
        "output": "外部综述",
        "intermediate_steps": [],
    })

    response = client.post(
        "/api/v1/review",
        json={"topic": "diffusion nowcasting", "source": "external", "max_papers": 5},
    )

    assert response.status_code == 200
    data = response.json()
    assert data["source"] == "external"
    assert data["paper_count"] == 1
    assert data["papers"][0]["title"] == "External Paper"
    assert data["sources"] == []
    mock_search_cls.assert_called_once()


@patch("backend.api.review.BaseAgent")
@patch("backend.api.review.HybridRetriever")
def test_review_local_uses_library_and_rag_sources(mock_retriever_cls, mock_agent_cls, test_db):
    from backend.database import SessionLocal
    from backend.models.literature import Literature
    from langchain_core.documents import Document

    db = SessionLocal()
    try:
        lit = Literature(
            title="PreDiff",
            authors="Researcher",
            abstract="Latent diffusion for precipitation nowcasting.",
            year="2023",
            venue="NeurIPS",
            tags="diffusion,nowcasting",
            file_name="prediff.pdf",
            file_path="/tmp/prediff.pdf",
        )
        db.add(lit)
        db.commit()
        literature_id = lit.id
    finally:
        db.close()

    mock_retriever_cls.return_value.retrieve.return_value = [
        Document(
            page_content="PreDiff uses latent diffusion and knowledge alignment.",
            metadata={
                "literature_id": literature_id,
                "chunk_index": 2,
                "page_num": 5,
                "section": "Method",
                "highlight_x": 0.1,
                "highlight_y": 0.2,
                "highlight_w": 0.3,
                "highlight_h": 0.1,
            },
        )
    ]
    mock_agent_cls.return_value.arun = AsyncMock(return_value={
        "output": "本地综述 [S1]",
        "intermediate_steps": [],
    })

    response = client.post(
        "/api/v1/review",
        json={"topic": "PreDiff", "source": "local", "max_papers": 5},
    )

    assert response.status_code == 200
    data = response.json()
    assert data["source"] == "local"
    assert data["paper_count"] == 1
    assert data["papers"][0]["literature_id"] == literature_id
    assert data["sources"][0]["ref"] == "S1"
    assert data["sources"][0]["page_num"] == 5
    assert data["sources"][0]["section"] == "Method"
    assert data["sources"][0]["highlight_x"] == 0.1
    assert data["evidence_summary"][0]["refs"] == ["S1"]
    assert data["evidence_summary"][0]["sections"] == ["Method"]
    mock_retriever_cls.return_value.retrieve.assert_called_once()
    prompt = mock_agent_cls.return_value.arun.call_args.args[0]
    assert "## 关键论文对比" in prompt
    assert "Method · p.5" in prompt


@patch("backend.api.review.BaseAgent")
@patch("backend.api.review.HybridRetriever")
def test_review_local_returns_insufficient_evidence_without_agent(mock_retriever_cls, mock_agent_cls, test_db):
    from backend.database import SessionLocal
    from backend.models.literature import Literature

    db = SessionLocal()
    try:
        lit = Literature(
            title="Unrelated Paper",
            authors="Researcher",
            abstract="A short abstract.",
            year="2024",
            venue="arXiv",
            file_name="unrelated.pdf",
            file_path="/tmp/unrelated.pdf",
        )
        db.add(lit)
        db.commit()
    finally:
        db.close()

    mock_retriever_cls.return_value.retrieve.return_value = []

    response = client.post(
        "/api/v1/review",
        json={"topic": "quantum protein folding", "source": "local", "max_papers": 5},
    )

    assert response.status_code == 200
    data = response.json()
    assert "没有检索到足够支撑该主题综述的原文片段" in data["summary"]
    assert data["sources"] == []
    assert data["evidence_summary"] == []
    mock_agent_cls.return_value.arun.assert_not_called()


def test_review_filters_cited_sources_and_builds_evidence_summary():
    from backend.api.review import _build_evidence_summary, _filter_cited_sources

    sources = [
        {"ref": "S1", "title": "Paper A", "year": "2023", "venue": "ICLR", "section": "Method", "page_num": 2},
        {"ref": "S2", "title": "Paper B", "year": "2024", "venue": "NeurIPS", "section": "Experiment", "page_num": 5},
    ]

    cited = _filter_cited_sources(sources, "方法来自第一篇论文 [S1]，未引用第二篇。")
    assert [source["ref"] for source in cited] == ["S1"]

    evidence_summary = _build_evidence_summary(cited)
    assert evidence_summary == [{
        "title": "Paper A",
        "year": "2023",
        "venue": "ICLR",
        "refs": ["S1"],
        "sections": ["Method"],
        "pages": [2],
    }]


@patch("backend.api.evals.run_case")
@patch("backend.api.evals.load_cases")
def test_run_rag_eval_endpoint_returns_summary(mock_load_cases, mock_run_case, test_db):
    from evals.run_rag_eval import EvalResult

    mock_load_cases.return_value = [
        {"id": "ok", "question": "你是什么模型"},
        {"id": "bad", "question": "解释论文方法"},
    ]
    mock_run_case.side_effect = [
        EvalResult(
            case_id="ok",
            passed=True,
            latency_ms=100,
            checks={"non_empty_answer": True},
            failed_checks=[],
            source_count=0,
        ),
        EvalResult(
            case_id="bad",
            passed=False,
            latency_ms=300,
            checks={"non_empty_answer": True, "citation_marker": False},
            failed_checks=["citation_marker"],
            source_count=0,
            invalid_refs=[],
        ),
    ]

    response = client.post(
        "/api/v1/evals/rag",
        json={"max_cases": 2},
    )

    assert response.status_code == 200
    data = response.json()
    assert data["passed"] == 1
    assert data["total"] == 2
    assert data["pass_rate"] == 0.5
    assert data["avg_latency_ms"] == 200
    assert data["failed_cases"][0]["case_id"] == "bad"
    assert len(data["results"]) == 2
    assert mock_run_case.call_count == 2


@patch("backend.api.literature.HybridRetriever")
def test_delete_literature_cleans_vector_chunks(mock_retriever_cls, test_db):
    from backend.database import SessionLocal
    from backend.models.literature import Literature

    mock_retriever_cls.return_value.delete_documents.return_value = 3

    db = SessionLocal()
    try:
        lit = Literature(
            title="Delete Me",
            authors="Author",
            abstract="Abstract",
            file_name="delete.pdf",
            file_path="/tmp/delete.pdf",
        )
        db.add(lit)
        db.commit()
        literature_id = lit.id
    finally:
        db.close()

    response = client.delete(f"/api/v1/literature/{literature_id}")

    assert response.status_code == 200
    assert response.json()["deleted_chunks"] == 3
    mock_retriever_cls.return_value.delete_documents.assert_called_once_with(literature_id)


@patch("backend.api.literature.parse_pdf_task")
@patch("backend.api.literature.HybridRetriever")
def test_reparse_literature_resets_status_and_submits_task(mock_retriever_cls, mock_task, test_db, tmp_path):
    from backend.database import SessionLocal
    from backend.models.literature import Literature

    pdf_path = tmp_path / "paper.pdf"
    pdf_path.write_bytes(b"%PDF-1.4")
    mock_retriever_cls.return_value.delete_documents.return_value = 4
    mock_task.delay.return_value.id = "reparse-task-id"

    db = SessionLocal()
    try:
        lit = Literature(
            title="Failed Paper",
            authors="Author",
            abstract="Abstract",
            venue="ICLR",
            file_name="paper.pdf",
            file_path=str(pdf_path),
            file_hash="abc123",
            parse_status="failed",
            parse_error="old error",
            chunk_count=9,
        )
        db.add(lit)
        db.commit()
        literature_id = lit.id
    finally:
        db.close()

    response = client.post(f"/api/v1/literature/{literature_id}/reparse")

    assert response.status_code == 200
    data = response.json()
    assert data["parse_status"] == "pending"
    assert data["parse_error"] == ""
    assert data["chunk_count"] == 0
    assert data["parse_task_id"] == "reparse-task-id"
    assert data["deleted_chunks"] == 4
    mock_retriever_cls.return_value.delete_documents.assert_called_once_with(literature_id)
    mock_task.delay.assert_called_once_with(
        str(pdf_path),
        "paper.pdf",
        "ICLR",
        "abc123",
        literature_id,
    )


def test_reparse_literature_missing_file_returns_400(test_db):
    from backend.database import SessionLocal
    from backend.models.literature import Literature

    db = SessionLocal()
    try:
        lit = Literature(
            title="Missing File Paper",
            authors="Author",
            abstract="Abstract",
            file_name="missing.pdf",
            file_path="/tmp/not-exist-academic-assistant.pdf",
            parse_status="failed",
            parse_error="old error",
        )
        db.add(lit)
        db.commit()
        literature_id = lit.id
    finally:
        db.close()

    response = client.post(f"/api/v1/literature/{literature_id}/reparse")

    assert response.status_code == 400
    assert "PDF 文件不存在" in response.json()["detail"]


@patch("backend.api.chat.LiteratureAgent")
def test_chat_updates_default_session_title_from_first_message(mock_agent_cls, test_db):
    mock_agent = mock_agent_cls.return_value
    mock_agent.arun = AsyncMock(return_value={
        "output": "测试回复",
        "intermediate_steps": [],
    })

    session_response = client.post("/api/v1/sessions", json={"user_id": "test_user"})
    session_id = session_response.json()["id"]

    response = client.post(
        "/api/v1/chat",
        json={
            "message": "你好，解读一下这篇论文的模型框架",
            "user_id": "test_user",
            "session_id": session_id,
        },
    )

    assert response.status_code == 200
    list_response = client.get("/api/v1/sessions", params={"user_id": "test_user"})
    assert list_response.status_code == 200
    assert list_response.json()[0]["title"] == "解读一下这篇论文的模型框架"


@patch("backend.main.parse_pdf_task")
def test_upload_pdf(mock_task, test_db):
    mock_task.delay.return_value.id = "fake-task-id"

    with tempfile.NamedTemporaryFile(suffix=".pdf", delete=False) as f:
        f.write(
            b"%PDF-1.4\n%a\xc3\xa3\xcf\xd3\n"
            b"1 0 obj\n<< /Type /Catalog /Pages 2 0 R >>\nendobj\n"
            b"2 0 obj\n<< /Type /Pages /Kids [3 0 R] /Count 1 >>\nendobj\n"
            b"3 0 obj\n<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] >>\nendobj\n"
            b"xref\n0 4\n"
            b"0000000000 65535 f \n"
            b"0000000010 00000 n \n"
            b"0000000063 00000 n \n"
            b"0000000122 00000 n \n"
            b"trailer\n<< /Size 4 /Root 1 0 R >>\n"
            b"startxref\n187\n%%EOF"
        )

    try:
        with open(f.name, "rb") as file:
            response = client.post(
                "/api/v1/upload",
                files={"file": ("test.pdf", file, "application/pdf")},
            )

        assert response.status_code == 200
        data = response.json()
        assert "file_id" in data
        assert data["literature_id"] is not None
        assert data["parse_status"] == "pending"
        mock_task.delay.assert_called_once()
        assert mock_task.delay.call_args.args[-1] == data["literature_id"]
    finally:
        os.unlink(f.name)


@patch("backend.api.chat.LiteratureAgent")
def test_chat(mock_agent_cls, test_db):
    mock_agent = mock_agent_cls.return_value
    mock_agent.arun = AsyncMock(return_value={
        "output": "测试回复",
        "intermediate_steps": [],
    })

    response = client.post(
        "/api/v1/chat",
        json={"message": "你好", "user_id": "test_user"},
    )

    assert response.status_code == 200
    assert "response" in response.json()
    assert "session_id" in response.json()


@patch("backend.api.chat.LiteratureAgent")
def test_chat_model_identity_uses_config(mock_agent_cls, test_db):
    from config.settings import settings

    response = client.post(
        "/api/v1/chat",
        json={"message": "具体是哪个版本", "user_id": "test_user"},
    )

    assert response.status_code == 200
    data = response.json()
    assert settings.LLM_MODEL in data["response"]
    assert "DeepSeek" in data["response"]
    assert data["session_id"]
    assert data["message_id"] is not None
    mock_agent_cls.assert_not_called()


def test_model_identity_detection_avoids_paper_model_questions():
    from backend.api.chat import _is_model_identity_query

    assert _is_model_identity_query("你现在是什么模型")
    assert _is_model_identity_query("具体是哪个版本")
    assert not _is_model_identity_query("请解读 LDM 的模型框架")


def test_wrap_math_uses_display_blocks_for_full_formulas():
    from backend.api.chat import _wrap_math

    text = r"L_{DM} = \mathbb{E}_{x, \epsilon \sim \mathcal{N}(0,1), t} \left[ \|\epsilon - \epsilon_\theta(x_t, t)\|_2^2 \right] \tag{1}"

    assert _wrap_math(text) == f"$$\n{text}\n$$"


def test_citation_fallback_and_parsing():
    from backend.api.chat import (
        _build_citation_context,
        _ensure_minimum_citation,
        _has_sufficient_evidence,
        _parse_citations,
        _citation_dict_to_list,
    )
    from langchain_core.documents import Document

    source_map = {
        "1": {"ref": "1", "literature_id": 7, "chunk_index": 0, "content": "first"},
        "2": {"ref": "2", "literature_id": 7, "chunk_index": 1, "content": "second"},
    }

    output = _ensure_minimum_citation("LDM 在潜空间执行扩散。", source_map)
    assert output.endswith("[1]")

    citations = _parse_citations("结论来自第一段 [1]，实验来自第二段 [2]。", source_map)
    citation_list = _citation_dict_to_list(citations)
    assert [item["ref"] for item in citation_list] == ["1", "2"]

    docs = [
        Document(
            page_content="Latent diffusion trains diffusion models in latent space.",
            metadata={"literature_id": 7, "chunk_index": 0, "section": "Method", "page_num": 3},
        )
    ]
    context, built_source_map = _build_citation_context(docs)
    assert "[1] (Method · page 3)" in context
    assert built_source_map["1"]["content"].startswith("Latent diffusion")
    assert _has_sufficient_evidence("latent diffusion method", docs)
    assert not _has_sufficient_evidence("quantum protein folding", docs)


def test_dynamic_rag_top_k_shrinks_for_long_context():
    from backend.api.chat import TOP_K, RAG_MIN_TOP_K, _select_rag_top_k

    assert _select_rag_top_k("解释这篇论文的贡献", [], "") == TOP_K

    long_history = [
        SimpleNamespace(message="问题" * 1000, response="回答" * 6000),
        SimpleNamespace(message="追问" * 1000, response="补充回答" * 6000),
    ]

    assert _select_rag_top_k("继续分析实验结果", long_history, "") == RAG_MIN_TOP_K


@patch("backend.api.chat.Reranker")
@patch("backend.api.chat.HybridRetriever")
@patch("backend.api.chat.LiteratureAgent")
def test_chat_returns_no_evidence_without_calling_agent(mock_agent_cls, mock_retriever_cls, mock_reranker_cls, test_db):
    import backend.database as db_module
    from backend.models.literature import Literature
    from langchain_core.documents import Document

    db = db_module.SessionLocal()
    lit = Literature(
        title="Latent Diffusion Models",
        authors="Author",
        abstract="",
        year="2022",
        venue="arXiv",
        file_path="paper.pdf",
        file_name="paper.pdf",
        parse_status="completed",
    )
    db.add(lit)
    db.commit()
    literature_id = lit.id
    db.close()

    mock_retriever_cls.return_value.retrieve.return_value = [
        Document(
            page_content="This chunk only discusses autoencoders and image synthesis.",
            metadata={"literature_id": literature_id, "chunk_index": 0},
        )
    ]
    mock_reranker_cls.return_value.rerank.return_value = [
        ("This chunk only discusses autoencoders and image synthesis.", 0.1)
    ]

    response = client.post(
        "/api/v1/chat",
        json={"message": "量子蛋白折叠方法如何实现并验证？", "user_id": "test_user", "literature_id": literature_id},
    )

    assert response.status_code == 200
    data = response.json()
    assert "没有检索到足够直接的原文依据" in data["response"]
    assert data["sources"] == []
    mock_agent_cls.return_value.arun.assert_not_called()


def test_memory_extraction_has_periodic_schedule():
    from backend.worker import celery
    from config.settings import settings

    schedule = celery.conf.beat_schedule["extract-user-memories"]
    assert schedule["task"] == "backend.worker.extract_memories_task"
    assert schedule["schedule"] == settings.MEMORY_EXTRACTION_INTERVAL_SECONDS
