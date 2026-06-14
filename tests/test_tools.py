"""Tests for agent tools: CitationTool, AcademicSearchTool, GraphTool, PDFParserTool."""

import pytest
from unittest.mock import patch, MagicMock


# ---------------------------------------------------------------------------
# CitationTool — internal formatting logic
# ---------------------------------------------------------------------------

class TestCitationTool:
    def test_format_apa_single_author(self):
        from agent.tools.citation_tool import CitationTool
        # Tool treats FIRST word as surname: "Smith John" -> "Smith, J."
        tool = CitationTool(
            title="Machine Learning",
            authors="Smith John",
            year="2024",
            journal="AI Journal",
            volume="10",
            issue="2",
            pages="100-120",
            format="apa",
        )
        result = tool._format_apa(["Smith John"])
        assert "Smith, J." in result
        assert "2024" in result
        assert "Machine Learning" in result

    def test_format_apa_two_authors(self):
        from agent.tools.citation_tool import CitationTool
        tool = CitationTool(
            title="Deep Learning Advances",
            authors="Wang Alice, Chen Bob",
            year="2023",
            format="apa",
        )
        result = tool._format_apa(["Wang Alice", "Chen Bob"])
        assert "Wang, A." in result
        assert "Chen, B." in result
        assert "2023" in result

    def test_format_apa_three_plus_authors(self):
        from agent.tools.citation_tool import CitationTool
        tool = CitationTool(
            title="NLP Survey",
            authors="A, B, C",
            year="2025",
            format="apa",
        )
        result = tool._format_apa(["A First", "B Second", "C Third"])
        assert "et al." in result

    def test_format_gb7714_three_authors(self):
        from agent.tools.citation_tool import CitationTool
        tool = CitationTool(
            title="中文文献标题",
            authors="张三, 李四, 王五",
            year="2024",
            journal="计算机学报",
            volume="47",
            pages="1-20",
            format="gb7714",
        )
        result = tool._format_gb7714(["张三", "李四", "王五"])
        assert "张三" in result and "李四" in result and "王五" in result
        assert "[J]" in result
        assert "2024" in result

    def test_format_gb7714_many_authors(self):
        from agent.tools.citation_tool import CitationTool
        tool = CitationTool(
            title="Test",
            authors="A, B, C, D",
            year="2023",
            format="gb7714",
        )
        result = tool._format_gb7714(["A", "B", "C", "D"])
        assert "等" in result

    def test_format_mla_single_author(self):
        from agent.tools.citation_tool import CitationTool
        # Tool treats FIRST word as surname: "Doe John" -> "Doe, John."
        tool = CitationTool(
            title="Essay Title",
            authors="Doe John",
            year="2024",
            journal="Journal",
            format="mla",
        )
        result = tool._format_mla(["Doe John"])
        assert "Doe, John." in result
        assert '"Essay Title."' in result

    def test_arun_unknown_format(self):
        from agent.tools.citation_tool import CitationTool
        import asyncio
        tool = CitationTool(
            title="Test",
            authors="X",
            year="2024",
            format="unknown",
        )
        result = asyncio.run(tool.arun())
        assert "error" in result

    def test_to_schema(self):
        from agent.tools.citation_tool import CitationTool
        tool = CitationTool()
        schema = tool.to_schema()
        assert schema["function"]["name"] == "citation_tool"
        assert "title" in schema["function"]["parameters"]["properties"]


# ---------------------------------------------------------------------------
# AcademicSearchTool — tool schema and parameter handling
# ---------------------------------------------------------------------------

class TestAcademicSearchTool:
    def test_default_values(self):
        from agent.tools.search_tool import AcademicSearchTool
        tool = AcademicSearchTool()
        assert tool.max_results == 5
        assert tool.source == "both"
        assert tool.query is None  # required, not set yet

    def test_set_params(self):
        from agent.tools.search_tool import AcademicSearchTool
        tool = AcademicSearchTool()
        tool.set_params({"query": "deep learning", "max_results": 10, "source": "arxiv"})
        assert tool.query == "deep learning"
        assert tool.max_results == 10
        assert tool.source == "arxiv"

    def test_to_schema(self):
        from agent.tools.search_tool import AcademicSearchTool
        tool = AcademicSearchTool()
        schema = tool.to_schema()
        assert schema["function"]["name"] == "academic_search"
        params = schema["function"]["parameters"]
        assert "query" in params["properties"]
        assert "max_results" in params["properties"]
        assert params["properties"]["max_results"]["type"] == "integer"

    @patch("agent.tools.search_tool.aiohttp.ClientSession")
    def test_search_arxiv(self, mock_session_cls):
        from agent.tools.search_tool import AcademicSearchTool
        import asyncio

        arxiv_xml = """<?xml version="1.0" encoding="UTF-8"?>
<feed xmlns="http://www.w3.org/2005/Atom">
  <entry>
    <title>Test Paper</title>
    <author><name>Author One</name></author>
    <summary>This is a test abstract.</summary>
    <id>http://arxiv.org/abs/2401.00001</id>
    <link href="http://arxiv.org/abs/2401.00001"/>
    <published>2024-01-01</published>
  </entry>
</feed>"""

        class MockResponse:
            status = 200

            async def text(self):
                return arxiv_xml

            def raise_for_status(self):
                pass

        class MockGetContext:
            """Async context manager returned by session.get()"""
            async def __aenter__(self):
                return MockResponse()

            async def __aexit__(self, *args):
                pass

        mock_session = MagicMock()
        mock_session.get.return_value = MockGetContext()
        mock_session_cls.return_value.__aenter__.return_value = mock_session

        tool = AcademicSearchTool(query="test", source="arxiv")
        result = asyncio.run(tool.arun())

        assert "papers" in result
        assert len(result["papers"]) == 1
        assert result["papers"][0]["title"] == "Test Paper"


# ---------------------------------------------------------------------------
# GraphTool — basic smoke test
# ---------------------------------------------------------------------------

class TestGraphTool:
    def test_arun_extracts_pdf_captions(self, tmp_path):
        from agent.tools.graph_tool import GraphTool
        import asyncio
        import fitz

        pdf_path = tmp_path / "figures.pdf"
        doc = fitz.open()
        page = doc.new_page()
        page.insert_text(
            (72, 72),
            "Figure 1. Architecture overview for the proposed model.\n"
            "Regular paragraph text.",
        )
        doc.save(pdf_path)
        doc.close()

        tool = GraphTool(file_path=str(pdf_path), page_num=1, output_dir=str(tmp_path / "figures"))
        result = asyncio.run(tool.arun())

        assert result["status"] == "success"
        assert result["captions"][0]["text"].startswith("Figure 1")

    def test_arun_missing_file(self):
        from agent.tools.graph_tool import GraphTool
        import asyncio

        tool = GraphTool(file_path="/fake/path.pdf", page_num=1)
        result = asyncio.run(tool.arun())

        assert "error" in result
        assert "不存在" in result["error"]

    def test_to_schema(self):
        from agent.tools.graph_tool import GraphTool
        tool = GraphTool()
        schema = tool.to_schema()
        assert schema["function"]["name"] == "graph_extractor"
        params = schema["function"]["parameters"]["properties"]
        assert "file_path" in params
        assert "page_num" in params


# ---------------------------------------------------------------------------
# PDFParserTool — text extraction helpers
# ---------------------------------------------------------------------------

class TestPDFParserTool:
    def test_extract_title_from_text(self):
        from agent.tools.parser_tool import PDFParserTool
        from unittest.mock import MagicMock

        # Create a minimal instance with just enough to test the method
        tool = object.__new__(PDFParserTool)
        text = (
            "Deep Learning for NLP: A Comprehensive Survey\n"
            "John Smith, Jane Doe\n\n"
            "Abstract\n"
            "This paper surveys deep learning methods for NLP...\n\n"
            "Introduction\n"
            "Natural language processing has seen..."
        )
        title = PDFParserTool._extract_title_from_text(tool, text)
        assert "Deep Learning" in title

    def test_extract_title_short_text(self):
        from agent.tools.parser_tool import PDFParserTool
        tool = object.__new__(PDFParserTool)
        text = "Short\nDoc\n"
        title = PDFParserTool._extract_title_from_text(tool, text)
        assert title == "未命名文献"

    def test_extract_abstract_from_text(self):
        from agent.tools.parser_tool import PDFParserTool
        tool = object.__new__(PDFParserTool)
        text = (
            "Title Here\n\n"
            "Abstract\n"
            "This is the abstract content. It describes the paper.\n\n"
            "Introduction\n"
            "More content here..."
        )
        abstract = PDFParserTool._extract_abstract_from_text(tool, text)
        assert "abstract content" in abstract.lower()

    def test_extract_abstract_not_found(self):
        from agent.tools.parser_tool import PDFParserTool
        tool = object.__new__(PDFParserTool)
        text = "Just some text without abstract section."
        abstract = PDFParserTool._extract_abstract_from_text(tool, text)
        assert abstract == "无法提取摘要"

    def test_repair_truncated_title_joins_next_line(self):
        from agent.tools.parser_tool import PDFParserTool
        tool = object.__new__(PDFParserTool)
        text = (
            "PreDiff: Precipitation Nowcasting with\n"
            "Latent Diffusion Models\n"
            "Author One, Author Two\n"
            "Abstract\n"
            "Paper content"
        )

        repaired = PDFParserTool._repair_truncated_title(
            tool,
            "PreDiff: Precipitation Nowcasting with",
            text,
        )

        assert repaired == "PreDiff: Precipitation Nowcasting with Latent Diffusion Models"

    def test_choose_title_removes_author_appended_by_llm(self):
        from agent.tools.parser_tool import PDFParserTool
        tool = object.__new__(PDFParserTool)
        text = (
            "High-Resolution Image Synthesis with Latent Diffusion Models\n"
            "Robin Rombach1 *\n"
            "Andreas Blattmann1 ∗\n"
            "Abstract\n"
            "Paper content"
        )

        title = PDFParserTool._choose_title(
            tool,
            "High-Resolution Image Synthesis with Latent Diffusion Models Robin Rombach1 *",
            "",
            text,
        )

        assert title == "High-Resolution Image Synthesis with Latent Diffusion Models"

    def test_extract_authors_from_front_matter(self):
        from agent.tools.parser_tool import PDFParserTool
        tool = object.__new__(PDFParserTool)
        text = (
            "High-Resolution Image Synthesis with Latent Diffusion Models\n"
            "Robin Rombach1 *\n"
            "Andreas Blattmann1 ∗\n"
            "Dominik Lorenz1\n"
            "Patrick Esser\n"
            "Bjorn Ommer1\n"
            "1Ludwig Maximilian University of Munich & IWR, Heidelberg University, Germany\n"
            "Runway ML\n"
            "https://github.com/CompVis/latent-diffusion\n"
            "Abstract\n"
            "Paper content"
        )

        authors = PDFParserTool._extract_authors_from_text(
            tool,
            "High-Resolution Image Synthesis with Latent Diffusion Models",
            text,
        )

        assert authors == "Robin Rombach; Andreas Blattmann; Dominik Lorenz; Patrick Esser; Bjorn Ommer"

    def test_extract_authors_with_interleaved_affiliations(self):
        from agent.tools.parser_tool import PDFParserTool
        tool = object.__new__(PDFParserTool)
        text = (
            "PreDiff: Precipitation Nowcasting with\n"
            "Latent Diffusion Models\n"
            "Zhihan Gao∗\n"
            "The Hong Kong University of Science and Technology\n"
            "zhihan.gao@connect.ust.hk\n"
            "Xingjian Shi†\n"
            "Boson AI\n"
            "xshiab@connect.ust.hk\n"
            "Boran Han\n"
            "AWS\n"
            "boranhan@amazon.com\n"
            "Abstract\n"
            "Paper content"
        )

        authors = PDFParserTool._extract_authors_from_text(
            tool,
            "PreDiff: Precipitation Nowcasting with Latent Diffusion Models",
            text,
        )

        assert authors == "Zhihan Gao; Xingjian Shi; Boran Han"

    def test_extract_year_from_filename(self):
        from agent.tools.parser_tool import PDFParserTool
        tool = object.__new__(PDFParserTool)

        year = PDFParserTool._extract_year_from_filename(
            tool,
            "2022_High-Resolution_Image_Synthesis_with_Latent_Diffusion_Models.pdf",
        )

        assert year == "2022"

    def test_extract_venue_from_published_statement(self):
        from agent.tools.parser_tool import PDFParserTool
        tool = object.__new__(PDFParserTool)
        text = (
            "Published as a conference paper at ICLR 2026\n"
            "FLOWCAST: ADVANCING PRECIPITATION NOWCASTING\n"
            "Abstract\n"
            "Paper content"
        )

        venue = PDFParserTool._extract_venue_from_text(tool, text)

        assert venue == "ICLR"

    def test_extract_venue_from_neurips_front_matter(self):
        from agent.tools.parser_tool import PDFParserTool
        tool = object.__new__(PDFParserTool)
        text = (
            "PreDiff: Precipitation Nowcasting with Latent Diffusion Models\n"
            "Zhihan Gao\n"
            "37th Conference on Neural Information Processing Systems (NeurIPS 2023).\n"
            "arXiv:2307.10422v2 [cs.LG] 28 Dec 2023\n"
            "Abstract\n"
            "Paper content"
        )

        venue = PDFParserTool._extract_venue_from_text(tool, text)

        assert venue == "NeurIPS"

    def test_extract_venue_after_introduction_when_pdf_text_order_is_weird(self):
        from agent.tools.parser_tool import PDFParserTool
        tool = object.__new__(PDFParserTool)
        text = (
            "PreDiff: Precipitation Nowcasting with Latent Diffusion Models\n"
            "Abstract\n"
            "Paper content\n"
            "1\n"
            "Introduction\n"
            "Body text extracted before the page footer.\n"
            "37th Conference on Neural Information Processing Systems (NeurIPS 2023).\n"
            "arXiv:2307.10422v2 [cs.LG] 28 Dec 2023\n"
        )

        venue = PDFParserTool._extract_venue_from_text(tool, text)

        assert venue == "NeurIPS"

    def test_extract_venue_falls_back_to_arxiv(self):
        from agent.tools.parser_tool import PDFParserTool
        tool = object.__new__(PDFParserTool)
        text = (
            "High-Resolution Image Synthesis with Latent Diffusion Models\n"
            "Robin Rombach\n"
            "arXiv:2112.10752v2 [cs.CV] 13 Apr 2022\n"
            "Abstract\n"
            "Paper content"
        )

        venue = PDFParserTool._extract_venue_from_text(tool, text)

        assert venue == "arXiv"

    def test_extract_venue_ignores_references(self):
        from agent.tools.parser_tool import PDFParserTool
        tool = object.__new__(PDFParserTool)
        text = (
            "A Paper Without Venue\n"
            "Author One\n"
            "Abstract\n"
            "Paper content\n"
            "Introduction\n"
            "More content\n"
            "References\n"
            "[1] Someone. In CVPR, 2022."
        )

        venue = PDFParserTool._extract_venue_from_text(tool, text)

        assert venue == ""

    def test_find_duplicate_literature_matches_title_and_year(self, tmp_path):
        from agent.tools.parser_tool import PDFParserTool
        from backend.database import Base
        from backend.models.literature import Literature
        from sqlalchemy import create_engine
        from sqlalchemy.orm import sessionmaker

        engine = create_engine(f"sqlite:///{tmp_path / 'dupe.db'}", connect_args={"check_same_thread": False})
        TestingSession = sessionmaker(bind=engine)
        Base.metadata.create_all(bind=engine)
        db = TestingSession()
        existing = Literature(
            title="FlowCast: Advancing Precipitation Nowcasting with Conditional Flow Matching",
            authors="Author",
            abstract="",
            year="2026",
            venue="ICLR",
            file_path="flowcast.pdf",
            file_name="flowcast.pdf",
            parse_status="completed",
        )
        db.add(existing)
        db.commit()

        tool = PDFParserTool(db_session=db)
        duplicate = tool._find_duplicate_literature("FlowCast: New Subtitle", "2026")

        assert duplicate.id == existing.id
        db.close()

    def test_find_duplicate_literature_ignores_conflicting_year(self, tmp_path):
        from agent.tools.parser_tool import PDFParserTool
        from backend.database import Base
        from backend.models.literature import Literature
        from sqlalchemy import create_engine
        from sqlalchemy.orm import sessionmaker

        engine = create_engine(f"sqlite:///{tmp_path / 'not_dupe.db'}", connect_args={"check_same_thread": False})
        TestingSession = sessionmaker(bind=engine)
        Base.metadata.create_all(bind=engine)
        db = TestingSession()
        db.add(Literature(
            title="FlowCast",
            authors="Author",
            abstract="",
            year="2026",
            venue="ICLR",
            file_path="flowcast.pdf",
            file_name="flowcast.pdf",
            parse_status="completed",
        ))
        db.commit()

        tool = PDFParserTool(db_session=db)
        duplicate = tool._find_duplicate_literature("FlowCast", "2025")

        assert duplicate is None
        db.close()

    def test_to_schema(self):
        from agent.tools.parser_tool import PDFParserTool
        from unittest.mock import MagicMock
        tool = PDFParserTool(db_session=MagicMock())
        schema = tool.to_schema()
        assert schema["function"]["name"] == "pdf_parser"
        assert "file_path" in schema["function"]["parameters"]["properties"]
        # db_session should NOT appear in schema (non-JSON type)
        assert "db_session" not in schema["function"]["parameters"]["properties"]

    def test_locate_chunk_bbox_returns_normalized_highlight(self, tmp_path):
        from agent.tools.parser_tool import PDFParserTool
        from unittest.mock import MagicMock
        import fitz

        pdf_path = tmp_path / "highlight.pdf"
        doc = fitz.open()
        page = doc.new_page()
        page.insert_text(
            (72, 72),
            "This paragraph is the source evidence used for citation highlighting.",
        )
        doc.save(pdf_path)
        doc.close()

        doc = fitz.open(pdf_path)
        try:
            tool = PDFParserTool(db_session=MagicMock())
            bbox = tool._locate_chunk_bbox(
                doc[0],
                "This paragraph is the source evidence used for citation highlighting.",
            )
        finally:
            doc.close()

        assert bbox is not None
        assert 0 <= bbox["highlight_x"] <= 1
        assert 0 <= bbox["highlight_y"] <= 1
        assert bbox["highlight_w"] > 0
        assert bbox["highlight_h"] > 0

    @patch("agent.tools.parser_tool.HybridRetriever")
    @patch("agent.tools.parser_tool.EmbeddingModel")
    @patch("agent.tools.parser_tool.SemanticChunker")
    @patch("agent.tools.parser_tool.fitz.open")
    def test_arun_persists_llm_year_and_venue(
        self,
        mock_fitz_open,
        mock_chunker_cls,
        mock_embedding_cls,
        mock_retriever_cls,
        tmp_path,
    ):
        from agent.tools.parser_tool import PDFParserTool
        from backend.database import Base
        from backend.models.literature import Literature
        from sqlalchemy import create_engine
        from sqlalchemy.orm import sessionmaker
        from unittest.mock import AsyncMock, MagicMock
        import asyncio

        pdf_path = tmp_path / "paper.pdf"
        pdf_path.write_bytes(b"%PDF-1.4")

        class FakePage:
            def get_text(self):
                return "Title\nAbstract\nThis is an abstract for testing.\nIntroduction"

        class FakeDoc:
            metadata = {}

            def __iter__(self):
                return iter([FakePage()])

        fake_doc = FakeDoc()
        mock_fitz_open.return_value = fake_doc

        fake_chunk = MagicMock()
        fake_chunk.page_content = "chunk text"
        fake_chunk.metadata = {"page_num": 1}
        mock_chunker_cls.return_value.split_pages.return_value = [fake_chunk]
        mock_embedding_cls.return_value.embed_documents.return_value = [[0.1, 0.2]]

        engine = create_engine(f"sqlite:///{tmp_path / 'test.db'}", connect_args={"check_same_thread": False})
        TestingSession = sessionmaker(bind=engine)
        Base.metadata.create_all(bind=engine)
        db = TestingSession()

        tool = PDFParserTool(db_session=db)
        tool.file_path = str(pdf_path)
        tool._extract_metadata_via_llm = AsyncMock(return_value={
            "title": "Latent Diffusion Models",
            "authors": "Robin Rombach",
            "abstract": "A paper about latent diffusion.",
            "year": "2022",
            "venue": "CVPR",
        })

        result = asyncio.run(tool.arun())

        lit = db.query(Literature).filter(Literature.id == result["literature_id"]).first()
        assert lit.year == "2022"
        assert lit.venue == "CVPR"
        db.close()

    @patch("agent.tools.parser_tool.HybridRetriever")
    @patch("agent.tools.parser_tool.EmbeddingModel")
    @patch("agent.tools.parser_tool.SemanticChunker")
    @patch("agent.tools.parser_tool.fitz.open")
    def test_arun_updates_existing_pending_literature(
        self,
        mock_fitz_open,
        mock_chunker_cls,
        mock_embedding_cls,
        mock_retriever_cls,
        tmp_path,
    ):
        from agent.tools.parser_tool import PDFParserTool
        from backend.database import Base
        from backend.models.literature import Literature
        from sqlalchemy import create_engine
        from sqlalchemy.orm import sessionmaker
        from unittest.mock import AsyncMock, MagicMock
        import asyncio

        pdf_path = tmp_path / "paper.pdf"
        pdf_path.write_bytes(b"%PDF-1.4")

        class FakePage:
            def get_text(self):
                return "Title\nAbstract\nThis is an abstract for testing.\nIntroduction"

        class FakeDoc:
            metadata = {}

            def __iter__(self):
                return iter([FakePage()])

        mock_fitz_open.return_value = FakeDoc()

        fake_chunk = MagicMock()
        fake_chunk.page_content = "chunk text"
        fake_chunk.metadata = {"page_num": 1}
        mock_chunker_cls.return_value.split_pages.return_value = [fake_chunk]
        mock_embedding_cls.return_value.embed_documents.return_value = [[0.1, 0.2]]

        engine = create_engine(f"sqlite:///{tmp_path / 'test_existing.db'}", connect_args={"check_same_thread": False})
        TestingSession = sessionmaker(bind=engine)
        Base.metadata.create_all(bind=engine)
        db = TestingSession()

        lit = Literature(
            title="paper",
            authors="",
            abstract="",
            file_path=str(pdf_path),
            file_name="paper.pdf",
            parse_status="pending",
            chunk_count=0,
        )
        db.add(lit)
        db.commit()
        literature_id = lit.id

        tool = PDFParserTool(db_session=db)
        tool.file_path = str(pdf_path)
        tool.literature_id = literature_id
        tool._extract_metadata_via_llm = AsyncMock(return_value={
            "title": "Updated Paper",
            "authors": "Author One",
            "abstract": "Updated abstract.",
            "year": "2024",
            "venue": "ICLR",
        })

        result = asyncio.run(tool.arun())

        updated = db.query(Literature).filter(Literature.id == literature_id).first()
        assert result["literature_id"] == literature_id
        assert db.query(Literature).count() == 1
        assert updated.title == "Updated Paper"
        assert updated.parse_status == "completed"
        assert updated.parse_error == ""
        assert updated.chunk_count == 1
        db.close()
