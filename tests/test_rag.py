"""Tests for RAG components: SemanticChunker, EmbeddingModel, HybridRetriever, Reranker."""

import pytest
from unittest.mock import patch, MagicMock


# ---------------------------------------------------------------------------
# SemanticChunker
# ---------------------------------------------------------------------------

class TestSemanticChunker:
    def test_split_text_returns_documents(self):
        from rag.chunker import SemanticChunker
        chunker = SemanticChunker(chunk_size=500, chunk_overlap=50)
        text = "This is sentence one. " * 100
        chunks = chunker.split_text(text)
        assert len(chunks) > 0
        assert all(hasattr(c, "page_content") for c in chunks)
        # Each chunk should have content
        assert all(len(c.page_content) > 0 for c in chunks)

    def test_short_text_returns_single_chunk(self):
        from rag.chunker import SemanticChunker
        chunker = SemanticChunker(chunk_size=1000, chunk_overlap=200)
        # 需要 >= 80 字符，否则被噪声过滤器丢弃
        text = "This is a sufficiently long sentence that spans more than eighty characters for testing."
        chunks = chunker.split_text(text)
        assert len(chunks) == 1
        assert chunks[0].page_content == text

    def test_empty_text(self):
        from rag.chunker import SemanticChunker
        chunker = SemanticChunker()
        chunks = chunker.split_text("")
        assert len(chunks) == 0

    def test_chunk_overlap(self):
        from rag.chunker import SemanticChunker
        chunker = SemanticChunker(chunk_size=200, chunk_overlap=50)
        text = "word " * 200
        chunks = chunker.split_text(text)
        # With chunk_size=200 and overlap=50, we should get multiple chunks
        assert len(chunks) >= 2
        # Each chunk should be at most chunk_size characters
        assert all(len(c.page_content) <= 200 for c in chunks)

    def test_split_pages_preserves_page_num(self):
        from rag.chunker import SemanticChunker

        chunker = SemanticChunker(chunk_size=1000, chunk_overlap=100)
        chunks = chunker.split_pages([
            (3, "This page contains enough alphabetic content to pass the quality filter and keep metadata."),
        ])

        assert len(chunks) == 1
        assert chunks[0].metadata["page_num"] == 3

    def test_split_pages_adds_section_metadata(self):
        from rag.chunker import SemanticChunker

        chunker = SemanticChunker(chunk_size=1000, chunk_overlap=100)
        chunks = chunker.split_pages([
            (1, "Abstract\nThis abstract contains enough alphabetic content to pass the quality filter."),
            (2, "1 Introduction\nThis introduction contains enough alphabetic content to pass the quality filter."),
        ])

        sections = [chunk.metadata["section"] for chunk in chunks]
        assert "Abstract" in sections
        assert "Introduction" in sections


# ---------------------------------------------------------------------------
# EmbeddingModel (singleton)
# ---------------------------------------------------------------------------

class TestEmbeddingModel:
    @patch("rag.embedding.SentenceTransformer")
    def test_singleton_behavior(self, mock_st):
        from rag.embedding import EmbeddingModel
        a = EmbeddingModel()
        b = EmbeddingModel()
        assert a is b

    @patch("rag.embedding.SentenceTransformer")
    def test_embed_query(self, mock_st):
        mock_instance = MagicMock()
        mock_instance.encode.return_value = MagicMock()
        mock_instance.encode.return_value.tolist.return_value = [0.1, 0.2, 0.3]
        mock_st.return_value = mock_instance

        # Reset singleton to force re-init with mock
        import rag.embedding
        rag.embedding.EmbeddingModel._instance = None

        model = rag.embedding.EmbeddingModel()
        result = model.embed_query("test query")
        assert isinstance(result, list)
        assert len(result) == 3

    @patch("rag.embedding.SentenceTransformer")
    def test_embed_documents(self, mock_st):
        mock_instance = MagicMock()
        mock_instance.encode.return_value = MagicMock()
        mock_instance.encode.return_value.tolist.return_value = [[0.1, 0.2], [0.3, 0.4]]
        mock_st.return_value = mock_instance

        import rag.embedding
        rag.embedding.EmbeddingModel._instance = None

        model = rag.embedding.EmbeddingModel()
        result = model.embed_documents(["doc1", "doc2"])
        assert isinstance(result, list)
        assert len(result) == 2


# ---------------------------------------------------------------------------
# HybridRetriever
# ---------------------------------------------------------------------------

class TestHybridRetriever:
    @pytest.fixture(autouse=True)
    def reset_singleton(self):
        import rag.retriever
        rag.retriever.HybridRetriever._instance = None
        yield
        rag.retriever.HybridRetriever._instance = None

    @patch("rag.retriever.chromadb.PersistentClient")
    @patch("rag.retriever.EmbeddingModel")
    def test_singleton_behavior(self, mock_emb, mock_chroma):
        from rag.retriever import HybridRetriever
        a = HybridRetriever()
        b = HybridRetriever()
        assert a is b

    @patch("rag.retriever.chromadb.PersistentClient")
    @patch("rag.retriever.EmbeddingModel")
    def test_add_documents(self, mock_emb, mock_chroma):
        from rag.retriever import HybridRetriever
        from langchain_core.documents import Document

        mock_collection = MagicMock()
        mock_chroma.return_value.get_or_create_collection.return_value = mock_collection

        retriever = HybridRetriever()
        docs = [
            Document(
                page_content="Document one content here.",
                metadata={"page_num": 2, "highlight_x": 0.1, "highlight_y": 0.2},
            ),
            Document(page_content="Document two content here.", metadata={"page_num": 3}),
        ]
        embeddings = [[0.1, 0.2], [0.3, 0.4]]

        retriever.add_documents(docs, embeddings, literature_id=1)

        # Verify collection.add was called
        mock_collection.add.assert_called_once()
        call_args = mock_collection.add.call_args[1]
        assert len(call_args["ids"]) == 2
        assert call_args["ids"] == ["1_0", "1_1"]
        assert call_args["metadatas"][0]["page_num"] == 2
        assert call_args["metadatas"][0]["highlight_x"] == 0.1
        assert call_args["metadatas"][0]["doc_id"] == "1_0"
        assert call_args["metadatas"][0]["next_chunk_id"] == "1_1"
        assert call_args["metadatas"][1]["prev_chunk_id"] == "1_0"

    @patch("rag.retriever.chromadb.PersistentClient")
    @patch("rag.retriever.EmbeddingModel")
    def test_retrieve_by_literature_id(self, mock_emb, mock_chroma):
        from rag.retriever import HybridRetriever

        mock_emb_instance = MagicMock()
        mock_emb_instance.embed_query.return_value = [0.1, 0.2, 0.3]
        mock_emb.return_value = mock_emb_instance

        mock_collection = MagicMock()
        mock_collection.query.return_value = {
            "ids": [["1_0", "1_1"]],
            "distances": [[0.1, 0.9]],
            "documents": [["content one", "content two"]],
            "metadatas": [[
                {"literature_id": 1, "chunk_index": 0},
                {"literature_id": 1, "chunk_index": 1},
            ]],
        }
        mock_chroma.return_value.get_or_create_collection.return_value = mock_collection

        retriever = HybridRetriever()
        results = retriever.retrieve("test query", literature_id=1, top_k=2)

        assert len(results) <= 2
        assert all(hasattr(doc, "page_content") for doc in results)
        assert all(hasattr(doc, "metadata") for doc in results)

    @patch("rag.retriever.chromadb.PersistentClient")
    @patch("rag.retriever.EmbeddingModel")
    def test_retrieve_rebuilds_bm25_from_persistent_chroma(self, mock_emb, mock_chroma):
        from rag.retriever import HybridRetriever

        mock_emb_instance = MagicMock()
        mock_emb_instance.embed_query.return_value = [0.1, 0.2, 0.3]
        mock_emb.return_value = mock_emb_instance

        mock_collection = MagicMock()
        mock_collection.query.return_value = {
            "ids": [["1_0"]],
            "distances": [[0.2]],
            "documents": [["generic vector result"]],
            "metadatas": [[{"literature_id": 1, "chunk_index": 0}]],
        }
        mock_collection.get.return_value = {
            "ids": ["1_0", "2_0", "3_0"],
            "documents": [
                "generic vector result",
                "FlowCast uses a temporal diffusion architecture for forecasting.",
                "another unrelated paper about graph neural networks",
            ],
            "metadatas": [
                {"literature_id": 1, "chunk_index": 0},
                {"literature_id": 2, "chunk_index": 0},
                {"literature_id": 3, "chunk_index": 0},
            ],
        }
        mock_chroma.return_value.get_or_create_collection.return_value = mock_collection

        retriever = HybridRetriever()
        results = retriever.retrieve("FlowCast architecture", top_k=2)

        result_ids = {
            f"{doc.metadata['literature_id']}_{doc.metadata['chunk_index']}"
            for doc in results
        }
        assert "2_0" in result_ids
        mock_collection.get.assert_called()

    @patch("rag.retriever.chromadb.PersistentClient")
    @patch("rag.retriever.EmbeddingModel")
    def test_retrieve_expands_neighbor_context(self, mock_emb, mock_chroma):
        from rag.retriever import HybridRetriever

        mock_emb_instance = MagicMock()
        mock_emb_instance.embed_query.return_value = [0.1, 0.2, 0.3]
        mock_emb.return_value = mock_emb_instance

        mock_collection = MagicMock()
        mock_collection.query.return_value = {
            "ids": [["1_1"]],
            "distances": [[0.1]],
            "documents": [["central method chunk"]],
            "metadatas": [[{
                "doc_id": "1_1",
                "literature_id": 1,
                "chunk_index": 1,
                "prev_chunk_id": "1_0",
                "next_chunk_id": "1_2",
            }]],
        }
        mock_collection.get.return_value = {
            "ids": ["1_0", "1_1", "1_2"],
            "documents": [
                "previous context chunk",
                "central method chunk",
                "next context chunk",
            ],
            "metadatas": [
                {"doc_id": "1_0", "literature_id": 1, "chunk_index": 0},
                {"doc_id": "1_1", "literature_id": 1, "chunk_index": 1},
                {"doc_id": "1_2", "literature_id": 1, "chunk_index": 2},
            ],
        }
        mock_chroma.return_value.get_or_create_collection.return_value = mock_collection

        retriever = HybridRetriever()
        results = retriever.retrieve("method", literature_id=1, top_k=1)

        assert len(results) == 1
        assert "previous context chunk" in results[0].page_content
        assert "central method chunk" in results[0].page_content
        assert "next context chunk" in results[0].page_content
        assert results[0].metadata["expanded"] is True

    @patch("rag.retriever.chromadb.PersistentClient")
    @patch("rag.retriever.EmbeddingModel")
    def test_delete_documents_removes_chroma_chunks_and_indexes(self, mock_emb, mock_chroma):
        from rag.retriever import HybridRetriever

        mock_collection = MagicMock()
        mock_collection.get.return_value = {
            "ids": ["7_0", "7_1"],
            "metadatas": [
                {"literature_id": 7, "chunk_index": 0},
                {"literature_id": 7, "chunk_index": 1},
            ],
        }
        mock_chroma.return_value.get_or_create_collection.return_value = mock_collection

        retriever = HybridRetriever()
        retriever._ensure_initialized()
        retriever.bm25_indexes[7] = {"index": MagicMock(), "doc_ids": ["7_0", "7_1"]}
        retriever.bm25_documents = {
            "7_0": MagicMock(),
            "7_1": MagicMock(),
            "8_0": MagicMock(),
        }

        deleted = retriever.delete_documents(7)

        assert deleted == 2
        mock_collection.delete.assert_called_once_with(ids=["7_0", "7_1"])
        assert 7 not in retriever.bm25_indexes
        assert "7_0" not in retriever.bm25_documents
        assert "8_0" in retriever.bm25_documents


# ---------------------------------------------------------------------------
# Reranker
# ---------------------------------------------------------------------------

class TestReranker:
    @pytest.fixture(autouse=True)
    def reset_singleton(self):
        import rag.reranker
        rag.reranker.Reranker._instance = None
        yield
        rag.reranker.Reranker._instance = None

    @patch("rag.reranker.CrossEncoder")
    def test_singleton_behavior(self, mock_ce):
        from rag.reranker import Reranker
        a = Reranker()
        b = Reranker()
        assert a is b

    @patch("rag.reranker.CrossEncoder")
    def test_rerank_empty(self, mock_ce):
        from rag.reranker import Reranker
        reranker = Reranker()
        result = reranker.rerank("query", [])
        assert result == []

    @patch("rag.reranker.CrossEncoder")
    def test_rerank_returns_sorted(self, mock_ce):
        from rag.reranker import Reranker

        mock_model = MagicMock()
        # Simulate higher score for doc2
        mock_model.predict.return_value = [0.3, 0.9, 0.5]
        mock_ce.return_value = mock_model

        reranker = Reranker()
        docs = ["doc one", "doc two", "doc three"]
        result = reranker.rerank("query", docs, top_k=2)

        assert len(result) == 2
        # doc two should be first (highest score)
        assert result[0][0] == "doc two"
        assert result[0][1] == 0.9
