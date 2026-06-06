from __future__ import annotations

from pathlib import Path

from app.config import Settings
from app.core.bm25_store import BM25Store
from app.core.embeddings import EmbeddingModel
from app.core.hybrid_retriever import HybridRetriever
from app.core.rag_chain import RAGChain
from app.core.vector_store import VectorStore


def make_settings(tmp_path: Path) -> Settings:
    settings = Settings(
        data_dir=tmp_path,
        upload_dir=tmp_path / "uploads",
        chroma_dir=tmp_path / "chroma",
        faiss_dir=tmp_path / "faiss",
        bm25_dir=tmp_path / "bm25",
        eval_dir=tmp_path / "eval",
        vector_backend="local",
        embedding_backend="hash",
        openai_api_key="",
    )
    settings.ensure_directories()
    return settings


def test_rag_chain_uses_mock_llm_without_key(tmp_path: Path) -> None:
    settings = make_settings(tmp_path)
    vector_store = VectorStore(settings, EmbeddingModel(settings))
    bm25_store = BM25Store(settings)
    chunk = {
        "content": "没有 OPENAI_API_KEY 时，系统会使用 Mock LLM 生成简化回答。",
        "metadata": {
            "document_id": "doc1",
            "source": "readme.md",
            "file_type": "markdown",
            "page": 1,
            "chunk_id": "doc1_0",
            "created_at": "2026-06-04T00:00:00Z",
        },
    }
    vector_store.add_chunks([chunk])
    bm25_store.add_chunks([chunk])
    rag = RAGChain(settings, HybridRetriever(vector_store, bm25_store))

    result = rag.answer("没有 OPENAI_API_KEY 会怎样？", top_k=3)

    assert "Mock LLM" in result["answer"]
    assert result["sources"][0]["chunk_id"] == "doc1_0"

