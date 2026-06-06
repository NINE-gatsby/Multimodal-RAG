from __future__ import annotations

from pathlib import Path

from app.config import Settings
from app.core.bm25_store import BM25Store
from app.core.embeddings import EmbeddingModel
from app.core.hybrid_retriever import HybridRetriever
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


def test_hybrid_retriever_returns_chunk(tmp_path: Path) -> None:
    settings = make_settings(tmp_path)
    vector_store = VectorStore(settings, EmbeddingModel(settings))
    bm25_store = BM25Store(settings)
    chunks = [
        {
            "content": "Hybrid Search 使用 Dense Retrieval 和 BM25，再通过 RRF 融合结果。",
            "metadata": {
                "document_id": "doc1",
                "source": "demo.md",
                "file_type": "markdown",
                "page": 1,
                "chunk_id": "doc1_0",
                "created_at": "2026-06-04T00:00:00Z",
            },
        }
    ]
    vector_store.add_chunks(chunks)
    bm25_store.add_chunks(chunks)

    results = HybridRetriever(vector_store, bm25_store).search("BM25 RRF 融合", top_k=5)

    assert results
    assert results[0]["metadata"]["chunk_id"] == "doc1_0"

