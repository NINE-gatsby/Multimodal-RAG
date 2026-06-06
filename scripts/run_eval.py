from __future__ import annotations

import json
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.config import get_settings
from app.core.bm25_store import BM25Store
from app.core.embeddings import EmbeddingModel
from app.core.evaluator import RAGASEvaluator
from app.core.hybrid_retriever import HybridRetriever
from app.core.rag_chain import RAGChain
from app.core.vector_store import VectorStore


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    settings = get_settings()
    embeddings = EmbeddingModel(settings)
    vector_store = VectorStore(settings, embeddings)
    bm25_store = BM25Store(settings)
    retriever = HybridRetriever(vector_store, bm25_store)
    rag_chain = RAGChain(settings, retriever)
    evaluator = RAGASEvaluator(settings, rag_chain)
    print(json.dumps(evaluator.run(), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
