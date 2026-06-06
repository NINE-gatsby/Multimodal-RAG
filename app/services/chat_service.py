from __future__ import annotations

from typing import Any, Dict

from app.config import Settings
from app.core.bm25_store import BM25Store
from app.core.hybrid_retriever import HybridRetriever
from app.core.rag_chain import RAGChain
from app.core.vector_store import VectorStore


class ChatService:
    def __init__(self, settings: Settings, vector_store: VectorStore, bm25_store: BM25Store):
        self.retriever = HybridRetriever(vector_store, bm25_store)
        self.rag_chain = RAGChain(settings, self.retriever)

    def chat(self, query: str, top_k: int) -> Dict[str, Any]:
        return self.rag_chain.answer(query=query, top_k=top_k)

