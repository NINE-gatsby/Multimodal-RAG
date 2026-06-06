from __future__ import annotations

import re
from typing import Any, Dict, Iterable, List

from app.core.bm25_store import BM25Store, tokenize
from app.core.vector_store import VectorStore


class HybridRetriever:
    def __init__(self, vector_store: VectorStore, bm25_store: BM25Store):
        self.vector_store = vector_store
        self.bm25_store = bm25_store

    def search(self, query: str, top_k: int = 5) -> List[Dict[str, Any]]:
        return self.search_many([query], top_k=top_k)

    def search_many(self, queries: Iterable[str], top_k: int = 5) -> List[Dict[str, Any]]:
        result_lists: List[List[Dict[str, Any]]] = []
        expanded_queries = self._expand_queries(queries)
        for query in expanded_queries:
            limit = max(top_k * 4, top_k)
            result_lists.append(self.vector_store.search(query, top_k=limit))
            result_lists.append(self.bm25_store.search(query, top_k=limit))
        fused = reciprocal_rank_fusion(result_lists)
        reranked = self._rerank(" ".join(expanded_queries), fused)
        return reranked[:top_k]

    def _expand_queries(self, queries: Iterable[str]) -> List[str]:
        expanded: List[str] = []
        for query in queries:
            query = query.strip() if query else ""
            if not query:
                continue
            expanded.append(query)
            normalized = query.replace("Al", "AI").replace("ＡＩ", "AI")
            if normalized != query:
                expanded.append(normalized)
            if "Agentic" in normalized or "企业工作流" in normalized or "工作流" in normalized:
                expanded.append(f"{normalized} 目标理解 任务规划 检索知识库 调用工具 人工确认 审计日志")
            if "多模态" in normalized or "知识库流程" in normalized:
                expanded.append(f"{normalized} PDF Markdown TXT 图片 OCR 文本抽取 Chunk 向量化 Hybrid Search RAG 引用来源 RAGAS")
            if "推理成本" in normalized:
                expanded.append(f"{normalized} 模型大小 上下文长度 Top-K 输出长度 工具调用次数 缓存命中率")
            if "治理" in normalized or "合规" in normalized:
                expanded.append(f"{normalized} 透明度 版权政策 安全评估 风险分级 人工监督 事件响应")
        return list(dict.fromkeys(expanded))

    def _rerank(self, query: str, items: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        query_tokens = set(tokenize(query))
        query_phrases = _phrases(query)
        for item in items:
            content = item.get("content", "")
            metadata = item.get("metadata", {})
            searchable = " ".join(
                [
                    content,
                    str(metadata.get("source", "")),
                    str(metadata.get("file_type", "")),
                    str(metadata.get("chunk_id", "")),
                ]
            )
            doc_tokens = set(tokenize(searchable))
            overlap = len(query_tokens & doc_tokens) / max(1, len(query_tokens))
            phrase_hits = sum(1 for phrase in query_phrases if phrase and phrase in searchable)
            phrase_score = phrase_hits / max(1, len(query_phrases))
            first_line = content.splitlines()[0] if content else ""
            title_boost = 0.08 if any(token in first_line for token in query_tokens) else 0.0
            generic_penalty = 0.05 if str(metadata.get("source", "")).lower().startswith("readme") else 0.0
            item["score"] = (
                float(item.get("score", 0.0))
                + 0.35 * overlap
                + 0.18 * phrase_score
                + title_boost
                - generic_penalty
            )
        items.sort(key=lambda row: row.get("score", 0.0), reverse=True)
        return items


def _phrases(query: str) -> List[str]:
    parts = [part.strip() for part in re.split(r"[\s,，。；;：:！？!?()\[\]（）]+", query) if part.strip()]
    return [part for part in parts if len(part) >= 2]


def reciprocal_rank_fusion(results_list: List[List[Dict[str, Any]]], k: int = 60) -> List[Dict[str, Any]]:
    scores: Dict[str, float] = {}
    best_items: Dict[str, Dict[str, Any]] = {}
    retrievers: Dict[str, List[str]] = {}

    for results in results_list:
        for rank, item in enumerate(results):
            metadata = item.get("metadata", {})
            chunk_id = str(metadata.get("chunk_id", ""))
            if not chunk_id:
                continue
            scores[chunk_id] = scores.get(chunk_id, 0.0) + 1.0 / (k + rank + 1)
            if chunk_id not in best_items or item.get("score", 0.0) > best_items[chunk_id].get("score", 0.0):
                best_items[chunk_id] = dict(item)
            retrievers.setdefault(chunk_id, [])
            source = item.get("retriever", "")
            if source and source not in retrievers[chunk_id]:
                retrievers[chunk_id].append(source)

    fused = []
    for chunk_id, score in scores.items():
        item = best_items[chunk_id]
        item["score"] = float(score)
        item["retriever"] = "+".join(retrievers.get(chunk_id, []))
        fused.append(item)
    fused.sort(key=lambda row: row["score"], reverse=True)
    return fused
