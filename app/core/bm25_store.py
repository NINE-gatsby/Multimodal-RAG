from __future__ import annotations

import re
from pathlib import Path
from typing import Any, Dict, List

from app.config import Settings
from app.utils.file_utils import metadata_to_jsonable, read_json, write_json


TOKEN_RE = re.compile(r"[\u4e00-\u9fff]|[A-Za-z0-9_]+", re.UNICODE)


def tokenize(text: str) -> List[str]:
    return TOKEN_RE.findall(text.lower())


class BM25Store:
    def __init__(self, settings: Settings):
        self.settings = settings
        self.index_path: Path = settings.bm25_path / "index.json"
        self.records: List[Dict[str, Any]] = read_json(self.index_path, [])
        self._bm25 = None
        self._build()

    def add_chunks(self, chunks: List[Dict[str, Any]]) -> None:
        incoming = []
        for chunk in chunks:
            metadata = metadata_to_jsonable(chunk["metadata"])
            incoming.append({"content": chunk["content"], "metadata": metadata})
        incoming_ids = {item["metadata"]["chunk_id"] for item in incoming}
        self.records = [item for item in self.records if item["metadata"]["chunk_id"] not in incoming_ids]
        self.records.extend(incoming)
        self._save()
        self._build()

    def delete_document(self, document_id: str) -> None:
        self.records = [
            item for item in self.records if item.get("metadata", {}).get("document_id") != document_id
        ]
        self._save()
        self._build()

    def search(self, query: str, top_k: int = 5) -> List[Dict[str, Any]]:
        if not self.records:
            return []
        query_tokens = tokenize(query)
        if not query_tokens:
            return []
        if self._bm25 is not None:
            scores = self._bm25.get_scores(query_tokens)
            scored = [
                {
                    "content": record["content"],
                    "metadata": record["metadata"],
                    "score": float(score),
                    "retriever": "bm25",
                }
                for record, score in zip(self.records, scores)
            ]
        else:
            query_set = set(query_tokens)
            scored = []
            for record in self.records:
                doc_tokens = tokenize(record["content"])
                overlap = len(query_set & set(doc_tokens))
                score = overlap / max(1, len(query_set))
                scored.append(
                    {
                        "content": record["content"],
                        "metadata": record["metadata"],
                        "score": float(score),
                        "retriever": "bm25",
                    }
                )
        scored.sort(key=lambda item: item["score"], reverse=True)
        return [item for item in scored if item["score"] > 0][:top_k]

    def _build(self) -> None:
        try:
            from rank_bm25 import BM25Okapi  # type: ignore

            corpus = [tokenize(record["content"]) for record in self.records]
            self._bm25 = BM25Okapi(corpus) if corpus else None
        except Exception:
            self._bm25 = None

    def _save(self) -> None:
        write_json(self.index_path, self.records)

