from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Dict, List, Optional

from app.config import Settings
from app.core.embeddings import EmbeddingModel
from app.utils.file_utils import metadata_to_jsonable, read_json, write_json


class VectorStore:
    def __init__(self, settings: Settings, embeddings: Optional[EmbeddingModel] = None):
        self.settings = settings
        self.embeddings = embeddings or EmbeddingModel(settings)
        self.backend = settings.vector_backend
        self.collection = None
        self._faiss = None
        self._faiss_index = None
        self._records_path = self._records_file_for_backend()
        self._records: List[Dict[str, Any]] = read_json(self._records_path, [])

        if self.backend == "chroma":
            self._init_chroma()
        elif self.backend == "faiss":
            self._init_faiss()
        else:
            self.backend = "local"

    def _records_file_for_backend(self) -> Path:
        if self.settings.vector_backend == "faiss":
            return self.settings.faiss_path / "faiss_records.json"
        return self.settings.data_path / "vector_records.json"

    def _init_chroma(self) -> None:
        try:
            import chromadb  # type: ignore

            client = chromadb.PersistentClient(path=str(self.settings.chroma_path))
            self.collection = client.get_or_create_collection(name="documents")
            self.backend = "chroma"
        except Exception:
            self.collection = None
            self.backend = "local"

    def _init_faiss(self) -> None:
        try:
            import faiss  # type: ignore
            import numpy as np  # type: ignore

            self._faiss = faiss
            self._np = np
            self.backend = "faiss"
            self._rebuild_faiss()
        except Exception:
            self._faiss = None
            self._faiss_index = None
            self.backend = "local"

    def add_chunks(self, chunks: List[Dict[str, Any]]) -> None:
        if not chunks:
            return
        texts = [chunk["content"] for chunk in chunks]
        vectors = self.embeddings.embed_documents(texts)
        records = []
        for chunk, vector in zip(chunks, vectors):
            metadata = metadata_to_jsonable(chunk["metadata"])
            chunk_id = str(metadata["chunk_id"])
            records.append(
                {
                    "id": chunk_id,
                    "content": chunk["content"],
                    "metadata": metadata,
                    "embedding": vector,
                }
            )

        if self.backend == "chroma" and self.collection is not None:
            ids = [record["id"] for record in records]
            try:
                self.collection.delete(ids=ids)
            except Exception:
                pass
            self.collection.add(
                ids=ids,
                documents=[record["content"] for record in records],
                metadatas=[record["metadata"] for record in records],
                embeddings=[record["embedding"] for record in records],
            )

        existing_ids = {record["id"] for record in records}
        self._records = [record for record in self._records if record["id"] not in existing_ids]
        self._records.extend(records)
        self._save_records()
        if self.backend == "faiss":
            self._rebuild_faiss()

    def delete_document(self, document_id: str) -> None:
        if self.backend == "chroma" and self.collection is not None:
            try:
                self.collection.delete(where={"document_id": document_id})
            except Exception:
                pass
        self._records = [
            record for record in self._records if record.get("metadata", {}).get("document_id") != document_id
        ]
        self._save_records()
        if self.backend == "faiss":
            self._rebuild_faiss()

    def search(self, query: str, top_k: int = 5) -> List[Dict[str, Any]]:
        top_k = max(1, top_k)
        query_vector = self.embeddings.embed_query(query)
        if self.backend == "chroma" and self.collection is not None:
            try:
                result = self.collection.query(
                    query_embeddings=[query_vector],
                    n_results=top_k,
                    include=["documents", "metadatas", "distances"],
                )
                return self._format_chroma_results(result)
            except Exception:
                return self._local_search(query_vector, top_k)
        if self.backend == "faiss" and self._faiss_index is not None:
            return self._faiss_search(query_vector, top_k)
        return self._local_search(query_vector, top_k)

    def _format_chroma_results(self, result: Dict[str, Any]) -> List[Dict[str, Any]]:
        documents = (result.get("documents") or [[]])[0]
        metadatas = (result.get("metadatas") or [[]])[0]
        distances = (result.get("distances") or [[]])[0]
        items = []
        for document, metadata, distance in zip(documents, metadatas, distances):
            score = 1.0 / (1.0 + float(distance))
            items.append({"content": document, "metadata": metadata or {}, "score": score, "retriever": "dense"})
        return items

    def _faiss_search(self, query_vector: List[float], top_k: int) -> List[Dict[str, Any]]:
        if not self._records:
            return []
        query_array = self._np.array([query_vector], dtype="float32")
        scores, indices = self._faiss_index.search(query_array, min(top_k, len(self._records)))
        items = []
        for score, index in zip(scores[0], indices[0]):
            if index < 0:
                continue
            record = self._records[int(index)]
            items.append(
                {
                    "content": record["content"],
                    "metadata": record["metadata"],
                    "score": float(score),
                    "retriever": "dense",
                }
            )
        return items

    def _local_search(self, query_vector: List[float], top_k: int) -> List[Dict[str, Any]]:
        scored = []
        for record in self._records:
            score = cosine_similarity(query_vector, record.get("embedding", []))
            scored.append(
                {
                    "content": record["content"],
                    "metadata": record["metadata"],
                    "score": score,
                    "retriever": "dense",
                }
            )
        scored.sort(key=lambda item: item["score"], reverse=True)
        return scored[:top_k]

    def _rebuild_faiss(self) -> None:
        if self._faiss is None or not self._records:
            self._faiss_index = None
            return
        dim = len(self._records[0].get("embedding", [])) or self.embeddings.dim
        index = self._faiss.IndexFlatIP(dim)
        vectors = [record["embedding"] for record in self._records if len(record.get("embedding", [])) == dim]
        if vectors:
            index.add(self._np.array(vectors, dtype="float32"))
        self._faiss_index = index

    def _save_records(self) -> None:
        write_json(self._records_path, self._records)


def cosine_similarity(left: List[float], right: List[float]) -> float:
    if not left or not right or len(left) != len(right):
        return 0.0
    dot = sum(a * b for a, b in zip(left, right))
    left_norm = math.sqrt(sum(a * a for a in left)) or 1.0
    right_norm = math.sqrt(sum(b * b for b in right)) or 1.0
    return float(dot / (left_norm * right_norm))

