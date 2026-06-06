from __future__ import annotations

import hashlib
import math
import re
from typing import Iterable, List

from app.config import Settings


TOKEN_RE = re.compile(r"[\u4e00-\u9fff]|[A-Za-z0-9_]+", re.UNICODE)


class EmbeddingModel:
    def __init__(self, settings: Settings):
        self.settings = settings
        self.dim = 384
        self.backend = "hash"
        self._model = None
        self._load_attempted = False

    def _try_load_sentence_transformer(self) -> None:
        try:
            from sentence_transformers import SentenceTransformer  # type: ignore

            self._model = SentenceTransformer(self.settings.embedding_model)
            dim = self._model.get_sentence_embedding_dimension()
            self.dim = int(dim or self.dim)
            self.backend = "sentence-transformers"
        except Exception:
            self._model = None
            self.backend = "hash"

    def embed_documents(self, texts: Iterable[str]) -> List[List[float]]:
        texts = list(texts)
        if self.settings.embedding_backend != "hash" and not self._load_attempted:
            self._try_load_sentence_transformer()
            self._load_attempted = True
        if self._model is not None:
            vectors = self._model.encode(texts, normalize_embeddings=True).tolist()
            return [[float(x) for x in vector] for vector in vectors]
        return [self._hash_embedding(text) for text in texts]

    def embed_query(self, text: str) -> List[float]:
        return self.embed_documents([text])[0]

    def _hash_embedding(self, text: str) -> List[float]:
        vector = [0.0] * self.dim
        tokens = TOKEN_RE.findall(text.lower())
        if not tokens:
            return vector
        for token in tokens:
            digest = hashlib.sha256(token.encode("utf-8")).digest()
            index = int.from_bytes(digest[:4], "little") % self.dim
            sign = 1.0 if digest[4] % 2 == 0 else -1.0
            vector[index] += sign
        norm = math.sqrt(sum(value * value for value in vector)) or 1.0
        return [value / norm for value in vector]
