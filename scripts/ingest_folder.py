from __future__ import annotations

import argparse
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.config import get_settings
from app.core.bm25_store import BM25Store
from app.core.embeddings import EmbeddingModel
from app.core.vector_store import VectorStore
from app.services.document_service import DocumentService
from app.utils.file_utils import SUPPORTED_EXTENSIONS


def main() -> None:
    parser = argparse.ArgumentParser(description="Ingest all supported files from a folder.")
    parser.add_argument("folder", type=Path)
    args = parser.parse_args()

    settings = get_settings()
    embeddings = EmbeddingModel(settings)
    vector_store = VectorStore(settings, embeddings)
    bm25_store = BM25Store(settings)
    service = DocumentService(settings, vector_store, bm25_store)

    for path in args.folder.rglob("*"):
        if path.is_file() and path.suffix.lower() in SUPPORTED_EXTENSIONS:
            try:
                result = service.ingest_path(path)
                print(f"{result['status']}: {path.name} -> {result['chunks']} chunks")
            except Exception as exc:
                print(f"failed: {path} -> {exc}")


if __name__ == "__main__":
    main()

