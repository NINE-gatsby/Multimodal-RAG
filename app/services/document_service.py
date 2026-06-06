from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List

from app.config import Settings
from app.core.bm25_store import BM25Store
from app.core.document_loader import DocumentLoader
from app.core.text_splitter import split_text
from app.core.vector_store import VectorStore
from app.utils.file_utils import (
    SUPPORTED_EXTENSIONS,
    compute_document_id,
    detect_file_type,
    read_json,
    safe_filename,
    write_json,
)


class DocumentService:
    def __init__(self, settings: Settings, vector_store: VectorStore, bm25_store: BM25Store):
        self.settings = settings
        self.vector_store = vector_store
        self.bm25_store = bm25_store
        self.loader = DocumentLoader(settings)
        self.manifest_path = settings.data_path / "documents.json"

    def ingest_upload(self, filename: str, content: bytes) -> Dict[str, Any]:
        self._validate_file(filename, content)
        document_id = compute_document_id(content, filename)
        manifest = self._load_manifest()
        if document_id in manifest:
            record = manifest[document_id]
            return {
                "status": "success",
                "document_id": document_id,
                "filename": record["filename"],
                "chunks": record["chunks"],
                "duplicate": True,
            }

        stored_name = f"{document_id}_{safe_filename(filename)}"
        target_path = self.settings.upload_path / stored_name
        target_path.write_bytes(content)
        return self._ingest_saved_file(target_path, filename, document_id, manifest)

    def ingest_path(self, file_path: Path) -> Dict[str, Any]:
        content = file_path.read_bytes()
        return self.ingest_upload(file_path.name, content)

    def list_documents(self) -> List[Dict[str, Any]]:
        manifest = self._load_manifest()
        return sorted(manifest.values(), key=lambda row: row.get("created_at", ""), reverse=True)

    def delete_document(self, document_id: str) -> bool:
        manifest = self._load_manifest()
        record = manifest.pop(document_id, None)
        if record is None:
            return False
        self.vector_store.delete_document(document_id)
        self.bm25_store.delete_document(document_id)
        self._delete_uploaded_file(record.get("path", ""))
        self._save_manifest(manifest)
        return True

    def _ingest_saved_file(
        self,
        path: Path,
        original_filename: str,
        document_id: str,
        manifest: Dict[str, Any],
    ) -> Dict[str, Any]:
        file_type = detect_file_type(original_filename)
        created_at = datetime.now(timezone.utc).isoformat()
        pages = self.loader.load(path, original_filename)
        if not pages:
            raise ValueError(
                "No text could be extracted from this file. For images, check PaddleOCR/Tesseract installation."
            )

        chunks: List[Dict[str, Any]] = []
        for page in pages:
            metadata = {
                "document_id": document_id,
                "source": original_filename,
                "file_type": file_type,
                "page": page.get("page", 1),
                "created_at": created_at,
            }
            metadata.update(page.get("metadata", {}))
            page_chunks = split_text(
                page.get("text", ""),
                metadata=metadata,
                chunk_size=self.settings.chunk_size,
                chunk_overlap=self.settings.chunk_overlap,
            )
            chunks.extend(page_chunks)

        for index, chunk in enumerate(chunks):
            chunk["metadata"]["chunk_id"] = f"{document_id}_{index}"

        self.vector_store.add_chunks(chunks)
        self.bm25_store.add_chunks(chunks)
        record = {
            "document_id": document_id,
            "filename": original_filename,
            "file_type": file_type,
            "chunks": len(chunks),
            "created_at": created_at,
            "path": str(path),
        }
        manifest[document_id] = record
        self._save_manifest(manifest)
        return {
            "status": "success",
            "document_id": document_id,
            "filename": original_filename,
            "chunks": len(chunks),
            "duplicate": False,
        }

    def _validate_file(self, filename: str, content: bytes) -> None:
        suffix = Path(filename).suffix.lower()
        if suffix not in SUPPORTED_EXTENSIONS:
            raise ValueError(f"Unsupported file type: {suffix}")
        if not content:
            raise ValueError("Uploaded file is empty.")
        if len(content) > self.settings.max_upload_bytes:
            raise ValueError(f"File exceeds MAX_UPLOAD_MB={self.settings.max_upload_mb}.")

    def _delete_uploaded_file(self, path_value: str) -> None:
        if not path_value:
            return
        try:
            path = Path(path_value).resolve()
            upload_root = self.settings.upload_path.resolve()
            if upload_root == path.parent or upload_root in path.parents:
                path.unlink(missing_ok=True)
        except Exception:
            pass

    def _load_manifest(self) -> Dict[str, Any]:
        return read_json(self.manifest_path, {})

    def _save_manifest(self, manifest: Dict[str, Any]) -> None:
        write_json(self.manifest_path, manifest)

