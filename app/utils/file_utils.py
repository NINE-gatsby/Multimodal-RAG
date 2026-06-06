from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path
from typing import Any, Dict


SUPPORTED_EXTENSIONS = {".pdf", ".md", ".markdown", ".txt", ".png", ".jpg", ".jpeg", ".webp"}


def safe_filename(filename: str) -> str:
    stem = Path(filename).stem.strip() or "document"
    suffix = Path(filename).suffix.lower()
    stem = re.sub(r"[^\w\-.()\u4e00-\u9fff ]+", "_", stem, flags=re.UNICODE)
    stem = re.sub(r"\s+", "_", stem).strip("._")
    return f"{stem or 'document'}{suffix}"


def detect_file_type(filename: str) -> str:
    suffix = Path(filename).suffix.lower()
    if suffix == ".pdf":
        return "pdf"
    if suffix in {".md", ".markdown"}:
        return "markdown"
    if suffix == ".txt":
        return "txt"
    if suffix in {".png", ".jpg", ".jpeg", ".webp"}:
        return "image"
    raise ValueError(f"Unsupported file type: {suffix}")


def compute_document_id(content: bytes, filename: str) -> str:
    digest = hashlib.sha256(content + filename.encode("utf-8", errors="ignore")).hexdigest()
    return digest[:16]


def read_json(path: Path, default: Any) -> Any:
    if not path.exists():
        return default
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def write_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
    tmp.replace(path)


def metadata_to_jsonable(metadata: Dict[str, Any]) -> Dict[str, Any]:
    cleaned: Dict[str, Any] = {}
    for key, value in metadata.items():
        if value is None:
            cleaned[key] = ""
        elif isinstance(value, (str, int, float, bool)):
            cleaned[key] = value
        else:
            cleaned[key] = str(value)
    return cleaned

