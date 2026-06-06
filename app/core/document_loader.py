from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List

from app.config import Settings
from app.core.ocr import OCRClient
from app.core.text_splitter import clean_text
from app.utils.file_utils import detect_file_type


class DocumentLoader:
    def __init__(self, settings: Settings):
        self.settings = settings
        self.ocr = OCRClient(settings)

    def load(self, file_path: Path, filename: str | None = None) -> List[Dict[str, Any]]:
        filename = filename or file_path.name
        file_type = detect_file_type(filename)
        if file_type == "pdf":
            pages = self._load_pdf(file_path)
        elif file_type == "markdown":
            pages = self._load_text(file_path, keep_markdown=True)
        elif file_type == "txt":
            pages = self._load_text(file_path, keep_markdown=False)
        elif file_type == "image":
            pages = self._load_image(file_path)
        else:
            raise ValueError(f"Unsupported file type: {file_type}")

        for page in pages:
            page["text"] = clean_text(page.get("text", ""))
            page.setdefault("page", 1)
        cleaned_pages = [page for page in pages if page.get("text")]
        if file_type == "image" and not cleaned_pages:
            warning = ""
            if pages:
                warning = str(pages[0].get("metadata", {}).get("ocr_warning", ""))
            raise ValueError(
                "图片 OCR 没有识别到文本。"
                f"{warning} "
                "请确认图片里有清晰文字；如仍失败，可安装 PaddleOCR，或安装 Tesseract 并在 .env 中设置 TESSERACT_CMD。"
            )
        return cleaned_pages

    def _load_pdf(self, file_path: Path) -> List[Dict[str, Any]]:
        try:
            from pypdf import PdfReader  # type: ignore
        except Exception as exc:
            raise RuntimeError("pypdf is required to parse PDF files. Install it with pip.") from exc

        pages: List[Dict[str, Any]] = []
        with file_path.open("rb") as f:
            reader = PdfReader(f)
            for index, page in enumerate(reader.pages, start=1):
                text = page.extract_text() or ""
                pages.append({"page": index, "text": text})
        return pages

    def _load_text(self, file_path: Path, keep_markdown: bool) -> List[Dict[str, Any]]:
        text = self._read_text_file(file_path)
        if not keep_markdown:
            text = text.replace("\r\n", "\n")
        return [{"page": 1, "text": text}]

    def _load_image(self, file_path: Path) -> List[Dict[str, Any]]:
        text, warning = self.ocr.extract_text(file_path)
        metadata: Dict[str, Any] = {}
        if warning:
            metadata["ocr_warning"] = warning
        return [{"page": 1, "text": text, "metadata": metadata}]

    @staticmethod
    def _read_text_file(file_path: Path) -> str:
        for encoding in ("utf-8", "utf-8-sig", "gb18030", "latin-1"):
            try:
                return file_path.read_text(encoding=encoding)
            except UnicodeDecodeError:
                continue
        return file_path.read_text(errors="ignore")
