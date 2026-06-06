from __future__ import annotations

from pathlib import Path

from app.config import Settings
from app.core.document_loader import DocumentLoader


def make_settings(tmp_path: Path) -> Settings:
    settings = Settings(
        data_dir=tmp_path,
        upload_dir=tmp_path / "uploads",
        chroma_dir=tmp_path / "chroma",
        faiss_dir=tmp_path / "faiss",
        bm25_dir=tmp_path / "bm25",
        eval_dir=tmp_path / "eval",
        vector_backend="local",
        embedding_backend="hash",
        openai_api_key="",
    )
    settings.ensure_directories()
    return settings


def test_markdown_loader_preserves_text(tmp_path: Path) -> None:
    path = tmp_path / "note.md"
    path.write_text("# 标题\n\n这是 Markdown 正文。", encoding="utf-8")

    loader = DocumentLoader(make_settings(tmp_path))
    pages = loader.load(path)

    assert pages[0]["page"] == 1
    assert "标题" in pages[0]["text"]
    assert "Markdown 正文" in pages[0]["text"]


def test_txt_loader_reads_utf8(tmp_path: Path) -> None:
    path = tmp_path / "note.txt"
    path.write_text("多模态 RAG 测试文本", encoding="utf-8")

    loader = DocumentLoader(make_settings(tmp_path))
    pages = loader.load(path)

    assert pages[0]["text"] == "多模态 RAG 测试文本"

