from __future__ import annotations

from app.core.text_splitter import clean_text, split_text


def test_clean_text_removes_extra_blank_lines() -> None:
    assert clean_text("a\n\n\n\nb") == "a\n\nb"


def test_split_text_binds_metadata() -> None:
    chunks = split_text(
        "第一段内容。\n\n第二段内容。" * 80,
        metadata={"source": "demo.txt", "page": 1},
        chunk_size=120,
        chunk_overlap=20,
    )

    assert len(chunks) > 1
    assert chunks[0]["metadata"]["source"] == "demo.txt"
    assert chunks[0]["content"]

