from __future__ import annotations

import re
from typing import Any, Dict, List


def clean_text(text: str) -> str:
    text = text.replace("\x00", " ")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def _split_by_paragraph(text: str) -> List[str]:
    blocks = [block.strip() for block in re.split(r"\n\s*\n", text) if block.strip()]
    return blocks or [text.strip()]


def _split_by_semantic_blocks(text: str) -> List[str]:
    """Keep Markdown headings and list groups together before size-based splitting."""
    paragraphs = _split_by_paragraph(text)
    blocks: List[str] = []
    current = ""
    for paragraph in paragraphs:
        is_heading = bool(re.match(r"^\s{0,3}#{1,6}\s+", paragraph)) or (
            len(paragraph) <= 48 and not re.search(r"[。！？.!?]\s*$", paragraph)
        )
        if is_heading:
            if current:
                blocks.append(current.strip())
            current = paragraph
            continue

        candidate = f"{current}\n\n{paragraph}".strip() if current else paragraph
        if current and len(candidate) <= 900:
            current = candidate
        else:
            if current:
                blocks.append(current.strip())
            current = paragraph

    if current:
        blocks.append(current.strip())
    return blocks or [text.strip()]


def _metadata_prefix(metadata: Dict[str, Any]) -> str:
    source = str(metadata.get("source", "")).strip()
    file_type = str(metadata.get("file_type", "")).strip()
    page = str(metadata.get("page", "")).strip()
    parts = []
    if source:
        parts.append(f"文档: {source}")
    if file_type:
        parts.append(f"类型: {file_type}")
    if page:
        parts.append(f"页码: {page}")
    return "\n".join(parts)


def split_text(
    text: str,
    metadata: Dict[str, Any],
    chunk_size: int = 800,
    chunk_overlap: int = 120,
) -> List[Dict[str, Any]]:
    text = clean_text(text)
    if not text:
        return []
    chunk_size = max(100, chunk_size)
    chunk_overlap = max(0, min(chunk_overlap, chunk_size // 2))

    blocks = _split_by_semantic_blocks(text)
    chunks: List[str] = []
    current = ""
    for block in blocks:
        if len(block) > chunk_size:
            if current:
                chunks.append(current.strip())
                current = ""
            start = 0
            while start < len(block):
                end = start + chunk_size
                chunks.append(block[start:end].strip())
                if end >= len(block):
                    break
                start = max(0, end - chunk_overlap)
            continue

        candidate = f"{current}\n\n{block}".strip() if current else block
        if len(candidate) <= chunk_size:
            current = candidate
        else:
            if current:
                chunks.append(current.strip())
            current = block

    if current:
        chunks.append(current.strip())

    if chunk_overlap and len(chunks) > 1:
        with_overlap: List[str] = []
        previous_tail = ""
        for chunk in chunks:
            combined = f"{previous_tail}\n{chunk}".strip() if previous_tail else chunk
            with_overlap.append(combined[: chunk_size + chunk_overlap].strip())
            previous_tail = chunk[-chunk_overlap:]
        chunks = with_overlap

    prefix = _metadata_prefix(metadata)
    enriched_chunks = []
    for chunk in chunks:
        chunk = chunk.strip()
        if not chunk:
            continue
        content = f"{prefix}\n\n{chunk}".strip() if prefix else chunk
        enriched_chunks.append({"content": content, "metadata": dict(metadata)})
    return enriched_chunks
