from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Literal

try:
    from pydantic_settings import BaseSettings, SettingsConfigDict
except Exception:  # pragma: no cover - compatibility fallback
    from pydantic import BaseSettings  # type: ignore

    SettingsConfigDict = dict  # type: ignore


PROJECT_ROOT = Path(__file__).resolve().parents[1]


class Settings(BaseSettings):
    app_name: str = "Multimodal RAG"
    app_env: str = "development"
    log_level: str = "INFO"

    openai_api_key: str = ""
    openai_model: str = "gpt-4o-mini"
    openai_base_url: str = ""
    openai_base_url: str = ""

    data_dir: Path = Path("data")
    upload_dir: Path = Path("data/uploads")
    chroma_dir: Path = Path("data/chroma_db")
    faiss_dir: Path = Path("data/faiss_index")
    bm25_dir: Path = Path("data/bm25")
    eval_dir: Path = Path("data/eval")

    embedding_model: str = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
    embedding_backend: Literal["auto", "sentence-transformers", "hash"] = "auto"
    vector_backend: Literal["chroma", "faiss", "local"] = "chroma"
    chunk_size: int = 800
    chunk_overlap: int = 120
    default_top_k: int = 5
    max_upload_mb: int = 50
    ragas_mode: Literal["fast", "full"] = "fast"

    ocr_engine: Literal["auto", "paddle", "tesseract", "none"] = "auto"
    tesseract_cmd: str = ""

    model_config = SettingsConfigDict(
        env_file=PROJECT_ROOT / ".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    def resolve_path(self, value: Path) -> Path:
        return value if value.is_absolute() else PROJECT_ROOT / value

    @property
    def data_path(self) -> Path:
        return self.resolve_path(self.data_dir)

    @property
    def upload_path(self) -> Path:
        return self.resolve_path(self.upload_dir)

    @property
    def chroma_path(self) -> Path:
        return self.resolve_path(self.chroma_dir)

    @property
    def faiss_path(self) -> Path:
        return self.resolve_path(self.faiss_dir)

    @property
    def bm25_path(self) -> Path:
        return self.resolve_path(self.bm25_dir)

    @property
    def eval_path(self) -> Path:
        return self.resolve_path(self.eval_dir)

    @property
    def max_upload_bytes(self) -> int:
        return self.max_upload_mb * 1024 * 1024

    def ensure_directories(self) -> None:
        for path in (
            self.data_path,
            self.upload_path,
            self.chroma_path,
            self.faiss_path,
            self.bm25_path,
            self.eval_path,
        ):
            path.mkdir(parents=True, exist_ok=True)


@lru_cache
def get_settings() -> Settings:
    settings = Settings()
    settings.ensure_directories()
    return settings
