from __future__ import annotations

import logging
import sys
from pathlib import Path

try:
    from loguru import logger as loguru_logger
except Exception:  # pragma: no cover
    loguru_logger = None


def setup_logger(log_level: str = "INFO", log_file: Path | None = None):
    if loguru_logger is None:
        logging.basicConfig(level=getattr(logging, log_level.upper(), logging.INFO))
        return logging.getLogger("multimodal_rag")

    loguru_logger.remove()
    loguru_logger.add(sys.stderr, level=log_level.upper(), enqueue=True)
    if log_file is not None:
        log_file.parent.mkdir(parents=True, exist_ok=True)
        loguru_logger.add(log_file, rotation="10 MB", retention="14 days", level=log_level.upper())
    return loguru_logger

