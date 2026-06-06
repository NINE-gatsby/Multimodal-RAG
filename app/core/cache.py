from __future__ import annotations

from pathlib import Path
from typing import Any, Optional

from app.utils.file_utils import read_json, write_json


class JsonCache:
    def __init__(self, path: Path):
        self.path = path
        self.data = read_json(path, {})

    def get(self, key: str) -> Optional[Any]:
        return self.data.get(key)

    def set(self, key: str, value: Any) -> None:
        self.data[key] = value
        write_json(self.path, self.data)

