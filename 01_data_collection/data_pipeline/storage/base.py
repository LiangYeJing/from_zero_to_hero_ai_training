from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any, Iterable


class StorageBackend(ABC):
    @abstractmethod
    def save_records(
        self, records: Iterable[dict[str, Any]], path: str | Path
    ) -> Path:
        raise NotImplementedError
