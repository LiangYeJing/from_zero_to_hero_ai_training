from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path
from typing import Any, Iterable

from data_pipeline.storage.base import StorageBackend


def _json_default(value: Any) -> Any:
    if hasattr(value, "tolist"):
        return value.tolist()
    if hasattr(value, "item"):
        return value.item()
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, bytes):
        raise TypeError("Binary assets must be stored through AssetStore, not inline JSONL.")
    raise TypeError(f"Object of type {type(value).__name__} is not JSON serializable.")


class JSONLStorage(StorageBackend):
    def save_records(
        self, records: Iterable[dict[str, Any]], path: str | Path
    ) -> Path:
        destination = Path(path)
        destination.parent.mkdir(parents=True, exist_ok=True)
        fd, temporary = tempfile.mkstemp(
            prefix=f".{destination.name}.", suffix=".tmp", dir=destination.parent
        )
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as stream:
                for record in records:
                    stream.write(json.dumps(record, ensure_ascii=False, default=_json_default))
                    stream.write("\n")
                stream.flush()
                os.fsync(stream.fileno())
            os.replace(temporary, destination)
        except Exception:
            if os.path.exists(temporary):
                os.unlink(temporary)
            raise
        return destination
