from __future__ import annotations

import json
import os
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

from data_pipeline.storage.jsonl import JSONLStorage
from data_pipeline.storage.parquet import ParquetStorage
from data_pipeline.storage.assets import LocalAssetStore


class StorageManager:
    """统一保存记录、元数据、报告及二进制资源。"""

    def __init__(self, root: str | Path) -> None:
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self.backends = {
            "jsonl": JSONLStorage(),
            "parquet": ParquetStorage(),
        }
        self.assets = LocalAssetStore(self.root / "assets")

    def save_records(
        self,
        records: Iterable[dict[str, Any]],
        *,
        dataset_name: str,
        split: str,
        format: str = "parquet",
        subdir: str = "processed",
    ) -> Path:
        if format not in self.backends:
            raise ValueError(f"Unsupported format '{format}'. Choose: {list(self.backends)}")
        suffix = ".jsonl" if format == "jsonl" else ".parquet"
        path = self.root / subdir / dataset_name / f"{split}{suffix}"
        return self.backends[format].save_records(records, path)

    def save_metadata(
        self, metadata: dict[str, Any], *, dataset_name: str, filename: str = "metadata.json"
    ) -> Path:
        path = self.root / "metadata" / dataset_name / filename
        self._atomic_json(path, metadata)
        return path

    def save_report(
        self, report: dict[str, Any], *, dataset_name: str, filename: str = "report.json"
    ) -> Path:
        path = self.root / "reports" / dataset_name / filename
        self._atomic_json(path, report)
        return path

    @staticmethod
    def _atomic_json(path: Path, payload: dict[str, Any]) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        fd, temporary = tempfile.mkstemp(
            prefix=f".{path.name}.", suffix=".tmp", dir=path.parent
        )
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as stream:
                json.dump(payload, stream, ensure_ascii=False, indent=2, default=str)
                stream.write("\n")
                stream.flush()
                os.fsync(stream.fileno())
            os.replace(temporary, path)
        except Exception:
            if os.path.exists(temporary):
                os.unlink(temporary)
            raise

    def build_run_metadata(
        self,
        *,
        dataset_name: str,
        run_id: str,
        source_metadata: dict[str, Any],
        pipeline_metadata: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        return {
            "dataset_name": dataset_name,
            "run_id": run_id,
            "created_at": datetime.now(timezone.utc).isoformat(),
            "source": source_metadata,
            "pipeline": pipeline_metadata or {},
        }
