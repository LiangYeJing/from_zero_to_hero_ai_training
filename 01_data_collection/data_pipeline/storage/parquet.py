from __future__ import annotations

from pathlib import Path
from typing import Any, Iterable

from data_pipeline.storage.base import StorageBackend


class ParquetStorage(StorageBackend):
    """Parquet backend for tabular/record data; requires pyarrow."""

    def save_records(
        self, records: Iterable[dict[str, Any]], path: str | Path
    ) -> Path:
        try:
            import pyarrow as pa
            import pyarrow.parquet as pq
        except ImportError as exc:
            raise RuntimeError(
                "Parquet support is not installed. Run: uv pip install -e '.[storage]'"
            ) from exc

        destination = Path(path)
        destination.parent.mkdir(parents=True, exist_ok=True)
        table = pa.Table.from_pylist(list(records))
        temporary = destination.with_name(f".{destination.name}.tmp")
        pq.write_table(table, temporary)
        temporary.replace(destination)
        return destination
