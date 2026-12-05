from __future__ import annotations

from datetime import datetime
from typing import Any, Mapping

from data_pipeline.core.contracts import DatasetEnvelope, ExecutionContext, Provenance


class TimeSeriesRowExtractor:
    """Extracts one timestamped multivariate observation without normalizing it."""

    def __init__(self, *, time_column: str = "date",
                 value_columns: list[str] | None = None) -> None:
        self.time_column = time_column
        self.value_columns = value_columns

    def extract(self, raw_record: Mapping[str, Any], *, context: ExecutionContext,
                provenance: Provenance) -> DatasetEnvelope[dict[str, Any]]:
        if self.time_column not in raw_record:
            raise KeyError(f"Missing timestamp column {self.time_column!r}")
        timestamp = raw_record[self.time_column]
        if isinstance(timestamp, datetime):
            timestamp = timestamp.isoformat()
        else:
            timestamp = str(timestamp)
        columns = self.value_columns or [
            key for key in raw_record if key != self.time_column
        ]
        values: dict[str, float | None] = {}
        for column in columns:
            raw_value = raw_record.get(column)
            if raw_value is None or raw_value == "":
                values[column] = None
            else:
                try:
                    values[column] = float(raw_value)
                except (TypeError, ValueError):
                    values[column] = None
        sample_id = (
            f"{context.dataset.dataset_id}:{provenance.source_split}:"
            f"{provenance.source_sample_id}"
        )
        return DatasetEnvelope(
            sample_id=sample_id, modality="timeseries",
            payload={"timestamp": timestamp, "values": values},
            provenance=provenance,
            metadata={"feature_columns": list(columns)},
        )
