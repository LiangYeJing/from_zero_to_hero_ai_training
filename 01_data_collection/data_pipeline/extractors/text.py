from __future__ import annotations

from typing import Any, Mapping

from data_pipeline.core.contracts import DatasetEnvelope, ExecutionContext, Provenance


class TextClassificationExtractor:
    """Maps text classification rows from configurable source column names."""

    def __init__(
        self, *, text_column: str = "text", label_column: str | None = "label",
        label_mapping: Mapping[Any, Any] | None = None,
        dataset_name: str | None = None,
    ) -> None:
        self.text_column = text_column
        self.label_column = label_column
        self.label_mapping = dict(label_mapping or {})
        self.dataset_name = dataset_name

    def extract(self, raw_record: Mapping[str, Any], *, context: ExecutionContext,
                provenance: Provenance) -> DatasetEnvelope[dict[str, Any]]:
        if self.text_column not in raw_record:
            raise KeyError(f"Missing text column {self.text_column!r}")
        text = raw_record[self.text_column]
        if text is None:
            text = ""
        if not isinstance(text, str):
            text = str(text)
        payload: dict[str, Any] = {"text": text}
        label_name = None
        if self.label_column is not None and self.label_column in raw_record:
            label = raw_record[self.label_column]
            if isinstance(label, str) and label.strip().lstrip("-").isdigit():
                label = int(label.strip())
            mapped = self.label_mapping.get(label, label)
            payload["label"] = mapped
            label_name = str(mapped)
        sample_id = (
            f"{context.dataset.dataset_id}:{provenance.source_split}:"
            f"{provenance.source_sample_id}"
        )
        return DatasetEnvelope(
            sample_id=sample_id, modality="text", payload=payload,
            provenance=provenance,
            metadata={"dataset_name": self.dataset_name or context.dataset.dataset_id,
                      "label_name": label_name},
        )
