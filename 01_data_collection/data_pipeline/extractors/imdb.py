from __future__ import annotations

from typing import Any, Mapping

from data_pipeline.core.contracts import DatasetEnvelope, ExecutionContext, Provenance


class IMDbExtractor:
    """Dataset-specific mapping for stanfordnlp/imdb's text/label schema."""

    def extract(
        self,
        raw_record: Mapping[str, Any],
        *,
        context: ExecutionContext,
        provenance: Provenance,
    ) -> DatasetEnvelope[dict[str, Any]]:
        text = raw_record.get("text")
        label = raw_record.get("label")
        if not isinstance(text, str):
            raise TypeError("IMDb field 'text' must be a string.")
        if label not in (0, 1):
            raise ValueError(f"IMDb field 'label' must be 0 or 1, got {label!r}.")
        return DatasetEnvelope(
            sample_id=f"{context.dataset.dataset_id}:{provenance.source_split}:{provenance.source_sample_id}",
            modality="text",
            payload={"text": text, "label": int(label)},
            provenance=provenance,
            metadata={"label_name": "neg" if label == 0 else "pos"},
        )
