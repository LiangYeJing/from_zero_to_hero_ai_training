from __future__ import annotations

from data_pipeline.core.contracts import DatasetEnvelope, ExecutionContext


class StripTextTransformer:
    """A small reusable text transform; returns a new envelope, never mutates input."""

    def transform(self, sample: DatasetEnvelope, *, context: ExecutionContext) -> DatasetEnvelope:
        if sample.modality != "text" or not isinstance(sample.payload, dict):
            return sample
        payload = dict(sample.payload)
        text = payload.get("text")
        if isinstance(text, str):
            payload["text"] = text.strip()
        provenance = sample.provenance
        if "strip_text_whitespace" not in provenance.transformations:
            provenance = type(provenance)(
                source_uri=provenance.source_uri,
                source_dataset_id=provenance.source_dataset_id,
                source_version=provenance.source_version,
                source_split=provenance.source_split,
                source_sample_id=provenance.source_sample_id,
                source_revision=provenance.source_revision,
                checksum=provenance.checksum,
                acquired_at=provenance.acquired_at,
                transformations=provenance.transformations + ("strip_text_whitespace",),
            )
        return DatasetEnvelope(
            sample_id=sample.sample_id,
            modality=sample.modality,
            payload=payload,
            provenance=provenance,
            metadata=dict(sample.metadata),
            raw_payload_ref=sample.raw_payload_ref,
        )
