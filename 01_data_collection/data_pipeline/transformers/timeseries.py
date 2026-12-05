from __future__ import annotations

from data_pipeline.core.contracts import DatasetEnvelope, ExecutionContext


class SentinelValueTransformer:
    """Maps configured sentinel values to None; records the operation in lineage."""

    def __init__(self, sentinels: tuple[float, ...] = (-9999.0,)) -> None:
        self.sentinels = set(float(value) for value in sentinels)

    def transform(self, sample: DatasetEnvelope, *, context: ExecutionContext) -> DatasetEnvelope:
        if sample.modality != "timeseries":
            return sample
        payload = dict(sample.payload)
        values = {
            key: (None if value is not None and float(value) in self.sentinels else value)
            for key, value in payload.get("values", {}).items()
        }
        payload["values"] = values
        provenance = sample.provenance
        if "sentinel_to_missing" not in provenance.transformations:
            provenance = type(provenance)(
                source_uri=provenance.source_uri,
                source_dataset_id=provenance.source_dataset_id,
                source_version=provenance.source_version,
                source_split=provenance.source_split,
                source_sample_id=provenance.source_sample_id,
                source_revision=provenance.source_revision,
                checksum=provenance.checksum,
                acquired_at=provenance.acquired_at,
                transformations=provenance.transformations + ("sentinel_to_missing",),
            )
        return DatasetEnvelope(
            sample_id=sample.sample_id, modality=sample.modality, payload=payload,
            provenance=provenance, metadata=dict(sample.metadata),
            raw_payload_ref=sample.raw_payload_ref,
        )
