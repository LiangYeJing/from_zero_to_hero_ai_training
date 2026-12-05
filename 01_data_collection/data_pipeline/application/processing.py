from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Iterable

from data_pipeline.core.contracts import (
    DatasetEnvelope, DatasetManifest, ExecutionContext, Provenance, ValidationIssue,
)
from data_pipeline.core.ports import (
    DatasetHandlePort, ExtractorPort, TransformerPort, ValidatorPort,
)


@dataclass(frozen=True)
class ProcessingResult:
    records: tuple[DatasetEnvelope[Any], ...]
    accepted: int
    rejected: int
    issues: tuple[ValidationIssue, ...]
    metrics: dict[str, Any]


class ProcessingPipeline:
    """Extract -> transform -> validate, independent of concrete datasets/libraries.

    A dataset-specific Extractor maps a raw row into DatasetEnvelope. Shared
    Transformers and Validators are injected as ordered sequences.
    """

    def __init__(
        self,
        *,
        extractor: ExtractorPort,
        transformers: Iterable[TransformerPort] = (),
        validators: Iterable[ValidatorPort] = (),
        reject_invalid: bool = True,
    ) -> None:
        self.extractor = extractor
        self.transformers = tuple(transformers)
        self.validators = tuple(validators)
        self.reject_invalid = reject_invalid

    def run(
        self,
        handle: DatasetHandlePort,
        *,
        manifest: DatasetManifest,
        split: str,
        run_id: str,
        limit: int | None = None,
        config: dict[str, Any] | None = None,
    ) -> ProcessingResult:
        if split not in handle.split_names():
            raise KeyError(f"Split '{split}' not available. Available: {handle.split_names()}")
        if limit is not None and limit < 1:
            raise ValueError("limit must be >= 1 or None")

        context = ExecutionContext(
            run_id=run_id,
            dataset=manifest,
            config=config or {},
            metadata={"split": split, "dataset_id": handle.dataset_id},
        )
        accepted_records: list[DatasetEnvelope[Any]] = []
        issues: list[ValidationIssue] = []
        seen_ids: set[str] = set()
        raw_count = 0
        for index, raw_record in enumerate(handle.iter_split(split, limit=limit)):
            raw_count += 1
            source_sample_id = raw_record.get("id", index)
            sample_id = f"{manifest.dataset_id}:{split}:{source_sample_id}"
            if sample_id in seen_ids:
                issues.append(ValidationIssue(
                    code="duplicate_sample_id",
                    message=f"Duplicate sample identifier: {sample_id}",
                    severity="error",
                    sample_id=sample_id,
                ))
                continue
            seen_ids.add(sample_id)
            provenance = Provenance(
                source_uri=str(handle.metadata.get("source_path", handle.metadata.get("dataset_id", "local://unknown"))),
                source_dataset_id=manifest.dataset_id,
                source_version=manifest.version,
                source_split=split,
                source_sample_id=source_sample_id,
            )
            sample = self.extractor.extract(
                raw_record, context=context, provenance=provenance,
            )
            for transformer in self.transformers:
                sample = transformer.transform(sample, context=context)
                if not isinstance(sample, DatasetEnvelope):
                    raise TypeError(
                        f"{type(transformer).__name__}.transform must return DatasetEnvelope"
                    )

            sample_issues: list[ValidationIssue] = []
            for validator in self.validators:
                report = validator.validate(sample, context=context)
                if not report.valid:
                    sample_issues.extend(report.issues)
            issues.extend(sample_issues)
            if sample_issues and self.reject_invalid:
                continue
            accepted_records.append(sample)

        rejected = raw_count - len(accepted_records)
        return ProcessingResult(
            records=tuple(accepted_records),
            accepted=len(accepted_records),
            rejected=rejected,
            issues=tuple(issues),
            metrics={
                "split": split,
                "raw_records": raw_count,
                "accepted_records": len(accepted_records),
                "rejected_records": rejected,
                "transformer_count": len(self.transformers),
                "validator_count": len(self.validators),
            },
        )
