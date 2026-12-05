from __future__ import annotations

from data_pipeline.core.contracts import (
    DatasetEnvelope, ExecutionContext, ValidationIssue, ValidationReport,
)


class NonEmptyTextValidator:
    def validate(self, sample: DatasetEnvelope, *, context: ExecutionContext) -> ValidationReport:
        if sample.modality != "text":
            return ValidationReport.success(skipped=True)
        text = sample.payload.get("text") if isinstance(sample.payload, dict) else None
        if isinstance(text, str) and text.strip():
            return ValidationReport.success(text_characters=len(text))
        return ValidationReport(
            valid=False,
            issues=(ValidationIssue(
                code="empty_text",
                message="Text payload is empty or missing.",
                sample_id=sample.sample_id,
                field_name="text",
            ),),
        )
