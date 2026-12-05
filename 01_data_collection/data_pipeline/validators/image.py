from __future__ import annotations

from data_pipeline.core.contracts import (
    DatasetEnvelope, ExecutionContext, ValidationIssue, ValidationReport,
)


class ImageMetadataValidator:
    def validate(self, sample: DatasetEnvelope, *, context: ExecutionContext) -> ValidationReport:
        if sample.modality != "image":
            return ValidationReport.success(skipped=True)
        payload = sample.payload
        required = ("asset_ref", "width", "height")
        missing = [key for key in required if not payload.get(key)]
        if missing:
            return ValidationReport(
                valid=False,
                issues=(ValidationIssue(
                    code="image_metadata_missing",
                    message=f"Missing image metadata: {missing}",
                    sample_id=sample.sample_id,
                ),),
            )
        if int(payload["width"]) <= 0 or int(payload["height"]) <= 0:
            return ValidationReport(
                valid=False,
                issues=(ValidationIssue(
                    code="invalid_image_dimensions",
                    message="Image width and height must be positive.",
                    sample_id=sample.sample_id,
                ),),
            )
        return ValidationReport.success(width=payload["width"], height=payload["height"])
