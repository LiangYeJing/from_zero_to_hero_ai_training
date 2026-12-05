from __future__ import annotations

import math
from datetime import datetime

from data_pipeline.core.contracts import (
    DatasetEnvelope, ExecutionContext, ValidationIssue, ValidationReport,
)


class TimeSeriesRowValidator:
    def __init__(self, *, require_parseable_timestamp: bool = True,
                 require_any_observed_value: bool = True) -> None:
        self.require_parseable_timestamp = require_parseable_timestamp
        self.require_any_observed_value = require_any_observed_value

    def validate(self, sample: DatasetEnvelope, *, context: ExecutionContext) -> ValidationReport:
        if sample.modality != "timeseries":
            return ValidationReport.success(skipped=True)
        issues = []
        timestamp = sample.payload.get("timestamp")
        if self.require_parseable_timestamp:
            try:
                datetime.fromisoformat(str(timestamp).replace("Z", "+00:00"))
            except (TypeError, ValueError):
                issues.append(ValidationIssue(
                    code="invalid_timestamp", message=f"Invalid timestamp: {timestamp!r}",
                    sample_id=sample.sample_id, field_name="timestamp",
                ))
        values = sample.payload.get("values", {})
        observed = [value for value in values.values() if value is not None]
        non_finite = [key for key, value in values.items()
                      if value is not None and not math.isfinite(float(value))]
        if non_finite:
            issues.append(ValidationIssue(
                code="non_finite_timeseries_value",
                message=f"Non-finite values in columns: {non_finite}",
                sample_id=sample.sample_id,
            ))
        if self.require_any_observed_value and not observed:
            issues.append(ValidationIssue(
                code="all_values_missing", message="All time-series values are missing.",
                sample_id=sample.sample_id,
            ))
        return ValidationReport(valid=not issues, issues=tuple(issues),
                                metrics={"observed_values": len(observed)})
