from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Generic, Mapping, TypeVar

PayloadT = TypeVar("PayloadT")


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


@dataclass(frozen=True)
class LicenseMetadata:
    name: str | None = None
    url: str | None = None
    redistributable: bool | None = None
    terms: str | None = None


@dataclass(frozen=True)
class DatasetManifest:
    """Dataset identity and acquisition metadata, independent of its provider."""
    dataset_id: str
    version: str
    modality: str
    license: LicenseMetadata = field(default_factory=LicenseMetadata)
    checksum_algorithm: str | None = None
    checksum: str | None = None
    schema_version: str = "1"
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.dataset_id.strip():
            raise ValueError("dataset_id must not be empty")
        if not self.version.strip():
            raise ValueError("version must not be empty")
        if not self.modality.strip():
            raise ValueError("modality must not be empty")


@dataclass(frozen=True)
class Provenance:
    """样本级来源追踪，不绑定任何下载平台。"""
    source_uri: str
    source_dataset_id: str
    source_version: str | None = None
    source_split: str | None = None
    source_sample_id: str | int | None = None
    source_revision: str | None = None
    checksum: str | None = None
    acquired_at: str = field(default_factory=utc_now_iso)
    transformations: tuple[str, ...] = ()


@dataclass(frozen=True)
class DatasetEnvelope(Generic[PayloadT]):
    """稳定的数据外层契约，保留各模态独立的 payload。"""
    sample_id: str
    modality: str
    payload: PayloadT
    provenance: Provenance
    metadata: Mapping[str, Any] = field(default_factory=dict)
    raw_payload_ref: str | None = None

    def __post_init__(self) -> None:
        if not self.sample_id.strip():
            raise ValueError("sample_id must not be empty")
        if not self.modality.strip():
            raise ValueError("modality must not be empty")


@dataclass(frozen=True)
class SplitDescriptor:
    name: str
    num_rows: int | None = None
    schema: Mapping[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class DatasetDescriptor:
    dataset_id: str
    version: str | None
    splits: tuple[SplitDescriptor, ...]
    metadata: Mapping[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class ValidationIssue:
    code: str
    message: str
    severity: str = "error"
    sample_id: str | None = None
    field_name: str | None = None
    details: Mapping[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class ValidationReport:
    valid: bool
    issues: tuple[ValidationIssue, ...] = ()
    metrics: Mapping[str, Any] = field(default_factory=dict)

    @classmethod
    def success(cls, **metrics: Any) -> "ValidationReport":
        return cls(valid=True, metrics=metrics)


@dataclass(frozen=True)
class StorageReceipt:
    uri: str
    format: str
    records_written: int
    checksum: str | None = None
    metadata: Mapping[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class ExecutionContext:
    run_id: str
    dataset: DatasetManifest
    config: Mapping[str, Any] = field(default_factory=dict)
    metadata: Mapping[str, Any] = field(default_factory=dict)
