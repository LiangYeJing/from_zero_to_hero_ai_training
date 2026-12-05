from __future__ import annotations

from collections.abc import Iterable, Iterator
from typing import Any, Protocol, runtime_checkable

from data_pipeline.core.contracts.models import (
    DatasetEnvelope, DatasetManifest, ExecutionContext, Provenance, StorageReceipt,
    ValidationReport,
)


@runtime_checkable
class DatasetHandlePort(Protocol):
    """A locally available dataset view with splits and schema metadata."""

    dataset_id: str
    metadata: dict[str, Any]
    streaming: bool

    def split_names(self) -> list[str]: ...
    def get_split(self, name: str) -> Any: ...
    def iter_split(self, name: str, *, limit: int | None = None) -> Iterator[dict[str, Any]]: ...
    def split_num_rows(self, name: str) -> int | None: ...


@runtime_checkable
class ExtractorPort(Protocol):
    def extract(
        self, raw_record: dict[str, Any], *, context: ExecutionContext,
        provenance: Provenance,
    ) -> DatasetEnvelope[Any]: ...


@runtime_checkable
class TransformerPort(Protocol):
    def transform(
        self, sample: DatasetEnvelope[Any], *, context: ExecutionContext,
    ) -> DatasetEnvelope[Any]: ...


@runtime_checkable
class ValidatorPort(Protocol):
    def validate(
        self, sample: DatasetEnvelope[Any], *, context: ExecutionContext,
    ) -> ValidationReport: ...


@runtime_checkable
class StoragePort(Protocol):
    def write(
        self, records: Iterable[DatasetEnvelope[Any]], *,
        manifest: DatasetManifest, destination: str,
        context: ExecutionContext,
    ) -> StorageReceipt: ...

    def read(self, reference: str) -> Iterator[DatasetEnvelope[Any]]: ...
