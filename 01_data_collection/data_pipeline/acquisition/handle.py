from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Iterator, Mapping


@dataclass
class DatasetHandle:
    """A lightweight wrapper around Hugging Face Dataset objects.

    The handle preserves the underlying dataset objects. It does not eagerly
    convert them into pandas, lists, or tensors.
    """

    dataset_id: str
    splits: Mapping[str, Any]
    streaming: bool
    metadata: dict[str, Any] = field(default_factory=dict)

    def split_names(self) -> list[str]:
        return list(self.splits.keys())

    def get_split(self, name: str) -> Any:
        try:
            return self.splits[name]
        except KeyError as exc:
            raise KeyError(
                f"Split '{name}' not available. Available: {self.split_names()}"
            ) from exc

    def iter_split(self, name: str, *, limit: int | None = None) -> Iterator[dict[str, Any]]:
        dataset = self.get_split(name)
        iterator = iter(dataset)
        count = 0
        for row in iterator:
            yield dict(row)
            count += 1
            if limit is not None and count >= limit:
                break

    def split_num_rows(self, name: str) -> int | None:
        dataset = self.get_split(name)
        try:
            return len(dataset)
        except (TypeError, AttributeError):
            return None
