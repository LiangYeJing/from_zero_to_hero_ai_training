from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any

from data_pipeline.acquisition.handle import DatasetHandle


@dataclass
class HuggingFaceLoadConfig:
    dataset_id: str
    name: str | None = None
    revision: str = "main"
    split: str | None = None
    data_files: Any = None
    streaming: bool = False
    cache_dir: str | None = None
    token: str | bool | None = None
    trust_remote_code: bool | None = None
    download_mode: str | None = None
    verification_mode: str | None = None
    data_dir: str | None = None
    num_proc: int | None = None
    extra_kwargs: dict[str, Any] = field(default_factory=dict)


class HuggingFaceLoader:
    """Shared Hugging Face acquisition adapter.

    Optional dependencies are imported lazily so the core package remains
    usable without installing `datasets`.
    """

    def __init__(self, *, resolve_revision: bool = False) -> None:
        self.resolve_revision = resolve_revision

    def load(self, config: HuggingFaceLoadConfig) -> DatasetHandle:
        try:
            from datasets import load_dataset
        except ImportError as exc:
            raise RuntimeError(
                "Hugging Face support is not installed. Run: "
                "uv pip install -e '.[huggingface]'"
            ) from exc

        kwargs: dict[str, Any] = {
            "path": config.dataset_id,
            "revision": config.revision,
            "streaming": config.streaming,
        }
        optional = {
            "name": config.name,
            "split": config.split,
            "data_files": config.data_files,
            "cache_dir": config.cache_dir,
            "token": config.token,
            "trust_remote_code": config.trust_remote_code,
            "download_mode": config.download_mode,
            "verification_mode": config.verification_mode,
            "data_dir": config.data_dir,
            "num_proc": config.num_proc,
        }
        kwargs.update({key: value for key, value in optional.items() if value is not None})
        kwargs.update(config.extra_kwargs)

        loaded = load_dataset(**kwargs)

        # A selected split returns a Dataset/IterableDataset; otherwise a
        # DatasetDict/IterableDatasetDict exposes its split mapping.
        if config.split is not None:
            splits = {config.split: loaded}
        elif hasattr(loaded, "items"):
            splits = dict(loaded.items())
        else:
            splits = {"default": loaded}

        info = {}
        first = next(iter(splits.values()), None)
        dataset_info = getattr(first, "info", None)
        if dataset_info is not None:
            info = {
                "description": getattr(dataset_info, "description", None),
                "citation": getattr(dataset_info, "citation", None),
                "homepage": getattr(dataset_info, "homepage", None),
                "license": getattr(dataset_info, "license", None),
                "features": str(getattr(dataset_info, "features", None)),
            }

        metadata = {
            "provider": "huggingface",
            "dataset_id": config.dataset_id,
            "config_name": config.name,
            "requested_revision": config.revision,
            "selected_split": config.split,
            "streaming": config.streaming,
            "downloaded_at": datetime.now(timezone.utc).isoformat(),
            "split_names": list(splits),
            "split_num_rows": {
                split_name: self._safe_len(dataset)
                for split_name, dataset in splits.items()
            },
            "dataset_info": info,
        }

        if self.resolve_revision:
            metadata["resolved_revision"] = self._resolve_revision(
                config.dataset_id, config.revision, config.token
            )

        return DatasetHandle(
            dataset_id=config.dataset_id,
            splits=splits,
            streaming=config.streaming,
            metadata=metadata,
        )

    @staticmethod
    def _safe_len(dataset: Any) -> int | None:
        try:
            return len(dataset)
        except (TypeError, AttributeError):
            return None

    @staticmethod
    def _resolve_revision(
        dataset_id: str, revision: str, token: str | bool | None
    ) -> str | None:
        try:
            from huggingface_hub import HfApi
            info = HfApi().dataset_info(
                repo_id=dataset_id, revision=revision, token=token
            )
            return getattr(info, "sha", None)
        except Exception:
            # Loading should not fail solely because optional revision
            # resolution failed; the requested revision remains recorded.
            return None
