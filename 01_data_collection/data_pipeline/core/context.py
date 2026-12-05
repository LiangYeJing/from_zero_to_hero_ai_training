from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from uuid import uuid4


@dataclass
class PipelineContext:
    """Run-scoped state shared by all pipeline stages."""

    dataset_name: str
    modality: str
    config: dict[str, Any] = field(default_factory=dict)
    run_id: str = field(default_factory=lambda: uuid4().hex[:12])
    started_at: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    artifacts: dict[str, Any] = field(default_factory=dict)
    metadata: dict[str, Any] = field(default_factory=dict)
    records: list[dict[str, Any]] = field(default_factory=list)

    def add_artifact(self, key: str, value: Any) -> None:
        if not key or "." not in key:
            raise ValueError("Artifact keys must be namespaced, e.g. 'raw.dataset'.")
        self.artifacts[key] = value

    def get_artifact(self, key: str, default: Any = None) -> Any:
        return self.artifacts.get(key, default)

    def require_artifact(self, key: str) -> Any:
        if key not in self.artifacts:
            raise KeyError(f"Required artifact is missing: {key}")
        return self.artifacts[key]

    def resolve_path(self, path: str | Path) -> Path:
        candidate = Path(path).expanduser()
        if candidate.is_absolute():
            return candidate
        workspace = Path(self.config.get("workspace", ".")).expanduser()
        return (workspace / candidate).resolve()
