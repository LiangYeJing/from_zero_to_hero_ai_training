from __future__ import annotations

from typing import Type
from data_pipeline.stages.base import Stage


class StageRegistry:
    def __init__(self) -> None:
        self._stages: dict[str, Type[Stage]] = {}

    def register(self, stage_id: str, stage_cls: Type[Stage]) -> None:
        if not stage_id:
            raise ValueError("stage_id cannot be empty.")
        if not issubclass(stage_cls, Stage):
            raise TypeError(f"{stage_cls!r} must inherit from Stage.")
        if stage_id in self._stages:
            raise KeyError(f"Stage already registered: {stage_id}")
        self._stages[stage_id] = stage_cls

    def create(self, stage_id: str, **kwargs) -> Stage:
        try:
            stage_cls = self._stages[stage_id]
        except KeyError as exc:
            available = ", ".join(sorted(self._stages)) or "<none>"
            raise KeyError(f"Unknown stage '{stage_id}'. Registered: {available}") from exc
        return stage_cls(**kwargs)

    def contains(self, stage_id: str) -> bool:
        return stage_id in self._stages

    def list_stages(self) -> list[str]:
        return sorted(self._stages)
