from __future__ import annotations

from abc import ABC, abstractmethod
from typing import ClassVar

from data_pipeline.core.context import PipelineContext
from data_pipeline.core.result import StageResult


class Stage(ABC):
    name: ClassVar[str] = "unnamed"

    def setup(self, context: PipelineContext) -> None:
        pass

    @abstractmethod
    def run(self, context: PipelineContext) -> StageResult:
        raise NotImplementedError

    def teardown(self, context: PipelineContext) -> None:
        pass
