from __future__ import annotations

from data_pipeline.acquisition.huggingface import (
    HuggingFaceLoadConfig,
    HuggingFaceLoader,
)
from data_pipeline.core.context import PipelineContext
from data_pipeline.core.result import StageResult
from data_pipeline.stages.base import Stage


class HuggingFaceAcquireStage(Stage):
    name = "huggingface_acquire"

    def __init__(
        self,
        config: HuggingFaceLoadConfig,
        loader: HuggingFaceLoader | None = None,
    ) -> None:
        self.config = config
        self.loader = loader or HuggingFaceLoader()

    def run(self, context: PipelineContext) -> StageResult:
        handle = self.loader.load(self.config)
        return StageResult(
            artifacts={"raw.dataset_handle": handle},
            metrics={
                "split_names": handle.split_names(),
                "streaming": handle.streaming,
                "split_num_rows": handle.metadata.get("split_num_rows", {}),
            },
            message=f"Loaded {handle.dataset_id} from Hugging Face.",
        )
