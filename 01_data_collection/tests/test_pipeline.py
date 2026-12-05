import pytest

from data_pipeline import Pipeline, PipelineContext, StageResult
from data_pipeline.pipeline.engine import PipelineExecutionError
from data_pipeline.pipeline.registry import StageRegistry
from data_pipeline.stages.base import Stage


class Acquire(Stage):
    name = "acquire"
    def run(self, context):
        return StageResult(artifacts={"raw.items": [1, 2, 3]})


class Transform(Stage):
    name = "transform"
    def run(self, context):
        return StageResult(
            artifacts={"processed.items": [x * 2 for x in context.require_artifact("raw.items")]}
        )


class Broken(Stage):
    name = "broken"
    def run(self, context):
        raise ValueError("intentional failure")


def test_pipeline_passes_artifacts_between_stages():
    context = PipelineContext(dataset_name="test", modality="test")
    result = Pipeline([Acquire(), Transform()]).run(context)
    assert result.artifacts["processed.items"] == [2, 4, 6]
    assert result.metadata["pipeline_status"] == "completed"


def test_registry():
    registry = StageRegistry()
    registry.register("acquire", Acquire)
    assert isinstance(registry.create("acquire"), Acquire)
    with pytest.raises(KeyError):
        registry.register("acquire", Acquire)


def test_failure_is_recorded():
    context = PipelineContext(dataset_name="test", modality="test")
    with pytest.raises(PipelineExecutionError):
        Pipeline([Acquire(), Broken()]).run(context)
    assert context.metadata["pipeline_status"] == "failed"
    assert context.metadata["execution"][-1]["status"] == "failed"
