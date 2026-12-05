from __future__ import annotations

from datetime import datetime, timezone
from typing import Iterable

from data_pipeline.core.context import PipelineContext
from data_pipeline.core.result import StageResult
from data_pipeline.stages.base import Stage


class PipelineExecutionError(RuntimeError):
    pass


class Pipeline:
    def __init__(self, stages: Iterable[Stage], *, stop_on_error: bool = True) -> None:
        self.stages = list(stages)
        self.stop_on_error = stop_on_error
        names = [stage.name for stage in self.stages]
        if any(name == "unnamed" for name in names):
            raise ValueError("Every stage must define a meaningful class-level name.")
        if len(names) != len(set(names)):
            raise ValueError(f"Stage names must be unique within a pipeline: {names}")

    def run(self, context: PipelineContext) -> PipelineContext:
        context.metadata.setdefault("execution", [])
        context.metadata["pipeline_status"] = "running"

        for stage in self.stages:
            record = {
                "stage": stage.name,
                "status": "running",
                "started_at": datetime.now(timezone.utc).isoformat(),
            }
            setup_ok = False
            stage_error = None
            try:
                stage.setup(context)
                setup_ok = True
                result = stage.run(context)
                if not isinstance(result, StageResult):
                    raise TypeError(
                        f"Stage '{stage.name}' must return StageResult, got "
                        f"{type(result).__name__}."
                    )
                for key, value in result.artifacts.items():
                    context.add_artifact(key, value)
                record.update(
                    status=result.status,
                    message=result.message,
                    metrics=result.metrics,
                )
            except Exception as exc:
                stage_error = exc
                record.update(
                    status="failed",
                    error_type=type(exc).__name__,
                    error=str(exc),
                )
            finally:
                if setup_ok:
                    try:
                        stage.teardown(context)
                    except Exception as exc:
                        if stage_error is None:
                            stage_error = exc
                            record.update(
                                status="failed",
                                error_type=type(exc).__name__,
                                error=f"Teardown failed: {exc}",
                            )
                record["finished_at"] = datetime.now(timezone.utc).isoformat()
                context.metadata["execution"].append(record)

            if stage_error is not None:
                context.metadata["pipeline_status"] = "failed"
                if self.stop_on_error:
                    raise PipelineExecutionError(
                        f"Pipeline failed at stage '{stage.name}': {stage_error}"
                    ) from stage_error

        if context.metadata["pipeline_status"] != "failed":
            context.metadata["pipeline_status"] = "completed"
        context.metadata["finished_at"] = datetime.now(timezone.utc).isoformat()
        return context
