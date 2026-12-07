'''
Name        : Liangyejing
Email       : liangyejing@hnu.edu.cn
Date        : 2026-12-06 10:21:29
Description : 
'''
from __future__ import annotations

from datetime import datetime, timezone 
from typing import Iterable

from data_pipeline.core.context import PipelineContext
from data_pipeline.core.result import StageResult
from data_pipeline.stages.base import Stage

class PipelineExecutionError(RuntimeError):
    """
    功能：表示管道执行过程中发生的错误，当某个阶段执行失败时，会抛出该异常，包含失败阶段的相关信息。
    """
    pass

class Pipeline:
    """
    功能：数据流水编排器，负责顺序执行各个阶段，并处理阶段之间的依赖关系和数据传递。
    """
    def __init__(self, stages: Iterable[Stage], *, stop_on_error: bool = True) -> None:
        """
        功能：初始化流水线
        参数：
            stages: 一个可迭代对象，包含流水线的各个阶段（Stage）。
            stop_on_error: 是否在某个阶段执行失败时停止整个流水线的执行，默认为 True。
        """
        self.stages = list(stages)
        self.stop_on_error = stop_on_error

        names = [stage.name for stage in self.stages]

        if any(name == "unamed" for name in names):
            raise ValueError("All stages must have a name.")

        if len(names) != len(set(names)):
            raise ValueError("Stage names must be unique.")

    def run(self, context: PipelineContext) -> PipelineContext:
        """
        功能：执行流水线，按顺序运行各个阶段，并处理阶段之间的依赖关系和数据传递。
        参数：
            context: 流水线上下文对象，包含流水线执行所需的配置信息和状态。
        返回：
            PipelineContext: 执行完成后的流水线上下文对象，包含各个阶段的执行结果和状态。
        """
        context.metadata.setdefault("execution", [])
        context.metadata["pipeline_status"] = "running"

        for stage in self.stages:
            record = {
                "stage": stage.name,
                "status": "running",
                "started_at": datetime.now(timezone.utc).isoformat(),
            }
            # 标记 setup 是否成功，并且保存当前阶段捕获到的异常
            setup_ok = False
            stage_error = None

            try:
                stage.setup(context)
                setup_ok = True

                result = stage.run(context)

                if not isinstance(result, StageResult):
                    raise TypeError(
                        f"Stage {stage.name} returned an invalid result type: {type(result).__name__}. "
                        f"Expected a StageResult instance."
                    )

                for key, value in result.artifacts.items():
                    context.add_artifact(key, value)

                record.update(
                    status=result.status,
                    message=result.message,
                    metrics=result.metrics,
                )
            except Exception as e:
                stage_error = e
                record.update(
                    status="failed",
                    error_type=type(e).__name__,
                    error=str(e),
                )
            finally:
                if setup_ok:
                    try:
                        stage.teardown(context)
                    except Exception as e:
                        stage_error = e
                        record.update(
                            status="failed",
                            error_type=type(e).__name__,
                            error=str(e),
                        )
                record["finished_at"] = datetime.now(timezone.utc).isoformat()
                context.metadata["execution"].append(record)

            if stage_error is not None:
                context.metadata["pipeline_status"] = "failed"
                if self.stop_on_error:
                    raise PipelineExecutionError(
                        f"Pipeline execution failed at stage '{stage.name}': {stage_error}"
                    ) from stage_error
        if context.metadata["pipeline_status"] != "failed":
            context.metadata["pipeline_status"] = "completed"

        context.metadata["finished_at"] = datetime.now(timezone.utc).isoformat()
        return context