'''
Name       : Liangyejing
Email      : liangyejing@hnu.edu.cn
Date       : 2026-12-05
Description: Hugging Face 数据获取阶段（HuggingFaceAcquireStage），将 HuggingFaceLoader 接入流水线 Stage 生命周期
'''
# 启用 PEP 563 延迟求值类型注解，支持联合类型（HuggingFaceLoader | None）等语法
from __future__ import annotations

from data_pipeline.acquisition.huggingface import (
    HuggingFaceLoadConfig,
    HuggingFaceLoader,
)
from data_pipeline.core.context import PipelineContext
from data_pipeline.core.result import StageResult
from data_pipeline.stages.base import Stage


class HuggingFaceAcquireStage(Stage):
    """流水线数据获取阶段：负责从 Hugging Face 加载数据集并将结果句柄注册到流水线上下文中。"""

    # 覆写基类 Stage.name，提供唯一且有意义的阶段标识，用于 Pipeline 唯一性校验与执行日志记录
    name = "huggingface_acquire"

    def __init__(
        self,
        config: HuggingFaceLoadConfig,
        loader: HuggingFaceLoader | None = None,
    ) -> None:
        """初始化 Hugging Face 获取阶段。

        参数:
            config: Hugging Face 加载配置对象（包含 dataset_id、split、streaming 等参数）。
            loader: 可选的加载器实例（依赖注入）；未传入时默认创建标准 HuggingFaceLoader()。
                    允许外部注入自定义配置（如 resolve_revision=True）或测试用的 Mock Loader。
        """
        self.config = config
        self.loader = loader or HuggingFaceLoader()

    def run(self, context: PipelineContext) -> StageResult:
        """执行数据加载，并将产出的 DatasetHandle 封装为标准 StageResult 返回。

        参数:
            context: 当前流水线的共享上下文对象（本阶段作为起点暂未读取前置产物）。

        返回:
            StageResult 对象：
                - artifacts: 以带命名空间的键 `"raw.dataset_handle"` 输出句柄，
                             由 Pipeline 自动写入 context.artifacts 供下游阶段消费。
                - metrics: 记录划分名称列表、是否流式加载及各划分行数，写入执行元数据。
                - message: 人类可读的加载成功摘要。
        """
        # 委托给底层适配器执行实际加载，返回轻量级 DatasetHandle
        handle = self.loader.load(self.config)

        # 返回标准化阶段结果（默认 status="success"）
        return StageResult(
            artifacts={"raw.dataset_handle": handle},
            metrics={
                "split_names": handle.split_names(),
                "streaming": handle.streaming,
                "split_num_rows": handle.metadata.get("split_num_rows", {}),
            },
            message=f"Loaded {handle.dataset_id} from Hugging Face.",
        )