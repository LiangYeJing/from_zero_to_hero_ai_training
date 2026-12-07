'''
Name        : Liangyejing
Email       : liangyejing@hnu.edu.cn
Date        : 2026-12-05 19:32:40
Description : 流水线阶段抽象基类（Stage），定义所有具体阶段必须遵循的接口与生命周期钩子
'''
from __future__ import annotations

from abc import ABC, abstractmethod
from typing import ClassVar

from data_pipeline.core.context import PipelineContext
from data_pipeline.core.result import StageResult

class Stage(ABC):
    """
    功能：流水线阶段抽象基类，定义所有具体阶段必须遵循的接口与生命周期钩子。
    """
    name: ClassVar[str] = "unamed"

    def setup(self, context: PipelineContext) -> None:
        """
        功能：阶段的初始化钩子方法，在阶段执行前调用，用于进行必要的资源准备和配置。
        参数：
            context: 流水线上下文对象，包含流水线执行所需的配置信息和状态。
        """
        pass

    def teardown(self, context: PipelineContext) -> None:
        """
        功能：阶段的清理钩子方法，在阶段执行后调用，用于释放资源和进行清理工作。
        参数：
            context: 流水线上下文对象，包含流水线执行所需的配置信息和状态。
        """
        pass

    @abstractmethod
    def run(self, context: PipelineContext) -> StageResult:
        """
        功能：执行阶段的核心逻辑，必须由子类实现。
        参数：
            context: 流水线上下文对象，包含流水线执行所需的配置信息和状态。
        返回：
            StageResult: 阶段执行结果对象，包含执行状态、输出数据和错误信息等。
        """
        pass