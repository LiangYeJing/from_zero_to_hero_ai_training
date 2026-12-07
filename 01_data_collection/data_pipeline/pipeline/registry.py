'''
Name        : Liangyejing
Email       : liangyejing@hnu.edu.cn
Date        : 2026-12-05 19:32:40
Description : 阶段注册表（StageRegistry），负责管理所有 Stage 子类的注册与动态实例化
'''
from __future__ import annotations

from typing import Type
from data_pipeline.stages.base import Stage

class StageRegistry:
    """
    功能：阶段注册表，负责管理所有 Stage 子类的注册与动态实例化。
    """
    def __init__(self) -> None:
        """
        功能：初始化阶段注册表，创建一个空的注册字典。
        """
        self._stages: dict[str, Type[Stage]] = {}

    def register(self, stage_id: str, stage_cls: Type[Stage]) -> None:
        """
        功能：注册一个阶段类，将其与指定的阶段 ID 关联。
        参数：
            stage_id: 阶段的唯一标识符，用于在注册表中查找阶段类。
            stage_cls: 要注册的阶段类，必须是 Stage 的子类。
        """
        if not stage_id:
            raise ValueError("Stage ID must be a non-empty string.")

        if not issubclass(stage_cls, Stage):
            raise TypeError("stage_cls must be a subclass of Stage.")

        if stage_id in self._stages:
            raise KeyError(f"Stage ID '{stage_id}' is already registered.")

        self._stages[stage_id] = stage_cls

    def create(self, stage_id: str, **kwargs) -> Stage:
        """
        功能：根据阶段 ID 动态实例化一个阶段对象。
        参数：
            stage_id: 阶段的唯一标识符，用于在注册表中查找阶段类。
            **kwargs: 传递给阶段类构造函数的关键字参数。
        返回：
            实例化的阶段对象。
        """
        try:
            stage_cls = self._stages[stage_id]
        except KeyError:
            available_stages = ", ".join(self._stages.keys()) or "<none>"
            raise ValueError(f"Stage ID '{stage_id}' is not registered. Available stages: {available_stages}")

        return stage_cls(**kwargs)

    def contains(self, stage_id: str) -> bool:
        """
        功能：检查注册表中是否包含指定的阶段 ID。
        参数：
            stage_id: 阶段的唯一标识符，用于在注册表中查找阶段类。
        返回：
            bool: 如果注册表中包含指定的阶段 ID，则返回 True；否则返回 False。
        """
        return stage_id in self._stages

    def list_stages(self) -> list[str]:
        """
        功能：列出注册表中所有已注册的阶段 ID。
        返回：
            list[str]: 包含所有已注册阶段 ID 的列表。
        """
        return sorted(self._stages.keys())