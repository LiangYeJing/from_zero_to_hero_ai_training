'''
Name       : Liangyejing
Email      : liangyejing@hnu.edu.cn
Date       : 2026-12-05
Description: 阶段执行结果（StageResult），用于标准化封装每个 Stage.run() 的输出状态、产物、指标与说明信息
'''
# 启用 PEP 563 延迟求值类型注解，支持在类型提示中使用内置泛型（如 dict[str, Any]）
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass
class StageResult:
    """单个流水线阶段（Stage）执行后的标准返回值封装。"""

    # 阶段执行状态，默认为 "success"；合法值仅限 "success"（成功）或 "skipped"（跳过）
    status: str = "success"
    # 该阶段产出的产物字典（键需带命名空间，如 {"raw.dataset": df}），由 Pipeline 自动注册到 context.artifacts
    artifacts: dict[str, Any] = field(default_factory=dict)
    # 该阶段收集的量化指标（如处理条数、耗时、过滤比例等），会被记录到 context.metadata["execution"] 中
    metrics: dict[str, Any] = field(default_factory=dict)
    # 可选的人类可读摘要或说明信息（例如跳过原因、执行概况等）
    message: str = ""

    def __post_init__(self) -> None:
        """dataclass 初始化后自动触发的校验钩子：确保 status 只能取合法的非失败状态。"""
        # 仅允许 "success" 或 "skipped"；若阶段执行失败，应直接抛出异常由 Pipeline 统一捕获并标记为 "failed"
        if self.status not in {"success", "skipped"}:
            raise ValueError("StageResult.status must be 'success' or 'skipped'.")