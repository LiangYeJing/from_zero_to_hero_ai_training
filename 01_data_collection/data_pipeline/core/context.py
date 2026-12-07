'''
Name        : Liangyejing
Email       : liangyejing@hnu.edu.cn
Date        : 2026-12-06 10:20:26
Description : 流水线上下文（PipelineContext），封装单次运行的共享状态、产物管理与路径解析
'''
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from uuid import uuid4

@dataclass
class PipelineContext:

    # 当前处理的数据集名称、模态标识（例如：图像、文本、音频等）
    dataset_name: str
    modality: str

    config: dict[str, Any] = field(default_factory=dict)
    run_id: str = field(default_factory=lambda: uuid4().hex[:12])
    started_at: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    artifacts: dict[str, Any] = field(default_factory=dict)
    metadata: dict[str, Any] = field(default_factory=dict)
    records: list[dict[str, Any]] = field(default_factory=list)

    def add_artifact(self, key: str, value: Any) -> None:
        """
        功能：向上下文中添加一个产物（artifact），用于在不同阶段之间共享数据。
        参数：
            key: 产物的唯一标识符，用于在上下文中查找产物。
            value: 要添加的产物，可以是任意类型的数据。
        """
        if not key or "." not in key:
            raise ValueError("Artifact key must be a non-empty string containing at least one dot ('.').")
        self.artifacts[key] = value

    def get_artifact(self, key: str, default: Any = None) -> Any:
        """
        功能：强制获取产物：用于当前阶段强依赖前置阶段产出的场景。
        """
        return self.artifacts.get(key, default)

    def require_artifact(self, key: str) -> Any:
        """强制获取产物：用于当前阶段强依赖前置阶段产出的场景。

        异常:
            KeyError: 当必需的产物缺失时立即报错，尽早暴露阶段编排顺序或上游失败问题。
        """
        if key not in self.artifacts:
            raise KeyError(f"Required artifact is missing: {key}")
        return self.artifacts[key]

    def resolve_path(self, path: str | Path) -> Path:
        """将输入路径统一解析为规范的 Path 对象。

        解析规则:
            1. 先展开用户目录符号（如 '~' -> '/home/user'）。
            2. 若已是绝对路径，直接返回。
            3. 若为相对路径，则基于 config["workspace"]（未配置时默认为当前工作目录 "."）拼接并解析为绝对路径。

        参数:
            path: 待解析的字符串路径或 Path 对象。

        返回:
            解析后的 Path 对象。
        """
        candidate = Path(path).expanduser()
        if candidate.is_absolute():
            return candidate
        workspace = Path(self.config.get("workspace", ".")).expanduser()
        # resolve() 会消除路径中的 '..'、'.' 以及符号链接，返回规范化的绝对路径
        return (workspace / candidate).resolve()