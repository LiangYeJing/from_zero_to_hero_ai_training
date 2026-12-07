'''
Name       : Liangyejing
Email      : liangyejing@hnu.edu.cn
Date       : 2026-12-05
Description: 数据集句柄实现（DatasetHandle），对 Hugging Face Dataset 对象进行轻量级封装并实现 DatasetHandlePort 协议
'''
# 启用 PEP 563 延迟求值类型注解，支持联合类型（int | None）等语法
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Iterator, Mapping


@dataclass
class DatasetHandle:
    """Hugging Face Dataset 对象的轻量级封装（适配器实现，隐式满足 DatasetHandlePort 协议）。

    该句柄保留底层数据集对象本身，不会在初始化时将其急切（eagerly）转换为 pandas、list 或 tensor，
    从而避免内存暴涨，同时兼容常规内存映射数据集与流式（IterableDataset）数据集。
    """

    # 数据集唯一标识（如 "wikitext"、"HuggingFaceFW/fineweb"）
    dataset_id: str
    # 划分名称到底层数据集对象的映射（例如 {"train": hf_train_ds, "test": hf_test_ds}）
    splits: Mapping[str, Any]
    # 是否处于流式加载模式（True 表示底层为 IterableDataset，通常不支持 len() 与随机索引）
    streaming: bool
    # 数据集级扩展元数据字典（使用 default_factory 避免可变默认参数共享）
    metadata: dict[str, Any] = field(default_factory=dict)

    def split_names(self) -> list[str]:
        """返回当前数据集包含的所有划分名称列表。"""
        return list(self.splits.keys())

    def get_split(self, name: str) -> Any:
        """按名称获取指定划分的底层数据集对象。

        异常:
            KeyError: 当请求的划分不存在时抛出，并在错误信息中列出所有可用划分名称。
        """
        try:
            return self.splits[name]
        except KeyError as exc:
            # 保留原始异常链（from exc），同时提供更友好的排查提示
            raise KeyError(
                f"Split '{name}' not available. Available: {self.split_names()}"
            ) from exc

    def iter_split(self, name: str, *, limit: int | None = None) -> Iterator[dict[str, Any]]:
        """惰性迭代指定划分中的样本，并将每条记录统一转为标准 Python dict 输出。

        参数:
            name: 划分名称（如 "train"）。
            limit: 仅限关键字参数，限制最多返回的样本条数；None 表示遍历全部样本。

        返回:
            逐条产出样本字典的生成器（Iterator）。
        """
        dataset = self.get_split(name)
        iterator = iter(dataset)
        count = 0
        for row in iterator:
            # 显式转换为标准 dict，屏蔽底层不同数据源可能返回的自定义 Mapping/Row 类型
            yield dict(row)
            count += 1
            # 达到数量上限后提前终止迭代（常用于快速抽样或调试）
            if limit is not None and count >= limit:
                break

    def split_num_rows(self, name: str) -> int | None:
        """尝试获取指定划分的总样本行数。

        对于常规 Dataset 返回整数行数；对于流式 IterableDataset（未实现 __len__），
        捕获 TypeError/AttributeError 并安全返回 None。
        """
        dataset = self.get_split(name)
        try:
            return len(dataset)
        except (TypeError, AttributeError):
            return None