'''
Name       : Liangyejing
Email      : liangyejing@hnu.edu.cn
Date       : 2026-12-05
Description: 数据流水线核心端口协议定义（Ports），基于结构化子类型（Protocol）解耦核心流程与具体适配器实现
'''
# 启用 PEP 563 延迟求值类型注解，支持联合类型（int | None）及延迟解析
from __future__ import annotations

from collections.abc import Iterable, Iterator
from typing import Any, Protocol, runtime_checkable

from data_pipeline.core.contracts.models import (
    DatasetEnvelope,
    DatasetManifest,
    ExecutionContext,
    Provenance,
    StorageReceipt,
    ValidationReport,
)


@runtime_checkable
class DatasetHandlePort(Protocol):
    """本地或远程数据集句柄端口协议：提供统一的划分（split）访问与元信息查询视图。

    使用 @runtime_checkable 装饰后，不仅支持静态类型检查（mypy/Pyright），
    还允许在运行时通过 isinstance(obj, DatasetHandlePort) 校验对象是否满足协议。
    """

    # 数据集唯一标识
    dataset_id: str
    # 数据集级元数据字典
    metadata: dict[str, Any]
    # 是否以流式（Streaming）方式读取（流式读取通常无法提前获知总行数）
    streaming: bool

    def split_names(self) -> list[str]:
        """返回当前数据集包含的所有划分名称列表（如 ["train", "validation", "test"]）。"""
        ...

    def get_split(self, name: str) -> Any:
        """按名称获取指定划分的底层对象（例如 HuggingFace Dataset 或本地文件句柄）。"""
        ...

    def iter_split(self, name: str, *, limit: int | None = None) -> Iterator[dict[str, Any]]:
        """按行迭代指定划分的原始样本字典。

        参数:
            name: 划分名称。
            limit: 仅限关键字参数。限制最多迭代返回的样本条数（None 表示不限制，常用于抽样调试）。
        """
        ...

    def split_num_rows(self, name: str) -> int | None:
        """返回指定划分的总样本行数；若为流式数据集或行数未知则返回 None。"""
        ...


@runtime_checkable
class ExtractorPort(Protocol):
    """数据提取器端口协议：负责将数据源的原始字典（raw_record）解析并封装为标准的 DatasetEnvelope。"""

    def extract(
        self,
        raw_record: dict[str, Any],
        *,
        context: ExecutionContext,
        provenance: Provenance,
    ) -> DatasetEnvelope[Any]:
        """提取单条原始记录并包装为带溯源信息的标准样本信封。

        参数:
            raw_record: 上游数据集迭代出的原始字典记录。
            context: 仅限关键字参数，只读执行上下文。
            provenance: 仅限关键字参数，当前样本的来源追踪信息。

        返回:
            封装完成的标准 DatasetEnvelope 对象。
        """
        ...


@runtime_checkable
class TransformerPort(Protocol):
    """数据变换器端口协议：负责对单条标准样本执行清洗、格式化、特征提取或增强等变换操作。"""

    def transform(
        self,
        sample: DatasetEnvelope[Any],
        *,
        context: ExecutionContext,
    ) -> DatasetEnvelope[Any]:
        """接收一个样本信封并返回变换后的新样本信封（配合不可变模型，避免就地修改）。"""
        ...


@runtime_checkable
class ValidatorPort(Protocol):
    """数据校验器端口协议：负责对样本内容与结构进行合规性检查，并输出标准化校验报告。"""

    def validate(
        self,
        sample: DatasetEnvelope[Any],
        *,
        context: ExecutionContext,
    ) -> ValidationReport:
        """校验单条样本，返回包含 valid 标志、问题明细（issues）及指标（metrics）的 ValidationReport。"""
        ...


@runtime_checkable
class StoragePort(Protocol):
    """数据存储端口协议：抽象底层存储介质（如本地 Parquet、JSONL、S3、WebDataset），提供统一读写接口。"""

    def write(
        self,
        records: Iterable[DatasetEnvelope[Any]],
        *,
        manifest: DatasetManifest,
        destination: str,
        context: ExecutionContext,
    ) -> StorageReceipt:
        """将一批样本信封写入目标存储位置。

        参数:
            records: 可迭代的样本信封流（使用 Iterable 兼容列表、生成器等流式输入，降低内存占用）。
            manifest: 仅限关键字参数，数据集清单元数据。
            destination: 仅限关键字参数，写入目标路径或 URI。
            context: 仅限关键字参数，当前执行上下文。

        返回:
            包含写入路径、格式、记录数与校验和的 StorageReceipt 回执。
        """
        ...

    def read(self, reference: str) -> Iterator[DatasetEnvelope[Any]]:
        """根据存储引用（路径或 URI）以迭代器方式流式读回 DatasetEnvelope 样本序列。"""
        ...