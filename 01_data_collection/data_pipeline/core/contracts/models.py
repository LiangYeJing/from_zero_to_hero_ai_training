'''
Name       : Liangyejing
Email      : liangyejing@hnu.edu.cn
Date       : 2026-12-05
Description: 数据流水线核心契约与不可变数据模型定义（清单、溯源、样本信封、校验报告、存储回执与执行上下文）
'''
# 启用 PEP 563 延迟求值类型注解，支持联合类型（str | None）及前向引用
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Generic, Mapping, TypeVar

# 泛型类型变量：用于表示不同模态（文本、图像、音频等）的样本载荷（payload）类型
PayloadT = TypeVar("PayloadT")


def utc_now_iso() -> str:
    """返回当前 UTC 时间的 ISO 8601 格式字符串，作为时间戳的默认工厂函数。"""
    return datetime.now(timezone.utc).isoformat()


@dataclass(frozen=True)
class LicenseMetadata:
    """数据集许可证元数据（不可变），用于记录合规性与再分发约束。"""
    # 许可证名称（如 "Apache-2.0"、"CC-BY-4.0"）
    name: str | None = None
    # 许可证官方说明链接
    url: str | None = None
    # 是否允许二次分发（None 表示未明确）
    redistributable: bool | None = None
    # 补充条款或使用限制说明
    terms: str | None = None


@dataclass(frozen=True)
class DatasetManifest:
    """数据集身份与获取元数据（不可变），与具体托管平台（如 HuggingFace、S3、本地）解耦。"""
    # 数据集唯一标识（必填，不可为空白）
    dataset_id: str
    # 数据集版本号（必填，不可为空白）
    version: str
    # 数据模态（如 "text"、"image"、"multimodal"，必填）
    modality: str
    # 许可证信息，默认生成空的 LicenseMetadata 实例
    license: LicenseMetadata = field(default_factory=LicenseMetadata)
    # 校验和算法名称（如 "sha256"、"md5"）
    checksum_algorithm: str | None = None
    # 数据集整体校验和，用于完整性验证
    checksum: str | None = None
    # 清单自身的 Schema 版本，便于未来数据结构演进与向后兼容
    schema_version: str = "1"
    # 扩展元数据（使用只读视角类型 Mapping，表达不可变语义）
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        """初始化后校验：确保核心身份字段不是空字符串或纯空白字符。"""
        if not self.dataset_id.strip():
            raise ValueError("dataset_id must not be empty")
        if not self.version.strip():
            raise ValueError("version must not be empty")
        if not self.modality.strip():
            raise ValueError("modality must not be empty")


@dataclass(frozen=True)
class Provenance:
    """样本级来源追踪信息（不可变），记录单条样本的血缘与变换历史，不绑定任何下载平台。"""
    # 原始数据位置 URI（如本地路径、s3://、hf:// 或 HTTP URL）
    source_uri: str
    # 所属源数据集的唯一标识
    source_dataset_id: str
    # 源数据集版本号
    source_version: str | None = None
    # 所属数据划分（如 "train"、"validation"、"test"）
    source_split: str | None = None
    # 样本在源数据集中的原始 ID 或行号
    source_sample_id: str | int | None = None
    # 源仓库的修订版本（如 Git commit hash）
    source_revision: str | None = None
    # 单条样本内容的校验和，用于去重或篡改检测
    checksum: str | None = None
    # 样本获取时间（UTC ISO 8601），默认在创建时自动生成
    acquired_at: str = field(default_factory=utc_now_iso)
    # 样本经历过的变换步骤记录（使用不可变元组 tuple，按执行顺序追加）
    transformations: tuple[str, ...] = ()


@dataclass(frozen=True)
class DatasetEnvelope(Generic[PayloadT]):
    """稳定的样本外层契约（泛型不可变信封）：统一封装元信息与溯源，同时保留各模态独立的 payload 类型。"""
    # 流水线内部统一的样本唯一标识（必填）
    sample_id: str
    # 样本模态（必填）
    modality: str
    # 具体的样本内容载荷，类型由泛型参数 PayloadT 决定（如 TextPayload、ImagePayload）
    payload: PayloadT
    # 该样本的完整来源追踪对象
    provenance: Provenance
    # 样本级扩展元数据（如质量分、语言标签等）
    metadata: Mapping[str, Any] = field(default_factory=dict)
    # 可选的原始载荷外部引用（如对象存储 URI），用于大文件场景避免在内存中保存原始大对象
    raw_payload_ref: str | None = None

    def __post_init__(self) -> None:
        """初始化后校验：确保 sample_id 与 modality 非空。"""
        if not self.sample_id.strip():
            raise ValueError("sample_id must not be empty")
        if not self.modality.strip():
            raise ValueError("modality must not be empty")


@dataclass(frozen=True)
class SplitDescriptor:
    """单个数据划分（Split）的描述信息，用于加载前的元信息探测。"""
    # 划分名称（如 "train"、"test"）
    name: str
    # 该划分的样本行数（流式数据集可能未知，故可为 None）
    num_rows: int | None = None
    # 该划分的字段结构（Schema）描述
    schema: Mapping[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class DatasetDescriptor:
    """数据集结构描述符：汇总数据集标识、版本及所有可用 Split 的元信息。"""
    # 数据集标识
    dataset_id: str
    # 数据集版本（未知时可为 None）
    version: str | None
    # 包含的所有划分描述符（使用不可变元组）
    splits: tuple[SplitDescriptor, ...]
    # 数据集级补充描述信息
    metadata: Mapping[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class ValidationIssue:
    """单条数据校验问题记录，用于精确定位异常样本与字段。"""
    # 机器可读的错误码（如 "MISSING_FIELD"、"INVALID_ENCODING"）
    code: str
    # 人类可读的错误说明
    message: str
    # 严重级别（默认为 "error"，也可扩展为 "warning"、"info"）
    severity: str = "error"
    # 触发问题的样本 ID（数据集级问题时可为 None）
    sample_id: str | None = None
    # 触发问题的具体字段名
    field_name: str | None = None
    # 额外的结构化诊断上下文（如期望值、实际值）
    details: Mapping[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class ValidationReport:
    """数据校验汇总报告：记录整体是否通过、所有问题明细及统计指标。"""
    # 校验是否整体通过
    valid: bool
    # 发现的所有问题集合（不可变元组，默认为空）
    issues: tuple[ValidationIssue, ...] = ()
    # 校验过程统计指标（如总样本数、通过率、耗时等）
    metrics: Mapping[str, Any] = field(default_factory=dict)

    @classmethod
    def success(cls, **metrics: Any) -> "ValidationReport":
        """便捷工厂方法：快速构造一个校验通过的报告，并附带任意关键字指标。"""
        return cls(valid=True, metrics=metrics)


@dataclass(frozen=True)
class StorageReceipt:
    """数据落盘/写入完成后的存储回执，用于审计、下游衔接与断点续传。"""
    # 写入目标位置的 URI（如文件路径或对象存储地址）
    uri: str
    # 存储格式（如 "parquet"、"jsonl"、"webdataset"）
    format: str
    # 实际成功写入的记录条数
    records_written: int
    # 写入产物的校验和
    checksum: str | None = None
    # 额外的存储元数据（如分片数、压缩算法、文件大小）
    metadata: Mapping[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class ExecutionContext:
    """不可变的只读执行上下文快照：将单次运行 ID、数据集清单与运行配置打包传递给各组件。"""
    # 本次运行的唯一标识
    run_id: str
    # 当前处理的数据集清单对象
    dataset: DatasetManifest
    # 运行配置映射
    config: Mapping[str, Any] = field(default_factory=dict)
    # 附加运行元数据
    metadata: Mapping[str, Any] = field(default_factory=dict)