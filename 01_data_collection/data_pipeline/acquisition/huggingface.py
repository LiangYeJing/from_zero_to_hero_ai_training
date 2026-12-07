'''
Name       : Liangyejing
Email      : liangyejing@hnu.edu.cn
Date       : 2026-12-05
Description: Hugging Face 数据集加载适配器（HuggingFaceLoader），支持延迟导入可选依赖、统一拆分封装与元信息采集
'''
# 启用 PEP 563 延迟求值类型注解，支持联合类型（str | None 等）及前向引用
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any

from data_pipeline.acquisition.handle import DatasetHandle


@dataclass
class HuggingFaceLoadConfig:
    """Hugging Face `datasets.load_dataset()` 的结构化加载配置，将常用参数类型化并保留透传扩展口。"""

    # 数据集在 Hub 上的仓库 ID 或本地脚本/目录路径（必填，如 "wikitext"、"HuggingFaceFW/fineweb"）
    dataset_id: str
    # 数据集子配置名称（subset/config name，如 "wikitext-2-raw-v1"）
    name: str | None = None
    # 目标分支、标签或 Commit SHA，默认为 "main"
    revision: str = "main"
    # 指定加载单个划分（如 "train"、"train[:1000]"）；为 None 时加载全部可用划分
    split: str | None = None
    # 指定自定义数据文件（字符串、列表或字典映射）
    data_files: Any = None
    # 是否启用流式加载（True 返回 IterableDataset，适合超大数据集边下边读）
    streaming: bool = False
    # 本地缓存目录路径，为 None 时使用 Hugging Face 默认缓存目录
    cache_dir: str | None = None
    # 访问私有/受限仓库的鉴权 Token（字符串、True 使用本地登录态、或 None）
    token: str | bool | None = None
    # 是否允许执行数据集仓库自带的自定义加载脚本
    trust_remote_code: bool | None = None
    # 下载策略（如 "reuse_dataset_if_exists"、"force_redownload"）
    download_mode: str | None = None
    # 数据校验模式（如 "no_checks"、"basic_checks"、"all_checks"）
    verification_mode: str | None = None
    # 仓库内的子目录路径
    data_dir: str | None = None
    # 本地构建/预处理数据集时的多进程并发数
    num_proc: int | None = None
    # 透传给 load_dataset() 的额外关键字参数（使用 default_factory 防止可变默认参数共享）
    extra_kwargs: dict[str, Any] = field(default_factory=dict)


class HuggingFaceLoader:
    """Hugging Face 数据获取适配器。

    设计原则：将 `datasets`、`huggingface_hub` 等可选依赖延迟到方法内部导入，
    确保核心数据流水线包在未安装 Hugging Face 依赖的环境下依然可以正常导入和运行。
    """

    def __init__(self, *, resolve_revision: bool = False) -> None:
        """初始化加载器。

        参数:
            resolve_revision: 仅限关键字参数。为 True 时，会在加载后额外调用 Hub API
                              将分支名（如 "main"）解析为精确的 Git Commit SHA，便于实验可复现。
        """
        self.resolve_revision = resolve_revision

    def load(self, config: HuggingFaceLoadConfig) -> DatasetHandle:
        """根据配置加载 Hugging Face 数据集，并封装为统一的 DatasetHandle 返回。"""
        # 1. 延迟导入可选依赖：若未安装 datasets，给出明确的安装命令提示并保留异常链
        try:
            from datasets import load_dataset
        except ImportError as exc:
            raise RuntimeError(
                "Hugging Face support is not installed. Run: "
                "uv pip install -e '.[huggingface]'"
            ) from exc

        # 2. 组装传给 load_dataset() 的参数字典
        kwargs: dict[str, Any] = {
            "path": config.dataset_id,
            "revision": config.revision,
            "streaming": config.streaming,
        }
        optional = {
            "name": config.name,
            "split": config.split,
            "data_files": config.data_files,
            "cache_dir": config.cache_dir,
            "token": config.token,
            "trust_remote_code": config.trust_remote_code,
            "download_mode": config.download_mode,
            "verification_mode": config.verification_mode,
            "data_dir": config.data_dir,
            "num_proc": config.num_proc,
        }
        # 仅透传非 None 的可选参数，避免覆盖 load_dataset() 自身的默认行为
        kwargs.update({key: value for key, value in optional.items() if value is not None})
        # 合并用户自定义扩展参数（优先级最高，可覆盖上面的字段）
        kwargs.update(config.extra_kwargs)

        # 3. 执行实际加载
        loaded = load_dataset(**kwargs)

        # 4. 统一标准化为 {split_name: dataset_obj} 字典结构：
        # - 指定了 split 时，load_dataset 返回单个 Dataset / IterableDataset；
        # - 未指定 split 时，通常返回 DatasetDict / IterableDatasetDict（具有 .items() 方法）；
        # - 兜底情况（既未指定 split 也不是映射类型），统一放入 "default" 键下。
        if config.split is not None:
            splits = {config.split: loaded}
        elif hasattr(loaded, "items"):
            splits = dict(loaded.items())
        else:
            splits = {"default": loaded}

        # 5. 提取数据集元信息（从第一个 split 的 .info 属性中安全读取）
        info = {}
        first = next(iter(splits.values()), None)
        dataset_info = getattr(first, "info", None)
        if dataset_info is not None:
            info = {
                "description": getattr(dataset_info, "description", None),
                "citation": getattr(dataset_info, "citation", None),
                "homepage": getattr(dataset_info, "homepage", None),
                "license": getattr(dataset_info, "license", None),
                # features 为复杂的 Hugging Face Features 对象，转为字符串便于后续 JSON 序列化
                "features": str(getattr(dataset_info, "features", None)),
            }

        # 6. 汇总构建完整的获取元数据，供审计、日志与溯源使用
        metadata = {
            "provider": "huggingface",
            "dataset_id": config.dataset_id,
            "config_name": config.name,
            "requested_revision": config.revision,
            "selected_split": config.split,
            "streaming": config.streaming,
            "downloaded_at": datetime.now(timezone.utc).isoformat(),
            "split_names": list(splits),
            # 统计每个划分的行数（流式数据集不支持 len()，安全记为 None）
            "split_num_rows": {
                split_name: self._safe_len(dataset)
                for split_name, dataset in splits.items()
            },
            "dataset_info": info,
        }

        # 7. 若开启了版本精确解析，则补充记录具体的 Git Commit SHA
        if self.resolve_revision:
            metadata["resolved_revision"] = self._resolve_revision(
                config.dataset_id, config.revision, config.token
            )

        # 8. 返回轻量级 DatasetHandle，对外屏蔽底层 Hugging Face 对象细节
        return DatasetHandle(
            dataset_id=config.dataset_id,
            splits=splits,
            streaming=config.streaming,
            metadata=metadata,
        )

    @staticmethod
    def _safe_len(dataset: Any) -> int | None:
        """安全获取数据集行数：常规 Dataset 返回长度，流式 IterableDataset 捕获异常并返回 None。"""
        try:
            return len(dataset)
        except (TypeError, AttributeError):
            return None

    @staticmethod
    def _resolve_revision(
        dataset_id: str, revision: str, token: str | bool | None
    ) -> str | None:
        """通过 Hugging Face Hub API 将分支/标签名解析为精确的 Commit SHA（用于数据版本锁死与复现）。"""
        try:
            from huggingface_hub import HfApi
            info = HfApi().dataset_info(
                repo_id=dataset_id, revision=revision, token=token
            )
            return getattr(info, "sha", None)
        except Exception:
            # 降级容错：版本解析属于增强功能（例如离线环境或网络波动时可能失败），
            # 不应因此阻断主加载流程，静默返回 None，metadata 中仍保留 requested_revision。
            return None