'''
Name       : Liangyejing
Email      : liangyejing@hnu.edu.cn
Date       : 2026-12-05
Description: 本地数据集句柄与加载器（LocalDatasetHandle、LocalDatasetLoader、LocalImageFolderLoader），支持常见表格/文本格式及图像目录结构
'''
# 启用 PEP 563 延迟求值类型注解，支持联合类型（str | Path、int | None）等现代语法
from __future__ import annotations

import csv
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterator, Mapping


@dataclass
class LocalDatasetHandle:
    """面向本地小规模文件的轻量级数据集视图（隐式实现 DatasetHandlePort 协议，兼容 DatasetPreview）。

    支持格式：CSV、JSONL/NDJSON、JSON（数组或 {"data": [...]}）以及 Parquet（需安装 pandas 与 parquet 引擎）。
    划分规则：名为 train.*、test.*、validation.* 等的文件自动映射为对应 split；单文件默认映射为 `data` split。
    """

    # 数据集唯一标识
    dataset_id: str
    # 划分名称到内存样本列表的映射（与 HuggingFace 版本不同，此处已将样本加载为 list[dict]）
    splits: Mapping[str, list[dict[str, Any]]]
    # 数据集级元数据（来源路径、各划分对应文件及行数等）
    metadata: dict[str, Any] = field(default_factory=dict)
    # 标记是否为流式读取；本地加载器一次性读入内存，故固定默认为 False
    streaming: bool = False

    def split_names(self) -> list[str]:
        """返回当前数据集包含的所有划分名称列表。"""
        return list(self.splits)

    def get_split(self, name: str) -> list[dict[str, Any]]:
        """按名称获取指定划分的样本列表；若不存在则抛出带可用列表提示的 KeyError。"""
        try:
            return self.splits[name]
        except KeyError as exc:
            raise KeyError(f"Split '{name}' not available. Available: {self.split_names()}") from exc

    def iter_split(self, name: str, *, limit: int | None = None) -> Iterator[dict[str, Any]]:
        """迭代指定划分的样本，每条返回浅拷贝后的新字典（防止下游意外修改内存中的原始行）。

        参数:
            name: 划分名称。
            limit: 仅限关键字参数，限制最多返回的样本数；通过切片 rows[:limit] 实现，天然兼容 limit=0。
        """
        rows = self.get_split(name)
        yield from (dict(row) for row in (rows if limit is None else rows[:limit]))

    def split_num_rows(self, name: str) -> int:
        """返回指定划分的精确样本行数（全量在内存中，必然为 int）。"""
        return len(self.get_split(name))


class LocalDatasetLoader:
    """本地结构化/文本数据集加载器：支持从单个文件或包含多个划分文件的目录中加载数据。"""

    # 支持的文件扩展名集合（统一小写匹配）
    SUPPORTED_SUFFIXES = {".csv", ".jsonl", ".ndjson", ".json", ".parquet"}

    def load(self, path: str | Path, *, dataset_id: str | None = None) -> LocalDatasetHandle:
        """加载本地文件或目录，返回封装好的 LocalDatasetHandle。

        参数:
            path: 本地文件或目录路径（支持 '~' 与相对路径）。
            dataset_id: 可选的自定义数据集 ID；未指定时默认取路径名（source.stem）。
        """
        # 规范化为绝对路径并检查是否存在
        source = Path(path).expanduser().resolve()
        if not source.exists():
            raise FileNotFoundError(source)

        # 若传入单文件则只读该文件；若传入目录则扫描其直接子文件中所有受支持的格式（按文件名排序保证确定性）
        files = [source] if source.is_file() else sorted(
            item for item in source.iterdir()
            if item.is_file() and item.suffix.lower() in self.SUPPORTED_SUFFIXES
        )
        if not files:
            raise ValueError(f"No supported dataset files found in {source}")

        splits: dict[str, list[dict[str, Any]]] = {}
        file_metadata: dict[str, str] = {}

        for file in files:
            suffix = file.suffix.lower()
            # 智能推断 split 名称：
            # 1. 文件名属于常见标准划分名（train/test/validation/valid/dev/unsupervised）时直接使用；
            # 2. 否则若只有单个文件，统一命名为 "data"；
            # 3. 多文件且非标准名时，直接使用各自的文件名（stem）。
            split = file.stem if file.stem.lower() in {
                "train", "test", "validation", "valid", "dev", "unsupervised"
            } else ("data" if len(files) == 1 else file.stem)

            rows = self._read(file, suffix)
            splits[split] = rows
            file_metadata[split] = str(file)

        return LocalDatasetHandle(
            dataset_id=dataset_id or source.stem,
            splits=splits,
            metadata={
                "provider": "local",
                "source_path": str(source),
                "files_by_split": file_metadata,
                "split_num_rows": {name: len(rows) for name, rows in splits.items()},
            },
        )

    @staticmethod
    def _read(path: Path, suffix: str) -> list[dict[str, Any]]:
        """按文件扩展名分发读取逻辑，统一返回 list[dict[str, Any]]。"""
        # 1. CSV：使用 utf-8-sig 自动去除 Windows Excel 导出的 UTF-8 BOM 头
        if suffix == ".csv":
            with path.open("r", encoding="utf-8-sig", newline="") as stream:
                return [dict(row) for row in csv.DictReader(stream)]

        # 2. JSONL / NDJSON：按行解析，自动跳过空行
        if suffix in {".jsonl", ".ndjson"}:
            with path.open("r", encoding="utf-8") as stream:
                return [json.loads(line) for line in stream if line.strip()]

        # 3. JSON：兼容顶层为数组 `[...]` 或外层包裹 `{"data": [...]}` 的常见格式
        if suffix == ".json":
            value = json.loads(path.read_text(encoding="utf-8"))
            if isinstance(value, dict) and isinstance(value.get("data"), list):
                value = value["data"]
            if not isinstance(value, list):
                raise ValueError(f"JSON dataset must be an array or contain a 'data' array: {path}")
            # 若数组元素本身是字典则转为 dict，若为标量/列表等非映射类型则自动包装为 {"value": row}
            return [dict(row) if isinstance(row, Mapping) else {"value": row} for row in value]

        # 4. Parquet：延迟导入 pandas，避免核心包强依赖重型数据分析库
        if suffix == ".parquet":
            try:
                import pandas as pd
            except ImportError as exc:
                raise RuntimeError("Reading Parquet requires the 'storage' or 'all' extra.") from exc
            return pd.read_parquet(path).to_dict(orient="records")

        raise ValueError(f"Unsupported dataset format: {suffix}")


class LocalImageFolderLoader:
    """本地图像分类目录加载器：读取标准目录结构 `root/{train,test}/class_name/image.ext`。"""

    # 支持的图像扩展名集合
    IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

    def load(self, path: str | Path, *, dataset_id: str | None = None) -> LocalDatasetHandle:
        """扫描图像目录并解码图像，生成带类别标签与损坏证据的 LocalDatasetHandle。"""
        # 延迟导入 Pillow，未安装时给出明确安装提示
        try:
            from PIL import Image
        except ImportError as exc:
            raise RuntimeError("Image-folder loading requires Pillow. Install `.[storage]`.") from exc

        root = Path(path).expanduser().resolve()
        if not root.is_dir():
            raise NotADirectoryError(root)

        # 获取一级子目录作为 split 目录；若根目录无子目录则回退为根目录本身
        split_dirs = [p for p in sorted(root.iterdir()) if p.is_dir()]
        if not split_dirs:
            split_dirs = [root]

        # 跨所有 split 收集并去重排序全部类别名，确保 train/test 使用完全一致的 label_to_id 映射
        class_names = sorted({
            class_dir.name
            for split_dir in split_dirs
            for class_dir in split_dir.iterdir() if class_dir.is_dir()
        })
        if not class_names:
            raise ValueError("Expected class subdirectories containing images.")

        # 构建“类别名称 -> 连续整数 ID”的确定性映射
        label_to_id = {name: index for index, name in enumerate(class_names)}
        splits: dict[str, list[dict[str, Any]]] = {}
        files_by_split: dict[str, str] = {}

        for split_dir in split_dirs:
            rows = []
            # 遍历当前 split 下的每个类别子目录
            for class_dir in sorted(p for p in split_dir.iterdir() if p.is_dir()):
                # 递归扫描类别目录下的所有文件（rglob("*") 支持嵌套子目录）
                for image_path in sorted(class_dir.rglob("*")):
                    if image_path.is_file() and image_path.suffix.lower() in self.IMAGE_SUFFIXES:
                        try:
                            with Image.open(image_path) as image:
                                # 强制立即解码像素数据并复制一份独立图像对象，
                                # 这样退出 with 块关闭文件句柄后，decoded 仍可安全使用且不泄露文件描述符
                                image.load()
                                decoded = image.copy()
                        except Exception:
                            # 容错设计：不直接中断加载，而是将损坏文件的路径与 _decode_error 标记保留下来，
                            # 供后续原始数据检查/校验阶段（Validation）统计和过滤
                            rows.append({
                                "image_path": str(image_path),
                                "label": label_to_id[class_dir.name],
                                "_decode_error": True,
                            })
                            continue

                        rows.append({
                            "image": decoded,
                            "image_path": str(image_path),
                            "label": label_to_id[class_dir.name],
                        })

            split_name = split_dir.name if split_dir != root else "data"
            splits[split_name] = rows
            files_by_split[split_name] = str(split_dir)

        return LocalDatasetHandle(
            dataset_id=dataset_id or root.name,
            splits=splits,
            metadata={
                "provider": "local_image_folder",
                "source_path": str(root),
                "class_names": class_names,
                "label_to_id": label_to_id,
                "files_by_split": files_by_split,
                "split_num_rows": {name: len(rows) for name, rows in splits.items()},
            },
        )