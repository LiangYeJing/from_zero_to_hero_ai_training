from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Iterable


def read_processed_jsonl(
    path: str | Path,
    *,
    expected_modality: str = "text",
) -> list[dict[str, Any]]:
    """读取第一章保存的 DatasetEnvelope，不改变原始 Schema。"""
    source = Path(path)
    if not source.is_file():
        raise FileNotFoundError(
            f"找不到数据文件：{source}。请先在第一章完成对应数据集的处理。"
        )

    records: list[dict[str, Any]] = []
    with source.open("r", encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, start=1):
            if not line.strip():
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(
                    f"JSONL 格式错误：{source}:{line_number}: {exc}"
                ) from exc

            required = {"sample_id", "modality", "payload"}
            if not isinstance(record, dict) or not required.issubset(record):
                raise ValueError(
                    f"不是第一章的 DatasetEnvelope：{source}:{line_number}"
                )
            if record["modality"] != expected_modality:
                raise ValueError(
                    f"模态不匹配：期望 {expected_modality!r}，"
                    f"实际 {record['modality']!r}，位置 {source}:{line_number}"
                )
            if not isinstance(record["payload"], dict):
                raise ValueError(f"payload 必须是对象：{source}:{line_number}")
            records.append(record)

    if not records:
        raise ValueError(f"数据文件没有有效记录：{source}")
    return records


def read_labeled_text(path: str | Path) -> list[tuple[str, str, str]]:
    """读取有监督文本，返回 (sample_id, text, label)。"""
    records = read_processed_jsonl(path)
    rows: list[tuple[str, str, str]] = []

    for record in records:
        payload = record["payload"]
        text = payload.get("text")
        label = payload.get("label")
        if isinstance(text, str) and label is not None:
            rows.append((str(record["sample_id"]), text, str(label)))

    if not rows:
        raise ValueError(f"{path} 中没有同时包含 text 和 label 的有效样本。")
    return rows


def read_unlabeled_text(path: str | Path) -> list[tuple[str, str]]:
    """读取语言模型语料，返回 (sample_id, text)，不要求存在标签。"""
    records = read_processed_jsonl(path)
    rows: list[tuple[str, str]] = []

    for record in records:
        text = record["payload"].get("text")
        if isinstance(text, str) and text.strip():
            rows.append((str(record["sample_id"]), text))

    if not rows:
        raise ValueError(f"{path} 中没有非空文本。")
    return rows


def sha256_file(path: str | Path) -> str:
    """计算输入数据文件指纹，用于追溯实验数据版本。"""
    import hashlib

    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        while chunk := stream.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def labels_to_ids(
    rows: Iterable[tuple[str, str, str]],
) -> tuple[list[tuple[str, int]], dict[str, int]]:
    """将原始标签稳定映射为 CrossEntropyLoss 所需的连续整数 ID。"""
    rows = list(rows)
    labels = sorted({str(row[2]) for row in rows})
    label_to_id = {label: index for index, label in enumerate(labels)}
    converted = [(text, label_to_id[str(label)]) for _, text, label in rows]
    return converted, label_to_id
