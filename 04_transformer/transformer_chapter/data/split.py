from __future__ import annotations

import random
from collections import defaultdict
from typing import Sequence


def stratified_split(
    labels: Sequence[int],
    *,
    validation_ratio: float = 0.1,
    seed: int = 42,
) -> tuple[list[int], list[int]]:
    """按类别分层划分训练/验证索引，避免随机切分造成类别比例偏移。"""
    if not 0.0 < validation_ratio < 1.0:
        raise ValueError("validation_ratio 必须位于 (0, 1) 之间。")

    groups: dict[int, list[int]] = defaultdict(list)
    for index, label in enumerate(labels):
        groups[int(label)].append(index)

    rng = random.Random(seed)
    train_indices: list[int] = []
    validation_indices: list[int] = []

    for label in sorted(groups):
        indices = list(groups[label])
        rng.shuffle(indices)
        if len(indices) < 2:
            raise ValueError(
                f"类别 {label} 只有 {len(indices)} 个样本，无法同时划分训练集和验证集。"
            )
        validation_count = max(1, round(len(indices) * validation_ratio))
        validation_count = min(validation_count, len(indices) - 1)
        validation_indices.extend(indices[:validation_count])
        train_indices.extend(indices[validation_count:])

    rng.shuffle(train_indices)
    rng.shuffle(validation_indices)
    return train_indices, validation_indices



def baseline_random_split(
    labels: Sequence[int],
    *,
    validation_ratio: float = 0.1,
    seed: int = 42,
) -> tuple[list[int], list[int]]:
    """复现第二章的随机切分规则，便于在相同样本划分下比较模型。"""
    if not 0.0 < validation_ratio < 1.0:
        raise ValueError("validation_ratio 必须位于 (0, 1) 之间。")
    if len(labels) < 2:
        raise ValueError("至少需要两个样本才能划分训练集和验证集。")

    indices = list(range(len(labels)))
    random.Random(seed).shuffle(indices)
    validation_count = max(1, int(len(indices) * validation_ratio))
    validation_indices = indices[:validation_count]
    train_indices = indices[validation_count:]
    if not train_indices:
        raise ValueError("训练集为空，请降低 validation_ratio。")
    return train_indices, validation_indices
