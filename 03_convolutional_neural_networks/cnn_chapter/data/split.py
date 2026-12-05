from __future__ import annotations

import torch


def stratified_split(records, *, validation_ratio: float, seed: int):
    """Deterministic class-stratified split; returns train and validation indices."""
    if not 0.0 < validation_ratio < 1.0:
        raise ValueError("validation_ratio must be between 0 and 1.")
    by_label: dict[int, list[int]] = {}
    for index, record in enumerate(records):
        label = int(record["payload"]["label"])
        by_label.setdefault(label, []).append(index)
    generator = torch.Generator().manual_seed(seed)
    train_indices, validation_indices = [], []
    for label in sorted(by_label):
        indices = torch.tensor(by_label[label], dtype=torch.long)
        permutation = indices[torch.randperm(len(indices), generator=generator)].tolist()
        validation_count = max(1, round(len(permutation) * validation_ratio))
        if validation_count >= len(permutation):
            raise ValueError(f"Not enough examples for class {label} to create a train split.")
        validation_indices.extend(permutation[:validation_count])
        train_indices.extend(permutation[validation_count:])
    return sorted(train_indices), sorted(validation_indices)
