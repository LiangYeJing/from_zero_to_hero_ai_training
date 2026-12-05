from __future__ import annotations

from typing import Any, Iterable


def chronological_split(
    records: Iterable[dict[str, Any]], *, train_ratio: float = 0.7,
    validation_ratio: float = 0.1,
) -> dict[str, list[dict[str, Any]]]:
    """Split ordered observations without shuffling or future-to-past leakage."""
    if not 0 < train_ratio < 1:
        raise ValueError("train_ratio must be between 0 and 1")
    if not 0 <= validation_ratio < 1 or train_ratio + validation_ratio >= 1:
        raise ValueError("validation_ratio must be >= 0 and train + validation < 1")
    rows = list(records)
    n = len(rows)
    train_end = int(n * train_ratio)
    validation_end = train_end + int(n * validation_ratio)
    if n >= 3:
        train_end = max(1, min(train_end, n - 2))
        validation_end = max(train_end + 1, min(validation_end, n - 1))
    return {
        "train": rows[:train_end],
        "validation": rows[train_end:validation_end],
        "test": rows[validation_end:],
    }


def fit_standardization(
    train_records: Iterable[dict[str, Any]], *, value_key: str = "values",
) -> dict[str, dict[str, float]]:
    """Fit per-feature mean/std on training observations only (population std)."""
    accum: dict[str, list[float]] = {}
    for record in train_records:
        for name, value in record.get(value_key, {}).items():
            if value is not None:
                number = float(value)
                if number == number and abs(number) != float("inf"):
                    accum.setdefault(name, []).append(number)
    stats: dict[str, dict[str, float]] = {}
    for name, values in accum.items():
        mean = sum(values) / len(values)
        variance = sum((value - mean) ** 2 for value in values) / len(values)
        std = variance ** 0.5
        stats[name] = {"mean": mean, "std": std if std > 0 else 1.0,
                       "count": float(len(values))}
    return stats


def apply_standardization(
    records: Iterable[dict[str, Any]], stats: dict[str, dict[str, float]], *,
    value_key: str = "values",
) -> list[dict[str, Any]]:
    """Apply already-fitted train statistics; never fits on validation/test."""
    output = []
    for record in records:
        copied = dict(record)
        values = dict(record.get(value_key, {}))
        for name, value in values.items():
            if value is not None and name in stats:
                values[name] = (float(value) - stats[name]["mean"]) / stats[name]["std"]
        copied[value_key] = values
        output.append(copied)
    return output
