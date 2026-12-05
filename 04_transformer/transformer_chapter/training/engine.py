from __future__ import annotations

import csv
import json
import math
import random
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn


def set_seed(seed: int) -> None:
    """固定 Python、NumPy 和 PyTorch 随机种子。"""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _atomic_json(path: Path, payload: Any) -> None:
    """先写临时文件，再原子替换，避免中断时留下半份 JSON。"""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    temporary.replace(path)


def _write_history(output_dir: Path, history: list[dict[str, Any]]) -> None:
    """同时保存完整 JSON、逐行 JSONL 和便于绘图的标量 CSV。"""
    _atomic_json(output_dir / "history.json", history)

    jsonl_path = output_dir / "history.jsonl"
    temporary = jsonl_path.with_suffix(".jsonl.tmp")
    with temporary.open("w", encoding="utf-8") as stream:
        for row in history:
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")
    temporary.replace(jsonl_path)

    flattened: list[dict[str, Any]] = []
    for row in history:
        item: dict[str, Any] = {"epoch": row["epoch"]}
        for split in ("train", "validation"):
            for key, value in row[split].items():
                if isinstance(value, (int, float, str, bool)):
                    item[f"{split}_{key}"] = value
        flattened.append(item)

    if flattened:
        csv_path = output_dir / "history.csv"
        with csv_path.open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(flattened[0]))
            writer.writeheader()
            writer.writerows(flattened)


def _rng_state() -> dict[str, Any]:
    """保存随机数状态，为后续断点续训预留完整信息。"""
    return {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch": torch.get_rng_state(),
        "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
    }


def _save_checkpoint(
    path: Path,
    *,
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler: torch.optim.lr_scheduler.LRScheduler,
    epoch: int,
    train_metrics: dict[str, Any],
    validation_metrics: dict[str, Any],
    best_validation_loss: float,
    experiment_config: dict[str, Any],
) -> None:
    """保存模型、优化器、调度器、指标、配置和随机数状态。"""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(
        {
            "format_version": 1,
            "epoch": epoch,
            "model_state": model.state_dict(),
            "optimizer_state": optimizer.state_dict(),
            "scheduler_state": scheduler.state_dict(),
            "model_config": getattr(model, "model_config", {}),
            "experiment_config": experiment_config,
            "train_metrics": train_metrics,
            "validation_metrics": validation_metrics,
            "best_validation_loss": best_validation_loss,
            "rng_state": _rng_state(),
        },
        temporary,
    )
    temporary.replace(path)


def _classification_metrics(
    logits: torch.Tensor,
    targets: torch.Tensor,
    num_classes: int,
) -> dict[str, Any]:
    """根据完整评估集计算 Accuracy、Macro-F1 和混淆矩阵。"""
    predictions = logits.argmax(dim=-1)
    confusion = torch.zeros((num_classes, num_classes), dtype=torch.int64)

    for truth, guess in zip(targets.view(-1), predictions.view(-1)):
        confusion[int(truth), int(guess)] += 1

    true_positive = confusion.diag().float()
    support = confusion.sum(dim=1).float()
    predicted_count = confusion.sum(dim=0).float()

    precision = true_positive / predicted_count.clamp_min(1)
    recall = true_positive / support.clamp_min(1)
    f1 = 2 * precision * recall / (precision + recall).clamp_min(1e-12)
    present = support > 0

    return {
        "accuracy": float(true_positive.sum() / confusion.sum().clamp_min(1)),
        "macro_precision": float(precision[present].mean()) if present.any() else 0.0,
        "macro_recall": float(recall[present].mean()) if present.any() else 0.0,
        "macro_f1": float(f1[present].mean()) if present.any() else 0.0,
        "per_class": [
            {
                "class_id": index,
                "support": int(support[index]),
                "precision": float(precision[index]),
                "recall": float(recall[index]),
                "f1": float(f1[index]),
            }
            for index in range(num_classes)
        ],
        "confusion_matrix": confusion.tolist(),
    }


def _start_epoch_meter(device: str) -> None:
    if str(device).startswith("cuda") and torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()


def _epoch_resource_metrics(
    *,
    start_time: float,
    item_count: int,
    device: str,
    item_name: str,
) -> dict[str, float]:
    # CUDA Kernel 默认异步执行；计时前同步，才能得到实际 Epoch 耗时。
    if str(device).startswith("cuda") and torch.cuda.is_available():
        torch.cuda.synchronize()
    elapsed = max(time.perf_counter() - start_time, 1e-9)
    result = {
        "seconds": elapsed,
        f"{item_name}_per_second": item_count / elapsed,
    }
    if str(device).startswith("cuda") and torch.cuda.is_available():
        result["peak_cuda_memory_mb"] = (
            torch.cuda.max_memory_allocated() / (1024 ** 2)
        )
    else:
        result["peak_cuda_memory_mb"] = 0.0
    return result


def _run_classifier_epoch(
    model: nn.Module,
    loader,
    *,
    device: str,
    num_classes: int,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer | None = None,
    grad_clip: float = 1.0,
) -> dict[str, Any]:
    training = optimizer is not None
    model.train(training)
    _start_epoch_meter(device)
    start_time = time.perf_counter()

    total_loss = 0.0
    total_samples = 0
    all_logits: list[torch.Tensor] = []
    all_labels: list[torch.Tensor] = []

    context = torch.enable_grad() if training else torch.no_grad()
    with context:
        for input_ids, labels, _lengths in loader:
            input_ids = input_ids.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)

            logits = model(input_ids)
            loss = criterion(logits, labels)

            if training:
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                if grad_clip > 0:
                    nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
                optimizer.step()

            batch_size = labels.size(0)
            total_loss += float(loss.item()) * batch_size
            total_samples += batch_size
            all_logits.append(logits.detach().cpu())
            all_labels.append(labels.detach().cpu())

    if total_samples == 0:
        raise ValueError("DataLoader 没有产生任何 Batch。")

    logits = torch.cat(all_logits)
    labels = torch.cat(all_labels)
    metrics = {"loss": total_loss / total_samples}
    metrics.update(_classification_metrics(logits, labels, num_classes))
    metrics.update(
        _epoch_resource_metrics(
            start_time=start_time,
            item_count=total_samples,
            device=device,
            item_name="samples",
        )
    )
    return metrics


def fit_classifier(
    model: nn.Module,
    train_loader,
    validation_loader,
    *,
    epochs: int,
    learning_rate: float,
    weight_decay: float,
    device: str,
    num_classes: int,
    output_dir: str | Path,
    experiment_config: dict[str, Any],
    grad_clip: float = 1.0,
) -> tuple[list[dict[str, Any]], int]:
    """训练 Encoder 分类器，每个 Epoch 都保存独立 Checkpoint。"""
    if epochs < 1:
        raise ValueError("epochs 必须大于 0。")

    output_dir = Path(output_dir)
    checkpoint_dir = output_dir / "checkpoints"
    checkpoint_dir.mkdir(parents=True, exist_ok=True)

    model.to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=learning_rate,
        weight_decay=weight_decay,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=epochs,
    )

    history: list[dict[str, Any]] = []
    best_loss = float("inf")
    best_epoch = 0
    checkpoint_index = {
        "format_version": 1,
        "task": "text_classification",
        "selection_metric": "validation.loss",
        "selection_direction": "min",
        "epochs": [],
    }

    for epoch in range(1, epochs + 1):
        train_metrics = _run_classifier_epoch(
            model,
            train_loader,
            device=device,
            num_classes=num_classes,
            criterion=criterion,
            optimizer=optimizer,
            grad_clip=grad_clip,
        )
        validation_metrics = _run_classifier_epoch(
            model,
            validation_loader,
            device=device,
            num_classes=num_classes,
            criterion=criterion,
        )

        current_lr = optimizer.param_groups[0]["lr"]
        scheduler.step()
        improved = validation_metrics["loss"] < best_loss
        if improved:
            best_loss = validation_metrics["loss"]
            best_epoch = epoch

        row = {
            "epoch": epoch,
            "learning_rate": current_lr,
            "train": train_metrics,
            "validation": validation_metrics,
        }
        history.append(row)

        epoch_path = checkpoint_dir / f"epoch_{epoch:04d}.pt"
        _save_checkpoint(
            epoch_path,
            model=model,
            optimizer=optimizer,
            scheduler=scheduler,
            epoch=epoch,
            train_metrics=train_metrics,
            validation_metrics=validation_metrics,
            best_validation_loss=best_loss,
            experiment_config=experiment_config,
        )
        _save_checkpoint(
            checkpoint_dir / "latest.pt",
            model=model,
            optimizer=optimizer,
            scheduler=scheduler,
            epoch=epoch,
            train_metrics=train_metrics,
            validation_metrics=validation_metrics,
            best_validation_loss=best_loss,
            experiment_config=experiment_config,
        )
        if improved:
            _save_checkpoint(
                output_dir / "best.pt",
                model=model,
                optimizer=optimizer,
                scheduler=scheduler,
                epoch=epoch,
                train_metrics=train_metrics,
                validation_metrics=validation_metrics,
                best_validation_loss=best_loss,
                experiment_config=experiment_config,
            )

        checkpoint_index["epochs"].append(
            {
                "epoch": epoch,
                "checkpoint": str(epoch_path.relative_to(output_dir)),
                "train": {
                    key: value for key, value in train_metrics.items()
                    if not isinstance(value, (dict, list))
                },
                "validation": {
                    key: value for key, value in validation_metrics.items()
                    if not isinstance(value, (dict, list))
                },
                "is_best": improved,
            }
        )
        _write_history(output_dir, history)
        _atomic_json(output_dir / "checkpoint_index.json", checkpoint_index)

        print(
            f"Epoch {epoch:03d}/{epochs} | "
            f"train_loss={train_metrics['loss']:.5f} "
            f"train_acc={train_metrics['accuracy']:.4f} | "
            f"val_loss={validation_metrics['loss']:.5f} "
            f"val_acc={validation_metrics['accuracy']:.4f} | "
            f"{'[BEST]' if improved else ''}"
        )

    return history, best_epoch


@torch.no_grad()
def evaluate_classifier(
    model: nn.Module,
    loader,
    *,
    device: str,
    num_classes: int,
) -> dict[str, Any]:
    model.to(device)
    return _run_classifier_epoch(
        model,
        loader,
        device=device,
        num_classes=num_classes,
        criterion=nn.CrossEntropyLoss(),
    )


def _run_language_model_epoch(
    model: nn.Module,
    loader,
    *,
    device: str,
    optimizer: torch.optim.Optimizer | None = None,
    grad_clip: float = 1.0,
) -> dict[str, Any]:
    training = optimizer is not None
    model.train(training)
    _start_epoch_meter(device)
    start_time = time.perf_counter()

    total_loss = 0.0
    total_tokens = 0
    total_correct = 0
    criterion = nn.CrossEntropyLoss(reduction="sum")
    context = torch.enable_grad() if training else torch.no_grad()

    with context:
        for input_ids, targets in loader:
            input_ids = input_ids.to(device, non_blocking=True)
            targets = targets.to(device, non_blocking=True)

            logits = model(input_ids)
            loss_sum = criterion(
                logits.reshape(-1, logits.size(-1)),
                targets.reshape(-1),
            )
            token_count = targets.numel()
            loss = loss_sum / token_count

            if training:
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                if grad_clip > 0:
                    nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
                optimizer.step()

            total_loss += float(loss_sum.item())
            total_tokens += token_count
            total_correct += int(
                (logits.argmax(dim=-1) == targets).sum().item()
            )

    if total_tokens == 0:
        raise ValueError("语言模型 DataLoader 没有产生有效 Token。")

    mean_loss = total_loss / total_tokens
    metrics = {
        "loss": mean_loss,
        "perplexity": math.exp(min(mean_loss, 20.0)),
        "token_accuracy": total_correct / total_tokens,
        "tokens": total_tokens,
    }
    metrics.update(
        _epoch_resource_metrics(
            start_time=start_time,
            item_count=total_tokens,
            device=device,
            item_name="tokens",
        )
    )
    return metrics


def fit_language_model(
    model: nn.Module,
    train_loader,
    validation_loader,
    *,
    epochs: int,
    learning_rate: float,
    weight_decay: float,
    device: str,
    output_dir: str | Path,
    experiment_config: dict[str, Any],
    grad_clip: float = 1.0,
) -> tuple[list[dict[str, Any]], int]:
    """训练 Decoder-only GPT，目标是预测序列中的下一个 Token。"""
    if epochs < 1:
        raise ValueError("epochs 必须大于 0。")

    output_dir = Path(output_dir)
    checkpoint_dir = output_dir / "checkpoints"
    checkpoint_dir.mkdir(parents=True, exist_ok=True)

    model.to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=learning_rate,
        weight_decay=weight_decay,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=epochs,
    )

    history: list[dict[str, Any]] = []
    best_loss = float("inf")
    best_epoch = 0
    checkpoint_index = {
        "format_version": 1,
        "task": "causal_language_modeling",
        "selection_metric": "validation.loss",
        "selection_direction": "min",
        "epochs": [],
    }

    for epoch in range(1, epochs + 1):
        train_metrics = _run_language_model_epoch(
            model,
            train_loader,
            device=device,
            optimizer=optimizer,
            grad_clip=grad_clip,
        )
        validation_metrics = _run_language_model_epoch(
            model,
            validation_loader,
            device=device,
        )

        current_lr = optimizer.param_groups[0]["lr"]
        scheduler.step()
        improved = validation_metrics["loss"] < best_loss
        if improved:
            best_loss = validation_metrics["loss"]
            best_epoch = epoch

        row = {
            "epoch": epoch,
            "learning_rate": current_lr,
            "train": train_metrics,
            "validation": validation_metrics,
        }
        history.append(row)

        epoch_path = checkpoint_dir / f"epoch_{epoch:04d}.pt"
        _save_checkpoint(
            epoch_path,
            model=model,
            optimizer=optimizer,
            scheduler=scheduler,
            epoch=epoch,
            train_metrics=train_metrics,
            validation_metrics=validation_metrics,
            best_validation_loss=best_loss,
            experiment_config=experiment_config,
        )
        _save_checkpoint(
            checkpoint_dir / "latest.pt",
            model=model,
            optimizer=optimizer,
            scheduler=scheduler,
            epoch=epoch,
            train_metrics=train_metrics,
            validation_metrics=validation_metrics,
            best_validation_loss=best_loss,
            experiment_config=experiment_config,
        )
        if improved:
            _save_checkpoint(
                output_dir / "best.pt",
                model=model,
                optimizer=optimizer,
                scheduler=scheduler,
                epoch=epoch,
                train_metrics=train_metrics,
                validation_metrics=validation_metrics,
                best_validation_loss=best_loss,
                experiment_config=experiment_config,
            )

        checkpoint_index["epochs"].append(
            {
                "epoch": epoch,
                "checkpoint": str(epoch_path.relative_to(output_dir)),
                "train": {
                    key: value for key, value in train_metrics.items()
                    if not isinstance(value, (dict, list))
                },
                "validation": {
                    key: value for key, value in validation_metrics.items()
                    if not isinstance(value, (dict, list))
                },
                "is_best": improved,
            }
        )
        _write_history(output_dir, history)
        _atomic_json(output_dir / "checkpoint_index.json", checkpoint_index)

        print(
            f"Epoch {epoch:03d}/{epochs} | "
            f"train_loss={train_metrics['loss']:.5f} "
            f"train_ppl={train_metrics['perplexity']:.2f} | "
            f"val_loss={validation_metrics['loss']:.5f} "
            f"val_ppl={validation_metrics['perplexity']:.2f} | "
            f"{'[BEST]' if improved else ''}"
        )

    return history, best_epoch


@torch.no_grad()
def evaluate_language_model(
    model: nn.Module,
    loader,
    *,
    device: str,
) -> dict[str, Any]:
    model.to(device)
    return _run_language_model_epoch(model, loader, device=device)
