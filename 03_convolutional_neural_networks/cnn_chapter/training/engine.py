from __future__ import annotations

import copy
import csv
import json
import random
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def classification_metrics(predictions: torch.Tensor, targets: torch.Tensor,
                           num_classes: int) -> dict[str, Any]:
    pred = predictions.argmax(dim=1)
    confusion = torch.zeros((num_classes, num_classes), dtype=torch.int64)
    for truth, guess in zip(targets.view(-1), pred.view(-1)):
        confusion[int(truth), int(guess)] += 1

    tp = confusion.diag().float()
    support = confusion.sum(dim=1).float()
    predicted = confusion.sum(dim=0).float()
    precision = tp / predicted.clamp_min(1)
    recall = tp / support.clamp_min(1)
    f1 = 2 * precision * recall / (precision + recall).clamp_min(1e-12)
    present = support > 0
    return {
        "accuracy": float(tp.sum() / confusion.sum().clamp_min(1)),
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


def run_epoch(model, loader, *, criterion, device, optimizer=None, num_classes=10):
    training = optimizer is not None
    model.train(training)
    # CUDA 同步后计时，统计完整训练/验证循环，而非异步提交时间。
    if str(device).startswith("cuda"):
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)
    start = time.perf_counter()
    total_loss = 0.0
    total_items = 0
    logits_all, labels_all = [], []
    context = torch.enable_grad() if training else torch.no_grad()
    with context:
        for images, labels in loader:
            images = images.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            logits = model(images)
            loss = criterion(logits, labels)
            if training:
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
            batch_size = labels.size(0)
            total_loss += loss.item() * batch_size
            total_items += batch_size
            logits_all.append(logits.detach().cpu())
            labels_all.append(labels.detach().cpu())
    if total_items == 0:
        raise ValueError("DataLoader produced no batches.")
    logits = torch.cat(logits_all)
    labels = torch.cat(labels_all)
    metrics = {"loss": total_loss / total_items}
    metrics.update(classification_metrics(logits, labels, num_classes))
    if str(device).startswith("cuda"):
        torch.cuda.synchronize(device)
        metrics["peak_cuda_memory_mb"] = torch.cuda.max_memory_allocated(device) / 1024**2
    metrics["seconds"] = max(time.perf_counter() - start, 1e-9)
    metrics["samples_per_second"] = total_items / metrics["seconds"]
    return metrics


def _atomic_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    temporary.replace(path)


def _save_checkpoint(path: Path, *, model, optimizer, epoch, train_metrics,
                     validation_metrics, best_validation_loss, config, rng_seed):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save({
        "format_version": 1,
        "epoch": epoch,
        "model_state": model.state_dict(),
        "optimizer_state": optimizer.state_dict(),
        "train_metrics": train_metrics,
        "validation_metrics": validation_metrics,
        "best_validation_loss": best_validation_loss,
        "config": config,
        "seed": rng_seed,
        "rng_state": {
            "python": random.getstate(),
            "numpy": np.random.get_state(),
            "torch": torch.get_rng_state(),
            "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
        },
    }, temporary)
    temporary.replace(path)


def _write_history(output_dir: Path, history: list[dict]) -> None:
    _atomic_json(output_dir / "history.json", history)
    jsonl = output_dir / "history.jsonl"
    temporary = jsonl.with_suffix(".jsonl.tmp")
    with temporary.open("w", encoding="utf-8") as stream:
        for row in history:
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")
    temporary.replace(jsonl)
    flattened = []
    for row in history:
        item = {"epoch": row["epoch"]}
        item.update({f"train_{key}": value for key, value in row["train"].items()
                     if not isinstance(value, (list, dict))})
        item.update({f"validation_{key}": value for key, value in row["validation"].items()
                     if not isinstance(value, (list, dict))})
        flattened.append(item)
    if flattened:
        with (output_dir / "history.csv").open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(flattened[0]))
            writer.writeheader()
            writer.writerows(flattened)


def fit(model, train_loader, validation_loader, *, epochs: int, learning_rate: float,
        weight_decay: float, device: str, num_classes: int, output_dir: str | Path,
        config: dict, seed: int):
    output_dir = Path(output_dir)
    checkpoint_dir = output_dir / "checkpoints"
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    model.to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate,
                                  weight_decay=weight_decay)
    history: list[dict] = []
    best_loss = float("inf")
    best_epoch = None
    best_state = None
    index = {
        "format_version": 1,
        "selection_metric": "validation.loss",
        "selection_direction": "min",
        "epochs": [],
    }

    for epoch in range(1, epochs + 1):
        train_metrics = run_epoch(
            model, train_loader, criterion=criterion, device=device,
            optimizer=optimizer, num_classes=num_classes,
        )
        validation_metrics = run_epoch(
            model, validation_loader, criterion=criterion, device=device,
            num_classes=num_classes,
        )
        improved = validation_metrics["loss"] < best_loss
        if improved:
            best_loss = validation_metrics["loss"]
            best_epoch = epoch
            best_state = copy.deepcopy(model.state_dict())

        row = {"epoch": epoch, "train": train_metrics, "validation": validation_metrics}
        history.append(row)
        epoch_path = checkpoint_dir / f"epoch_{epoch:04d}.pt"
        _save_checkpoint(
            epoch_path, model=model, optimizer=optimizer, epoch=epoch,
            train_metrics=train_metrics, validation_metrics=validation_metrics,
            best_validation_loss=best_loss, config=config, rng_seed=seed,
        )
        _save_checkpoint(
            checkpoint_dir / "latest.pt", model=model, optimizer=optimizer,
            epoch=epoch, train_metrics=train_metrics, validation_metrics=validation_metrics,
            best_validation_loss=best_loss, config=config, rng_seed=seed,
        )
        if improved:
            _save_checkpoint(
                output_dir / "best.pt", model=model, optimizer=optimizer, epoch=epoch,
                train_metrics=train_metrics, validation_metrics=validation_metrics,
                best_validation_loss=best_loss, config=config, rng_seed=seed,
            )
        index["epochs"].append({
            "epoch": epoch,
            "checkpoint": str(epoch_path.relative_to(output_dir)),
            "train": {k: v for k, v in train_metrics.items()
                      if k not in ("per_class", "confusion_matrix")},
            "validation": {k: v for k, v in validation_metrics.items()
                           if k not in ("per_class", "confusion_matrix")},
            "is_best": improved,
        })
        _write_history(output_dir, history)
        _atomic_json(output_dir / "checkpoint_index.json", index)
        print(
            f"epoch {epoch:03d}/{epochs} "
            f"train_loss={train_metrics['loss']:.5f} "
            f"train_acc={train_metrics['accuracy']:.4f} "
            f"val_loss={validation_metrics['loss']:.5f} "
            f"val_acc={validation_metrics['accuracy']:.4f} "
            f"{'[BEST]' if improved else ''}"
        )

    if best_state is not None:
        model.load_state_dict(best_state)
    return history, best_epoch


def evaluate(model, loader, *, device: str, num_classes: int):
    model.to(device)
    return run_epoch(
        model, loader, criterion=nn.CrossEntropyLoss(), device=device,
        num_classes=num_classes,
    )
