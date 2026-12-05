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


def set_seed(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def run_epoch(model, loader, *, criterion, device, optimizer=None, task="regression"):
    training = optimizer is not None
    model.train(training)
    # CUDA 同步后计时，统计完整训练/验证循环，而非异步提交时间。
    if str(device).startswith("cuda"):
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)
    start = time.perf_counter()
    total_loss = 0.0
    total_items = 0
    predictions, targets = [], []
    context = torch.enable_grad() if training else torch.no_grad()
    with context:
        for batch in loader:
            if task == "classification":
                inputs, lengths, labels = batch
                inputs, lengths, labels = inputs.to(device), lengths.to(device), labels.to(device)
                outputs = model(inputs, lengths)
                loss = criterion(outputs, labels)
                target = labels
            else:
                inputs, target = batch
                inputs, target = inputs.to(device), target.to(device)
                outputs = model(inputs)
                loss = criterion(outputs, target)
            if training:
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
            count = target.size(0)
            total_loss += loss.item() * count
            total_items += count
            predictions.append(outputs.detach().cpu())
            targets.append(target.detach().cpu())
    if total_items == 0:
        raise ValueError("DataLoader produced no batches.")
    pred = torch.cat(predictions)
    truth = torch.cat(targets)
    metrics = {"loss": total_loss / total_items}
    if task == "classification":
        metrics["accuracy"] = (pred.argmax(dim=-1) == truth).float().mean().item()
    else:
        metrics["mae"] = torch.mean(torch.abs(pred - truth)).item()
        metrics["rmse"] = torch.sqrt(torch.mean((pred - truth) ** 2)).item()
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


def _save_checkpoint(path: Path, *, model, optimizer, epoch: int,
                     train_metrics: dict, validation_metrics: dict,
                     best_validation_loss: float, task: str) -> None:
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
        "task": task,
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
        item.update({f"train_{key}": value for key, value in row["train"].items()})
        item.update({f"validation_{key}": value for key, value in row["validation"].items()})
        flattened.append(item)
    if flattened:
        csv_path = output_dir / "history.csv"
        with csv_path.open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(flattened[0]))
            writer.writeheader()
            writer.writerows(flattened)


def fit(model, train_loader, validation_loader, *, epochs: int, learning_rate: float,
        device: str = "cpu", task: str = "regression",
        checkpoint: str | Path | None = None):
    """
    Train and persist every epoch.

    `checkpoint` remains backward-compatible as the path to best.pt. For each run,
    sibling files are written to:
      checkpoints/epoch_XXXX.pt, checkpoints/latest.pt,
      history.json, history.jsonl, history.csv, checkpoint_index.json.
    """
    model.to(device)
    criterion = nn.CrossEntropyLoss() if task == "classification" else nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)

    best_path = Path(checkpoint) if checkpoint else None
    output_dir = best_path.parent if best_path else Path("artifacts/default_run")
    checkpoint_dir = output_dir / "checkpoints"
    checkpoint_dir.mkdir(parents=True, exist_ok=True)

    history: list[dict] = []
    best_loss = float("inf")
    best_state = None
    checkpoint_index = {
        "format_version": 1,
        "task": task,
        "epochs": [],
        "selection_metric": "validation.loss",
        "selection_direction": "min",
    }

    for epoch in range(1, epochs + 1):
        train_metrics = run_epoch(
            model, train_loader, criterion=criterion, device=device,
            optimizer=optimizer, task=task,
        )
        val_metrics = run_epoch(
            model, validation_loader, criterion=criterion, device=device, task=task,
        )
        row = {"epoch": epoch, "train": train_metrics, "validation": val_metrics}
        history.append(row)

        improved = val_metrics["loss"] < best_loss
        if improved:
            best_loss = val_metrics["loss"]
            best_state = copy.deepcopy(model.state_dict())

        epoch_path = checkpoint_dir / f"epoch_{epoch:04d}.pt"
        _save_checkpoint(
            epoch_path, model=model, optimizer=optimizer, epoch=epoch,
            train_metrics=train_metrics, validation_metrics=val_metrics,
            best_validation_loss=best_loss, task=task,
        )
        _save_checkpoint(
            checkpoint_dir / "latest.pt", model=model, optimizer=optimizer,
            epoch=epoch, train_metrics=train_metrics, validation_metrics=val_metrics,
            best_validation_loss=best_loss, task=task,
        )
        if improved and best_path:
            _save_checkpoint(
                best_path, model=model, optimizer=optimizer, epoch=epoch,
                train_metrics=train_metrics, validation_metrics=val_metrics,
                best_validation_loss=best_loss, task=task,
            )

        checkpoint_index["epochs"].append({
            "epoch": epoch,
            "checkpoint": str(epoch_path.relative_to(output_dir)),
            "train": train_metrics,
            "validation": val_metrics,
            "is_best": improved,
        })
        _write_history(output_dir, history)
        _atomic_json(output_dir / "checkpoint_index.json", checkpoint_index)

        print(
            f"epoch {epoch:03d}/{epochs} "
            f"train_loss={train_metrics['loss']:.6f} "
            f"val_loss={val_metrics['loss']:.6f} "
            f"{'[BEST]' if improved else ''}"
        )

    if best_state is not None:
        model.load_state_dict(best_state)
    return history


def evaluate(model, loader, *, device="cpu", task="regression"):
    criterion = nn.CrossEntropyLoss() if task == "classification" else nn.MSELoss()
    model.to(device)
    return run_epoch(model, loader, criterion=criterion, device=device, task=task)
