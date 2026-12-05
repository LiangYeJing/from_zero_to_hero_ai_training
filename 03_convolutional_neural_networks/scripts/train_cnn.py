from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

import torch
from torch.utils.data import DataLoader, Subset

from cnn_chapter.data.chapter01_images import (
    Chapter01ImageDataset, dataset_fingerprint, load_image_records,
)
from cnn_chapter.data.transforms import build_transforms
from cnn_chapter.data.split import stratified_split
from cnn_chapter.models import LeNet, SmallCNN
from cnn_chapter.training.engine import evaluate, fit, set_seed


def main(*, extra_models=None, default_model="small_cnn", default_output="artifacts"):
    # 04 ViT 通过注入模型工厂复用图像训练流程，03 不依赖 04。
    factories = {"lenet": LeNet, "small_cnn": SmallCNN, **(extra_models or {})}
    parser = argparse.ArgumentParser(
        description="Train CNN models using Chapter 01's image DatasetEnvelope and asset store."
    )
    parser.add_argument("--data-dir", default="../01_data_collection/data/processed/processed/cifar10")
    parser.add_argument("--asset-dir", default="../01_data_collection/data/processed/assets")
    parser.add_argument("--dataset", default="cifar10")
    parser.add_argument("--model", choices=list(factories), default=default_model)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--validation-ratio", type=float, default=0.1)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--output", default=default_output)
    args = parser.parse_args()

    if args.epochs < 1 or args.batch_size < 1:
        raise SystemExit("--epochs and --batch-size must be positive.")
    set_seed(args.seed)
    root = Path(args.data_dir)
    asset_root = Path(args.asset_dir)
    train_path, test_path = root / "train.jsonl", root / "test.jsonl"
    for path in (train_path, test_path):
        if not path.is_file():
            raise SystemExit(
                f"Missing {path}. In Chapter 01, preview CIFAR-10 and process "
                "the train and test splits first."
            )

    train_records = load_image_records(train_path)
    test_records = load_image_records(test_path)
    class_ids = sorted({int(r["payload"]["label"]) for r in train_records})
    test_class_ids = sorted({int(r["payload"]["label"]) for r in test_records})
    if class_ids != test_class_ids:
        raise SystemExit(
            f"Train/test class IDs differ: train={class_ids}, test={test_class_ids}"
        )
    num_classes = len(class_ids)
    if class_ids != list(range(num_classes)):
        raise SystemExit(f"Class IDs must be contiguous from 0; got {class_ids}")

    train_indices, validation_indices = stratified_split(
        train_records, validation_ratio=args.validation_ratio, seed=args.seed
    )
    train_dataset_all = Chapter01ImageDataset(
        train_records, asset_root=asset_root,
        transform=build_transforms(training=True),
    )
    validation_dataset_all = Chapter01ImageDataset(
        train_records, asset_root=asset_root,
        transform=build_transforms(training=False),
    )
    test_dataset = Chapter01ImageDataset(
        test_records, asset_root=asset_root,
        transform=build_transforms(training=False),
    )
    train_dataset = Subset(train_dataset_all, train_indices)
    validation_dataset = Subset(validation_dataset_all, validation_indices)

    loader_kwargs = {
        "batch_size": args.batch_size,
        "num_workers": args.num_workers,
        "pin_memory": args.device.startswith("cuda"),
    }
    train_loader = DataLoader(train_dataset, shuffle=True, **loader_kwargs)
    validation_loader = DataLoader(validation_dataset, shuffle=False, **loader_kwargs)
    test_loader = DataLoader(test_dataset, shuffle=False, **loader_kwargs)

    class_names = {}
    for record in train_records:
        label = int(record["payload"]["label"])
        name = record.get("metadata", {}).get("label_name")
        if name is not None:
            class_names[str(label)] = name
    if len(class_names) != num_classes:
        class_names = {str(label): f"class_{label}" for label in class_ids}

    model = factories[args.model](num_classes)
    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ")
    output_dir = Path(args.output) / args.dataset / args.model / run_id
    output_dir.mkdir(parents=True, exist_ok=False)

    fingerprints = {
        "train": dataset_fingerprint(train_path, asset_root),
        "test": dataset_fingerprint(test_path, asset_root),
    }
    config = {
        "dataset": args.dataset,
        "model": args.model,
        "num_classes": num_classes,
        "class_names": class_names,
        "input_channels": 3,
        "image_size": 32,
        "validation_ratio": args.validation_ratio,
        "train_examples": len(train_dataset),
        "validation_examples": len(validation_dataset),
        "test_examples": len(test_dataset),
        "batch_size": args.batch_size,
        "epochs": args.epochs,
        "learning_rate": args.learning_rate,
        "weight_decay": args.weight_decay,
        "seed": args.seed,
        "device": args.device,
        "augmentation": "RandomCrop(32,padding=4)+RandomHorizontalFlip" ,
        "normalization": {
            "mean": [0.4914, 0.4822, 0.4465],
            "std": [0.2470, 0.2435, 0.2616],
        },
        "validation_split": "stratified from Chapter 01 train split",
        "test_policy": "official test split used only after model selection",
    }
    (output_dir / "experiment_config.json").write_text(
        json.dumps(config, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    (output_dir / "data_fingerprint.json").write_text(
        json.dumps(fingerprints, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    history, best_epoch = fit(
        model, train_loader, validation_loader,
        epochs=args.epochs, learning_rate=args.learning_rate,
        weight_decay=args.weight_decay, device=args.device,
        num_classes=num_classes, output_dir=output_dir,
        config=config, seed=args.seed,
    )
    best_state = torch.load(output_dir / "best.pt", map_location=args.device,
                            weights_only=False)
    model.load_state_dict(best_state["model_state"])
    test_metrics = evaluate(
        model, test_loader, device=args.device, num_classes=num_classes
    )
    report = {
        "run_id": run_id,
        "config": config,
        "best_epoch": best_epoch,
        "best_validation_loss": min(row["validation"]["loss"] for row in history),
        "test_metrics": test_metrics,
        "data_fingerprints": fingerprints,
        "checkpoint_policy": "save_every_epoch",
    }
    (output_dir / "training_report.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print("Test metrics:")
    print(json.dumps(test_metrics, indent=2, ensure_ascii=False))
    print(f"Artifacts: {output_dir}")


if __name__ == "__main__":
    main()
