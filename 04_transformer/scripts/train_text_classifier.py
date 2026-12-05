from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from functools import partial
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from transformer_chapter.data.bpe_tokenizer import ByteBPETokenizer
from transformer_chapter.data.chapter01_reader import (
    read_labeled_text,
    read_processed_jsonl,
    sha256_file,
)
from transformer_chapter.data.datasets import (
    TextClassificationDataset,
    collate_classification,
)
from transformer_chapter.data.split import baseline_random_split, stratified_split
from transformer_chapter.models import TransformerEncoderClassifier
from transformer_chapter.training.engine import (
    evaluate_classifier,
    fit_classifier,
    set_seed,
)


CHAPTER_ROOT = Path(__file__).resolve().parents[1]
PROJECT_ROOT = CHAPTER_ROOT.parent


def parse_args():
    parser = argparse.ArgumentParser(
        description="使用第一章 IMDb 数据训练 BPE + Transformer Encoder 情感分类器。"
    )
    parser.add_argument(
        "--train",
        default=str(PROJECT_ROOT / "01_data_collection/data/processed/processed/imdb/train.jsonl"),
    )
    parser.add_argument(
        "--test",
        default=str(PROJECT_ROOT / "01_data_collection/data/processed/processed/imdb/test.jsonl"),
    )
    parser.add_argument("--dataset", default="imdb")
    parser.add_argument("--validation-ratio", type=float, default=0.1)
    parser.add_argument("--validation-split", choices=["baseline_random", "stratified"], default="baseline_random")
    parser.add_argument("--tokenizer-vocab-size", type=int, default=2048)
    parser.add_argument("--tokenizer-min-frequency", type=int, default=2)
    parser.add_argument("--tokenizer-max-training-words", type=int, default=200_000)
    parser.add_argument("--max-length", type=int, default=512)
    parser.add_argument("--d-model", type=int, default=128)
    parser.add_argument("--num-heads", type=int, default=4)
    parser.add_argument("--num-layers", type=int, default=2)
    parser.add_argument("--ffn-dim", type=int, default=512)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--learning-rate", type=float, default=3e-4)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--device",
        default="cuda" if torch.cuda.is_available() else "cpu",
    )
    parser.add_argument("--output", default=str(CHAPTER_ROOT / "artifacts"))
    return parser.parse_args()


def main():
    args = parse_args()
    if args.epochs < 1 or args.batch_size < 1:
        raise SystemExit("--epochs 和 --batch-size 必须大于 0。")
    if args.d_model % args.num_heads != 0:
        raise SystemExit("--d-model 必须能被 --num-heads 整除。")
    if not 0.0 < args.validation_ratio < 1.0:
        raise SystemExit("--validation-ratio 必须位于 (0, 1) 之间。")

    set_seed(args.seed)
    train_path = Path(args.train)
    test_path = Path(args.test)

    # 第一章负责处理数据；本章只读取已经落盘的 DatasetEnvelope。
    train_records = read_processed_jsonl(train_path)
    train_rows_raw = read_labeled_text(train_path)
    test_rows_raw = read_labeled_text(test_path)

    labels = sorted({row[2] for row in train_rows_raw})
    test_labels = {row[2] for row in test_rows_raw}
    if set(labels) != test_labels:
        raise SystemExit(
            f"训练集和测试集标签集合不一致：train={labels}, test={sorted(test_labels)}"
        )
    label_to_id = {label: index for index, label in enumerate(labels)}
    id_to_label = {str(index): label for label, index in label_to_id.items()}

    # Validation 只从官方 Train 内部分层划分；官方 Test 不参与模型选择。
    encoded_labels = [label_to_id[row[2]] for row in train_rows_raw]
    if args.validation_split == "baseline_random":
        # 默认复现第二章的随机切分，确保两章使用相同的 Train/Validation 样本。
        train_indices, validation_indices = baseline_random_split(
            encoded_labels,
            validation_ratio=args.validation_ratio,
            seed=args.seed,
        )
    else:
        train_indices, validation_indices = stratified_split(
            encoded_labels,
            validation_ratio=args.validation_ratio,
            seed=args.seed,
        )
    fit_rows = [
        (train_rows_raw[index][1], label_to_id[train_rows_raw[index][2]])
        for index in train_indices
    ]
    validation_rows = [
        (train_rows_raw[index][1], label_to_id[train_rows_raw[index][2]])
        for index in validation_indices
    ]
    test_rows = [
        (text, label_to_id[label])
        for _, text, label in test_rows_raw
    ]

    print("开始训练 BPE Tokenizer（仅使用训练子集）……")
    tokenizer = ByteBPETokenizer.train(
        (text for text, _ in fit_rows),
        vocab_size=args.tokenizer_vocab_size,
        min_frequency=args.tokenizer_min_frequency,
        max_training_words=args.tokenizer_max_training_words,
        sampling_seed=args.seed,
    )
    print(
        f"Tokenizer 完成：vocab_size={tokenizer.vocab_size}, "
        f"merge_rules={len(tokenizer.merges)}"
    )

    train_dataset = TextClassificationDataset(
        fit_rows, tokenizer, max_length=args.max_length
    )
    validation_dataset = TextClassificationDataset(
        validation_rows, tokenizer, max_length=args.max_length
    )
    test_dataset = TextClassificationDataset(
        test_rows, tokenizer, max_length=args.max_length
    )
    collate_fn = partial(
        collate_classification,
        pad_id=tokenizer.PAD_ID,
    )
    generator = torch.Generator().manual_seed(args.seed)
    loader_options = {
        "batch_size": args.batch_size,
        "num_workers": args.num_workers,
        "collate_fn": collate_fn,
        "pin_memory": str(args.device).startswith("cuda"),
    }
    train_loader = DataLoader(
        train_dataset,
        shuffle=True,
        generator=generator,
        **loader_options,
    )
    validation_loader = DataLoader(
        validation_dataset,
        shuffle=False,
        **loader_options,
    )
    test_loader = DataLoader(
        test_dataset,
        shuffle=False,
        **loader_options,
    )

    # 尽量沿用第一章记录的标签名称；缺失时再退回原始标签值。
    label_names: dict[str, str] = {}
    for record in train_records:
        raw_label = record["payload"].get("label")
        if raw_label is None:
            continue
        key = str(raw_label)
        name = record.get("metadata", {}).get("label_name")
        if name is not None:
            label_names[key] = str(name)
    for label in labels:
        label_names.setdefault(label, label)
    # 第一章保留原始数字标签；这里补充 IMDb 数据集的可读语义。
    if args.dataset.lower() == "imdb":
        label_names.update({"0": "negative", "1": "positive"})

    model = TransformerEncoderClassifier(
        vocab_size=tokenizer.vocab_size,
        num_classes=len(labels),
        pad_id=tokenizer.PAD_ID,
        d_model=args.d_model,
        num_heads=args.num_heads,
        num_layers=args.num_layers,
        ffn_dim=args.ffn_dim,
        max_length=args.max_length,
        dropout=args.dropout,
    )

    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ")
    output_dir = Path(args.output) / args.dataset / "transformer_encoder" / run_id
    output_dir.mkdir(parents=True, exist_ok=False)
    tokenizer.save(output_dir / "tokenizer.json")

    model_config = dict(model.model_config)
    experiment_config = {
        "dataset": args.dataset,
        "task": "sentiment_classification",
        "model": "transformer_encoder",
        "model_config": model_config,
        "tokenizer": {
            "algorithm": "byte_bpe_word_boundary_v1",
            "vocab_size": tokenizer.vocab_size,
            "merge_rules": len(tokenizer.merges),
            "max_training_words": args.tokenizer_max_training_words,
            "sampling_seed": args.seed,
            "fit_on": "official_train_fit_subset_only",
        },
        "label_to_id": label_to_id,
        "id_to_label": id_to_label,
        "label_names": label_names,
        "train_examples": len(train_dataset),
        "validation_examples": len(validation_dataset),
        "test_examples": len(test_dataset),
        "validation_ratio": args.validation_ratio,
        "validation_split": args.validation_split,
        "max_length": args.max_length,
        "batch_size": args.batch_size,
        "epochs": args.epochs,
        "learning_rate": args.learning_rate,
        "weight_decay": args.weight_decay,
        "grad_clip": args.grad_clip,
        "seed": args.seed,
        "device": args.device,
        "test_policy": "official test split is used only after best checkpoint selection",
    }
    data_fingerprint = {
        "train_jsonl_sha256": sha256_file(train_path),
        "test_jsonl_sha256": sha256_file(test_path),
    }
    (output_dir / "experiment_config.json").write_text(
        json.dumps(experiment_config, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    (output_dir / "data_fingerprint.json").write_text(
        json.dumps(data_fingerprint, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    history, best_epoch = fit_classifier(
        model,
        train_loader,
        validation_loader,
        epochs=args.epochs,
        learning_rate=args.learning_rate,
        weight_decay=args.weight_decay,
        device=args.device,
        num_classes=len(labels),
        output_dir=output_dir,
        experiment_config=experiment_config,
        grad_clip=args.grad_clip,
    )

    # 最终 Test 只评估 Validation Loss 最低的 Checkpoint。
    best_checkpoint = torch.load(
        output_dir / "best.pt",
        map_location=args.device,
        weights_only=False,
    )
    model.load_state_dict(best_checkpoint["model_state"])
    test_metrics = evaluate_classifier(
        model,
        test_loader,
        device=args.device,
        num_classes=len(labels),
    )
    report = {
        "run_id": run_id,
        "experiment_config": experiment_config,
        "data_fingerprint": data_fingerprint,
        "best_epoch": best_epoch,
        "best_validation_loss": min(
            row["validation"]["loss"] for row in history
        ),
        "test_metrics": test_metrics,
        "tokenizer_file": "tokenizer.json",
        "checkpoint_policy": "save_every_epoch",
    }
    (output_dir / "training_report.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    print("最终 Test 指标：")
    print(json.dumps(test_metrics, indent=2, ensure_ascii=False))
    print(f"实验产物：{output_dir}")


if __name__ == "__main__":
    main()
