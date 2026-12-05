from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from transformer_chapter.data.bpe_tokenizer import ByteBPETokenizer
from transformer_chapter.data.chapter01_reader import (
    read_unlabeled_text,
    sha256_file,
)
from transformer_chapter.data.datasets import CausalLanguageModelingDataset
from transformer_chapter.models import GPTLanguageModel
from transformer_chapter.training.engine import (
    evaluate_language_model,
    fit_language_model,
    set_seed,
)


CHAPTER_ROOT = Path(__file__).resolve().parents[1]
PROJECT_ROOT = CHAPTER_ROOT.parent


def parse_args():
    parser = argparse.ArgumentParser(
        description="使用第一章 WikiText-2 语料训练 Decoder-only GPT。"
    )
    parser.add_argument(
        "--data-dir",
        default=str(PROJECT_ROOT / "01_data_collection/data/processed/processed/wikitext2"),
    )
    parser.add_argument("--dataset", default="wikitext2")
    parser.add_argument("--extra-train", action="append", default=[], help="其他第一章文本训练 JSONL，可重复指定；不合并验证/测试")
    parser.add_argument("--tokenizer-vocab-size", type=int, default=2048)
    parser.add_argument("--tokenizer-min-frequency", type=int, default=2)
    parser.add_argument("--tokenizer-max-training-words", type=int, default=200_000)
    parser.add_argument("--block-size", type=int, default=128)
    parser.add_argument("--d-model", type=int, default=128)
    parser.add_argument("--num-heads", type=int, default=4)
    parser.add_argument("--num-layers", type=int, default=4)
    parser.add_argument("--ffn-dim", type=int, default=512)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--batch-size", type=int, default=64)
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

    set_seed(args.seed)
    data_dir = Path(args.data_dir)
    split_paths = {
        name: data_dir / f"{name}.jsonl"
        for name in ("train", "validation", "test")
    }
    for split_name, path in split_paths.items():
        if not path.is_file():
            raise SystemExit(
                f"缺少 {split_name} 数据：{path}。"
                "请先在第一章处理 WikiText-2 对应 Split。"
            )

    split_rows = {
        name: read_unlabeled_text(path)
        for name, path in split_paths.items()
    }
    split_texts = {
        name: [text for _, text in rows]
        for name, rows in split_rows.items()
    }

    # 多来源仅融合训练语料；去除完全相同的文本，避免重复计数及显式泄漏。
    if args.extra_train:
        heldout = set(split_texts["validation"]) | set(split_texts["test"])
        additional = [t for path in args.extra_train for _,t in read_unlabeled_text(path)]
        split_texts["train"] = list(dict.fromkeys(t for t in split_texts["train"] + additional if t not in heldout))
    print("开始训练 BPE Tokenizer（仅使用训练语料）……")
    tokenizer = ByteBPETokenizer.train(
        split_texts["train"],
        vocab_size=args.tokenizer_vocab_size,
        min_frequency=args.tokenizer_min_frequency,
        max_training_words=args.tokenizer_max_training_words,
        sampling_seed=args.seed,
    )
    print(
        f"Tokenizer 完成：vocab_size={tokenizer.vocab_size}, "
        f"merge_rules={len(tokenizer.merges)}"
    )

    datasets = {
        name: CausalLanguageModelingDataset(
            texts,
            tokenizer,
            block_size=args.block_size,
        )
        for name, texts in split_texts.items()
    }
    generator = torch.Generator().manual_seed(args.seed)
    loader_options = {
        "batch_size": args.batch_size,
        "num_workers": args.num_workers,
        "pin_memory": str(args.device).startswith("cuda"),
        "drop_last": False,
    }
    loaders = {
        "train": DataLoader(
            datasets["train"],
            shuffle=True,
            generator=generator,
            **loader_options,
        ),
        "validation": DataLoader(
            datasets["validation"],
            shuffle=False,
            **loader_options,
        ),
        "test": DataLoader(
            datasets["test"],
            shuffle=False,
            **loader_options,
        ),
    }

    model = GPTLanguageModel(
        vocab_size=tokenizer.vocab_size,
        pad_id=tokenizer.PAD_ID,
        eos_id=tokenizer.EOS_ID,
        d_model=args.d_model,
        num_heads=args.num_heads,
        num_layers=args.num_layers,
        ffn_dim=args.ffn_dim,
        block_size=args.block_size,
        dropout=args.dropout,
    )

    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ")
    output_dir = Path(args.output) / args.dataset / "gpt" / run_id
    output_dir.mkdir(parents=True, exist_ok=False)
    tokenizer.save(output_dir / "tokenizer.json")

    model_config = dict(model.model_config)
    experiment_config = {
        "dataset": args.dataset,
        "task": "causal_language_modeling",
        "model": "decoder_only_gpt",
        "model_config": model_config,
        "tokenizer": {
            "algorithm": "byte_bpe_word_boundary_v1",
            "vocab_size": tokenizer.vocab_size,
            "merge_rules": len(tokenizer.merges),
            "max_training_words": args.tokenizer_max_training_words,
            "sampling_seed": args.seed,
            "fit_on": "official_train_split_only",
        },
        "train_documents": len(split_texts["train"]),
        "extra_train": args.extra_train,
        "validation_documents": len(split_rows["validation"]),
        "test_documents": len(split_rows["test"]),
        "train_blocks": len(datasets["train"]),
        "validation_blocks": len(datasets["validation"]),
        "test_blocks": len(datasets["test"]),
        "block_size": args.block_size,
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
        split_name: sha256_file(path)
        for split_name, path in split_paths.items()
    }
    if args.extra_train:
        data_fingerprint["extra_train"] = {str(path): sha256_file(path) for path in args.extra_train}
    (output_dir / "experiment_config.json").write_text(
        json.dumps(experiment_config, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    (output_dir / "data_fingerprint.json").write_text(
        json.dumps(data_fingerprint, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    history, best_epoch = fit_language_model(
        model,
        loaders["train"],
        loaders["validation"],
        epochs=args.epochs,
        learning_rate=args.learning_rate,
        weight_decay=args.weight_decay,
        device=args.device,
        output_dir=output_dir,
        experiment_config=experiment_config,
        grad_clip=args.grad_clip,
    )

    best_checkpoint = torch.load(
        output_dir / "best.pt",
        map_location=args.device,
        weights_only=False,
    )
    model.load_state_dict(best_checkpoint["model_state"])
    test_metrics = evaluate_language_model(
        model,
        loaders["test"],
        device=args.device,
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
