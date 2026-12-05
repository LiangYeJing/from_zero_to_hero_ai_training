from __future__ import annotations

import argparse
import json
import hashlib
from datetime import datetime, timezone
import random
from pathlib import Path

import torch
from torch.utils.data import DataLoader, Subset

from classical_nn.data.chapter01_reader import read_processed_jsonl, text_rows
from classical_nn.data.sequence import (
    CharacterVocabulary, TextClassificationDataset, pad_text_batch,
)
from classical_nn.models.recurrent import RecurrentClassifier
from classical_nn.training.engine import evaluate, fit, set_seed


def main():
    parser = argparse.ArgumentParser(description="Train a character-level RNN/LSTM/GRU on Chapter 01 text artifacts.")
    parser.add_argument("--train", default="../01_data_collection/data/processed/processed/imdb/train.jsonl")
    parser.add_argument("--test", default="../01_data_collection/data/processed/processed/imdb/test.jsonl")
    parser.add_argument("--model", choices=["rnn", "lstm", "gru"], default="lstm")
    parser.add_argument("--max-length", type=int, default=512)
    parser.add_argument("--embedding-dim", type=int, default=64)
    parser.add_argument("--hidden-size", type=int, default=128)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--validation-ratio", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--output", default="artifacts")
    args = parser.parse_args()

    train_records = read_processed_jsonl(args.train, expected_modality="text")
    test_records = read_processed_jsonl(args.test, expected_modality="text")
    train_rows = text_rows(train_records)
    test_rows = text_rows(test_records)
    set_seed(args.seed)
    indices = list(range(len(train_rows)))
    random.Random(args.seed).shuffle(indices)
    val_count = max(1, int(len(indices) * args.validation_ratio))
    val_indices, fit_indices = indices[:val_count], indices[val_count:]
    fit_rows = [train_rows[i] for i in fit_indices]
    val_rows = [train_rows[i] for i in val_indices]
    vocab = CharacterVocabulary.build([text for text, _ in fit_rows])
    train_ds = TextClassificationDataset(fit_rows, vocab, max_length=args.max_length)
    val_ds = TextClassificationDataset(val_rows, vocab, max_length=args.max_length)
    test_ds = TextClassificationDataset(test_rows, vocab, max_length=args.max_length)
    collate = pad_text_batch
    loaders = {
        "train": DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, collate_fn=collate),
        "validation": DataLoader(val_ds, batch_size=args.batch_size, collate_fn=collate),
        "test": DataLoader(test_ds, batch_size=args.batch_size, collate_fn=collate),
    }
    labels = sorted({label for _, label in train_rows})
    label_to_id = {label: i for i, label in enumerate(labels)}
    # Re-map labels to contiguous class IDs for CrossEntropyLoss.
    for ds in (train_ds, val_ds, test_ds):
        ds.rows = [(text, label_to_id[label]) for text, label in ds.rows]
    model = RecurrentClassifier(
        len(vocab), len(labels), cell=args.model,
        embedding_dim=args.embedding_dim, hidden_size=args.hidden_size,
    )
    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ")
    out = Path(args.output) / "imdb" / args.model / run_id
    out.mkdir(parents=True, exist_ok=False)
    config = {**vars(args), "dataset": "imdb", "task": "classification", "label_mapping": label_to_id}
    (out / "experiment_config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    (out / "data_fingerprint.json").write_text(json.dumps({k: hashlib.sha256(Path(v).read_bytes()).hexdigest() for k,v in {"train": args.train, "test": args.test}.items()}, indent=2), encoding="utf-8")
    (out / "vocabulary.json").write_text(json.dumps(vocab.itos, ensure_ascii=False), encoding="utf-8")
    history = fit(
        model, loaders["train"], loaders["validation"], epochs=args.epochs,
        learning_rate=args.learning_rate, device=args.device, task="classification",
        checkpoint=out / "best.pt",
    )
    test_metrics = evaluate(model, loaders["test"], device=args.device, task="classification")
    report = {
        "dataset": "imdb", "model": args.model, "vocabulary_size": len(vocab),
        "label_mapping": label_to_id, "history": history, "test": test_metrics,
        "max_length": args.max_length, "validation_ratio": args.validation_ratio,
        "seed": args.seed, "device": args.device,
        "run_id": run_id, "checkpoint_policy": "save_every_epoch",
        "tokenization": "character_level_baseline",
    }
    out.mkdir(parents=True, exist_ok=True)
    (out / "vocabulary.json").write_text(json.dumps(vocab.itos, ensure_ascii=False), encoding="utf-8")
    (out / "training_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("test:", json.dumps(test_metrics, indent=2))
    print("saved:", out)


if __name__ == "__main__":
    main()
