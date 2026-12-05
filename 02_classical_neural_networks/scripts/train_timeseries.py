from __future__ import annotations

import argparse
import json
import hashlib
from datetime import datetime, timezone
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from classical_nn.data.chapter01_reader import read_processed_jsonl, time_series_rows
from classical_nn.data.sequence import SlidingWindowDataset
from classical_nn.data.preprocessing import ForwardFillMedianImputer, StandardScaler
from classical_nn.models.recurrent import MLPRegressor, RecurrentRegressor
from classical_nn.training.engine import evaluate, fit, set_seed


def main():
    parser = argparse.ArgumentParser(description="Train RNN/LSTM/GRU/MLP on Chapter 01 time-series artifacts.")
    parser.add_argument("--data-dir", default="../01_data_collection/data/processed/processed/weather")
    parser.add_argument("--dataset", default="weather")
    parser.add_argument("--model", choices=["rnn", "lstm", "gru", "mlp"], default="lstm")
    parser.add_argument("--window-size", type=int, default=24)
    parser.add_argument("--horizon", type=int, default=1)
    parser.add_argument("--hidden-size", type=int, default=64)
    parser.add_argument("--layers", type=int, default=1)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--output", default="artifacts")
    args = parser.parse_args()

    root = Path(args.data_dir)
    splits = {}
    for split in ("train", "validation", "test"):
        path = root / f"{split}.jsonl"
        if not path.exists():
            raise SystemExit(
                f"Missing {path}. Process Chapter 01 time-series data into train/validation/test JSONL first."
            )
        records = read_processed_jsonl(path, expected_modality="timeseries")
        splits[split] = time_series_rows(records)
    feature_names = splits["train"][0]
    for split, (names, _) in splits.items():
        if names != feature_names:
            raise SystemExit(f"Feature schema differs in {split}: {names} != {feature_names}")
    # 仅使用训练集拟合填充与标准化参数；保留真实观测掩码，禁止填充值成为标签。
    train_rows = splits["train"][1]
    imputer = ForwardFillMedianImputer().fit(train_rows, feature_names)
    imputed = {}
    observed_masks = {}
    missing_summary = {}
    for name, (_, values) in splits.items():
        transformed, observed = imputer.transform(values)
        imputed[name] = transformed
        observed_masks[name] = observed
        missing_summary[name] = {
            "records": int(len(values)),
            "missing_values": int((~observed).sum()),
            "missing_by_feature": {
                feature: int((~observed[:, index]).sum())
                for index, feature in enumerate(feature_names)
            },
            "imputed_values": int((~observed).sum()),
        }

    scaler = StandardScaler().fit(imputed["train"])
    scaled = {name: scaler.transform(values) for name, values in imputed.items()}
    datasets = {
        name: SlidingWindowDataset(
            values, window_size=args.window_size, horizon=args.horizon,
            target_valid_mask=observed_masks[name],
        )
        for name, values in scaled.items()
    }
    loaders = {
        name: DataLoader(ds, batch_size=args.batch_size, shuffle=(name == "train"))
        for name, ds in datasets.items()
    }
    for name, dataset in datasets.items():
        candidate_count = len(scaled[name]) - args.window_size - args.horizon + 1
        missing_summary[name]["candidate_windows"] = candidate_count
        missing_summary[name]["usable_windows"] = len(dataset)
        missing_summary[name]["excluded_target_windows"] = candidate_count - len(dataset)

    set_seed(args.seed)
    if args.model == "mlp":
        model = MLPRegressor(
            args.window_size * len(feature_names), len(feature_names),
            hidden_sizes=(args.hidden_size, args.hidden_size),
        )
    else:
        model = RecurrentRegressor(
            len(feature_names), len(feature_names), cell=args.model,
            hidden_size=args.hidden_size, num_layers=args.layers,
        )
    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ")
    out = Path(args.output) / args.dataset / args.model / run_id
    out.mkdir(parents=True, exist_ok=False)

    data_fingerprints = {}
    for split in ("train", "validation", "test"):
        data_path = root / f"{split}.jsonl"
        data_fingerprints[split] = hashlib.sha256(data_path.read_bytes()).hexdigest()

    preprocessing_report = {
        "dataset": args.dataset,
        "feature_names": feature_names,
        "missing_value_handling": imputer.report(),
        "scaling": scaler.report(),
        "split_diagnostics": missing_summary,
        "target_policy": (
            "exclude any window whose prediction target contains an originally "
            "missing value; imputed values may be used as historical inputs"
        ),
        "window_size": args.window_size,
        "horizon": args.horizon,
        "data_sha256": data_fingerprints,
    }
    (out / "preprocessing_report.json").write_text(
        json.dumps(preprocessing_report, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    (out / "experiment_config.json").write_text(json.dumps({**vars(args), "task": "regression"}, indent=2), encoding="utf-8")
    history = fit(
        model, loaders["train"], loaders["validation"], epochs=args.epochs,
        learning_rate=args.learning_rate, device=args.device,
        checkpoint=out / "best.pt",
    )
    test_metrics = evaluate(model, loaders["test"], device=args.device)
    report = {
        "dataset": args.dataset, "model": args.model, "features": feature_names,
        "window_size": args.window_size, "horizon": args.horizon,
        "scaler_fit_on": "train_only", "scaler": scaler.report(),
        "imputer": imputer.report(),
        "data_sha256": data_fingerprints,
        "preprocessing_report": "preprocessing_report.json",
        "history": history, "test": test_metrics,
        "seed": args.seed, "device": args.device,
        "run_id": run_id, "checkpoint_policy": "save_every_epoch",
    }
    (out / "training_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("test:", json.dumps(test_metrics, indent=2))
    print("saved:", out)


if __name__ == "__main__":
    main()
