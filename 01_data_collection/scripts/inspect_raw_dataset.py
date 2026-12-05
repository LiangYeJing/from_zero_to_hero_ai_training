from __future__ import annotations

import argparse
import os
from pathlib import Path

from data_pipeline.acquisition.huggingface import (
    HuggingFaceLoadConfig,
    HuggingFaceLoader,
)
from data_pipeline.inspection.raw_inspector import inspect_handle


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Download/load a Hugging Face dataset and inspect raw samples before extraction."
    )
    parser.add_argument("--dataset-id", required=True)
    parser.add_argument("--revision", default="main")
    parser.add_argument("--config-name")
    parser.add_argument("--split", default=None)
    parser.add_argument("--streaming", action="store_true")
    parser.add_argument("--samples", type=int, default=8)
    parser.add_argument("--output", default="reports/raw_inspection")
    parser.add_argument("--cache-dir", default=None)
    parser.add_argument(
        "--resolve-revision",
        action="store_true",
        help="Also resolve the requested revision to a commit SHA.",
    )
    args = parser.parse_args()

    if args.samples < 1:
        parser.error("--samples must be >= 1")

    config = HuggingFaceLoadConfig(
        dataset_id=args.dataset_id,
        name=args.config_name,
        revision=args.revision,
        split=args.split,
        streaming=args.streaming,
        cache_dir=args.cache_dir,
    )
    handle = HuggingFaceLoader(resolve_revision=args.resolve_revision).load(config)
    report = inspect_handle(
        handle,
        output_dir=args.output,
        samples_per_split=args.samples,
    )
    print("Dataset:", handle.dataset_id)
    print("Splits:", handle.split_names())
    print("HTML preview:", report["report_files"]["html"])
    print("JSON profile:", report["report_files"]["json"])


if __name__ == "__main__":
    main()
