from __future__ import annotations

import argparse

from data_pipeline.acquisition.huggingface import HuggingFaceLoadConfig, HuggingFaceLoader
from data_pipeline.inspection.dataset_preview import DatasetPreview


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Show dataset schema and two real raw examples from every split."
    )
    parser.add_argument("--dataset-id", required=True)
    parser.add_argument("--config-name")
    parser.add_argument("--revision", default="main")
    parser.add_argument("--split")
    parser.add_argument("--streaming", action="store_true")
    parser.add_argument("--examples", type=int, default=2,
                        help="Number of raw examples to show per split (default: 2).")
    parser.add_argument("--text-limit", type=int, default=1200,
                        help="Maximum characters displayed for each text value.")
    parser.add_argument("--output", default=None,
                        help="Output directory. Defaults to reports/dataset_preview/<dataset-name>.")
    parser.add_argument("--resolve-revision", action="store_true")
    args = parser.parse_args()

    if args.examples < 1:
        parser.error("--examples must be >= 1")
    if args.text_limit < 1:
        parser.error("--text-limit must be >= 1")

    output = args.output or (
        "reports/dataset_preview/" + args.dataset_id.replace("/", "__")
    )
    config = HuggingFaceLoadConfig(
        dataset_id=args.dataset_id,
        name=args.config_name,
        revision=args.revision,
        split=args.split,
        streaming=args.streaming,
    )
    handle = HuggingFaceLoader(resolve_revision=args.resolve_revision).load(config)
    DatasetPreview().preview(
        handle,
        output_dir=output,
        examples_per_split=args.examples,
        text_limit=args.text_limit,
    )


if __name__ == "__main__":
    main()
