from __future__ import annotations

import argparse

from data_pipeline.acquisition.huggingface import HuggingFaceLoadConfig, HuggingFaceLoader
from data_pipeline.inspection.modality_inspectors import (
    ImageDatasetInspector,
    TextDatasetInspector,
    TimeSeriesDatasetInspector,
)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Acquire and inspect a dataset with a modality-specific raw-data inspector."
    )
    parser.add_argument("--dataset-id", required=True)
    parser.add_argument("--modality", required=True, choices=["text", "image", "timeseries"])
    parser.add_argument("--config-name")
    parser.add_argument("--revision", default="main")
    parser.add_argument("--split")
    parser.add_argument("--streaming", action="store_true")
    parser.add_argument("--max-rows", type=int, default=0,
                        help="Maximum rows to scan per split; 0 means all rows.")
    parser.add_argument("--output", required=True)
    parser.add_argument("--resolve-revision", action="store_true")
    parser.add_argument("--text-column", default="text")
    parser.add_argument("--label-column", default="label")
    parser.add_argument("--image-column", default="image")
    parser.add_argument("--time-column", default="date")
    parser.add_argument("--sentinel-values", default=None,
                        help="Comma-separated numeric missing-value sentinels, e.g. -9999,-999.")
    parser.add_argument("--max-anomaly-examples", type=int, default=100)
    parser.add_argument("--sampling-strategy", choices=["sequential", "random", "stratified"], default="random")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--full-label-counts", action="store_true",
                        help="Scan the full split to count labels, even when --max-rows limits previews.")
    parser.add_argument("--class-names", default=None,
                        help="Optional comma-separated label names, e.g. airplane,automobile,bird,...")
    args = parser.parse_args()

    if args.max_rows < 0:
        parser.error("--max-rows must be >= 0")

    handle = HuggingFaceLoader(resolve_revision=args.resolve_revision).load(
        HuggingFaceLoadConfig(
            dataset_id=args.dataset_id,
            name=args.config_name,
            revision=args.revision,
            split=args.split,
            streaming=args.streaming,
        )
    )

    inspectors = {
        "text": TextDatasetInspector(),
        "image": ImageDatasetInspector(),
        "timeseries": TimeSeriesDatasetInspector(),
    }
    class_names = [item.strip() for item in args.class_names.split(",")] if args.class_names else None
    common = {"output_dir": args.output, "max_rows": args.max_rows}
    if args.modality == "text":
        report = inspectors["text"].inspect(
            handle, **common, text_column=args.text_column, label_column=args.label_column,
            sampling_strategy=args.sampling_strategy, seed=args.seed,
            full_label_counts=args.full_label_counts, class_names=class_names
        )
    elif args.modality == "image":
        report = inspectors["image"].inspect(
            handle, **common, image_column=args.image_column, label_column=args.label_column,
            sampling_strategy=args.sampling_strategy, seed=args.seed,
            full_label_counts=args.full_label_counts, class_names=class_names
        )
    else:
        weather_groups = {
            "temperature": ["T", "Tpot", "Tdew", "Tlog"],
            "humidity_water_vapor": ["rh", "sh", "VPmax", "VPact", "VPdef", "H2OC"],
            "wind": ["wv", "max. wv", "wd"],
            "precipitation": ["rain", "raining"],
            "radiation": ["SWDR", "PAR", "max. PAR"],
            "pressure_density": ["p", "rho"],
        }
        etth_groups = {"load": ["HUFL", "HULL", "MUFL", "MULL", "LUFL", "LULL"],
                       "target": ["OT"]}
        groups = etth_groups if args.config_name and args.config_name.lower() == "etth1" else weather_groups
        configured_sentinels = [-9999.0] if (
            args.dataset_id == "thuml/Time-Series-Library"
            and args.config_name and args.config_name.lower() == "weather"
        ) else []
        sentinel_values = (
            [float(value.strip()) for value in args.sentinel_values.split(",") if value.strip()]
            if args.sentinel_values is not None else configured_sentinels
        )
        report = inspectors["timeseries"].inspect(
            handle, **common, time_column=args.time_column, variable_groups=groups,
            sentinel_values=sentinel_values,
            max_anomaly_examples=args.max_anomaly_examples,
        )

    print("Dataset:", handle.dataset_id)
    print("Modality:", args.modality)
    print("Splits:", handle.split_names())
    print("HTML:", report["report_files"]["html"])
    print("JSON:", report["report_files"]["json"])


if __name__ == "__main__":
    main()
