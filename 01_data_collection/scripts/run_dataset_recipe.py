from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from data_pipeline.acquisition.huggingface import HuggingFaceLoadConfig, HuggingFaceLoader
from data_pipeline.acquisition.local_files import LocalDatasetLoader, LocalImageFolderLoader
from data_pipeline.application import ProcessingPipeline
from data_pipeline.core.contracts import DatasetManifest, LicenseMetadata
from data_pipeline.extractors import (
    ImageClassificationExtractor, TextClassificationExtractor, TimeSeriesRowExtractor,
)
from data_pipeline.inspection.dataset_preview import DatasetPreview
from data_pipeline.storage.assets import LocalAssetStore
from data_pipeline.storage.manager import StorageManager
from data_pipeline.preparation import chronological_split
from data_pipeline.transformers import SentinelValueTransformer, StripTextTransformer
from data_pipeline.validators import (
    ImageMetadataValidator, NonEmptyTextValidator, TimeSeriesRowValidator,
)


def load_catalog(path: Path) -> dict[str, Any]:
    try:
        import yaml
    except ImportError as exc:
        raise RuntimeError("Recipe CLI requires PyYAML: install `.[storage]` or `.[all]`.") from exc
    return yaml.safe_load(path.read_text(encoding="utf-8"))["datasets"]


def main() -> None:
    parser = argparse.ArgumentParser(description="Inspect/process a dataset using a shared recipe.")
    parser.add_argument("name", help="Dataset key in configs/datasets.yaml")
    parser.add_argument("--source", choices=("huggingface", "local"), default="huggingface")
    parser.add_argument("--path", help="Local file/directory when --source local")
    parser.add_argument("--split", default="train")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--output", default="data/processed")
    parser.add_argument("--format", choices=("jsonl", "parquet"), default="jsonl")
    parser.add_argument("--process", action="store_true", help="Run extraction after reviewing the preview.")
    args = parser.parse_args()

    catalog = load_catalog(Path("configs/datasets.yaml"))
    if args.name not in catalog:
        raise SystemExit(f"Unknown dataset {args.name!r}. Available: {', '.join(catalog)}")
    recipe = catalog[args.name]

    if args.source == "local":
        if not args.path:
            raise SystemExit("--path is required with --source local")
        if recipe["modality"] == "image":
            handle = LocalImageFolderLoader().load(args.path, dataset_id=args.name)
            recipe["class_names"] = handle.metadata.get("class_names", recipe.get("class_names"))
        else:
            handle = LocalDatasetLoader().load(args.path, dataset_id=args.name)
    else:
        config = HuggingFaceLoadConfig(
            dataset_id=recipe["dataset_id"],
            name=recipe.get("config_name"),
            revision="main",
            streaming=False,
        )
        handle = HuggingFaceLoader(resolve_revision=True).load(config)

    preview_dir = Path("reports/raw_inspection") / args.name
    preview = DatasetPreview().preview(
        handle, output_dir=preview_dir, examples_per_split=2,
    )
    print(f"Raw schema preview: {preview_dir / 'dataset_preview.html'}")
    if not args.process:
        print("Preview only. Inspect the report, then rerun with --process.")
        return

    # TSLib HF configs expose the complete ordered series as one split.
    # Derive chronological train/validation/test partitions only after the raw preview.
    if recipe["modality"] == "timeseries" and len(handle.split_names()) == 1:
        source_split = handle.split_names()[0]
        ordered_rows = list(handle.iter_split(source_split))
        derived = chronological_split(ordered_rows, train_ratio=0.7, validation_ratio=0.1)
        handle = type(handle)(
            dataset_id=handle.dataset_id,
            splits=derived,
            metadata={**handle.metadata, "split_strategy": "chronological",
                      "source_split": source_split,
                      "split_num_rows": {key: len(value) for key, value in derived.items()}},
            streaming=False,
        )
        print("Applied chronological 70/10/20 split to the single raw time-series split.")

    manifest = DatasetManifest(
        dataset_id=args.name, version=str(handle.metadata.get("resolved_revision") or "local-unversioned"),
        modality=recipe["modality"],
        license=LicenseMetadata(
            name=None if recipe.get("license") == "see_dataset_card" else recipe.get("license")
        ),
        metadata={"dataset_id": recipe["dataset_id"], "task": recipe["task"]},
    )
    modality = recipe["modality"]
    assets = LocalAssetStore(Path(args.output) / "assets")
    if modality == "text":
        extractor = TextClassificationExtractor(
            text_column=recipe["text_column"],
            label_column=recipe.get("label_column"),
        )
        transformers = [StripTextTransformer()]
        validators = [NonEmptyTextValidator()]
    elif modality == "image":
        extractor = ImageClassificationExtractor(
            assets, image_column=recipe.get("image_column", "image"),
            label_column=recipe.get("label_column", "label"),
            class_names=recipe.get("class_names"),
        )
        transformers, validators = [], [ImageMetadataValidator()]
    elif modality == "timeseries":
        extractor = TimeSeriesRowExtractor(time_column=recipe.get("time_column", "date"))
        transformers = [SentinelValueTransformer(tuple(recipe.get("sentinel_values", [-9999])))]
        validators = [TimeSeriesRowValidator()]
    else:
        raise SystemExit(f"Unsupported modality: {modality}")

    result = ProcessingPipeline(
        extractor=extractor, transformers=transformers, validators=validators,
    ).run(
        handle, manifest=manifest, split=args.split,
        run_id=f"{args.name}-{args.split}", limit=args.limit,
    )
    rows = [{
        "sample_id": item.sample_id, "modality": item.modality,
        "payload": item.payload, "provenance": {
            "source_uri": item.provenance.source_uri,
            "source_dataset_id": item.provenance.source_dataset_id,
            "source_version": item.provenance.source_version,
            "source_split": item.provenance.source_split,
            "source_sample_id": item.provenance.source_sample_id,
            "transformations": item.provenance.transformations,
        }, "metadata": dict(item.metadata),
    } for item in result.records]
    manager = StorageManager(args.output)
    output_path = manager.save_records(
        rows, dataset_name=args.name, split=args.split,
        format=args.format, subdir="processed",
    )
    manager.save_report({
        "dataset": args.name, "modality": modality,
        "metrics": result.metrics,
        "rejected_issues": [issue.__dict__ for issue in result.issues],
        "raw_preview": str(preview_dir / "dataset_preview.html"),
    }, dataset_name=args.name, filename=f"{args.split}_processing_report.json")
    print(json.dumps(result.metrics, indent=2))
    print(f"Saved: {output_path}")


if __name__ == "__main__":
    main()
