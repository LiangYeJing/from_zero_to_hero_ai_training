from __future__ import annotations

import argparse
from pathlib import Path

from data_pipeline.acquisition.local_files import LocalDatasetLoader
from data_pipeline.application import ProcessingPipeline
from data_pipeline.core.contracts import DatasetManifest
from data_pipeline.extractors import IMDbExtractor
from data_pipeline.transformers import StripTextTransformer
from data_pipeline.validators import NonEmptyTextValidator
from data_pipeline.storage.manager import StorageManager


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the example IMDb extraction pipeline.")
    parser.add_argument("path", help="Local directory or file containing IMDb-like records.")
    parser.add_argument("--split", default="train")
    parser.add_argument("--output", default="data/processed/imdb")
    parser.add_argument("--format", choices=("jsonl", "parquet"), default="jsonl")
    parser.add_argument("--limit", type=int, default=None)
    args = parser.parse_args()

    handle = LocalDatasetLoader().load(args.path, dataset_id="imdb")
    manifest = DatasetManifest(dataset_id="imdb", version="1", modality="text")
    result = ProcessingPipeline(
        extractor=IMDbExtractor(),
        transformers=[StripTextTransformer()],
        validators=[NonEmptyTextValidator()],
    ).run(
        handle, manifest=manifest, split=args.split,
        run_id="imdb-example", limit=args.limit,
    )
    destination = Path(args.output) / f"{args.split}.{ 'jsonl' if args.format == 'jsonl' else 'parquet' }"
    records = [
        {
            "sample_id": item.sample_id,
            "modality": item.modality,
            "payload": item.payload,
            "provenance": {
                "source_uri": item.provenance.source_uri,
                "source_dataset_id": item.provenance.source_dataset_id,
                "source_version": item.provenance.source_version,
                "source_split": item.provenance.source_split,
                "source_sample_id": item.provenance.source_sample_id,
                "transformations": item.provenance.transformations,
            },
            "metadata": dict(item.metadata),
        }
        for item in result.records
    ]
    output = StorageManager(destination.parent.parent).save_records(
        records,
        dataset_name=destination.parent.name,
        split=destination.stem,
        format=args.format,
        subdir="processed",
    )
    print(f"Accepted: {result.accepted}; rejected: {result.rejected}")
    print(f"Output: {output}")
    print(f"Metrics: {result.metrics}")


if __name__ == "__main__":
    main()
