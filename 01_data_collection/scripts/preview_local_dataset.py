from __future__ import annotations

import argparse
from pathlib import Path

from data_pipeline.acquisition.local_files import LocalDatasetLoader
from data_pipeline.inspection.dataset_preview import DatasetPreview


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Inspect a local dataset's schema and show two raw examples per split."
    )
    parser.add_argument("path", help="A local dataset file or a directory of split files.")
    parser.add_argument("--dataset-id", default=None)
    parser.add_argument("--output", default="reports/local_preview")
    parser.add_argument("--examples", type=int, default=2)
    args = parser.parse_args()

    handle = LocalDatasetLoader().load(args.path, dataset_id=args.dataset_id)
    DatasetPreview().preview(
        handle,
        output_dir=Path(args.output),
        examples_per_split=args.examples,
    )


if __name__ == "__main__":
    main()
