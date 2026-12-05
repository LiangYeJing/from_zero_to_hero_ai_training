from __future__ import annotations

import csv
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterator, Mapping


@dataclass
class LocalDatasetHandle:
    """A small local-file dataset view compatible with DatasetPreview.

    Supported formats: CSV, JSONL/NDJSON, JSON (array or {data: [...]}) and
    Parquet (requires pandas + a parquet engine). Files named train.*, test.*,
    validation.* become splits; a single file becomes the `data` split.
    """
    dataset_id: str
    splits: Mapping[str, list[dict[str, Any]]]
    metadata: dict[str, Any] = field(default_factory=dict)
    streaming: bool = False

    def split_names(self) -> list[str]:
        return list(self.splits)

    def get_split(self, name: str) -> list[dict[str, Any]]:
        try:
            return self.splits[name]
        except KeyError as exc:
            raise KeyError(f"Split '{name}' not available. Available: {self.split_names()}") from exc

    def iter_split(self, name: str, *, limit: int | None = None) -> Iterator[dict[str, Any]]:
        rows = self.get_split(name)
        yield from (dict(row) for row in (rows if limit is None else rows[:limit]))

    def split_num_rows(self, name: str) -> int:
        return len(self.get_split(name))


class LocalDatasetLoader:
    SUPPORTED_SUFFIXES = {".csv", ".jsonl", ".ndjson", ".json", ".parquet"}

    def load(self, path: str | Path, *, dataset_id: str | None = None) -> LocalDatasetHandle:
        source = Path(path).expanduser().resolve()
        if not source.exists():
            raise FileNotFoundError(source)
        files = [source] if source.is_file() else sorted(
            item for item in source.iterdir()
            if item.is_file() and item.suffix.lower() in self.SUPPORTED_SUFFIXES
        )
        if not files:
            raise ValueError(f"No supported dataset files found in {source}")
        splits: dict[str, list[dict[str, Any]]] = {}
        file_metadata: dict[str, str] = {}
        for file in files:
            suffix = file.suffix.lower()
            split = file.stem if file.stem.lower() in {
                "train", "test", "validation", "valid", "dev", "unsupervised"
            } else ("data" if len(files) == 1 else file.stem)
            rows = self._read(file, suffix)
            splits[split] = rows
            file_metadata[split] = str(file)
        return LocalDatasetHandle(
            dataset_id=dataset_id or source.stem,
            splits=splits,
            metadata={
                "provider": "local",
                "source_path": str(source),
                "files_by_split": file_metadata,
                "split_num_rows": {name: len(rows) for name, rows in splits.items()},
            },
        )

    @staticmethod
    def _read(path: Path, suffix: str) -> list[dict[str, Any]]:
        if suffix == ".csv":
            with path.open("r", encoding="utf-8-sig", newline="") as stream:
                return [dict(row) for row in csv.DictReader(stream)]
        if suffix in {".jsonl", ".ndjson"}:
            with path.open("r", encoding="utf-8") as stream:
                return [json.loads(line) for line in stream if line.strip()]
        if suffix == ".json":
            value = json.loads(path.read_text(encoding="utf-8"))
            if isinstance(value, dict) and isinstance(value.get("data"), list):
                value = value["data"]
            if not isinstance(value, list):
                raise ValueError(f"JSON dataset must be an array or contain a 'data' array: {path}")
            return [dict(row) if isinstance(row, Mapping) else {"value": row} for row in value]
        if suffix == ".parquet":
            try:
                import pandas as pd
            except ImportError as exc:
                raise RuntimeError("Reading Parquet requires the 'storage' or 'all' extra.") from exc
            return pd.read_parquet(path).to_dict(orient="records")
        raise ValueError(f"Unsupported dataset format: {suffix}")


class LocalImageFolderLoader:
    """Reads image-folder datasets: root/{train,test}/class_name/image.ext."""

    IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

    def load(self, path: str | Path, *, dataset_id: str | None = None) -> LocalDatasetHandle:
        try:
            from PIL import Image
        except ImportError as exc:
            raise RuntimeError("Image-folder loading requires Pillow. Install `.[storage]`.") from exc
        root = Path(path).expanduser().resolve()
        if not root.is_dir():
            raise NotADirectoryError(root)
        split_dirs = [p for p in sorted(root.iterdir()) if p.is_dir()]
        if not split_dirs:
            split_dirs = [root]
        class_names = sorted({
            class_dir.name
            for split_dir in split_dirs
            for class_dir in split_dir.iterdir() if class_dir.is_dir()
        })
        if not class_names:
            raise ValueError("Expected class subdirectories containing images.")
        label_to_id = {name: index for index, name in enumerate(class_names)}
        splits: dict[str, list[dict[str, Any]]] = {}
        files_by_split: dict[str, str] = {}
        for split_dir in split_dirs:
            rows = []
            for class_dir in sorted(p for p in split_dir.iterdir() if p.is_dir()):
                for image_path in sorted(class_dir.rglob("*")):
                    if image_path.is_file() and image_path.suffix.lower() in self.IMAGE_SUFFIXES:
                        try:
                            with Image.open(image_path) as image:
                                image.load()
                                decoded = image.copy()
                        except Exception:
                            # Keep corrupt-file evidence in the raw inspection stage.
                            rows.append({"image_path": str(image_path), "label": label_to_id[class_dir.name],
                                         "_decode_error": True})
                            continue
                        rows.append({"image": decoded, "image_path": str(image_path),
                                     "label": label_to_id[class_dir.name]})
            split_name = split_dir.name if split_dir != root else "data"
            splits[split_name] = rows
            files_by_split[split_name] = str(split_dir)
        return LocalDatasetHandle(
            dataset_id=dataset_id or root.name,
            splits=splits,
            metadata={
                "provider": "local_image_folder",
                "source_path": str(root),
                "class_names": class_names,
                "label_to_id": label_to_id,
                "files_by_split": files_by_split,
                "split_num_rows": {name: len(rows) for name, rows in splits.items()},
            },
        )
