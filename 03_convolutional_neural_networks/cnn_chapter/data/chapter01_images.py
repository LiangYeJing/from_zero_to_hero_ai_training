from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

from PIL import Image
from torch.utils.data import Dataset


def load_image_records(jsonl_path: str | Path) -> list[dict[str, Any]]:
    """Read Chapter 01 DatasetEnvelope JSONL without importing Chapter 01 internals."""
    path = Path(jsonl_path)
    records: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, 1):
            if not line.strip():
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSONL at {path}:{line_number}: {exc}") from exc
            if record.get("modality") != "image":
                raise ValueError(
                    f"Expected modality='image' at {path}:{line_number}, "
                    f"got {record.get('modality')!r}"
                )
            payload = record.get("payload") or {}
            required = ("asset_ref", "label")
            missing = [key for key in required if payload.get(key) is None]
            if missing:
                raise ValueError(
                    f"Missing image payload fields {missing} at {path}:{line_number}"
                )
            records.append(record)
    if not records:
        raise ValueError(f"No image records found in {path}")
    return records


class Chapter01ImageDataset(Dataset):
    """Resolve Chapter 01's relative asset_ref and apply training-time transforms."""

    def __init__(
        self,
        records: list[dict[str, Any]],
        *,
        asset_root: str | Path,
        transform=None,
        verify_assets: bool = True,
    ) -> None:
        self.records = records
        self.asset_root = Path(asset_root)
        self.transform = transform
        self.verify_assets = verify_assets

        for record in self.records:
            ref = record["payload"]["asset_ref"]
            asset_path = self._resolve(ref)
            if verify_assets and not asset_path.is_file():
                raise FileNotFoundError(
                    f"Image asset not found: {asset_path}. "
                    "Check --asset-dir; Chapter 01 stores binary assets separately."
                )

    def _resolve(self, asset_ref: str) -> Path:
        ref = Path(asset_ref)
        if ref.is_absolute() or ".." in ref.parts:
            raise ValueError(f"Unsafe asset_ref: {asset_ref!r}")
        return self.asset_root / ref

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, index: int):
        record = self.records[index]
        payload = record["payload"]
        image_path = self._resolve(payload["asset_ref"])
        with Image.open(image_path) as source:
            image = source.convert("RGB")
        if self.transform is not None:
            image = self.transform(image)
        label = int(payload["label"])
        return image, label


def sha256_file(path: str | Path, chunk_size: int = 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        while chunk := stream.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()


def dataset_fingerprint(jsonl_path: str | Path, asset_root: str | Path) -> dict[str, Any]:
    """Fingerprint metadata and referenced assets for reproducible experiments."""
    records = load_image_records(jsonl_path)
    assets = sorted({r["payload"]["asset_ref"] for r in records})
    digest = hashlib.sha256()
    digest.update(sha256_file(jsonl_path).encode())
    missing = []
    for ref in assets:
        path = Path(asset_root) / ref
        if not path.is_file():
            missing.append(ref)
            continue
        digest.update(ref.encode())
        digest.update(sha256_file(path).encode())
    if missing:
        raise FileNotFoundError(f"Missing {len(missing)} referenced image assets; first: {missing[0]}")
    return {
        "jsonl_sha256": sha256_file(jsonl_path),
        "unique_asset_count": len(assets),
        "content_sha256": digest.hexdigest(),
    }
