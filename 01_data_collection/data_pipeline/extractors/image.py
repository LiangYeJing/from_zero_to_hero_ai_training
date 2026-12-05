from __future__ import annotations

from typing import Any, Mapping

from data_pipeline.core.contracts import DatasetEnvelope, ExecutionContext, Provenance
from data_pipeline.storage.assets import LocalAssetStore


class ImageClassificationExtractor:
    """Stores original image bytes separately and emits a JSON-safe asset reference."""

    def __init__(self, asset_store: LocalAssetStore, *, image_column: str = "image",
                 label_column: str = "label", class_names: list[str] | None = None) -> None:
        self.asset_store = asset_store
        self.image_column = image_column
        self.label_column = label_column
        self.class_names = class_names

    def extract(self, raw_record: Mapping[str, Any], *, context: ExecutionContext,
                provenance: Provenance) -> DatasetEnvelope[dict[str, Any]]:
        if self.image_column not in raw_record:
            raise KeyError(f"Missing image column {self.image_column!r}")
        image = raw_record[self.image_column]
        if isinstance(image, dict):
            from PIL import Image
            import io
            if image.get("path"):
                image = Image.open(image["path"])
            elif image.get("bytes"):
                image = Image.open(io.BytesIO(image["bytes"]))
        if raw_record.get("_decode_error"):
            raise ValueError(f"Image decode failed: {raw_record.get('image_path')}")
        if not hasattr(image, "save") or not hasattr(image, "size"):
            raise TypeError("Image field must be a decoded Pillow image or image path mapping.")
        width, height = image.size
        asset_ref = self.asset_store.save_pillow_image(image, image_format="PNG")
        label = raw_record.get(self.label_column)
        label_name = (
            self.class_names[int(label)]
            if self.class_names is not None and label is not None
            and 0 <= int(label) < len(self.class_names)
            else None
        )
        sample_id = (
            f"{context.dataset.dataset_id}:{provenance.source_split}:"
            f"{provenance.source_sample_id}"
        )
        return DatasetEnvelope(
            sample_id=sample_id, modality="image",
            payload={"asset_ref": asset_ref, "width": width, "height": height,
                     "mode": getattr(image, "mode", None), "label": label},
            provenance=provenance,
            metadata={"label_name": label_name},
        )
