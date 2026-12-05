from PIL import Image
import json
import pytest
import torch

from cnn_chapter.data.chapter01_images import Chapter01ImageDataset, load_image_records


def make_record(asset_ref="ab/sample.png", label=2):
    return {
        "sample_id": "cifar10:train:1",
        "modality": "image",
        "payload": {
            "asset_ref": asset_ref, "width": 32, "height": 32,
            "mode": "RGB", "label": label,
        },
        "provenance": {"source_split": "train"},
        "metadata": {"label_name": "bird"},
    }


def test_load_and_read_chapter01_image_envelope(tmp_path):
    asset_root = tmp_path / "assets"
    (asset_root / "ab").mkdir(parents=True)
    Image.new("RGB", (32, 32), color="red").save(asset_root / "ab/sample.png")
    jsonl = tmp_path / "train.jsonl"
    jsonl.write_text(json.dumps(make_record()) + "\n", encoding="utf-8")
    records = load_image_records(jsonl)
    dataset = Chapter01ImageDataset(records, asset_root=asset_root)
    image, label = dataset[0]
    assert image.size == (32, 32)
    assert label == 2


def test_rejects_non_image_or_missing_asset_reference(tmp_path):
    jsonl = tmp_path / "bad.jsonl"
    record = make_record()
    record["modality"] = "text"
    jsonl.write_text(json.dumps(record), encoding="utf-8")
    with pytest.raises(ValueError, match="modality"):
        load_image_records(jsonl)


def test_rejects_path_traversal():
    record = make_record("../outside.png")
    with pytest.raises(ValueError, match="Unsafe asset_ref"):
        Chapter01ImageDataset([record], asset_root=".")
