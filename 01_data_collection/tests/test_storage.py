import json
from pathlib import Path

from data_pipeline.storage.manager import StorageManager


def test_jsonl_storage_writes_records(tmp_path):
    manager = StorageManager(tmp_path)
    path = manager.save_records(
        [{"text": "你好", "label": 1}],
        dataset_name="demo",
        split="train",
        format="jsonl",
    )
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    assert rows == [{"text": "你好", "label": 1}]


def test_metadata_and_report_are_saved(tmp_path):
    manager = StorageManager(tmp_path)
    metadata = manager.save_metadata({"dataset_id": "org/demo"}, dataset_name="demo")
    report = manager.save_report({"rows": 10}, dataset_name="demo")
    assert json.loads(metadata.read_text())["dataset_id"] == "org/demo"
    assert json.loads(report.read_text())["rows"] == 10


def test_asset_store_deduplicates_identical_bytes(tmp_path):
    manager = StorageManager(tmp_path)
    first = manager.assets.save_bytes(b"image-data", suffix=".png")
    second = manager.assets.save_bytes(b"image-data", suffix=".png")
    assert first == second
    assert (Path(tmp_path) / "assets" / first).read_bytes() == b"image-data"
