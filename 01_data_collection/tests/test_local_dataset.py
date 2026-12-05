import csv
import json

from data_pipeline.acquisition.local_files import LocalDatasetLoader
from data_pipeline.inspection.dataset_preview import DatasetPreview


def test_local_csv_directory_is_split_and_previewed(tmp_path):
    train = tmp_path / "train.csv"
    test = tmp_path / "test.csv"
    train.write_text("text,label\nhello,1\nworld,0\n", encoding="utf-8")
    test.write_text("text,label\nholdout,1\n", encoding="utf-8")

    handle = LocalDatasetLoader().load(tmp_path)
    assert handle.split_names() == ["test", "train"]
    assert handle.split_num_rows("train") == 2
    report = DatasetPreview().preview(handle, output_dir=tmp_path / "report")
    assert report["splits"]["train"]["column_names"] == ["text", "label"]
    assert len(report["splits"]["train"]["examples"]) == 2
    assert (tmp_path / "report" / "dataset_preview.html").exists()


def test_local_jsonl_and_json_single_file(tmp_path):
    jsonl = tmp_path / "records.jsonl"
    jsonl.write_text('{"text":"a","label":1}\n{"text":"b","label":0}\n', encoding="utf-8")
    handle = LocalDatasetLoader().load(jsonl)
    assert handle.split_names() == ["data"]
    assert handle.get_split("data")[1]["label"] == 0

    js = tmp_path / "array.json"
    js.write_text(json.dumps([{"x": 1}, {"x": 2}]), encoding="utf-8")
    assert LocalDatasetLoader().load(js).split_num_rows("data") == 2


def test_local_loader_rejects_missing_or_unsupported_path(tmp_path):
    import pytest
    with pytest.raises(FileNotFoundError):
        LocalDatasetLoader().load(tmp_path / "missing.csv")
    bad = tmp_path / "x.bin"
    bad.write_bytes(b"x")
    with pytest.raises(ValueError):
        LocalDatasetLoader().load(bad)
