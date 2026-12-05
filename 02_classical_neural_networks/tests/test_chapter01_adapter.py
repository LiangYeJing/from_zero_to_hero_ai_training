import json
import pytest

from classical_nn.data.chapter01_reader import (
    read_processed_jsonl, text_rows, time_series_rows,
)


def test_reads_chapter01_envelope_without_schema_rewrite(tmp_path):
    path = tmp_path / "train.jsonl"
    path.write_text(json.dumps({
        "sample_id": "imdb:train:0", "modality": "text",
        "payload": {"text": "great", "label": 1},
        "provenance": {"source_dataset_id": "imdb"},
        "metadata": {},
    }) + "\n", encoding="utf-8")
    records = read_processed_jsonl(path, expected_modality="text")
    assert text_rows(records) == [("great", 1)]
    assert records[0]["provenance"]["source_dataset_id"] == "imdb"


def test_rejects_wrong_modality_and_non_envelope(tmp_path):
    path = tmp_path / "bad.jsonl"
    path.write_text('{"text":"not an envelope"}\n', encoding="utf-8")
    with pytest.raises(ValueError, match="Not a Chapter 01 envelope"):
        read_processed_jsonl(path)


def test_time_series_rows_sort_by_timestamp_and_keep_feature_order():
    records = [
        {"modality": "timeseries", "payload": {"timestamp": "2020-01-02", "values": {"x": 2, "y": 4}}},
        {"modality": "timeseries", "payload": {"timestamp": "2020-01-01", "values": {"x": 1, "y": 3}}},
    ]
    names, rows = time_series_rows(records)
    assert names == ["x", "y"]
    assert rows == [[1, 3], [2, 4]]
