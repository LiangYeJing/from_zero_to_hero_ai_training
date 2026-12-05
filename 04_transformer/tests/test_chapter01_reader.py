import json

import pytest

from transformer_chapter.data.chapter01_reader import (
    read_labeled_text,
    read_processed_jsonl,
    read_unlabeled_text,
)


def write_records(path, records):
    path.write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in records),
        encoding="utf-8",
    )


def test_read_labeled_and_unlabeled_envelopes(tmp_path):
    path = tmp_path / "train.jsonl"
    records = [
        {
            "sample_id": "imdb:train:0",
            "modality": "text",
            "payload": {"text": "good movie", "label": 1},
            "metadata": {"label_name": "positive"},
        },
        {
            "sample_id": "wiki:train:1",
            "modality": "text",
            "payload": {"text": "some corpus text"},
            "metadata": {},
        },
    ]
    write_records(path, records)

    assert len(read_processed_jsonl(path)) == 2
    assert read_labeled_text(path)[0][1:] == ("good movie", "1")
    assert read_unlabeled_text(path)[1][1] == "some corpus text"


def test_reader_rejects_wrong_modality(tmp_path):
    path = tmp_path / "bad.jsonl"
    write_records(path, [{
        "sample_id": "image:1",
        "modality": "image",
        "payload": {},
    }])
    with pytest.raises(ValueError, match="模态不匹配"):
        read_processed_jsonl(path)
