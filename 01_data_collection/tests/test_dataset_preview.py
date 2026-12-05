from data_pipeline.acquisition.handle import DatasetHandle
from data_pipeline.inspection.dataset_preview import DatasetPreview


class PreviewDataset:
    features = {
        "text": "Value(dtype='string')",
        "label": "ClassLabel(names=['negative', 'positive'])",
    }
    column_names = ["text", "label"]

    def __init__(self):
        self.rows = [
            {"text": "first example", "label": 0},
            {"text": "second example", "label": 1},
            {"text": "third example", "label": 0},
        ]

    def __len__(self):
        return len(self.rows)

    def __iter__(self):
        return iter(self.rows)

    def __getitem__(self, index):
        return self.rows[index]


def test_dataset_preview_shows_schema_and_two_examples(tmp_path):
    handle = DatasetHandle(
        dataset_id="demo/text",
        splits={"train": PreviewDataset()},
        streaming=False,
        metadata={"provider": "test"},
    )
    report = DatasetPreview().preview(handle, output_dir=tmp_path, examples_per_split=2)
    split = report["splits"]["train"]
    assert split["num_rows"] == 3
    assert split["column_names"] == ["text", "label"]
    assert split["examples_shown"] == 2
    assert split["examples"][0]["fields"]["text"]["value"] == "first example"
    assert (tmp_path / "dataset_preview.html").exists()
    assert (tmp_path / "dataset_preview.json").exists()
    assert (tmp_path / "dataset_preview.txt").exists()
