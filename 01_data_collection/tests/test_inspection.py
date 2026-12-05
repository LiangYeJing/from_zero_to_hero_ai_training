from pathlib import Path
from types import SimpleNamespace

from data_pipeline.acquisition.handle import DatasetHandle
from data_pipeline.inspection.raw_inspector import RawDatasetInspector


class FakeDataset:
    features = {"text": "Value('string')", "label": "ClassLabel"}

    def __init__(self):
        self.rows = [
            {"text": "A positive example", "label": 1, "score": 0.25},
            {"text": "A negative example", "label": 0, "score": 0.75},
        ]

    def __len__(self):
        return len(self.rows)

    def __iter__(self):
        return iter(self.rows)


def test_raw_inspector_writes_html_and_json(tmp_path):
    handle = DatasetHandle(
        dataset_id="test/dataset",
        splits={"train": FakeDataset()},
        streaming=False,
        metadata={"provider": "test"},
    )
    report = RawDatasetInspector().inspect(
        handle, output_dir=tmp_path, samples_per_split=2
    )

    html_path = Path(report["report_files"]["html"])
    json_path = Path(report["report_files"]["json"])
    assert html_path.exists()
    assert json_path.exists()
    content = html_path.read_text(encoding="utf-8")
    assert "A positive example" in content
    assert "Raw dataset inspection" in content
    assert report["splits"]["train"]["num_rows"] == 2
