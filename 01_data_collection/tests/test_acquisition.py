from types import SimpleNamespace

from data_pipeline.acquisition.huggingface import HuggingFaceLoader, HuggingFaceLoadConfig


class FakeDataset:
    def __init__(self, rows):
        self.rows = rows
        self.info = SimpleNamespace(
            description="fake",
            citation="",
            homepage="",
            license="MIT",
            features={"text": "string"},
        )

    def __len__(self):
        return len(self.rows)

    def __iter__(self):
        return iter(self.rows)


def test_loader_wraps_datasetdict_without_materializing(monkeypatch):
    import sys
    from types import SimpleNamespace

    fake = {"train": FakeDataset([{"text": "a"}]), "test": FakeDataset([{"text": "b"}])}
    monkeypatch.setitem(sys.modules, "datasets", SimpleNamespace(load_dataset=lambda **kwargs: fake))

    handle = HuggingFaceLoader().load(
        HuggingFaceLoadConfig(dataset_id="org/dataset")
    )

    assert handle.split_names() == ["train", "test"]
    assert handle.split_num_rows("train") == 1
    assert next(handle.iter_split("test")) == {"text": "b"}
    assert handle.metadata["dataset_id"] == "org/dataset"


def test_loader_wraps_selected_split(monkeypatch):
    import sys
    from types import SimpleNamespace

    fake = FakeDataset([{"text": "x"}])
    monkeypatch.setitem(sys.modules, "datasets", SimpleNamespace(load_dataset=lambda **kwargs: fake))

    handle = HuggingFaceLoader().load(
        HuggingFaceLoadConfig(dataset_id="org/dataset", split="train")
    )

    assert handle.split_names() == ["train"]
    assert next(handle.iter_split("train")) == {"text": "x"}
