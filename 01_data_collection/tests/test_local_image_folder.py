import pytest

PIL = pytest.importorskip("PIL.Image")
from data_pipeline.acquisition.local_files import LocalImageFolderLoader


def test_local_image_folder_creates_stable_class_mapping_and_splits(tmp_path):
    for split in ("train", "test"):
        for label, color in (("cat", "red"), ("dog", "blue")):
            folder = tmp_path / split / label
            folder.mkdir(parents=True)
            PIL.new("RGB", (8, 8), color=color).save(folder / "sample.png")
    handle = LocalImageFolderLoader().load(tmp_path, dataset_id="tiny-cifar")
    assert handle.split_names() == ["test", "train"]
    assert handle.metadata["class_names"] == ["cat", "dog"]
    assert handle.get_split("train")[0]["image"].size == (8, 8)
    assert handle.get_split("train")[0]["label"] in (0, 1)
