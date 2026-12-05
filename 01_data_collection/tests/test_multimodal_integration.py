from data_pipeline.acquisition.local_files import LocalDatasetLoader
from data_pipeline.application import ProcessingPipeline
from data_pipeline.core.contracts import DatasetManifest
from data_pipeline.extractors import (
    ImageClassificationExtractor, TextClassificationExtractor, TimeSeriesRowExtractor,
)
from data_pipeline.preparation import (
    apply_standardization, chronological_split, fit_standardization, fuse_text_datasets,
)
from data_pipeline.storage.assets import LocalAssetStore
from data_pipeline.transformers import SentinelValueTransformer, StripTextTransformer
from data_pipeline.validators import (
    ImageMetadataValidator, NonEmptyTextValidator, TimeSeriesRowValidator,
)


def test_generic_text_extractor_supports_multiple_source_schemas(tmp_path):
    (tmp_path / "train.jsonl").write_text(
        '{"sentence":"  positive text ","label":1}\n', encoding="utf-8"
    )
    handle = LocalDatasetLoader().load(tmp_path, dataset_id="sst2")
    result = ProcessingPipeline(
        extractor=TextClassificationExtractor(text_column="sentence", label_column="label"),
        transformers=[StripTextTransformer()],
        validators=[NonEmptyTextValidator()],
    ).run(
        handle, manifest=DatasetManifest("sst2", "1", "text"),
        split="train", run_id="text",
    )
    assert result.records[0].payload == {"text": "positive text", "label": 1}
    assert "strip_text_whitespace" in result.records[0].provenance.transformations


def test_image_pipeline_keeps_pixels_as_external_asset(tmp_path):
    from PIL import Image
    image = Image.new("RGB", (32, 32), color=(255, 0, 0))
    asset = LocalAssetStore(tmp_path / "assets")
    (tmp_path / "train.jsonl").write_text(
        '{"label":2}\n', encoding="utf-8"
    )
    handle = LocalDatasetLoader().load(tmp_path, dataset_id="tiny-image")
    # Supply an in-memory row handle because JSONL intentionally does not encode image pixels.
    class ImageHandle:
        dataset_id = "tiny-image"
        metadata = {"source_path": "local://tiny-image"}
        streaming = False
        def split_names(self): return ["train"]
        def get_split(self, name): return [{"image": image, "label": 2}]
        def iter_split(self, name, *, limit=None): yield from self.get_split(name)
        def split_num_rows(self, name): return 1
    result = ProcessingPipeline(
        extractor=ImageClassificationExtractor(asset),
        validators=[ImageMetadataValidator()],
    ).run(
        ImageHandle(), manifest=DatasetManifest("tiny-image", "1", "image"),
        split="train", run_id="image",
    )
    assert result.accepted == 1
    assert result.records[0].payload["width"] == 32
    assert (asset.root / result.records[0].payload["asset_ref"]).exists()


def test_timeseries_pipeline_and_sentinel_cleaning(tmp_path):
    (tmp_path / "train.csv").write_text(
        "date,temp,humidity\n2020-01-01,10,20\n2020-01-02,-9999,30\n",
        encoding="utf-8",
    )
    handle = LocalDatasetLoader().load(tmp_path, dataset_id="weather")
    result = ProcessingPipeline(
        extractor=TimeSeriesRowExtractor(time_column="date"),
        transformers=[SentinelValueTransformer()],
        validators=[TimeSeriesRowValidator()],
    ).run(
        handle, manifest=DatasetManifest("weather", "1", "timeseries"),
        split="train", run_id="ts",
    )
    assert result.accepted == 2
    assert result.records[1].payload["values"]["temp"] is None
    assert "sentinel_to_missing" in result.records[1].provenance.transformations


def test_chronological_split_and_train_only_standardization():
    rows = [
        {"timestamp": str(i), "values": {"x": float(i)}}
        for i in range(10)
    ]
    splits = chronological_split(rows, train_ratio=0.6, validation_ratio=0.2)
    assert [r["timestamp"] for r in splits["train"]] == list(map(str, range(6)))
    assert [r["timestamp"] for r in splits["validation"]] == ["6", "7"]
    stats = fit_standardization(splits["train"])
    assert stats["x"]["mean"] == 2.5
    transformed_test = apply_standardization(splits["test"], stats)
    assert transformed_test[0]["values"]["x"] > 0


def test_text_fusion_requires_task_compatibility():
    from data_pipeline.core.contracts import DatasetEnvelope, Provenance
    p = Provenance(source_uri="local://x", source_dataset_id="x")
    imdb = DatasetEnvelope("imdb:0", "text", {"text": "good", "label": 1}, p)
    rotten = DatasetEnvelope("rotten:0", "text", {"text": "great", "label": 1}, p)
    fused = fuse_text_datasets(
        {"imdb": [imdb], "rotten": [rotten]},
        task_by_source={"imdb": "sentiment_binary", "rotten": "sentiment_binary"},
    )
    assert len(fused) == 2 and fused[1].sample_id.startswith("rotten::")
    import pytest
    with pytest.raises(ValueError, match="different task semantics"):
        fuse_text_datasets(
            {"imdb": [imdb], "ag_news": [rotten]},
            task_by_source={"imdb": "sentiment_binary", "ag_news": "topic_classification"},
        )
