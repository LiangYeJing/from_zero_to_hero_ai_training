from data_pipeline.acquisition.local_files import LocalDatasetLoader
from data_pipeline.application import ProcessingPipeline
from data_pipeline.core.contracts import (
    DatasetEnvelope, DatasetManifest, ExecutionContext, Provenance,
    ValidationIssue, ValidationReport,
)
from data_pipeline.extractors import IMDbExtractor
from data_pipeline.transformers import StripTextTransformer
from data_pipeline.validators import NonEmptyTextValidator


def test_imdb_extractor_transform_validate_end_to_end(tmp_path):
    train = tmp_path / "train.jsonl"
    train.write_text(
        '{"text":"  Great film.  ","label":1}\n'
        '{"text":"Bad film.","label":0}\n',
        encoding="utf-8",
    )
    handle = LocalDatasetLoader().load(tmp_path, dataset_id="imdb")
    manifest = DatasetManifest(dataset_id="imdb", version="1", modality="text")
    pipeline = ProcessingPipeline(
        extractor=IMDbExtractor(),
        transformers=[StripTextTransformer()],
        validators=[NonEmptyTextValidator()],
    )
    result = pipeline.run(
        handle, manifest=manifest, split="train", run_id="test-run",
    )
    assert result.accepted == 2
    assert result.rejected == 0
    assert result.records[0].payload["text"] == "Great film."
    assert result.records[0].payload["label"] == 1
    assert result.records[0].provenance.source_sample_id == 0
    assert result.records[0].sample_id == "imdb:train:0"


def test_invalid_samples_are_rejected_and_reported(tmp_path):
    (tmp_path / "train.jsonl").write_text(
        '{"text":"   ","label":1}\n{"text":"Valid","label":0}\n',
        encoding="utf-8",
    )
    handle = LocalDatasetLoader().load(tmp_path, dataset_id="imdb")
    pipeline = ProcessingPipeline(
        extractor=IMDbExtractor(),
        transformers=[StripTextTransformer()],
        validators=[NonEmptyTextValidator()],
    )
    result = pipeline.run(
        handle,
        manifest=DatasetManifest(dataset_id="imdb", version="1", modality="text"),
        split="train",
        run_id="test-run",
    )
    assert result.accepted == 1
    assert result.rejected == 1
    assert result.issues[0].code == "empty_text"


def test_extractor_can_be_replaced_without_changing_processing_pipeline(tmp_path):
    (tmp_path / "train.jsonl").write_text('{"body":"custom payload"}\n', encoding="utf-8")
    handle = LocalDatasetLoader().load(tmp_path, dataset_id="custom")

    class CustomExtractor:
        def extract(self, raw_record, *, context, provenance):
            return DatasetEnvelope(
                sample_id="custom:0",
                modality="text",
                payload={"text": raw_record["body"]},
                provenance=provenance,
            )

    pipeline = ProcessingPipeline(extractor=CustomExtractor())
    result = pipeline.run(
        handle,
        manifest=DatasetManifest(dataset_id="custom", version="1", modality="text"),
        split="train",
        run_id="custom-run",
    )
    assert result.records[0].payload["text"] == "custom payload"
