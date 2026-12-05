import ast
from pathlib import Path

from data_pipeline.core.contracts import (
    DatasetEnvelope, DatasetManifest, Provenance, StorageReceipt, ValidationReport,
)
from data_pipeline.core.ports import (
    DatasetHandlePort, ExtractorPort, StoragePort, TransformerPort, ValidatorPort,
)


FORBIDDEN_CORE_IMPORT_ROOTS = {
    "datasets", "huggingface_hub", "modelscope", "pandas", "PIL",
    "torch", "torchvision", "tensorflow", "boto3", "google",
}


def test_core_has_no_concrete_provider_or_ml_framework_imports():
    core_dir = Path(__file__).parents[1] / "data_pipeline" / "core"
    violations = []
    for path in core_dir.rglob("*.py"):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            roots = []
            if isinstance(node, ast.Import):
                roots = [alias.name.split(".")[0] for alias in node.names]
            elif isinstance(node, ast.ImportFrom) and node.module:
                roots = [node.module.split(".")[0]]
            for root in roots:
                if root in FORBIDDEN_CORE_IMPORT_ROOTS:
                    violations.append(f"{path.name}: {root}")
    assert not violations, "Core imports infrastructure dependencies: " + ", ".join(violations)


def test_ports_are_structural_and_allow_custom_local_readers():
    class CustomLocalHandle:
        dataset_id = "custom-format"
        metadata = {}
        streaming = False
        def split_names(self):
            return ["train"]
        def get_split(self, name):
            return [{"x": 1}]
        def iter_split(self, name, *, limit=None):
            yield {"x": 1}
        def split_num_rows(self, name):
            return 1

    assert isinstance(CustomLocalHandle(), DatasetHandlePort)

    class CustomTransformer:
        def transform(self, sample, *, context):
            return sample

    assert isinstance(CustomTransformer(), TransformerPort)


def test_envelope_keeps_modality_payload_and_provenance():
    provenance = Provenance(
        source_uri="gdrive://shared-folder/file.csv",
        source_dataset_id="team/private-weather",
        source_version="sha256:abc",
        source_split="train",
        source_sample_id=42,
    )
    sample = DatasetEnvelope(
        sample_id="team-weather-train-42",
        modality="timeseries",
        payload={"timestamp": "2026-01-01T00:00:00", "values": [1.2, 3.4]},
        provenance=provenance,
        raw_payload_ref="raw://team-weather/train/42",
    )
    assert sample.payload["values"] == [1.2, 3.4]
    assert sample.provenance.source_sample_id == 42
    assert sample.raw_payload_ref == "raw://team-weather/train/42"


def test_storage_receipt_and_validation_report_are_provider_neutral():
    report = ValidationReport.success(rows=2)
    receipt = StorageReceipt(uri="s3://bucket/out.parquet", format="parquet", records_written=2)
    assert report.valid and report.metrics["rows"] == 2
    assert receipt.records_written == 2
