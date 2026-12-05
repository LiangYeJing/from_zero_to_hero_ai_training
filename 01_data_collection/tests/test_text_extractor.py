from data_pipeline.core.contracts import DatasetManifest, ExecutionContext, Provenance
from data_pipeline.extractors import TextClassificationExtractor


def test_text_extractor_normalizes_numeric_csv_label():
    extractor = TextClassificationExtractor()
    context = ExecutionContext("run", DatasetManifest("csv-text", "1", "text"))
    provenance = Provenance("local://data", "csv-text", source_split="train", source_sample_id=0)
    sample = extractor.extract(
        {"text": "review", "label": "1"}, context=context, provenance=provenance,
    )
    assert sample.payload["label"] == 1
    assert isinstance(sample.payload["label"], int)
