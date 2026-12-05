"""A dependency-free demonstration of the shared pipeline contract."""

from data_pipeline import Pipeline, PipelineContext, StageResult
from data_pipeline.stages.base import Stage


class DemoAcquire(Stage):
    name = "acquire"

    def run(self, context: PipelineContext) -> StageResult:
        # Replace this with the shared Hugging Face loader in M2.
        raw_records = [
            {"text": "A first example.", "label": 1},
            {"text": "A second example.", "label": 0},
        ]
        return StageResult(
            artifacts={"raw.records": raw_records},
            metrics={"raw_count": len(raw_records)},
            message="Created demo raw records.",
        )


class DemoExtract(Stage):
    name = "extract"

    def run(self, context: PipelineContext) -> StageResult:
        raw_records = context.require_artifact("raw.records")
        extracted = [{"text": row["text"], "label": row["label"]} for row in raw_records]
        return StageResult(
            artifacts={"extract.records": extracted},
            metrics={"extracted_count": len(extracted)},
            message="Extracted demo text records.",
        )


class DemoValidate(Stage):
    name = "validate"

    def run(self, context: PipelineContext) -> StageResult:
        records = context.require_artifact("extract.records")
        if not records or any(not row.get("text") for row in records):
            raise ValueError("Demo validation failed: empty text found.")
        return StageResult(
            metrics={"validated_count": len(records)},
            message="All demo records passed validation.",
        )


def main() -> None:
    context = PipelineContext(
        dataset_name="demo_text",
        modality="text",
        config={"workspace": "."},
    )
    pipeline = Pipeline([DemoAcquire(), DemoExtract(), DemoValidate()])
    result = pipeline.run(context)

    print(f"Run ID: {result.run_id}")
    print(f"Pipeline status: {result.metadata['pipeline_status']}")
    for item in result.metadata["execution"]:
        print(f"- {item['stage']}: {item['status']} ({item.get('message', '')})")
    print(f"Artifacts: {sorted(result.artifacts)}")


if __name__ == "__main__":
    main()
