# Pipeline Core (M1)

This is the first implementation milestone for `01_data_collection`.

## Scope

Implemented in this milestone:

- A shared `PipelineContext` for run-level state and artifact references.
- A common `Stage` contract and `StageResult`.
- A `StageRegistry` for registering and resolving components.
- A sequential `Pipeline` engine with stage-level execution records.
- A small demo that proves different implementations can be composed without changing the engine.
- Unit tests for execution order, artifact passing, registration, and failure handling.

Not implemented yet:

- Hugging Face acquisition.
- Modality-specific extractors and transformers.
- Persistent storage backends.
- Cache/replay and incremental execution.
- Dataset-specific cleaning rules.

Those will be added in subsequent milestones without changing the core stage contract.

## Install

```bash
cd 01_data_collection
python -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
```

## Run the demo

```bash
python -m data_pipeline.demo
```

## Run tests

```bash
pytest -q
```

## Design rule

The engine knows only the `Stage` contract. It must not import or branch on
Weather, CIFAR-10, IMDb, or any other dataset-specific implementation.

Shared behavior belongs in `data_pipeline/core` and `data_pipeline/pipeline`.
Dataset- and modality-specific behavior belongs in extension modules.
