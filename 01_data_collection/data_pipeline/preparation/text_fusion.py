from __future__ import annotations

from collections.abc import Iterable

from data_pipeline.core.contracts import DatasetEnvelope


def fuse_text_datasets(
    datasets: dict[str, Iterable[DatasetEnvelope]],
    *,
    task_by_source: dict[str, str],
    require_same_task: bool = True,
) -> list[DatasetEnvelope]:
    """Combine text datasets while namespacing IDs and retaining source provenance.

    By default, datasets from different tasks cannot be mixed. This prevents
    accidental fusion of sentiment labels, topic labels, star ratings, and
    unlabeled language-model corpora as if their targets meant the same thing.
    """
    unknown = set(datasets) - set(task_by_source)
    if unknown:
        raise ValueError(f"Missing task declarations for sources: {sorted(unknown)}")
    tasks = {task_by_source[name] for name in datasets}
    if require_same_task and len(tasks) > 1:
        raise ValueError(
            "Cannot fuse datasets with different task semantics: "
            + ", ".join(f"{name}={task_by_source[name]}" for name in datasets)
        )
    fused: list[DatasetEnvelope] = []
    seen: set[str] = set()
    for source_name, records in datasets.items():
        for record in records:
            if record.modality != "text":
                raise ValueError(f"Source {source_name!r} contains non-text sample {record.sample_id}")
            new_id = f"{source_name}::{record.sample_id}"
            if new_id in seen:
                raise ValueError(f"Duplicate fused sample ID: {new_id}")
            seen.add(new_id)
            metadata = dict(record.metadata)
            metadata.update({
                "source_dataset": source_name,
                "task": task_by_source[source_name],
            })
            fused.append(DatasetEnvelope(
                sample_id=new_id, modality="text", payload=dict(record.payload),
                provenance=record.provenance, metadata=metadata,
                raw_payload_ref=record.raw_payload_ref,
            ))
    return fused
