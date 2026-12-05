# Chapter 01 — Data Collection and Preparation
## M3 + M4 Completion Record

This chapter is considered complete when the project can inspect, process,
validate, and persist text, image, and time-series data through a consistent
pipeline while keeping modality-specific behavior explicit.

## M3 — Pipeline foundation

M3 establishes:

- Minimal, provider-independent local data entry.
- Schema-first raw preview before extraction.
- `DatasetEnvelope`, `DatasetManifest`, and sample-level `Provenance`.
- Structural Ports for dataset handles, extractors, transformers, validators,
  and storage.
- Constructor-injected `ProcessingPipeline`.
- Structured accepted/rejected outcomes and validation issues.
- Reusable JSONL/Parquet storage and a separate binary asset store.
- Architecture tests enforcing inward dependencies.

## M4 — Multimodal dataset integration

M4 demonstrates the same processing contract across three data families.

### Text / NLP

Dataset recipes:

| Dataset | Task | Expected columns |
|---|---|---|
| IMDb | Binary sentiment | `text`, `label` |
| Rotten Tomatoes | Binary sentiment | `text`, `label` |
| GLUE SST-2 | Binary sentiment | `sentence`, `label` |
| AG News | Topic classification | `text`, `label` |
| Yelp Review Full | 5-class review rating | `text`, `label` |
| WikiText-2 raw | Language-modeling corpus | `text` |

Dataset cards and source references:

- [IMDb](https://huggingface.co/datasets/stanfordnlp/imdb)
- [Rotten Tomatoes](https://huggingface.co/datasets/cornell-movie-review-data/rotten_tomatoes)
- [GLUE / SST-2](https://huggingface.co/datasets/nyu-mll/glue)
- [AG News](https://huggingface.co/datasets/fancyzhx/ag_news)
- [Yelp Review Full](https://huggingface.co/datasets/Yelp/yelp_review_full)
- [WikiText](https://huggingface.co/datasets/Salesforce/wikitext)

Check each dataset card before use or redistribution. In particular, Rotten
Tomatoes currently reports an unknown license; Yelp specifies an external
Yelp dataset agreement; WikiText lists CC-BY-SA-3.0 and GFDL. Do not infer
permission to redistribute from availability on the Hub.

These datasets are not automatically merged into one label space. Fusion is
allowed only when task semantics are compatible and is explicit through
`fuse_text_datasets`. Sentiment labels, topic labels, star ratings, and
unlabeled language-modeling text remain distinct tasks.

### Images / CNN and ViT

CIFAR-10 recipe uses `p2pfl/CIFAR10` with `image` and `label` fields
([dataset card](https://huggingface.co/datasets/p2pfl/CIFAR10), which lists MIT).
For local image folders, use `root/{train,test}/class_name/image.ext`; class IDs
are generated from sorted class names and shared across splits. The
Extractor stores original image bytes in the asset store and writes only an
asset reference plus dimensions/mode/label into the sample payload. Resize,
augmentation, and normalization are intentionally not performed in data
ingestion; those are training-time transforms and must not mutate raw assets.

### Time series / LSTM and forecasting models

Weather, ETTh1, ETTh2, ETTm1, and ETTm2 recipes use the THUML
Time-Series-Library dataset configurations ([dataset card](https://huggingface.co/datasets/thuml/Time-Series-Library),
which lists CC-BY-4.0). The Extractor produces a timestamp
and named numeric values. Sentinel values are mapped to missing values only
when explicitly configured.

When a TSLib recipe exposes the full series as one split, the recipe runner
first previews the raw series, then derives chronological 70/10/20
train/validation/test partitions. `--split train`, `--split validation`, and
`--split test` select the corresponding partition. `chronological_split`
preserves order. `fit_standardization` computes per-feature statistics from
training observations only; those statistics can then be applied to
validation/test with `apply_standardization`. No random split is used for
forecasting data.

## Inspect first, process second

For Hugging Face recipes:

```bash
# 1. Download/load and create a raw schema report only.
python scripts/run_dataset_recipe.py imdb

# 2. Open reports/raw_inspection/imdb/dataset_preview.html.
#    Check split names, feature schema, actual examples and data types.

# 3. Only after review, explicitly run extraction and validation.
python scripts/run_dataset_recipe.py imdb --process --split train --limit 1000
```

For a local dataset:

```bash
python scripts/run_dataset_recipe.py weather \
  --source local --path ./data/raw/weather --preview-only

python scripts/run_dataset_recipe.py weather \
  --source local --path ./data/raw/weather --process --split data
```

Other examples:

```bash
python scripts/run_dataset_recipe.py cifar10
python scripts/run_dataset_recipe.py cifar10 --process --split train --limit 1000

python scripts/run_dataset_recipe.py etth1
python scripts/run_dataset_recipe.py etth1 --process --split train --limit 1000

python scripts/run_dataset_recipe.py rotten_tomatoes
python scripts/run_dataset_recipe.py sst2
python scripts/run_dataset_recipe.py ag_news
python scripts/run_dataset_recipe.py yelp_review_full
python scripts/run_dataset_recipe.py wikitext2
```

The preview-only invocation is the default. `--process` is required to run
extract/transform/validate. This makes the inspect-before-cleaning rule
operational rather than merely documentary.

## Outputs

- `reports/raw_inspection/<dataset>/dataset_preview.html`
- `reports/raw_inspection/<dataset>/dataset_preview.json`
- `reports/raw_inspection/<dataset>/dataset_preview.txt`
- `data/processed/<dataset>/<split>.jsonl` or `.parquet`
- `data/processed/assets/` for image binaries
- `data/processed/reports/<dataset>/<split>_processing_report.json`

Raw datasets are not overwritten. Image pixels are stored separately from
tabular metadata. The processed sample retains sample ID, modality, payload,
provenance, and metadata.

## Reproducibility and safeguards

- Record the dataset identifier and resolved revision when available.
- Inspect the actual schema before selecting field mappings.
- Keep source train/validation/test splits when provided.
- For forecasting datasets without official splits, use chronological splitting.
- Fit normalization statistics on train only; never fit on validation/test.
- Do not silently drop outliers. Record missing/sentinel handling as a
  transformation and preserve the original source.
- Do not fuse incompatible NLP task labels.
- Verify each dataset's current license and redistribution terms before
  redistributing it. A dataset being downloadable does not imply redistribution
  permission.

## Verification

Run the full test suite:

```bash
pytest -q
```

M3/M4 completion checks:

- Text, image, and time-series samples satisfy the same outer Envelope contract.
- Each modality has its own Extractor and Validator.
- Common processing orchestration is reused without modality branches.
- Image assets are not embedded as huge JSON blobs.
- Time-series split and normalization helpers prevent temporal leakage.
- Multi-source text fusion preserves source identity and rejects incompatible
  task semantics.
- Core does not import provider SDKs or ML frameworks.

## Deliberate non-goals

This chapter does not implement dataset download management, cloud-drive
connectors, model training, tokenization, image augmentation, model-specific
window generation, or inference. Those belong to acquisition outside this
pipeline, the next tokenizer/training chapters, or later task-specific work.


### Explicit multi-source NLP fusion

Use the helper only when the datasets share the same task semantics:

```python
from data_pipeline.preparation import fuse_text_datasets

combined = fuse_text_datasets(
    {"imdb": imdb_records, "rotten_tomatoes": rotten_tomatoes_records},
    task_by_source={
        "imdb": "binary_sentiment",
        "rotten_tomatoes": "binary_sentiment",
    },
)
```

Every fused sample receives a source-namespaced ID and keeps its original
Provenance. Yelp's 1–5 star ratings, AG News topic labels, and unlabeled
WikiText must not be mixed into the same supervised target space.
