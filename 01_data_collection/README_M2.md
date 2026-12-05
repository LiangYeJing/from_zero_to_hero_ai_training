# Chapter 01 — Data Collection

## M1/M2: Pipeline Core, Shared Acquisition, Raw Inspection and Storage

This chapter establishes a reusable data pipeline. The design principle is
**shared workflow, modality-specific logic**:

- Acquisition and persistence are shared.
- Extraction, transformation and validation are specialized behind common interfaces.
- Raw data is inspected and profiled **before extraction or cleaning**.
- Dataset revisions, split names and source metadata are recorded for reproducibility.

## 1. Environment

The development environment used for the initial verified run:

- OS: Ubuntu (Linux)
- Python: 3.14.6
- Environment manager: `uv`
- Virtual environment: project-root `.venv`
- Working directory for package commands: `01_data_collection/`

### 1.1 Create and activate the environment

Run from the repository root:

```bash
cd ~/Projects/from_zero_to_hero_ai_training
uv venv .venv
source .venv/bin/activate
```

### 1.2 Install the project

The first M1 installation was run from `01_data_collection/`:

```bash
cd ~/Projects/from_zero_to_hero_ai_training/01_data_collection
uv pip install -e ".[dev]"
```

The M2 installation command was:

```bash
uv pip install -e ".[dev,all]"
```

The initial Hugging Face request exposed a missing SOCKS transport dependency.
The exact diagnostic and repair commands were:

```bash
python - <<'PY'
import httpx2
import socksio

print("httpx2:", httpx2.__version__)
print("socksio:", socksio.__file__)
print("SOCKS support: OK")
PY
```

If the import fails, install SOCKS support for the HTTP client used by the
installed Hugging Face Hub version:

```bash
uv pip install "httpx2[socks]"
```

The project now declares `httpx2[socks]` in the `huggingface` and `all`
extras, and also provides a `requirements.txt` for direct environment setup.

### 1.3 Install from requirements.txt

From the repository root:

```bash
uv pip install -r 01_data_collection/requirements.txt
```

Or from this chapter directory:

```bash
uv pip install -r requirements.txt
```

### 1.4 Run tests

```bash
pytest -q
```

## 2. Verify Hugging Face access with IMDb

The first live dataset used to verify the shared loader was
`stanfordnlp/imdb`.

The exact command used for the successful download and preview was:

```bash
setproxy

python - <<'PY'
from data_pipeline.acquisition.huggingface import (
    HuggingFaceLoader,
    HuggingFaceLoadConfig,
)

config = HuggingFaceLoadConfig(
    dataset_id="stanfordnlp/imdb",
    revision="main",
    streaming=False,
)

loader = HuggingFaceLoader(resolve_revision=True)
handle = loader.load(config)

print("Dataset:", handle.dataset_id)
print("Splits:", handle.split_names())
print("Metadata:", handle.metadata)

for row in handle.iter_split("train", limit=3):
    print(row)
PY
```

Observed result from the successful run:

```text
Dataset: stanfordnlp/imdb
Splits: ['train', 'test', 'unsupervised']
split_num_rows:
  train: 25000
  test: 25000
  unsupervised: 50000
resolved_revision:
  e6281661ce1c48d982bc483cf8a173c1bbeb5d31
```

The first records contain a `text` field and an integer `label`.
The dataset feature metadata identifies the labels as
`ClassLabel(names=['neg', 'pos'])`.

The unauthenticated Hub warning does not mean the download failed. Setting
`HF_TOKEN` is optional for public datasets, but authentication can provide
higher rate limits. Never commit the token to Git.

## 3. Inspect raw data before extraction

This is an explicit stage in our workflow:

```text
Download / Acquisition
        |
        v
Raw Dataset Handle
        |
        v
Raw Inspection / Visualization   <-- inspect what was actually downloaded
        |
        v
Extractor
        |
        v
Transformer / Cleaning
        |
        v
Validator
        |
        v
Storage
```

**Why inspection comes before extraction:** extraction logic should be based
on the actual repository schema and sample content, not assumptions made from
the dataset name. We first inspect splits, feature types, sample records,
image dimensions/content and numeric distributions; only then do we design
the modality-specific extractor and cleaning rules.

### 3.1 Generate an IMDb raw-data report

Run from `01_data_collection/`:

```bash
setproxy

python scripts/inspect_raw_dataset.py \
    --dataset-id stanfordnlp/imdb \
    --revision main \
    --samples 8 \
    --output reports/raw_inspection/imdb \
    --resolve-revision
```

Open the generated report:

```bash
xdg-open reports/raw_inspection/imdb/raw_preview.html
```

The command creates:

```text
reports/raw_inspection/imdb/
├── raw_preview.html
└── raw_profile.json
```

The HTML report contains split summaries, field names and feature types,
raw sample previews, numeric sample distributions and sample-order trend plots when applicable.
Pillow images are embedded as thumbnails when the dataset yields decoded
PIL images. The JSON file records machine-readable profile information.

For streaming datasets, inspection reads only the requested number of
examples from each split; it does not exhaust the stream.

### 3.2 Inspect another dataset

The same command works for another Hugging Face repository:

```bash
python scripts/inspect_raw_dataset.py \
    --dataset-id DATASET_ID \
    --revision main \
    --samples 8 \
    --output reports/raw_inspection/DATASET_NAME
```

If a repository has configurations, pass its configuration name:

```bash
python scripts/inspect_raw_dataset.py \
    --dataset-id DATASET_ID \
    --config-name CONFIG_NAME \
    --samples 8 \
    --output reports/raw_inspection/DATASET_NAME
```

If you only want to inspect a particular split:

```bash
python scripts/inspect_raw_dataset.py \
    --dataset-id stanfordnlp/imdb \
    --split train \
    --samples 8 \
    --output reports/raw_inspection/imdb_train
```

## 4. Shared storage

The storage layer does not depend on whether records originated from weather,
image or text datasets.

Example:

```bash
python - <<'PY'
from data_pipeline.storage.manager import StorageManager

storage = StorageManager("data")

path = storage.save_records(
    [{"text": "example review", "label": 1}],
    dataset_name="demo",
    split="train",
    format="jsonl",
)

print("Saved:", path)
PY
```

Use JSONL for flexible record inspection and Parquet for columnar/tabular
records. Binary assets such as images should be stored separately; records
should retain asset references rather than embedding large binary blobs.

## 5. Current module boundaries

| Stage | Shared or specialized | Responsibility |
|---|---|---|
| Acquisition | Shared | Fetch HF datasets and retain Dataset objects |
| Raw inspection | Shared framework | Profile splits, fields and sample content |
| Extraction | Specialized | Interpret modality-specific raw structure |
| Transformation | Specialized components | Clean/normalize without losing provenance |
| Validation | Shared framework + specialized rules | Check schema and modality-specific quality |
| Storage | Shared | Persist records, assets, metadata and reports |

## 6. Reproducibility notes

- Record the dataset repository ID and resolved commit SHA.
- Record configuration name, split, streaming flag and relevant loader options.
- Keep raw, interim and processed data out of Git; keep code, configs and
  compact reports in Git when appropriate.
- Do not silently remove anomalous samples during inspection.
- Keep train/validation/test semantics from the source dataset unless a
  documented experiment explicitly changes them.
- Do not assume that a dataset repository name guarantees a particular
  schema. Inspect the actual features and examples first.

## 7. Next milestone

M3 will define the shared `BaseExtractor`, `BaseTransformer`, `BaseValidator`
and the common record envelope. The first dataset-specific implementations
will be written only after their raw inspection reports have been reviewed.


## 8. Modality-specific raw inspection

The current dataset declarations are:

- `imdb`: `stanfordnlp/imdb`
- `cifar10`: `p2pfl/CIFAR10`
- `weather`: `thuml/Time-Series-Library`, config `weather`
- `etth1`: same repository, config `ETTh1`, as a power time-series comparison

Install inspection dependencies:

```bash
uv pip install -e ".[inspection]"
```

### 8.1 IMDb text inspection

```bash
setproxy
python scripts/inspect_modality_dataset.py \
    --dataset-id stanfordnlp/imdb \
    --modality text \
    --max-rows 0 \
    --output reports/raw_inspection/imdb
```

### 8.2 CIFAR-10 image inspection

```bash
setproxy
python scripts/inspect_modality_dataset.py \
    --dataset-id p2pfl/CIFAR10 \
    --modality image \
    --max-rows 0 \
    --output reports/raw_inspection/cifar10
```

The report includes an image gallery, class distribution, dimensions, color modes,
and missing/undecodable image counts.

### 8.3 THUML Weather time-series inspection

```bash
setproxy
python scripts/inspect_modality_dataset.py \
    --dataset-id thuml/Time-Series-Library \
    --config-name weather \
    --modality timeseries \
    --time-column date \
    --max-rows 0 \
    --output reports/raw_inspection/weather
```

### 8.4 ETTh1 time-series comparison

```bash
setproxy
python scripts/inspect_modality_dataset.py \
    --dataset-id thuml/Time-Series-Library \
    --config-name ETTh1 \
    --modality timeseries \
    --time-column date \
    --max-rows 0 \
    --output reports/raw_inspection/etth1
```

Time-series reports include the time range, duplicate timestamps, missing-value
counts, descriptive statistics, multivariate plots, and Pearson correlation
matrices. Plot lines may be downsampled to a bounded number of points, while
statistics are computed from all scanned rows.

Each modality inspector writes HTML for human review and JSON for experiment
records. A full scan can take time and memory; start with `--max-rows 2000`
for a quick preview, then run the full scan when ready.


## 9. M2.3: Sampling strategies and quality diagnostics

The modality inspectors support three reproducible sampling strategies:

- `sequential`: take the first N rows. Useful for schema smoke tests, not for judging class balance.
- `random`: deterministic random sampling with a fixed seed. This is the default.
- `stratified`: sample by label to approximately preserve class proportions.

Example: random IMDb preview:

```bash
python scripts/inspect_modality_dataset.py \
    --dataset-id stanfordnlp/imdb \
    --modality text \
    --max-rows 2000 \
    --sampling-strategy random \
    --seed 42 \
    --output reports/raw_inspection/imdb
```

To combine a sampled preview with a full-split label count:

```bash
python scripts/inspect_modality_dataset.py \
    --dataset-id stanfordnlp/imdb \
    --modality text \
    --max-rows 2000 \
    --sampling-strategy random \
    --seed 42 \
    --full-label-counts \
    --output reports/raw_inspection/imdb
```

`--full-label-counts` makes an additional pass over the complete split. Text
length and duplicate-text statistics remain sample-based; the report separates
`label_counts_sample` from `label_counts_full`.

Unlabeled values such as IMDb Unsupervised label `-1` are now represented as
`unlabeled`, not incorrectly mapped to the final class name.

### 9.1 CIFAR-10 class names

If the source does not expose usable ClassLabel names, pass the mapping explicitly:

```bash
python scripts/inspect_modality_dataset.py \
    --dataset-id p2pfl/CIFAR10 \
    --modality image \
    --class-names airplane,automobile,bird,cat,deer,dog,frog,horse,ship,truck \
    --max-rows 2000 \
    --sampling-strategy stratified \
    --seed 42 \
    --output reports/raw_inspection/cifar10
```

### 9.2 Time-series grouped plots

Weather and ETTh1 variables are plotted in separate groups instead of forcing
different physical units onto one shared axis. Reports also include:

- the most common sampling interval;
- duplicate timestamps;
- estimated missing timestamp slots based on the modal interval;
- IQR outlier-candidate counts for numeric variables;
- per-column missing-value counts;
- a Pearson correlation matrix.

IQR results are candidate anomalies, not proof of erroneous data. Missing-slot
estimates depend on the modal interval and require review when multiple valid
sampling frequencies exist.

Plots may be downsampled to keep report sizes manageable. Descriptive,
missing-value and IQR statistics use all scanned rows.


## 10. Dataset Preview: the first step after acquisition

Before writing an Extractor, Cleaner, or modality-specific visualization, run
the generic Dataset Preview. It does not assume that a dataset is text, image,
or time series. It reads the Hugging Face Feature Schema and displays real rows.

```text
Acquire
  |
  v
Dataset Preview  <-- run this first for every new dataset
  |                 Schema + two real examples per split
  v
Raw Inspection     <-- design modality-specific analysis from observed data
  |
  v
Extractor
  |
  v
Transform / Validate
  |
  v
Storage
```

### 10.1 IMDb

```bash
setproxy

python scripts/preview_dataset.py \
    --dataset-id stanfordnlp/imdb \
    --revision main \
    --examples 2 \
    --output reports/dataset_preview/imdb \
    --resolve-revision
```

### 10.2 CIFAR-10

```bash
setproxy

python scripts/preview_dataset.py \
    --dataset-id p2pfl/CIFAR10 \
    --revision main \
    --examples 2 \
    --output reports/dataset_preview/cifar10
```

### 10.3 THUML Weather

```bash
setproxy

python scripts/preview_dataset.py \
    --dataset-id thuml/Time-Series-Library \
    --config-name weather \
    --revision main \
    --examples 2 \
    --output reports/dataset_preview/weather
```

### 10.4 Outputs

For every split, the preview reports:

- row count (which may be unknown for streaming datasets);
- column names and Hugging Face Feature types;
- two real examples;
- runtime Python types for each field;
- structural descriptions for nested values, arrays, images, and other objects;
- text previews (1,200 characters per field by default).

Files:

```text
reports/dataset_preview/<dataset>/
├── dataset_preview.html
├── dataset_preview.json
└── dataset_preview.txt
```

HTML is for browsing, TXT for quick terminal inspection, and JSON for
programmatic use. Image samples are embedded as thumbnails in HTML. JSON stores
image structure metadata such as dimensions and mode, not the binary payload.

### 10.5 Options

```bash
python scripts/preview_dataset.py --help
```

- `--examples`: number of real examples per split (default: 2).
- `--text-limit`: maximum preview characters per text field (default: 1,200).
- `--split`: preview only a selected split.
- `--streaming`: load in streaming mode.
- `--config-name`: select a dataset configuration such as `weather` or `ETTh1`.
- `--output`: report output directory.
- `--resolve-revision`: resolve and record the repository commit SHA.

**Policy: every newly introduced dataset must go through `preview_dataset.py` first. Review its schema and two real examples before implementing dataset-specific inspection, extraction, or cleaning.** Two examples are a structural preview, not a statistical sample; they must not be used to infer class balance or data quality.


## 11. M2.3.1: Time-series sentinels, column aliases, and timestamp localization

The time-series Inspector supports explicitly configured numeric sentinel
values. The Weather configuration declares `-9999`:

```yaml
weather:
  sentinel_values:
    - -9999
```

Run the Weather inspection:

```bash
python scripts/inspect_modality_dataset.py \
    --dataset-id thuml/Time-Series-Library \
    --config-name weather \
    --modality timeseries \
    --time-column date \
    --max-rows 0 \
    --output reports/raw_inspection/weather
```

Other sentinels can be supplied explicitly:

```bash
python scripts/inspect_modality_dataset.py \
    --dataset-id DATASET_ID \
    --config-name CONFIG_NAME \
    --modality timeseries \
    --time-column date \
    --sentinel-values=-9999,-999 \
    --max-rows 0 \
    --output reports/raw_inspection/DATASET_NAME
```

### 11.1 Sentinel-value policy

The Inspector never mutates the source Dataset or overwrites raw records. It:

- counts sentinel occurrences per numeric column;
- records a bounded number of row positions, timestamps, and original values;
- masks sentinels as NaN only in a temporary analysis copy;
- computes numeric summaries, correlations, and IQR candidates from that copy;
- reports native missing values separately from sentinel values.

Consequently, `numeric_summary` and correlation plots are not distorted by
placeholder values such as `-9999`, while the raw data remains unchanged.
Replacement, interpolation, or removal belongs to a later, explicitly recorded
Cleaning step informed by source documentation and experiments.

### 11.2 Column alias matching

Variable groups no longer require exact column-name equality. For example:

```python
{"temperature": ["T", "Tpot", "Tdew"]}
```

matches actual columns such as:

```text
T (degC)
Tpot (K)
Tdew (degC)
```

Matching ignores case, surrounding whitespace, and a trailing parenthesized
unit. The report records resolved columns and unmatched configured names, so
failed grouping is visible instead of silently placing everything in `other`.

### 11.3 Timestamp anomaly localization

In addition to duplicate counts and estimated missing-slot totals, reports
include:

- concrete duplicate timestamp values;
- previous and current timestamps for interval anomalies;
- observed and expected intervals;
- estimated missing slots when the observed interval is an integer multiple
  of the expected interval;
- the number of unparseable timestamps.

At most 100 anomaly examples are stored by default. Use
`--max-anomaly-examples` to change this limit.

The expected interval is inferred from the most common interval in the scanned
data. Multi-frequency, irregular, or intentionally sparse series require
manual interpretation. This diagnostic does not automatically fill timestamps.

### 11.4 Weather report review

After regenerating the Weather report, inspect:

- `sentinel_counts_by_column`: fields containing `-9999`;
- `sentinel_examples`: timestamps and locations of those values;
- `resolved_variable_groups`: whether variables were grouped correctly;
- `unmatched_variable_group_columns`: any configured aliases that did not match;
- `timestamp_anomalies`: concrete gaps and duplicate timestamps;
- `numeric_summary`: verify sentinel values no longer distort analysis.

These diagnostics inform future cleaning decisions; they do not perform cleaning.


### M2.3.1 release notes

- Project version bumped to `0.3.1`.
- The Weather Inspector enables `-9999` sentinel diagnostics by default; other datasets can pass `--sentinel-values` explicitly.
- Sentinels are masked only in a temporary analysis copy; the raw Dataset is not mutated.
- Variable grouping supports matching names after removing trailing unit annotations and reports both resolved and unmatched names.
- Timestamp anomaly reports include concrete timestamps and adjacent intervals.
