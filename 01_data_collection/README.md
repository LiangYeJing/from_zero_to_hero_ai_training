# Chapter 01: Data Collection & Preparation

> Data is the starting point of model learning. Don't rush into training. First, understand what we are training on and what the data actually represents.

## 1. Objectives

This chapter focuses on data-related challenges that arise before AI model training begins.

Before starting any training process, we need to collect, organize, analyze, clean, deduplicate, and standardize datasets, while establishing a reusable data management pipeline.

The goal is not simply to download as many datasets as possible. Instead, through hands-on data processing, we aim to understand how different data sources, dataset sizes, data distributions, and data quality affect subsequent model training.

This chapter focuses on three categories of data:

1. **Time Series Data:** Weather and other multivariate time-series datasets for future experiments with LSTM, GRU, Transformer, and other models.
2. **Image Data:** Image datasets for future experiments with CNN, ViT, and other computer vision models.
3. **Text Data:** Multi-source text datasets for future NLP tasks, small language models, and Transformer-based architectures.

Ultimately, we aim to establish a complete pipeline from raw data acquisition to standardized datasets.

```
Hugging Face Datasets
        |
        v
  Data Acquisition
        |
        v
  Raw Data Storage
        |
        v
  Data Inspection
        |
        v
  Data Cleaning
        |
        v
  Data Deduplication
        |
        v
  Data Analysis
        |
        v
  Data Validation
        |
        v
  Processed Datasets
        |
        v
  Dataset Adapters
```

## 2. Dataset Selection

### 2.1 Time Series: Time-Series Data

This category is primarily intended for studying time-series forecasting, long-sequence modeling, and multivariate temporal dependencies.

**Data Source:** [Hugging Face - THUML Time-Series-Library](https://huggingface.co/datasets/thuml/Time-Series-Library)

This collection contains several classical time-series benchmark datasets.

| Dataset     | Data Type                    | Main Application              |
| ----------- | ---------------------------- | ----------------------------- |
| Weather     | Multivariate weather data    | Weather forecasting           |
| ETTh1       | Transformer electricity data | Hourly forecasting            |
| ETTh2       | Transformer electricity data | Hourly forecasting            |
| ETTm1       | Transformer electricity data | 15-minute forecasting         |
| ETTm2       | Transformer electricity data | 15-minute forecasting         |
| Electricity | Electricity consumption data | Multivariate load forecasting |
| Traffic     | Traffic flow data            | Traffic forecasting           |

Main research topics:

- Checking timestamp integrity.
- Inspecting sampling intervals and temporal continuity.
- Detecting missing values and outliers.
- Multivariate statistical analysis.
- Correlation analysis between variables.
- Analyzing distribution changes across different time periods.
- Chronological splitting into training, validation, and test sets.

**Important considerations:**

1. Time-series data must not be randomly shuffled before splitting into training and test sets.
2. Normalization parameters must be calculated using the training set only.
3. Outliers should not be removed indiscriminately. Their practical significance must be evaluated first.
4. All missing-value handling operations must be documented to avoid concealing problems in the original data.

Future model directions:

- LSTM
- GRU
- RNN
- Transformer
- iTransformer

### 2.2 Image: Image Data

This category is intended for studying image classification, visual feature extraction, and performance differences between various vision architectures.

**Initial dataset:**

| Dataset  | Hugging Face ID | Number of Images | Main Application     |
| -------- | --------------- | ---------------- | -------------------- |
| CIFAR-10 | `p2pfl/CIFAR10` | 60,000           | Image classification |

Data source:

- [CIFAR-10](https://huggingface.co/datasets/p2pfl/CIFAR10)

CIFAR-10 contains RGB images belonging to 10 classes:

- Training set: 50,000 images.
- Test set: 10,000 images.
- Image resolution: 32 × 32.
- Image channels: RGB.

Main research topics:

- Image resolution and channel inspection.
- Image format validation.
- Corrupted image detection.
- Duplicate and near-duplicate image detection.
- Pixel value range and channel distribution analysis.
- Class distribution analysis.
- Image visualization and manual sample inspection.

**Important considerations:**

1. Original images must not be overwritten simply because subsequent models require different input resolutions.
2. Operations such as Resize, Crop, and Normalization should be separated from raw data processing.
3. Data augmentation belongs to subsequent model-specific experiments and should not directly modify the original dataset.
4. The official test set must remain independent and must not be used for training-time data augmentation or hyperparameter selection.

Future model directions:

- CNN
- ResNet
- ViT
- Other vision architectures

### 2.3 Text: Multi-Source Text Data

Text data is one of the most important components of this project.

We aim to establish a text dataset ecosystem covering multiple sources, domains, and tasks. Through independent training and multi-source fusion experiments, we want to investigate how data sources, text distributions, data quality, and data diversity affect NLP models.

Text datasets are divided into three levels.

#### A. Language Modeling Corpus: Pretraining Data

These datasets are intended for studying the fundamental training process of language models, including Tokenization, Vocabulary Construction, Embedding, and Next Token Prediction.

| Dataset      | Hugging Face ID             | Main Characteristics                             |
| ------------ | --------------------------- | ------------------------------------------------ |
| WikiText-2   | `Salesforce/wikitext`       | Small-scale Wikipedia corpus                     |
| WikiText-103 | `Salesforce/wikitext`       | Large-scale Wikipedia corpus                     |
| TinyStories  | `roneneldan/TinyStories`    | Short stories designed for small language models |
| FineWeb-Edu  | `HuggingFaceFW/fineweb-edu` | Educational web text                             |

Data sources:

- [WikiText](https://huggingface.co/datasets/Salesforce/wikitext)
- [TinyStories](https://huggingface.co/datasets/roneneldan/TinyStories)
- [FineWeb-Edu](https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu)

Initial priorities:

1. **WikiText-2:** Establish the basic text processing pipeline.
2. **TinyStories:** Investigate the effects of different writing styles and text distributions.
3. **WikiText-103:** Study the impact of increasing dataset size.
4. **FineWeb-Edu:** Introduce small subsets in later stages to investigate web text filtering and multi-source corpus fusion.

FineWeb-Edu is relatively large. We will not download the entire dataset during the initial stage. Instead, we can use Hugging Face Streaming or retrieve a specified subset.

#### B. Downstream NLP Tasks

These datasets are intended for studying text classification, sentiment analysis, and topic classification.

| Dataset         | Hugging Face ID                             | Task                                     | Labels              |
| --------------- | ------------------------------------------- | ---------------------------------------- | ------------------- |
| IMDb            | `stanfordnlp/imdb`                          | Movie review sentiment analysis          | Positive / Negative |
| SST-2           | `stanfordnlp/sst2`                          | Sentence-level sentiment classification  | Positive / Negative |
| Rotten Tomatoes | `cornell-movie-review-data/rotten_tomatoes` | Review sentiment classification          | Positive / Negative |
| Yelp Polarity   | `fancyzhx/yelp_polarity`                    | Business review sentiment classification | Positive / Negative |
| AG News         | `fancyzhx/ag_news`                          | News topic classification                | 4 classes           |

Data sources:

- [IMDb](https://huggingface.co/datasets/stanfordnlp/imdb)
- [SST-2](https://huggingface.co/datasets/stanfordnlp/sst2)
- [Rotten Tomatoes](https://huggingface.co/datasets/cornell-movie-review-data/rotten_tomatoes)
- [Yelp Polarity](https://huggingface.co/datasets/fancyzhx/yelp_polarity)
- [AG News](https://huggingface.co/datasets/fancyzhx/ag_news)

IMDb, SST-2, Rotten Tomatoes, and Yelp can serve as the foundation for multi-source sentiment classification experiments.

AG News will be treated as an independent topic classification task. Its labels must not be directly mixed with sentiment classification labels.

#### C. Instruction & Reasoning Data

These datasets will be introduced in later stages to investigate instruction following, question answering, and reasoning capabilities in small language models.

Planned data categories include:

- Instruction-following datasets.
- Question-answering datasets.
- Multi-turn conversational datasets.
- Mathematical and logical reasoning datasets.

These datasets will not be a primary download target at this stage. We will introduce them after establishing the fundamental language model training pipeline.

## 3. Multi-Source Text Data Fusion

Multi-source text data fusion is one of the major research directions of this project.

Single-source and multi-source training may produce different data distributions and generalization behaviors.

We want to investigate these differences through controlled experiments rather than simply concatenating multiple datasets.

### 3.1 Single-Source Experiments

Train independent models using individual datasets:

```
IMDb            -> Model A
SST-2           -> Model B
Rotten Tomatoes -> Model C
Yelp            -> Model D
```

Investigate how text characteristics, dataset size, class distribution, and data quality from different sources affect model training.

### 3.2 Multi-Source Fusion Experiments

Convert task-compatible datasets into a unified format:

[
D_{\mathrm{mix}}=D_1\cup D_2\cup D_3\cup D_4
]

Train on the resulting fused dataset to investigate whether combining different sources can improve model generalization.

### 3.3 Data Proportion Control

Control the contribution of each data source:

[
D_{\mathrm{mix}}=\sum_{i=1}^{n}\alpha_iD_i
]

where:

[
\sum_{i=1}^{n}\alpha_i=1
]

By adjusting the proportions of different data sources, we can investigate:

- The contribution of each individual source.
- How source proportions affect model performance.
- Differences in data distributions.
- Potential negative transfer between different sources.
- The relationship between data diversity and model generalization.

### 3.4 Cross-Source Generalization

For example:

| Training Dataset               | Test Dataset    |
| ------------------------------ | --------------- |
| IMDb                           | Rotten Tomatoes |
| Rotten Tomatoes                | Yelp            |
| IMDb + SST-2                   | Yelp            |
| IMDb + Rotten Tomatoes + SST-2 | Yelp            |

The objective is to investigate whether a model has actually learned task-relevant features or has merely memorized the linguistic patterns and expression styles of a particular dataset.

Important considerations:

- Detect duplicate samples across different sources.
- Detect near-duplicate reviews and highly similar texts.
- Prevent content leakage between training and test sets.
- Ensure consistent label definitions for cross-source evaluation.
- Do not attribute improvements caused by increased dataset size directly to source diversity.

Experiments should include controlled comparisons with fixed total training sample counts and fixed computational budgets.

### 3.5 Pretraining Corpus Fusion

Language model pretraining and downstream supervised learning are two separate experimental tracks.

For example:

```
WikiText-2
    |
    +------+
           |
TinyStories+----> Multi-source Pretraining Corpus
           |
FineWeb-Edu
```

Through unified text formatting, deduplication, quality filtering, and sampling ratio control, we can construct multi-source pretraining corpora.

The goal is to investigate how texts from different sources, writing styles, and domains affect small language models.

**Important:** Downstream classification datasets should not simply be treated as ordinary pretraining text and mixed into pretraining corpora. Their labels, task formats, and intended usage must be explicitly considered.

## 4. Data Collection and Processing Standards

### 4.1 Raw Data Must Never Be Overwritten

Data storage is divided into three stages:

| Directory    | Purpose                                                 |
| ------------ | ------------------------------------------------------- |
| `raw/`       | Original downloaded data; must not be modified directly |
| `interim/`   | Intermediate processing results                         |
| `processed/` | Standardized datasets that have passed quality checks   |

All data cleaning operations must be documented.

### 4.2 Data Source Metadata

Each dataset should record:

- Dataset Name.
- Hugging Face Dataset ID.
- Dataset Configuration.
- Dataset Revision / Version.
- License.
- Download Date.
- Original Split.
- Original Sample Count.
- Processed Sample Count.
- Cleaning Operations.

If a dataset does not explicitly provide certain information, it should be marked as `Unknown` rather than inferred.

### 4.3 Data Quality Inspection

**Time Series**

- Missing value ratio.
- Duplicate timestamps.
- Temporal continuity.
- Outlier distribution.
- Variable statistics.
- Time range and sampling frequency.

**Images**

- Image resolution.
- Image channels.
- File formats.
- Corrupted images.
- Duplicate images.
- Class distribution.
- Pixel value distribution.

**Text**

- Empty texts.
- Duplicate texts.
- Near-duplicate texts.
- Text length distribution.
- Abnormal characters.
- Language distribution.
- Label distribution.
- Distribution differences across data sources.

### 4.4 Data Cleaning Principles

We should not indiscriminately remove all anomalous samples simply to make a dataset look cleaner. Every cleaning operation must have a clear justification.

For example:

- Whether missing values should be imputed depends on the missingness mechanism and the task.
- Whether outliers should be removed depends on whether they represent genuine observations or data errors.
- Whether special characters should be removed from text depends on whether they carry meaningful semantic information.
- Whether images should be resized depends on the requirements of subsequent tasks and model inputs.

**The purpose of data cleaning is not to make data look tidy, but to make it more suitable for the target task while preserving as much original information as possible.**

## 5. Unified Data Schema

Data from different sources should be converted into a unified data management format.

### 5.1 Time Series

```
{
    "timestamp": "2024-01-01 00:00:00",
    "features": {
        "temperature": 12.5,
        "humidity": 65.0,
        "wind_speed": 3.2
    },
    "source": "weather"
}
```

This is only an example schema. Actual fields should be determined by the dataset itself.

### 5.2 Images

```
{
    "id": "image_000001",
    "image": "...",
    "label": 0,
    "source": "cifar10",
    "split": "train"
}
```

### 5.3 Downstream Text Tasks

```
{
    "id": "unique_sample_id",
    "text": "The original text content",
    "label": 1,
    "task": "sentiment_classification",
    "source": "imdb",
    "split": "train",
    "language": "en"
}
```

### 5.4 Pretraining Text

```
{
    "id": "unique_sample_id",
    "text": "The original text content",
    "source": "wikitext",
    "split": "train",
    "language": "en",
    "task": "causal_language_modeling"
}
```

A unified schema does not mean discarding original fields.

Original fields, labels, and source information must be preserved for traceability.

## 6. Project Directory Structure

```
01_data_collection/
│
├── README.md
│
├── configs/
│   └── datasets.yaml
│
├── scripts/
│   ├── download_datasets.py
│   ├── inspect_datasets.py
│   ├── clean_timeseries.py
│   ├── clean_images.py
│   ├── clean_text.py
│   └── generate_reports.py
│
├── src/
│   ├── download/
│   │   └── huggingface_loader.py
│   │
│   ├── inspection/
│   │   ├── statistics.py
│   │   └── visualization.py
│   │
│   ├── cleaning/
│   │   ├── timeseries.py
│   │   ├── images.py
│   │   └── text.py
│   │
│   └── validation/
│       ├── schema.py
│       └── quality.py
│
├── data/
│   ├── raw/
│   │   ├── timeseries/
│   │   ├── images/
│   │   └── text/
│   │       ├── pretraining/
│   │       │   ├── wikitext/
│   │       │   ├── tinystories/
│   │       │   └── fineweb_edu/
│   │       │
│   │       └── downstream/
│   │           ├── imdb/
│   │           ├── sst2/
│   │           ├── rotten_tomatoes/
│   │           ├── yelp/
│   │           └── ag_news/
│   │
│   ├── interim/
│   │   ├── timeseries/
│   │   ├── images/
│   │   └── text/
│   │
│   └── processed/
│       ├── timeseries/
│       ├── images/
│       └── text/
│           ├── pretraining/
│           ├── single_source/
│           └── multi_source/
│
├── reports/
│   ├── timeseries/
│   ├── images/
│   └── text/
│       ├── source_statistics/
│       ├── quality_analysis/
│       ├── distribution_analysis/
│       └── fusion_analysis/
│
└── tests/
    ├── test_timeseries.py
    ├── test_images.py
    └── test_text.py
```

## 7. Implementation Roadmap

This chapter is divided into four milestones.

### M1: Dataset Acquisition

Dataset collection and initial inspection.

- Retrieve datasets from Hugging Face.
- Record dataset sources, versions, and licenses.
- Preserve original datasets.
- Inspect dataset sizes, fields, and data types.
- Generate initial dataset statistics reports.

**Deliverables:** Original datasets and their metadata records.

### M2: Data Inspection & Analysis

Data quality analysis.

- Missing value, duplicate, and outlier analysis.
- Class distribution statistics.
- Text length distribution.
- Image resolution and pixel distribution.
- Time-series trends and variable correlations.
- Cross-source data distribution comparisons.

**Deliverables:** Data quality reports and visualizations.

### M3: Data Cleaning & Validation

Data cleaning and quality validation.

- Implement cleaning pipelines for all three data categories.
- Implement duplicate and near-duplicate detection.
- Record changes before and after cleaning.
- Establish unified data schemas.
- Implement automated data quality checks.

**Deliverables:** Cleaned intermediate datasets, validation results, and cleaning records.

### M4: Dataset Standardization

Standardized dataset construction.

- Pin dataset versions and processing configurations.
- Complete training, validation, and test splits.
- Build single-source and multi-source text datasets.
- Generate dataset statistics reports.
- Provide data interfaces for subsequent models.

**Deliverables:** Standardized datasets and complete data processing records.

## 8. Experimental Standards

Every data processing operation should be able to answer the following questions:

1. What is the original data, and where did it come from?
2. How large is the dataset, and what does its distribution look like?
3. What problems exist in the data, and why do we consider them problematic?
4. What cleaning operations were performed, and what justified them?
5. How many samples were removed or modified, and how did the distribution change?
6. How might these operations affect subsequent model training?
7. How can we ensure that the experiment is reproducible?

As much as possible, every experiment should preserve:

- Dataset versions.
- Data processing configurations.
- Random seeds.
- Data split records.
- Cleaning operation records.
- Data quality reports.
- Statistics before and after data processing.

One principle deserves particular attention:

**Do not automatically delete missing values, do not blindly clip outliers, and do not immediately apply oversampling just because class distributions are imbalanced.**

Analyze first, then decide.

## 9. Final Goals

After completing this chapter, we should have:

- Original datasets covering all three data categories.
- A complete dataset acquisition and source management mechanism.
- Reusable data inspection and cleaning pipelines.
- Data quality analysis and visualization reports.
- Standardized data storage formats.
- Single-source and multi-source text datasets.
- Reproducible data splits and processing records.
- A foundation for data loading across different future model architectures.

This chapter does not cover model training, Tokenizer training, model architecture design, or optimizer implementation. These topics will be addressed in subsequent chapters.

## 10. Final Thoughts

**Data is the starting point of model learning, but more data is not always better, and cleaner data is not always better either.**

We need to understand the origin, distribution, and quality of our data, as well as its relationship with the target task.

For a single source, we need to understand what it can offer. For multiple sources, we need to understand whether they complement each other or potentially introduce conflicts.

We should not collect data merely for the sake of training, nor should we clean data simply for the sake of cleaning it.

Understand the data first. Then decide how to use it.

**First, find Ji Xiaolan in the data. Find the data that tells the truth. Then let the model give us its answers.**

## M3.1 Architecture: Dependency Inversion and Third-Party Extensions

This project is not a collection of integrations for a fixed set of download
platforms. It is an extensible data pipeline where users can plug in arbitrary
data sources, processing logic, and storage systems.

### What Dependency Inversion means here

- Core owns stable domain contracts and ports. It imports no provider SDK,
  cloud SDK, data-processing framework, or ML framework.
- Adapters live outside Core and implement those ports. An adapter may depend
  on a provider SDK; Core must never depend back on an adapter.
- Application orchestration depends only on ports.
- A bootstrap/composition root wires concrete implementations at startup,
  preferably through constructor injection.
- Third parties can implement the interfaces in their own package or private
  repository. They do not need to modify this project's Core.

Hugging Face, ModelScope, Baidu Netdisk, local files, Google Drive, S3,
company data lakes, databases, and private HTTP APIs are therefore optional
adapters or integration mechanisms, not built-in Core concepts. Adding a
source must not require changing the Pipeline Runner or Core.

### Keep provider names out of closed Core enums

`SourceLocation.kind` is an open string and `uri` is an opaque locator. Core
does not maintain a closed `huggingface | baidu | gdrive` enum or branch on
provider names. The bootstrap layer selects and injects adapters from external
configuration.

If Baidu Netdisk does not offer a suitable programmatic integration for a
given workflow, users can download externally and use a Local File Adapter.
The Core contract remains unchanged.

### Credentials and private enterprise data

- A manifest stores source identity, version, and non-sensitive options only.
  It must not contain passwords, access tokens, cookies, or share extraction codes.
- Credentials are supplied through an external Secret Provider or the
  organization's own authentication mechanism.
- Access control, audit, redaction, and retention policies for private company
  data belong to the relevant adapter and organizational policy. Core does not
  assume all datasets are public.
- Logs and provenance must never contain credentials or sensitive raw content.

### Core contracts

New modules `data_pipeline.core.contracts` and `data_pipeline.core.ports` define:

- `DatasetManifest` / `SourceLocation`: dataset identity, version, modality,
  sources, and license metadata.
- `DatasetEnvelope`: a stable outer sample contract with modality-specific payload.
- `Provenance`: sample-level source, split, raw sample ID, version, and transform lineage.
- `DatasetSourcePort` / `RawDatasetHandlePort`: acquisition abstractions.
- `ExtractorPort` / `TransformerPort` / `ValidatorPort`: processing abstractions.
- `StoragePort`: persistence abstraction.
- `SecretProviderPort`: optional credential boundary.

Interfaces use Python `Protocol` and structural subtyping. A third-party
implementation only needs to provide the required methods; it does not have
to inherit from this project or modify its source.

### Dependency direction

```text
Third-party / Infrastructure Adapters
        | implements
        v
Core Ports + Domain Contracts
        ^
        | depends on
Application Orchestration
        ^
        |
Bootstrap / Composition Root wires implementations
```

Runtime data flow is not the same as source-code dependency direction. Data
flows from a Source into the Pipeline; source-code dependencies point inward
to abstractions owned by Core.

### Architecture tests

Run:

```bash
pytest -q tests/test_architecture_contracts.py
```

The tests ensure Core does not import concrete provider SDKs or data/ML
frameworks, and demonstrate that a custom enterprise source can satisfy the
contract without modifying Core.


See [`ARCHITECTURE_M3_1.md`](ARCHITECTURE_M3_1.md) for the M3.1 dependency-inversion and extension architecture.


## M3.2: Local Dataset Input and Schema-First Preview

This project does not manage where datasets are downloaded from and does not
ship connectors for Baidu Netdisk, Google Drive, ModelScope, or enterprise
data platforms. Users obtain their data independently and pass a local file
or directory to the pipeline.

The local entry point supports CSV, JSONL/NDJSON, and JSON. Parquet requires
the `storage` or `all` extra. In directory mode, `train.*`, `test.*`,
`validation.*`, `valid.*`, `dev.*`, and `unsupervised.*` are recognized as
split names. A single file is exposed as the `data` split.

### Inspect before writing an Extractor

```bash
python scripts/preview_local_dataset.py ./data/raw/my_dataset \
  --dataset-id my_dataset \
  --examples 2 \
  --output reports/raw_inspection/my_dataset
```

A single file can also be inspected:

```bash
python scripts/preview_local_dataset.py ./data/raw/train.jsonl \
  --output reports/raw_inspection/my_dataset
```

Outputs:

- `dataset_preview.html`: schema and two real examples per split;
- `dataset_preview.json`: machine-readable fields, types, and sample structures;
- `dataset_preview.txt`: terminal-readable summary.

### Design boundaries

- `LocalDatasetLoader` exposes local files through a common Dataset Handle.
- `DatasetPreview` observes schema and examples; it does not clean data.
- Extractors are written against the observed real structure and may be
  dataset-specific.
- Transformers and Validators follow shared contracts.
- Existing Storage implementations own persistence.
- Download providers, source acquisition clients, and authentication are
  outside the responsibility of the pipeline Core.

Adding another local file format requires only a reader that returns the same
Handle contract; Preview, Extractors, and orchestration do not need provider-specific
branches.


**Architecture scope clarification:** the pipeline starts from locally available data and does not manage download providers, cloud-drive authentication, or a provider registry. See [`ARCHITECTURE_M3_1.md`](ARCHITECTURE_M3_1.md).


## M3.3: Unified Extract → Transform → Validate Flow

M3.3 adds an abstraction-driven sample-processing flow. Dataset-specific
mapping belongs in an Extractor; the Pipeline only orchestrates Extractors,
Transformers, and Validators in order.

### Processing flow

```text
Local Dataset Handle
        |
        v
Dataset-specific Extractor
        |
        v
DatasetEnvelope
        |
        v
[Transformer 1 -> Transformer 2 -> ...]
        |
        v
[Validator 1 -> Validator 2 -> ...]
        |
        +---- valid ----> accepted records
        |
        +---- invalid --> rejected + structured issues
```

### Implemented example components

- `IMDbExtractor`: maps IMDb `text` and `label` fields into the common Envelope.
- `StripTextTransformer`: reusable leading/trailing whitespace cleanup.
- `NonEmptyTextValidator`: checks whether text is empty.
- `ProcessingPipeline`: depends on Ports and orchestrates components without
  knowing IMDb's field layout.

### Run the example

Prepare local files:

```text
data/raw/imdb/
├── train.jsonl
└── test.jsonl
```

Example records:

```json
{"text": "  This movie is excellent.  ", "label": 1}
{"text": "A disappointing movie.", "label": 0}
```

Run:

```bash
python scripts/run_imdb_pipeline.py \
    ./data/raw/imdb \
    --split train \
    --limit 1000 \
    --format jsonl \
    --output data/processed/imdb
```

The script extracts, transforms, validates, saves, and reports accepted and
rejected counts. `--limit` is for small trial runs; omit it for full processing.

### Adding another dataset

Usually:

1. Run `preview_local_dataset.py` to inspect the actual schema and examples.
2. Implement a dataset-specific Extractor.
3. Reuse compatible Transformers and Validators.
4. Add dataset-specific processing and validation only where necessary.
5. Save with the existing Storage implementation.

Do not put dataset field checks into `ProcessingPipeline`. Replacing an
Extractor must not require changing the Pipeline.

### Important behavior

- Sample IDs combine Dataset ID, Split, and the original sample ID.
- Provenance retains local source path, dataset version, split, and raw sample ID.
- Transformers return a new or equivalent `DatasetEnvelope`; they should not
  mutate the input in place.
- Validators return structured issues; invalid samples are rejected by default.
- This version processes samples one at a time. Batch processing can be added
  when measured performance needs justify it.


## M3/M4 Data Chapter Completion

See [`M3_M4_COMPLETION.md`](M3_M4_COMPLETION.md) for the scope, text/image/time-series recipes, commands, artifacts, leakage safeguards, and acceptance criteria. The recipe CLI defaults to raw preview; extraction/processing requires explicit `--process`.


See [`DESIGN_PHILOSOPHY.md`](DESIGN_PHILOSOPHY.md) for the project's minimalism and uniformity principles.


---

Later chapters consume persisted JSONL and image assets. No dataset downloads in Chapters 06–07; Chapter 05 checks recorded fingerprints.
