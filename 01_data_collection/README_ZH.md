# Chapter 01: Data Collection & Preparation

> 数据是模型学习的起点。不要急着训练，先弄清楚我们拿什么训练，以及这些数据究竟意味着什么。

## 1. 本章目标

本章主要解决 AI 模型训练之前的数据问题。

在正式开始模型训练之前，我们需要完成数据集的收集、整理、质量分析、清洗、去重和标准化，并建立一套可复用的数据管理流程。本章希望通过实际的数据处理，理解不同数据来源、数据规模、数据分布和数据质量对后续模型训练的影响。

本章围绕三类数据展开：

1. **Time Series Data**：天气及其他多变量时间序列数据，为后续 LSTM、GRU、Transformer 等模型提供实验数据。
2. **Image Data**：图像数据，为后续 CNN、ViT 等视觉模型提供实验数据。
3. **Text Data**：多来源文本数据，为后续 NLP、小型语言模型及 Transformer 提供实验数据。

最终建立从原始数据获取到标准化数据集的完整 Pipeline。

```text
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

## 2. 数据集规划

### 2.1 Time Series：时间序列数据

主要用于研究时间序列预测、长序列建模和多变量时间依赖关系。数据来源：[Hugging Face - THUML Time-Series-Library](https://huggingface.co/datasets/thuml/Time-Series-Library)。该数据集集合包含多种经典时间序列基准数据。

| Dataset | 数据类型 | 主要用途 |
|---|---|---|
| Weather | 多变量天气数据 | 天气预测 |
| ETTh1 | 电力变压器数据 | 小时级预测 |
| ETTh2 | 电力变压器数据 | 小时级预测 |
| ETTm1 | 电力变压器数据 | 15 分钟级预测 |
| ETTm2 | 电力变压器数据 | 15 分钟级预测 |
| Electricity | 电力负荷数据 | 多变量负荷预测 |
| Traffic | 交通流量数据 | 交通预测 |

主要研究内容：

- 时间索引完整性检查。
- 采样间隔与时间连续性检查。
- 缺失值和异常值检测。
- 多变量统计分析。
- 变量之间的相关性分析。
- 不同时间段的数据分布变化。
- 训练集、验证集和测试集的时间划分。

特别注意：

1. 时序数据不能简单地随机打乱后划分训练集和测试集。
2. 标准化参数只能通过训练集计算。
3. 不应直接删除所有异常值，需要先判断异常值是否具有实际意义。
4. 缺失值处理必须保留处理记录，避免掩盖原始数据问题。

后续模型方向：

- LSTM
- GRU
- RNN
- Transformer
- iTransformer

### 2.2 Image：图像数据

主要用于研究图像分类、视觉特征提取和不同视觉模型之间的性能差异。

第一阶段数据集：

| Dataset | Hugging Face ID | 图像规模 | 主要用途 |
|---|---|---|---|
| CIFAR-10 | `p2pfl/CIFAR10` | 60,000 | 图像分类 |

数据来源：

- [CIFAR-10](https://huggingface.co/datasets/p2pfl/CIFAR10)

CIFAR-10 包含 10 个类别的 RGB 图像：

- 训练集：50,000 张。
- 测试集：10,000 张。
- 图像尺寸：32 × 32。
- 图像通道：RGB。

主要研究内容：

- 图像尺寸和通道检查。
- 图像格式检查。
- 损坏图像检测。
- 重复图像和近重复图像检测。
- 像素值范围与通道分布分析。
- 类别分布分析。
- 图像可视化与人工抽样检查。

特别注意：

1. 原始图像不能因为后续模型输入尺寸不同而直接覆盖。
2. Resize、Crop、Normalization 等操作应该与原始数据处理分离。
3. 数据增强属于后续模型实验的数据变换，不应该直接改变原始数据。
4. 官方测试集应该保持独立，不参与训练过程中的数据增强和参数选择。

后续模型方向：

- CNN
- ResNet
- ViT
- 其他视觉模型

### 2.3 Text：多来源文本数据

文本数据是本项目的重要组成部分，建立多个来源、多个领域、多个任务的文本数据体系。我们希望通过不同数据集的独立训练和融合实验，研究数据来源、文本分布、数据质量以及数据多样性对 NLP 模型的影响。

文本数据分为三个层次。

#### A. Language Modeling Corpus：语言模型预训练语料

用于研究语言模型的基础训练过程，包括 Tokenization、Vocabulary、Embedding 和 Next Token Prediction。

| Dataset | Hugging Face ID | 主要特点 |
|---|---|---|
| WikiText-2 | `Salesforce/wikitext` | 小规模维基百科语料 |
| WikiText-103 | `Salesforce/wikitext` | 大规模维基百科语料 |
| TinyStories | `roneneldan/TinyStories` | 面向小模型的短篇故事 |
| FineWeb-Edu | `HuggingFaceFW/fineweb-edu` | 教育类网页文本 |

数据来源：

- [WikiText](https://huggingface.co/datasets/Salesforce/wikitext)
- [TinyStories](https://huggingface.co/datasets/roneneldan/TinyStories)
- [FineWeb-Edu](https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu)

#### B. Downstream NLP Tasks：下游 NLP 任务数据

用于研究文本分类、情感分析和主题分类。

| Dataset | Hugging Face ID | 任务 | 标签 |
|---|---|---|---|
| IMDb | `stanfordnlp/imdb` | 电影评论情感分析 | Positive / Negative |
| SST-2 | `stanfordnlp/sst2` | 句子情感分类 | Positive / Negative |
| Rotten Tomatoes | `cornell-movie-review-data/rotten_tomatoes` | 评论情感分类 | Positive / Negative |
| Yelp Polarity | `fancyzhx/yelp_polarity` | 商户评论情感分类 | Positive / Negative |
| AG News | `fancyzhx/ag_news` | 新闻主题分类 | 4 个类别 |

数据来源：

- [IMDb](https://huggingface.co/datasets/stanfordnlp/imdb)
- [SST-2](https://huggingface.co/datasets/stanfordnlp/sst2)
- [Rotten Tomatoes](https://huggingface.co/datasets/cornell-movie-review-data/rotten_tomatoes)
- [Yelp Polarity](https://huggingface.co/datasets/fancyzhx/yelp_polarity)
- [AG News](https://huggingface.co/datasets/fancyzhx/ag_news)

其中，IMDb、SST-2、Rotten Tomatoes 和 Yelp 可以作为多来源情感分类研究的基础。

AG News 则作为独立的主题分类任务，不能直接与情感分类数据混合标签。

#### C. Instruction & Reasoning Data：指令与推理数据

用于后续研究小型语言模型的指令跟随、问答和推理能力。

计划逐步引入：

- 指令跟随数据。
- 问答数据。
- 多轮对话数据。
- 数学与逻辑推理数据。

本阶段暂不将其作为主要下载目标，待基础语言模型训练流程建立后再进行扩展。

## 3. 多来源文本数据融合

多来源文本数据融合是本项目希望重点研究的方向之一。

单一来源训练与多来源融合训练，可能呈现出不同的数据分布和模型泛化表现。

我们希望通过可控实验，研究这种差异，而不是简单地将多个数据集拼接在一起。

### 3.1 单一来源实验

分别使用独立数据集进行训练：

```text
IMDb            -> Model A
SST-2           -> Model B
Rotten Tomatoes -> Model C
Yelp            -> Model D
```

研究不同来源的文本特征、数据规模、类别分布和数据质量对模型训练的影响。

### 3.2 多来源融合实验

对任务兼容的数据集进行统一格式处理：

\[
D_{\mathrm{mix}}=D_1\cup D_2\cup D_3\cup D_4
\]

通过融合数据集进行训练，研究不同来源的数据是否能够提高模型的泛化能力。

### 3.3 数据比例控制实验

控制不同来源的数据比例：

\[
D_{\mathrm{mix}}=\sum_{i=1}^{n}\alpha_iD_i
\]

其中：

\[
\sum_{i=1}^{n}\alpha_i=1
\]

通过调整不同数据来源的占比，研究：

- 不同来源的数据贡献。
- 数据比例对模型表现的影响。
- 数据分布差异。
- 不同来源之间的潜在负迁移。
- 数据多样性与模型泛化能力之间的关系。

### 3.4 跨来源泛化实验

例如：

| Training Dataset | Test Dataset |
|---|---|
| IMDb | Rotten Tomatoes |
| Rotten Tomatoes | Yelp |
| IMDb + SST-2 | Yelp |
| IMDb + Rotten Tomatoes + SST-2 | Yelp |

研究模型是否真正学习了任务相关特征，而不是仅仅记住某个数据集的表达习惯。

需要注意：

- 检查不同来源之间的重复样本。
- 检查近重复评论和相似文本。
- 保证训练集和测试集不存在内容泄漏。
- 对跨来源测试的标签定义进行一致性检查。
- 不能将数据规模增加带来的收益直接归因于数据来源多样性。

实验时需要设置固定训练样本总量和固定计算预算的对照组。

### 3.5 预训练语料融合

语言模型预训练与下游监督任务是两条不同的实验线。

例如：

```text
WikiText-2
    |
    +------+
           |
TinyStories+----> Multi-source Pretraining Corpus
           |
FineWeb-Edu
```

通过统一文本格式、去重、质量筛选和采样比例控制，构建多来源预训练语料。

研究不同来源、不同文体和不同领域的文本对小型语言模型的影响。

注意：下游分类数据不能直接当作普通预训练文本处理后就与预训练语料混用，必须明确其标签、任务格式及使用目的。

## 4. 数据收集与处理规范

### 4.1 原始数据不可覆盖

数据存储分为三个阶段：

| 目录 | 作用 |
|---|---|
| `raw/` | 原始下载数据，不允许直接修改 |
| `interim/` | 中间处理数据 |
| `processed/` | 经过质量检查的标准化数据 |

所有清洗操作都应该保留记录。

### 4.2 数据来源记录

每个数据集都需要记录：

- Dataset Name。
- Hugging Face Dataset ID。
- Dataset Configuration。
- Dataset Revision / Version。
- License。
- Download Date。
- Original Split。
- Original Sample Count。
- Processed Sample Count。
- Cleaning Operations。

如果数据集没有明确提供某项信息，应标记为 Unknown，而不是自行推断。

### 4.3 数据质量检查

**Time Series**

- 缺失值比例。
- 重复时间戳。
- 时间连续性。
- 异常值分布。
- 变量统计信息。
- 时间范围与采样频率。

**Images**

- 图像尺寸。
- 图像通道。
- 文件格式。
- 损坏图像。
- 重复图像。
- 类别分布。
- 像素值分布。

**Text**

- 空文本。
- 重复文本。
- 近重复文本。
- 文本长度分布。
- 异常字符。
- 语言分布。
- 标签分布。
- 不同来源的数据分布差异。

### 4.4 清洗原则

不要为了让数据看起来更加整齐，就直接删除所有异常数据。每一种清洗操作都必须有明确依据。

例如：

- 缺失值是否需要填充，取决于缺失机制和任务特点。
- 异常值是否需要删除，取决于它是真实现象还是数据错误。
- 文本是否需要去除特殊字符，取决于这些字符是否包含有效语义。
- 图像是否需要调整尺寸，取决于后续任务和模型输入要求。

**清洗的目的不是让数据变得整齐，而是让数据更加适合目标任务，同时尽可能保留原始信息。**

## 5. 统一数据 Schema

不同来源的数据需要转换为统一的数据管理格式。

### 5.1 时间序列

```python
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

以上仅为 Schema 示例，具体字段以实际数据集为准。

### 5.2 图像

```python
{
    "id": "image_000001",
    "image": "...",
    "label": 0,
    "source": "cifar10",
    "split": "train"
}
```

### 5.3 下游文本任务

```python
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

### 5.4 预训练文本

```python
{
    "id": "unique_sample_id",
    "text": "The original text content",
    "source": "wikitext",
    "split": "train",
    "language": "en",
    "task": "causal_language_modeling"
}
```

统一 Schema 不代表丢弃原始字段。

原始字段、原始标签和来源信息都应保留，以便后续追溯。

## 6. 项目目录结构

```text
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

## 7. 实施计划

本章分为四个阶段。

### M1：Dataset Acquisition

数据集收集与原始数据检查。

- 从 Hugging Face 获取数据集。
- 记录数据集来源、版本和 License。
- 保存原始数据。
- 检查数据规模、字段和数据类型。
- 生成初始数据统计报告。

**交付物：** 原始数据集及其元数据记录。

### M2：Data Inspection & Analysis

数据质量分析。

- 缺失值、重复值和异常值分析。
- 类别分布统计。
- 文本长度分布。
- 图像尺寸与像素分布。
- 时间序列趋势和变量相关性。
- 跨来源数据分布比较。

**交付物：** 数据质量分析报告及可视化结果。

### M3：Data Cleaning & Validation

数据清洗与质量验证。

- 实现三类数据的清洗流程。
- 实现重复数据和近重复数据检测。
- 记录清洗前后的数据变化。
- 建立统一数据 Schema。
- 编写自动化质量检查。

**交付物：** 清洗后的中间数据、质量验证结果和清洗记录。

### M4：Dataset Standardization

标准化数据集构建。

- 固化数据集版本和处理配置。
- 完成训练集、验证集和测试集划分。
- 建立单来源和多来源文本数据集。
- 建立数据集统计报告。
- 提供后续模型可使用的数据接口。

**交付物：** 标准化数据集及完整的数据处理记录。

## 8. 实验规范

本项目希望每一次数据处理都能够回答以下问题：

1. 原始数据是什么？从哪里获取？
2. 数据规模有多大？分布是什么样的？
3. 数据存在哪些问题？我们为什么认为它们是问题？
4. 我们进行了什么清洗操作？依据是什么？
5. 清洗之后损失了多少数据？分布发生了什么变化？
6. 这些处理可能对后续模型训练产生什么影响？
7. 如何保证实验能够复现？

所有实验都应该尽可能保留：

- 数据集版本。
- 数据处理配置。
- 随机种子。
- 数据划分记录。
- 清洗操作记录。
- 数据质量报告。
- 数据处理前后的统计结果。

尤其需要注意：**不要看到缺失值就直接删除，不要看到异常值就直接裁剪，也不要看到类别不均衡就直接过采样。**先分析，再决定。

## 9. 本章最终目标

完成本章后，我们应该拥有：

- 三类数据的原始数据集。
- 完整的数据下载和来源管理机制。
- 可复用的数据检查与清洗 Pipeline。
- 数据质量分析和可视化报告。
- 标准化的数据存储格式。
- 单来源和多来源文本数据集。
- 可复现的数据划分与处理记录。
- 面向后续不同模型的数据读取基础。

本章暂时不负责模型训练、Tokenizer 训练、模型架构设计和优化器实现，这些内容将在后续章节展开。

---

## 10. 最后

**数据是模型学习的起点，但数据不是越多越好，也不是越干净越好。**

我们需要理解数据的来源、分布、质量以及它与目标任务之间的关系。

对于单一来源，我们需要知道它能提供什么；对于多来源，我们需要知道它们之间能否互补，又是否可能产生冲突。

我们不应该为了训练而收集数据，也不应该为了清洗而清洗数据。

先理解数据，再决定如何使用数据。**先找到数据里的纪晓岚，找到说真话的数据，再让模型给出答案。**


## M3.1 架构原则：依赖倒置与第三方扩展

本项目不是某几个下载平台的集成脚本，而是一个允许用户接入任意数据源、处理逻辑和存储系统的可扩展数据 Pipeline。

### 依赖倒置的真正含义

- Core 定义稳定的业务契约和 Ports，不导入任何具体平台 SDK、云厂商 SDK、数据处理框架或模型框架。
- Adapter 在框架外部实现这些 Ports；Adapter 可以依赖平台 SDK，但 Core 不能反向依赖 Adapter。
- Application 负责编排流程，只依赖 Ports。
- Bootstrap / Composition Root 在程序启动时组装具体实现，并通过构造函数注入。
- 第三方用户可以在自己的包或私有仓库中实现接口，不需要修改本项目 Core。

因此，Hugging Face、ModelScope、百度网盘、本地文件、Google Drive、S3、公司内部数据湖、数据库或自建 HTTP API 都不是 Core 的内置概念，而是可选 Adapter 或外部接入方式。新增一个来源不应要求修改 Pipeline Runner 或 Core。

### 不把平台名写进核心枚举

`SourceLocation.kind` 是开放字符串，`uri` 是不透明定位符。Core 不维护 `huggingface | baidu | gdrive` 这样的封闭枚举，也不根据 provider 名称写分支。具体 Adapter 由 Bootstrap 根据配置注册和注入。

百度网盘若没有适合的程序化接入方式，可以由用户在外部完成下载，再使用 Local File Adapter；这不会改变 Core 契约。

### 凭据与企业数据

- Manifest 只记录来源标识、版本和非敏感配置，不保存密码、访问令牌、Cookie 或分享提取码。
- 凭据通过外部 Secret Provider 或用户自己的认证机制注入。
- 公司私有数据的访问控制、审计、脱敏和保留策略由相应 Adapter / 组织策略负责；通用 Core 不假设所有数据都可公开访问。
- 任何日志和 Provenance 都不得写入凭据或敏感原始内容。

### 核心契约

新增 `data_pipeline.core.contracts` 和 `data_pipeline.core.ports`：

- `DatasetManifest` / `SourceLocation`：数据集身份、版本、模态、来源和许可证元数据。
- `DatasetEnvelope`：统一外层样本契约，保留模态专属 Payload。
- `Provenance`：样本级来源、Split、原始样本 ID、版本和转换链。
- `DatasetSourcePort` / `RawDatasetHandlePort`：数据获取抽象。
- `ExtractorPort` / `TransformerPort` / `ValidatorPort`：处理抽象。
- `StoragePort`：持久化抽象。
- `SecretProviderPort`：可选的凭据访问边界。

接口使用 Python `Protocol`，采用结构化子类型：第三方实现只要提供约定的方法即可，不必继承本项目的基类，也不必修改本项目代码。

### 依赖方向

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

注意：运行时数据流与源码依赖方向不是一回事。数据从 Source 进入 Pipeline；但源码依赖始终指向 Core 定义的抽象。

### 架构测试

运行：

```bash
pytest -q tests/test_architecture_contracts.py
```

测试确保 Core 不导入具体平台 SDK 或 ML/数据处理框架，并验证自定义企业数据源可以在不修改 Core 的情况下满足接口。


M3.1 架构设计详见 [`ARCHITECTURE_M3_1.md`](ARCHITECTURE_M3_1.md)。


## M3.2：本地数据接入与 Schema-first Preview

本项目不负责管理数据从哪里下载，也不内置百度网盘、Google Drive、魔搭或企业数据平台的连接器。使用者自行取得数据后，将本地文件或目录交给 Pipeline 即可。

当前本地入口支持 CSV、JSONL/NDJSON、JSON；Parquet 需要安装 `storage` 或 `all` 依赖。目录模式下，`train.*`、`test.*`、`validation.*`、`valid.*`、`dev.*` 和 `unsupervised.*` 会识别为对应 split；单文件模式使用 `data` split。

### 先看数据，再决定如何 Extract

```bash
python scripts/preview_local_dataset.py ./data/raw/my_dataset \
  --dataset-id my_dataset \
  --examples 2 \
  --output reports/raw_inspection/my_dataset
```

也可以直接指定一个文件：

```bash
python scripts/preview_local_dataset.py ./data/raw/train.jsonl \
  --output reports/raw_inspection/my_dataset
```

输出：

- `dataset_preview.html`：浏览器查看 Schema 和每个 Split 的两个真实样本；
- `dataset_preview.json`：机器可读的字段、类型和样本结构；
- `dataset_preview.txt`：终端可读摘要。

### 设计边界

- LocalDatasetLoader 只负责把本地文件呈现为统一的 Dataset Handle。
- DatasetPreview 只负责观察 Schema 和样本，不执行清洗。
- Extractor 根据已经观察到的真实结构编写；不同数据集可以有不同 Extractor。
- Transformer 和 Validator 通过统一契约组合。
- 存储由现有 Storage 实现负责。
- 数据来源、下载客户端和认证不属于本项目 Core 的职责。

新增格式时，只需实现本地读取能力并返回相同的 Handle 契约；不需要修改 Preview、Extractor 或 Pipeline 编排。


**架构范围澄清（最小化版本）**：Pipeline 从用户已经下载到本地的数据开始，不负责下载渠道、云盘认证或 Provider Registry。详细边界见 [`ARCHITECTURE_M3_1.md`](ARCHITECTURE_M3_1.md)。


## M3.3：统一 Extract → Transform → Validate 流程

M3.3 建立了一个真正由抽象驱动的样本处理流程。数据集专属逻辑放在 Extractor；Pipeline 只负责按顺序调用 Extractor、Transformer 和 Validator。

### 处理结构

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

### 已实现的示例组件

- `IMDbExtractor`：将 IMDb 的 `text`、`label` 映射到统一 Envelope。
- `StripTextTransformer`：可复用的文本首尾空白清理。
- `NonEmptyTextValidator`：检查文本是否为空。
- `ProcessingPipeline`：只依赖 Ports，按顺序执行组件，不知道 IMDb 的字段细节。

### 运行示例

准备本地数据：

```text
data/raw/imdb/
├── train.jsonl
└── test.jsonl
```

每行示例：

```json
{"text": "  This movie is excellent.  ", "label": 1}
{"text": "A disappointing movie.", "label": 0}
```

运行：

```bash
python scripts/run_imdb_pipeline.py \
    ./data/raw/imdb \
    --split train \
    --limit 1000 \
    --format jsonl \
    --output data/processed/imdb
```

脚本会完成抽取、文本转换、验证和保存，并输出接受/拒绝数量。`--limit` 仅用于小规模试运行；正式处理时省略。

### 新增数据集时需要做什么？

通常只需要：

1. 先运行 `preview_local_dataset.py` 查看真实 Schema 和样本；
2. 编写该数据集自己的 Extractor；
3. 选择可复用的 Transformer 和 Validator；
4. 对特殊字段补充专属处理与验证；
5. 使用已有 Storage 保存结果。

不要把数据集字段判断写进 `ProcessingPipeline`。更换 Extractor 不应该要求修改 Pipeline。

### 关键行为

- 样本 ID 由 Dataset ID、Split 和原始样本 ID 组合。
- Provenance 保留本地来源路径、数据集版本、Split 和原始样本 ID。
- Transformer 必须返回新的或等价的 `DatasetEnvelope`，不应原地修改输入。
- Validator 返回结构化问题；默认拒绝未通过验证的样本。
- 当前版本按样本执行，后续如有性能需求再增加批处理接口，不提前增加复杂度。


## M3/M4 数据部分完成说明

M3/M4 的范围、三类模态数据集、执行命令、输出产物、数据泄漏防护和验收标准见 [`M3_M4_COMPLETION.md`](M3_M4_COMPLETION.md)。当前默认先生成原始数据 Preview；只有显式传入 `--process` 才会进入 Extract/Transform/Validate。


项目设计原则见 [`DESIGN_PHILOSOPHY.md`](DESIGN_PHILOSOPHY.md)：最小性原则与统一性原则。


---

后续章节只消费本章落盘的 JSONL 与图像 Asset。06/07 不重新下载数据，05 通过数据指纹核对实验。
