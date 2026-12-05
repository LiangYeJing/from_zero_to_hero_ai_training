# 第一章：数据收集与整理

## M1/M2：Pipeline Core、统一数据获取、原始数据检查与存储

本章建立一套可扩展的数据处理流水线，核心原则是**流程统一，模态处理逻辑独立**：

- 数据获取和数据持久化尽可能共用。
- Extract、Transform、Validate 通过统一接口接入，但具体实现针对数据集和模态。
- 在 Extract 和清洗之前，先检查真实下载的数据结构和样本内容。
- 记录数据集版本、配置、Split 和来源元数据，保证实验可追溯、可复现。

## 1. 环境配置

本次实际验证环境：

- 操作系统：Ubuntu Linux
- Python：3.14.6
- 环境管理：uv
- 虚拟环境：项目根目录 `.venv`
- Python 项目目录：`01_data_collection/`

### 1.1 创建并激活环境

在项目根目录执行：

```bash
cd ~/Projects/from_zero_to_hero_ai_training
uv venv .venv
source .venv/bin/activate
```

### 1.2 安装项目

M1 最初在 `01_data_collection/` 目录下执行：

```bash
cd ~/Projects/from_zero_to_hero_ai_training/01_data_collection
uv pip install -e ".[dev]"
```

M2 阶段执行：

```bash
uv pip install -e ".[dev,all]"
```

首次访问 Hugging Face Hub 时，出现 SOCKS 代理依赖缺失。使用下面的命令检查：

```bash
python - <<'PY'
import httpx2
import socksio

print("httpx2:", httpx2.__version__)
print("socksio:", socksio.__file__)
print("SOCKS support: OK")
PY
```

如果 `import socksio` 失败，安装当前 HTTP 客户端对应的 SOCKS 支持：

```bash
uv pip install "httpx2[socks]"
```

项目现在已经在 `pyproject.toml` 的 `huggingface` 和 `all` 可选依赖中声明 `httpx2[socks]`，并提供 `requirements.txt`。

### 1.3 通过 requirements.txt 安装

在项目根目录执行：

```bash
uv pip install -r 01_data_collection/requirements.txt
```

或者进入本目录后执行：

```bash
uv pip install -r requirements.txt
```

### 1.4 运行测试

```bash
pytest -q
```

## 2. 使用 IMDb 验证 Hugging Face 下载

第一个用于验证统一 Loader 的真实数据集是 `stanfordnlp/imdb`。

成功下载时执行的命令如下：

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

本次实际运行得到：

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

样本包含 `text` 和 `label` 字段。数据集特征信息将标签定义为：

```text
ClassLabel(names=['neg', 'pos'])
```

运行时出现的 unauthenticated requests 警告不代表下载失败。公开数据集通常可以匿名下载；配置 `HF_TOKEN` 可以获得更高的请求速率。不要把 Token 提交到 Git。

## 3. Extract 之前：原始数据检查与可视化

这是 Pipeline 中明确增加的一个阶段：

```text
Download / Acquisition
        |
        v
Raw Dataset Handle
        |
        v
Raw Inspection / Visualization  <-- 先看实际下载的数据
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

**为什么要在 Extract 之前检查？**

Extractor 的设计应该基于真实的数据结构，而不是根据数据集名称猜测。我们需要先看到：

- 数据集有哪些 Split，每个 Split 有多少条数据；
- 字段名称和 Hugging Face Feature 类型；
- 实际样本内容、标签和字段取值；
- 图像样本的真实内容、尺寸和模式；
- 数值字段在抽样数据中的分布。

先理解数据，再决定如何 Extract 和 Clean。检查阶段只观察和生成报告，不修改或删除样本。

### 3.1 生成 IMDb 原始数据报告

在 `01_data_collection/` 目录下执行：

```bash
setproxy

python scripts/inspect_raw_dataset.py \
    --dataset-id stanfordnlp/imdb \
    --revision main \
    --samples 8 \
    --output reports/raw_inspection/imdb \
    --resolve-revision
```

打开 HTML 报告：

```bash
xdg-open reports/raw_inspection/imdb/raw_preview.html
```

生成目录：

```text
reports/raw_inspection/imdb/
├── raw_preview.html
└── raw_profile.json
```

HTML 报告包括 Split 概览、字段和 Feature 类型、原始样本预览，以及适用时的数值分布图和按样本顺序绘制的趋势图。若数据集返回解码后的 PIL Image，会在报告中嵌入图像缩略图。JSON 文件保存机器可读的数据概况。

对于 Streaming Dataset，检查器只读取每个 Split 指定数量的样本，不会遍历完整数据流。

### 3.2 检查其他数据集

相同命令也适用于其他 Hugging Face 数据集：

```bash
python scripts/inspect_raw_dataset.py \
    --dataset-id DATASET_ID \
    --revision main \
    --samples 8 \
    --output reports/raw_inspection/DATASET_NAME
```

如果数据集仓库包含多个配置，需要指定配置名称：

```bash
python scripts/inspect_raw_dataset.py \
    --dataset-id DATASET_ID \
    --config-name CONFIG_NAME \
    --samples 8 \
    --output reports/raw_inspection/DATASET_NAME
```

只检查某一个 Split：

```bash
python scripts/inspect_raw_dataset.py \
    --dataset-id stanfordnlp/imdb \
    --split train \
    --samples 8 \
    --output reports/raw_inspection/imdb_train
```

## 4. 统一存储

Storage 不关心数据来自 Weather、Image 还是 Text。

示例：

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

JSONL 适合灵活的记录保存和人工检查；Parquet 适合列式、表格化数据。图像等二进制资产应独立保存，在数据记录中保存资产引用，而不是把大型二进制内容直接嵌入 JSONL。

## 5. 当前模块边界

| 阶段 | 共用或独立 | 职责 |
|---|---|---|
| Acquisition | 共用 | 获取 HF 数据集并保留 Dataset 对象 |
| Raw Inspection | 共用框架 | 检查 Split、字段和样本内容 |
| Extraction | 独立实现 | 解释模态特定的原始结构 |
| Transformation | 独立组件 | 清洗和规范化，同时保留来源信息 |
| Validation | 共用框架 + 专项规则 | 检查 Schema 和模态特定质量 |
| Storage | 共用 | 保存记录、资产、元数据和报告 |

## 6. 可复现性约定

- 记录数据集仓库 ID 和解析到的 Commit SHA。
- 记录配置名称、Split、Streaming 标志和相关 Loader 参数。
- 原始、临时和处理后数据不提交到 Git；代码、配置和适当规模的报告可以提交。
- 检查阶段不应静默删除异常样本。
- 除非实验明确说明并记录，否则保留源数据集的 Train / Validation / Test 语义。
- 不要仅根据数据集仓库名称假定 Schema；先检查真实 Feature 和样本。

## 7. 下一阶段

M3 将定义统一的 `BaseExtractor`、`BaseTransformer`、`BaseValidator` 和数据记录 Envelope。只有在查看原始数据检查报告后，才开始编写具体模态的数据集适配实现。


## 8. 三类数据集的模态专属检查

配置文件 `configs/datasets.yaml` 当前声明：

- `imdb`：`stanfordnlp/imdb`
- `cifar10`：`p2pfl/CIFAR10`
- `weather`：`thuml/Time-Series-Library`，配置名 `weather`
- `etth1`：同一仓库，配置名 `ETTh1`，作为电力时序对照

先安装依赖：

```bash
uv pip install -e ".[inspection]"
```

### 8.1 IMDb：文本检查

```bash
setproxy
python scripts/inspect_modality_dataset.py \
    --dataset-id stanfordnlp/imdb \
    --modality text \
    --samples 12 \
    --output reports/raw_inspection/imdb
```

说明：`--samples` 参数用于旧版通用检查器；模态检查器使用 `--max-rows`，默认 0 表示扫描所有行。

正确命令：

```bash
python scripts/inspect_modality_dataset.py \
    --dataset-id stanfordnlp/imdb \
    --modality text \
    --max-rows 0 \
    --output reports/raw_inspection/imdb
```

### 8.2 CIFAR-10：图像检查

```bash
setproxy
python scripts/inspect_modality_dataset.py \
    --dataset-id p2pfl/CIFAR10 \
    --modality image \
    --max-rows 0 \
    --output reports/raw_inspection/cifar10
```

检查图像画廊、类别分布、图像尺寸、颜色模式和缺失/无法解码的图像。

### 8.3 THUML Weather：时间序列检查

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

### 8.4 ETTh1：额外时间序列对照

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

时间序列报告包含时间范围、重复时间戳、缺失统计、数值描述统计、多变量时间曲线和 Pearson 相关性矩阵。绘图可按最大点数下采样，但统计基于扫描到的完整行。

每个模态检查器输出 HTML 和 JSON。HTML 用于人工观察，JSON 用于后续实验记录。扫描完整数据可能需要一定时间和内存；可先使用 `--max-rows 2000` 进行快速预览，再决定是否全量扫描。


## 9. M2.3：抽样策略与质量诊断

模态检查器支持三种可复现的抽样方式：

- `sequential`：按原始顺序取前 N 条，仅适合快速检查文件结构，不适合判断类别分布。
- `random`：固定随机种子进行随机抽样，默认方式。
- `stratified`：根据标签进行分层抽样，尽量保持样本中的类别比例。

例如 IMDb 使用随机抽样：

```bash
python scripts/inspect_modality_dataset.py \
    --dataset-id stanfordnlp/imdb \
    --modality text \
    --max-rows 2000 \
    --sampling-strategy random \
    --seed 42 \
    --output reports/raw_inspection/imdb
```

如果希望在抽样预览的同时，额外获得全量标签计数：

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

`--full-label-counts` 会额外遍历完整 Split，因此即使 `--max-rows` 为 2000，也会读取全部样本来统计标签。文本长度、重复文本等其他统计仍基于抽样数据，报告会区分 `label_counts_sample` 和 `label_counts_full`。

对于没有标签的样本（例如 IMDb Unsupervised 中的 `-1`），标签名称会显示为 `unlabeled`，不会再错误映射为最后一个类别。

### 9.1 CIFAR-10 类别名称

如果数据源没有提供可直接读取的 ClassLabel 名称，可显式传入映射：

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

### 9.2 时间序列分组可视化

Weather 和 ETTh1 按变量组分别绘制曲线，避免不同量纲的变量全部挤在同一个坐标轴上。时间序列报告还会记录：

- 最常见采样间隔；
- 重复时间戳；
- 根据最常见采样间隔估算的缺失时间点数量；
- 每个数值变量的 IQR 异常值候选数量；
- 每列缺失值数量；
- Pearson 相关性矩阵。

IQR 结果只是异常值候选，不代表这些点一定是错误数据。估算缺失时间点也依赖于最常见间隔，若数据本身存在多种合法采样频率，需要人工复核。

时间序列图为了控制文件大小会进行绘图下采样；描述统计、缺失统计和 IQR 统计基于扫描到的全部记录。


## 10. Dataset Preview：下载后的第一件事

在编写任何 Extractor、Cleaner 或模态专属可视化之前，先运行通用 Dataset Preview。它不假设数据集属于文本、图像还是时间序列，而是直接读取 Hugging Face Dataset 的 Feature Schema 和真实样本。

```text
Acquire
  |
  v
Dataset Preview  <-- 每个新数据集首先运行
  |                 Schema + 两条真实样本 / Split
  v
Raw Inspection     <-- 根据实际字段和样本设计专属分析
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

### 10.1 IMDb 示例

```bash
setproxy

python scripts/preview_dataset.py \
    --dataset-id stanfordnlp/imdb \
    --revision main \
    --examples 2 \
    --output reports/dataset_preview/imdb \
    --resolve-revision
```

### 10.2 CIFAR-10 示例

```bash
setproxy

python scripts/preview_dataset.py \
    --dataset-id p2pfl/CIFAR10 \
    --revision main \
    --examples 2 \
    --output reports/dataset_preview/cifar10
```

### 10.3 THUML Weather 示例

```bash
setproxy

python scripts/preview_dataset.py \
    --dataset-id thuml/Time-Series-Library \
    --config-name weather \
    --revision main \
    --examples 2 \
    --output reports/dataset_preview/weather
```

### 10.4 输出内容

每个 Split 都会输出：

- 样本数量（Streaming 数据集可能未知）；
- 字段名称；
- Hugging Face Feature 类型；
- 两条真实样本；
- 每个字段的运行时 Python 类型；
- 嵌套字段、数组、图像等对象的结构描述；
- 文本内容预览（默认最多 1,200 个字符）。

输出文件：

```text
reports/dataset_preview/<dataset>/
├── dataset_preview.html
├── dataset_preview.json
└── dataset_preview.txt
```

HTML 用于浏览，TXT 用于终端/快速检查，JSON 用于后续程序读取。图像样本会在 HTML 中显示缩略图；JSON 中保存图像类型、尺寸和模式等结构信息，不会把图像二进制塞进 JSON。

### 10.5 参数说明

```bash
python scripts/preview_dataset.py --help
```

- `--examples`：每个 Split 展示多少条真实样本，默认 2。
- `--text-limit`：单个文本字段的预览长度，默认 1,200 字符。
- `--split`：只预览指定 Split。
- `--streaming`：以 Streaming 方式加载。
- `--config-name`：选择数据集配置，例如 `weather` 或 `ETTh1`。
- `--output`：报告输出目录。
- `--resolve-revision`：解析并记录仓库 Commit SHA。

**约定：每引入一个新数据集，先运行 `preview_dataset.py`，阅读 Schema 和两个真实样本，再编写数据集专属 Inspector、Extractor 或清洗逻辑。** 两条样本是结构预览，不是统计抽样，不能用它们判断类别平衡或数据质量。


## 11. M2.3.1：时间序列特殊值、字段别名与时间异常定位

时间序列 Inspector 支持显式配置数值哨兵值（Sentinel Values）。例如 Weather 配置中的 `-9999`：

```yaml
weather:
  sentinel_values:
    - -9999
```

运行 Weather 检查时，默认识别该配置：

```bash
python scripts/inspect_modality_dataset.py \
    --dataset-id thuml/Time-Series-Library \
    --config-name weather \
    --modality timeseries \
    --time-column date \
    --max-rows 0 \
    --output reports/raw_inspection/weather
```

也可以通过命令行覆盖或指定其他哨兵值：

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

### 11.1 哨兵值处理原则

Inspector 不会修改原始 Dataset，也不会覆盖原始记录。它会：

- 统计每个数值字段中哨兵值的数量；
- 记录有限数量的样本位置、时间戳和原始值；
- 在临时分析副本中将哨兵值屏蔽为 NaN；
- 基于临时分析副本计算数值统计、相关性和 IQR 候选异常；
- 在报告中分别展示原生缺失值和哨兵值。

因此，`numeric_summary` 和相关性图不会被 `-9999` 这种占位值污染，但原始数据仍保持不变。是否在正式 Cleaning 阶段替换、插值或删除，需要后续根据数据源说明和实验决定。

### 11.2 字段名称别名匹配

分组配置不再要求字段名称完全一致。例如：

```python
{"temperature": ["T", "Tpot", "Tdew"]}
```

可以匹配实际字段：

```text
T (degC)
Tpot (K)
Tdew (degC)
```

匹配时会忽略大小写、首尾空格和末尾括号中的单位。报告记录实际匹配结果和未匹配的配置名称，避免静默地把所有变量都放进 `other`。

### 11.3 时间异常定位

除重复时间戳数量和估计缺失时间点总数外，报告还会记录：

- 重复时间戳的具体值；
- 相邻时间戳的前后位置；
- 实际间隔和预期间隔；
- 在间隔为预期频率整数倍时估计的缺失时间点数量；
- 无法解析的时间戳数量。

异常明细默认最多保留 100 条，可通过 `--max-anomaly-examples` 调整。

注意：预期间隔根据当前扫描数据中最常见的时间差估计。对于多频率、不规则采样或本身允许长间隔的数据，需要人工解释异常记录；该诊断不会自动补齐时间戳。

### 11.4 Weather 报告重点

重新生成 Weather 报告后，重点检查：

- `sentinel_counts_by_column`：哪些字段含有 `-9999`；
- `sentinel_examples`：这些值出现在哪些时间点；
- `resolved_variable_groups`：温度、湿度、风、降雨、辐射和气压字段是否成功归组；
- `unmatched_variable_group_columns`：是否仍有字段别名没有匹配；
- `timestamp_anomalies`：具体缺失区间和重复时间戳；
- `numeric_summary`：确认统计结果没有被哨兵值污染。

这些结果用于决定后续清洗策略，不代表已经完成清洗。


### M2.3.1 版本记录

- 项目版本更新为 `0.3.1`。
- Weather Inspector 默认启用 `-9999` 哨兵值诊断；其他数据集可通过 `--sentinel-values` 显式指定。
- 哨兵值只在临时分析副本中屏蔽，不修改原始 Dataset。
- 字段分组支持忽略单位后缀的名称匹配，报告同时输出匹配和未匹配字段。
- 时间异常报告包含具体时间戳和相邻间隔。
