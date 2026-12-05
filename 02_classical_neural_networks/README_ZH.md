# 02 · 经典神经网络（Classical Neural Networks）

本章直接消费 `01_data_collection` 产生的处理后数据，不重新下载、不复制数据清洗逻辑，也不依赖 Hugging Face SDK。

## 本章目标

从基础神经网络进入序列建模，理解模型如何从数据中学习：

1. MLP：前馈网络、线性层、激活函数、损失函数、反向传播。
2. Vanilla RNN：循环状态与时间步展开。
3. LSTM：输入门、遗忘门、输出门和细胞状态。
4. GRU：更新门、重置门及其与 LSTM 的差异。
5. 通过统一训练循环比较收敛、泛化和计算成本。

## 与第一章的边界

第一章负责数据收集、Schema、Extractor、清洗、验证和持久化。

第二章只依赖第一章的**已保存数据契约**：JSONL 中每行包含 `sample_id`、`modality`、`payload`、`provenance` 和 `metadata`。`classical_nn.data.chapter01_reader` 是本章的防腐层（Adapter），不导入第一章内部实现，也不重新实现其存储逻辑。

默认产物路径来自第一章 `StorageManager`：

```text
01_data_collection/data/processed/processed/<dataset>/<split>.jsonl
```

图像二进制 Asset 不在本章使用；本章实验使用 NLP 文本和时序数据。

## 环境安装

建议在项目根目录共用 `.venv`：

```bash
cd ~/Projects/from_zero_to_hero_ai_training
source .venv/bin/activate

cd 02_classical_neural_networks
uv pip install -e ".[dev]"
```

如果尚未安装 PyTorch，按自己的 CUDA/CPU 环境从 PyTorch 官方安装选择器安装匹配版本，再执行上面的安装命令。

## 准备第一章数据

### A. Weather / ETT 时序数据

先在第一章完成原始数据 Preview，再处理三个时间段。以 Weather 为例：

```bash
cd ../01_data_collection

# 先检查真实 Schema 和样本
python scripts/run_dataset_recipe.py weather

# 再分别生成按时间顺序划分的三个产物
python scripts/run_dataset_recipe.py weather --process --split train
python scripts/run_dataset_recipe.py weather --process --split validation
python scripts/run_dataset_recipe.py weather --process --split test
```

输出应包含：

```text
01_data_collection/data/processed/processed/weather/
├── train.jsonl
├── validation.jsonl
└── test.jsonl
```

如果你在第一章使用了自定义 `--output`，第二章运行时通过 `--data-dir` 指向对应的 `processed/<dataset>` 目录。

### B. IMDb 文本分类

```bash
cd ../01_data_collection

python scripts/run_dataset_recipe.py imdb
python scripts/run_dataset_recipe.py imdb --process --split train
python scripts/run_dataset_recipe.py imdb --process --split test
```

第二章会从训练集内部再划分 validation；官方 test 只用于最终评估。

## 实验一：Weather 下一时刻预测（RNN / LSTM / GRU / MLP）

```bash
cd ../02_classical_neural_networks

python scripts/train_timeseries.py \
  --data-dir ../01_data_collection/data/processed/processed/weather \
  --dataset weather --model lstm \
  --window-size 24 --horizon 1 \
  --hidden-size 64 --batch-size 64 \
  --epochs 20 --learning-rate 1e-3
```

切换模型：

```bash
python scripts/train_timeseries.py --model rnn
python scripts/train_timeseries.py --model lstm
python scripts/train_timeseries.py --model gru
python scripts/train_timeseries.py --model mlp
```

注意：RNN/LSTM/GRU 使用序列输入 `[batch, time, feature]`；MLP 将窗口展平为向量。四者预测同一目标，才能做公平对比。

当前是**多变量下一时刻预测**：输入过去 `window_size` 个观测，预测 `horizon` 步之后的全部特征。它是可运行的基线任务，不代表已经覆盖长期多步预测或滑动解码。缺失值处理采用独立预处理模块，具体策略见下文。

## 时序数据预处理：缺失值与标准化

时序数据在构造 Sliding Window 之前，必须显式完成缺失值处理和标准化。
这两个步骤位于 `classical_nn/data/preprocessing/`，不塞进 Dataset 或模型内部。

当前默认策略：

1. `ForwardFillMedianImputer` 仅在训练集拟合每个特征的 Median。
2. 每个 Split 内按时间顺序 Forward Fill；若某个 Split 开头没有历史观测，则使用训练集 Median。
3. 同时保留原始观测掩码（`True` 表示原始观测，`False` 表示填充值）。
4. StandardScaler 仅使用填充后的训练集拟合，Validation/Test 只调用 `transform`。
5. 输入窗口允许包含填充值；但如果预测目标位置的任意目标特征原本缺失，则丢弃该窗口，绝不把填充值伪装成 Ground Truth。

因此，缺失值处理不会修改第一章的数据文件，也不会把填充值当作真实标签。

每次运行会额外保存 `preprocessing_report.json`，其中记录每个 Split 的缺失值数量、特征级缺失分布、可用/排除窗口数、Median、标准化参数和原始 JSONL 的 SHA-256 指纹。该报告与 Epoch Checkpoint 一起构成第五章 Evaluation 的实验依据。

对于 Weather 当前诊断出的情况，缺失值只出现在训练集的三个特征，Validation/Test 没有缺失。这个策略不会删除原始记录，只会排除预测目标本身缺失的窗口。

## 实验二：IMDb 字符级文本分类（RNN / LSTM / GRU）

```bash
python scripts/train_text_classifier.py \
  --train ../01_data_collection/data/processed/processed/imdb/train.jsonl \
  --test ../01_data_collection/data/processed/processed/imdb/test.jsonl \
  --model lstm --max-length 512 \
  --epochs 5 --batch-size 64
```

字符级编码只是为了让本章能直接研究循环网络，不是最终 NLP Tokenizer 方案。Tokenizer 的系统研究在第四章展开，具体实现与实验入口见 `../04_transformer/README_ZH.md`。

## Checkpoint 与 Epoch 历史（强制保留）

**每一次训练运行都会单独创建 run 目录，不覆盖之前的实验。每个 Epoch 都会保存完整模型 Checkpoint 和指标。**

```text
artifacts/
└── weather/
    └── lstm/
        └── 20261205T120000Z/
            ├── best.pt
            ├── training_report.json
            ├── history.json
            ├── history.jsonl
            ├── history.csv
            ├── checkpoint_index.json
            └── checkpoints/
                ├── epoch_0001.pt
                ├── epoch_0002.pt
                ├── ...
                ├── epoch_0020.pt
                └── latest.pt
```

文件职责：

| 文件 | 用途 |
|---|---|
| `checkpoints/epoch_NNNN.pt` | 对应 Epoch 的模型权重、优化器状态、训练/验证指标和随机数状态 |
| `checkpoints/latest.pt` | 最近一个 Epoch 的完整状态 |
| `best.pt` | 验证集 Loss 最低的 Checkpoint |
| `history.json` | 完整 Epoch 指标，方便 Python 分析 |
| `history.jsonl` | 一行一个 Epoch，方便流式处理 |
| `history.csv` | 扁平化指标，方便 pandas / Excel / 绘图 |
| `checkpoint_index.json` | Epoch、Checkpoint 路径、指标及是否为最佳模型的索引 |
| `training_report.json` | 本次实验配置、训练历史、最终 Test 指标及标准化参数 |

这样第五章 Evaluation 不必重新训练，就可以读取同一次实验的所有 Epoch，分析训练曲线、验证曲线、过拟合起点、最佳 Epoch，并对不同模型/数据集/超参数实验进行横向比较。

**重要：** 每次运行使用独立 UTC 时间戳目录，避免第二次训练覆盖第一次实验。每个训练脚本都必须通过共享 `fit()` 训练引擎执行保存策略；后续章节也应遵循同一实验产物契约。时序标准化只在 train split 拟合。

## 从零理解门控单元

`classical_nn/models/cells.py` 提供显式的 `VanillaRNNCell`、`ManualLSTMCell` 和
`ManualGRUCell`。这些实现直接写出每个时间步的门控计算，适合逐行阅读和检查梯度；
正式训练脚本则使用 PyTorch 的融合 RNN/LSTM/GRU 实现，避免 Python 时间步循环成为
不必要的性能瓶颈。两条路径分别服务于理解和实验，不重复维护两套完整训练框架。

## 模型原理速览

### MLP

\[
h^{(l)} = \phi(W^{(l)}h^{(l-1)} + b^{(l)})
\]

\[
\hat y = W^{(L)}h^{(L-1)} + b^{(L)}
\]

### Vanilla RNN

\[
h_t = \tanh(W_{xh}x_t + W_{hh}h_{t-1} + b_h)
\]

\[
y_t = W_{hy}h_t + b_y
\]

### LSTM

\[
f_t=\sigma(W_f[x_t,h_{t-1}]+b_f),\quad
i_t=\sigma(W_i[x_t,h_{t-1}]+b_i)
\]

\[
\tilde C_t=\tanh(W_C[x_t,h_{t-1}]+b_C)
\]

\[
C_t=f_t\odot C_{t-1}+i_t\odot\tilde C_t
\]

\[
o_t=\sigma(W_o[x_t,h_{t-1}]+b_o),\quad
h_t=o_t\odot\tanh(C_t)
\]

### GRU

\[
z_t=\sigma(W_z[x_t,h_{t-1}]),\quad
r_t=\sigma(W_r[x_t,h_{t-1}])
\]

\[
\tilde h_t=\tanh(W_h[x_t,r_t\odot h_{t-1}])
\]

\[
h_t=(1-z_t)\odot h_{t-1}+z_t\odot\tilde h_t
\]

## 验证

```bash
pytest -q
ruff check classical_nn scripts tests
```

## 设计约束

- 最小性：只实现本章实验需要的数据适配、模型和训练循环。
- 统一性：所有模型共用训练、评估、日志和 checkpoint 机制。
- 求同存异：RNN/LSTM/GRU 保留各自门控机制；MLP 不被强行包装成循环模型。
- 数据边界：不修改第一章原始或处理后数据；本章只读。
- 可复现：显式记录 seed、数据路径、模型配置和评估结果。
- 不提前引入：不在本章实现 CNN、Transformer、RL、蒸馏或推理加速。

## 本章完成标准

- [ ] 能解释 MLP 的前向传播、损失和反向传播。
- [ ] 能推导 RNN 的时间步递推与 BPTT。
- [ ] 能解释 Vanilla RNN 的梯度消失/爆炸。
- [ ] 能推导 LSTM 的门控与细胞状态更新。
- [ ] 能解释 GRU 与 LSTM 的结构差异。
- [ ] 在同一时序数据、同一窗口和同一评价协议下比较 RNN/LSTM/GRU/MLP。
- [ ] 在文本任务上完成字符级 RNN/LSTM/GRU 对照。
- [ ] 分析模型参数量、训练时间、收敛曲线和验证集泛化差异。


---

本版新增实验配置与文本数据指纹保存；可直接使用第五章 `replay` 读取各 Epoch，时序指标仍在标准化空间。训练耗时与吞吐同时记录。
