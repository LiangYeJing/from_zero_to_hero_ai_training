# 04 · Transformer：从 Tokenizer 到小型语言模型

本章不直接调用 `nn.TransformerEncoder` 或现成的 GPT 模型，而是把 Transformer 的关键计算过程拆开实现。与第二章的字符级 RNN/LSTM/GRU 使用同一 IMDb 官方 Train/Test，并默认对齐 Train/Validation 样本划分；但 Tokenizer（字符级 vs. BPE）和优化配置不同，因此这属于任务级基线比较，不应直接解释为严格控制变量的纯架构消融。

本章分成两条实验线：

1. **Encoder-only Transformer**：使用 IMDb 做情感分类，与第二章的 RNN / LSTM / GRU 在同一数据集上比较。
2. **Decoder-only GPT**：使用 WikiText-2 做 Next Token Prediction，真正走一遍小型自回归语言模型的训练和生成流程。

这两条实验线使用相同的 BPE Tokenizer、注意力实现、实验记录和 Checkpoint 规范，但任务目标和模型结构不同，不强行塞进同一种训练循环。

## 1. 本章要解决什么问题？

第二章已经通过 MLP、RNN、LSTM 和 GRU 理解了前馈计算、循环状态和门控机制。现在进一步需要回答：

- 为什么 RNN 必须按时间步传递状态，而 Transformer 可以并行处理一个序列？
- Self-Attention 到底在计算什么？Q、K、V 分别承担什么作用？
- 为什么需要 Multi-Head，而不是只计算一次 Attention？
- 位置编码解决了什么问题？没有它，模型为什么无法直接区分 Token 顺序？
- Residual Connection 和 LayerNorm 如何参与每一层的计算？
- Encoder 的双向注意力与 GPT 的因果注意力有什么区别？
- 语言模型为什么可以通过 Next Token Prediction 学习文本分布？
- Tokenizer 的词表、Merge Rules 和模型 Embedding 之间是什么关系？

本章希望通过可运行代码回答这些问题，而不是只调用一个现成模型。

## 2. 与前面章节的关系

```text
01_data_collection
    |
    | 统一 DatasetEnvelope / JSONL
    |
    +-----------------------+
    |                       |
    v                       v
IMDb Train/Test          WikiText-2
    |                       |
    v                       v
02 RNN/LSTM/GRU           04 GPT
    |
    +-----------------------+
                            |
                            v
                     04 Transformer
                     Encoder / Decoder
```

本章只读取第一章处理好的文本 JSONL，不重新下载数据、不修改第一章文件，也不依赖第一章内部 Python 模块。

第一章的文本数据契约：

```json
{
  "sample_id": "imdb:train:...",
  "modality": "text",
  "payload": {
    "text": "The original text",
    "label": 1
  },
  "provenance": {
    "source_split": "train"
  },
  "metadata": {
    "label_name": "1"
  }
}
```

语言模型语料没有监督标签：

```json
{
  "sample_id": "wikitext2:train:...",
  "modality": "text",
  "payload": {
    "text": "The original corpus text"
  },
  "provenance": {
    "source_split": "train"
  },
  "metadata": {}
}
```

## 3. 环境安装

建议继续复用项目根目录的 `.venv`：

```bash
cd ~/Projects/from_zero_to_hero_ai_training
source .venv/bin/activate

cd 04_transformer
uv pip install -e ".[dev]" --no-deps --no-build-isolation
```

如果 PyTorch 已经按照服务器 CUDA 环境安装，先检查版本和 GPU 是否正常，不要为了安装本章依赖而无条件覆盖已有 CUDA 版本。下面的安装命令使用 `--no-deps`，因此要求当前环境已经有可用的 PyTorch 和 NumPy；测试时还需要 pytest：

```bash
python - <<'PY'
import torch
print("PyTorch:", torch.__version__)
print("CUDA available:", torch.cuda.is_available())
if torch.cuda.is_available():
    print("GPU:", torch.cuda.get_device_name(0))
    print("CUDA runtime:", torch.version.cuda)
PY
```

## 4. 准备第一章数据

### 4.1 IMDb：Encoder 情感分类

在第一章执行：

```bash
cd ../01_data_collection

# 先检查数据字段、标签和样本
python scripts/run_dataset_recipe.py imdb

# 处理官方训练集和测试集
python scripts/run_dataset_recipe.py imdb --process --split train
python scripts/run_dataset_recipe.py imdb --process --split test
```

预期产物：

```text
01_data_collection/data/processed/processed/imdb/
├── train.jsonl
└── test.jsonl
```

默认使用与第二章 RNN/LSTM/GRU 完全相同的随机切分规则（相同 seed、相同 validation_ratio、相同样本顺序和向下取整），从而让两章使用相同的 Train/Validation 样本。也可以通过 `--validation-split stratified` 切换为分层切分。官方 Test 不参与 Tokenizer 拟合、训练和模型选择。

### 4.2 WikiText-2：Decoder-only GPT

在第一章执行：

```bash
python scripts/run_dataset_recipe.py wikitext2

python scripts/run_dataset_recipe.py wikitext2 --process --split train
python scripts/run_dataset_recipe.py wikitext2 --process --split validation
python scripts/run_dataset_recipe.py wikitext2 --process --split test
```

预期产物：

```text
01_data_collection/data/processed/processed/wikitext2/
├── train.jsonl
├── validation.jsonl
└── test.jsonl
```

这里使用数据集原本提供的 Train / Validation / Test 划分，不将 Test 语料并入训练。

## 5. Tokenizer：Byte-level BPE

Tokenizer 决定文本如何映射为 Token ID。Embedding 层只接收整数 ID，并不知道原始字符串是什么。

本章实现一个用于教学和实验的 Byte-level BPE：

1. 将 UTF-8 字节作为初始符号，初始字节词表覆盖 0–255。
2. 统计训练语料中相邻符号对的频率。
3. 每次选择频率最高的符号对进行合并。
4. 保存 Merge Rules 和词表。
5. 推理时按照学习到的 Merge Rank 重放合并规则。

其核心过程可以表示为：

\[
D_{\mathrm{bytes}} \rightarrow V_0
\]

\[
(a,b)=\arg\max_{(x,y)}\operatorname{Frequency}(x,y)
\]

\[
V_{t+1}=V_t\cup\{a\Vert b\}
\]

重复执行，直到达到词表规模或没有满足最低频率要求的符号对。

### 关于实现边界

当前实现采用**词边界内合并**的简化 Byte-BPE：空白字符以原始字节保留，BPE 合并只发生在非空白片段内部。

它可以覆盖任意 UTF-8 字节，不会因为未登录字符而直接丢失内容，但它并不等同于 GPT-2、tiktoken 或 SentencePiece 的完整分词实现。尤其是预分词规则、词表组织和特殊 Token 约定均有差异。

本章的重点是理解 BPE 的统计与合并机制，而不是声称复刻某个工业级 Tokenizer。

### 防止数据泄漏

- IMDb Tokenizer 只使用官方 Train 内部的训练子集拟合。
- WikiText-2 Tokenizer 只使用官方 Train 拟合。
- Validation 和 Test 只使用已经拟合好的 Tokenizer 编码。
- Tokenizer 的完整 Merge Rules 保存在每次实验目录中，推理不需要重新训练。

默认词表目标为 2048，实际词表可能小于目标值，因为可合并的符号对数量有限。默认最多从整个训练语料中通过固定随机种子的 Reservoir Sampling 抽取 200,000 个词元用于学习 Merge Rules，避免只取语料开头造成分布偏置，同时控制纯 Python BPE 训练成本；可通过 `--tokenizer-max-training-words` 调整。

## 6. Transformer Encoder：IMDb 情感分类

### 6.1 模型结构

```text
原始文本
   |
Byte-level BPE
   |
[CLS] Token IDs [EOS]
   |
Token Embedding
   |
Sinusoidal Positional Encoding
   |
Transformer Encoder Block × N
   |
LayerNorm
   |
读取 CLS 表示
   |
Linear Classification Head
   |
Positive / Negative
```

本章直接实现 Multi-Head Attention、FFN、Residual Connection 和 LayerNorm，不调用 PyTorch 封装的 Transformer Encoder。

### 6.2 Scaled Dot-Product Attention

给定 Query、Key 和 Value：

\[
Q,K,V\in\mathbb{R}^{T\times d_k}
\]

注意力计算为：

\[
\operatorname{Attention}(Q,K,V)
=
\operatorname{Softmax}
\left(
\frac{QK^\top}{\sqrt{d_k}}+M
\right)V
\]

其中 \(M\) 是可选 Mask。Padding Mask 会屏蔽无效 Token，因果 Mask 会屏蔽未来 Token。

### 6.3 Multi-Head Attention

不同 Head 在不同的投影子空间中计算注意力：

\[
\operatorname{head}_i
=
\operatorname{Attention}
(QW_i^Q,KW_i^K,VW_i^V)
\]

\[
\operatorname{MHA}(Q,K,V)
=
\operatorname{Concat}(\operatorname{head}_1,\ldots,\operatorname{head}_h)W^O
\]

代码中会显式完成 Q/K/V 线性投影、维度拆分、Scaled Dot-Product、Head 拼接和输出投影。

### 6.4 Positional Encoding

Self-Attention 本身不包含序列顺序，因此需要位置编码：

\[
PE(pos,2i)=
\sin\left(
\frac{pos}{10000^{2i/d_{\mathrm{model}}}}
\right)
\]

\[
PE(pos,2i+1)=
\cos\left(
\frac{pos}{10000^{2i/d_{\mathrm{model}}}}
\right)
\]

本章先使用固定正弦/余弦位置编码，不引入 RoPE，避免同时引入过多机制。

### 6.5 Encoder Block

使用 Pre-LN 结构：

\[
X'=X+\operatorname{MHA}(\operatorname{LN}(X))
\]

\[
Y=X'+\operatorname{FFN}(\operatorname{LN}(X'))
\]

FFN 对每个 Token 位置独立应用：

\[
\operatorname{FFN}(x)
=
W_2\operatorname{GELU}(W_1x+b_1)+b_2
\]

Encoder 分类任务使用 `[CLS]` 位置的最终表示进入分类头。

### 6.6 训练命令

先用较小配置做服务器环境验证：

```bash
cd ../04_transformer

python scripts/train_text_classifier.py \
    --train ../01_data_collection/data/processed/processed/imdb/train.jsonl \
    --test ../01_data_collection/data/processed/processed/imdb/test.jsonl \
    --tokenizer-vocab-size 512 \
    --max-length 256 \
    --d-model 128 \
    --num-heads 4 \
    --num-layers 2 \
    --ffn-dim 512 \
    --batch-size 16 \
    --epochs 1 \
    --num-workers 0
```

确认数据读取、Tokenizer、前向传播、反向传播、Checkpoint 和 Test 流程正常后，再提高训练预算。

如果需要单独使用分层切分，可增加 `--validation-split stratified`。正式实验可以从以下配置开始：

```bash
python scripts/train_text_classifier.py \
    --tokenizer-vocab-size 2048 \
    --max-length 512 \
    --d-model 128 \
    --num-heads 4 \
    --num-layers 2 \
    --ffn-dim 512 \
    --batch-size 32 \
    --epochs 10 \
    --learning-rate 3e-4 \
    --weight-decay 0.01 \
    --seed 42
```

模型规模、Epoch 和 Batch Size 都是实验起点，不是已经验证过的最优配置。当前训练入口为单 GPU、FP32 实现，不会自动使用多张 GPU；真实服务器验证步骤见 `SERVER_VALIDATION.md`。

## 7. Decoder-only GPT：Next Token Prediction

Encoder 分类任务只能说明模型能够利用上下文完成判别，还不足以覆盖语言模型的生成训练。

因此，本章增加一条独立的自回归语言模型实验线。

### 7.1 模型结构

```text
Token IDs
   |
Token Embedding
   |
Positional Encoding
   |
Causal Transformer Block × N
   |
Final LayerNorm
   |
LM Head
   |
Vocabulary Logits
```

GPT 使用因果注意力 Mask：

\[
M_{ij}=
\begin{cases}
0,&j\le i\
-\infty,&j>i
\end{cases}
\]

因此位置 \(i\) 只能读取当前位置和过去位置，不能读取未来 Token。

### 7.2 Next Token Prediction

输入序列：

```text
[BOS] The model learns from
```

监督目标：

```text
The model learns from data
```

训练目标是最大化下一个 Token 的条件概率：

\[
\mathcal{L}
=
-\sum_{t=1}^{T-1}
\log P(x_{t+1}\mid x_{\le t})
\]

代码中将同一 Token Stream 切分为固定长度 Block，输入与目标向右错开一个 Token。

### 7.3 训练命令

先进行小规模环境验证：

```bash
python scripts/train_language_model.py \
    --tokenizer-vocab-size 512 \
    --block-size 64 \
    --d-model 128 \
    --num-heads 4 \
    --num-layers 2 \
    --ffn-dim 512 \
    --batch-size 16 \
    --epochs 1 \
    --num-workers 0
```

确认训练流程正常后，再提高训练预算：

```bash
python scripts/train_language_model.py \
    --tokenizer-vocab-size 2048 \
    --block-size 128 \
    --d-model 128 \
    --num-heads 4 \
    --num-layers 4 \
    --ffn-dim 512 \
    --batch-size 64 \
    --epochs 10 \
    --learning-rate 3e-4 \
    --weight-decay 0.01 \
    --seed 42
```

当前 GPT 是用于理解和实验的小型 Decoder-only 模型，不是为了在 WikiText-2 上达到工业级语言模型的生成质量。当前实现为单 GPU、FP32，不包含 DDP、AMP 或 KV Cache。

## 8. 推理与生成

### 8.1 IMDb 情感预测

训练结束后，找到对应 Run 目录中的 `best.pt`：

```bash
python scripts/predict_sentiment.py \
    --checkpoint artifacts/imdb/transformer_encoder/<run_id>/best.pt \
    --text "This movie is surprisingly good."
```

脚本自动读取同目录的 `tokenizer.json`，输出类别和概率。

### 8.2 GPT 文本生成

```bash
python scripts/generate_text.py \
    --checkpoint artifacts/wikitext2/gpt/<run_id>/best.pt \
    --prompt "The history of" \
    --max-new-tokens 100 \
    --temperature 0.8 \
    --top-k 40
```

参数含义：

- `temperature=0`：贪心选择概率最高的 Token。
- `temperature>0`：按温度缩放后的概率采样。
- `top-k`：每一步只保留概率最高的 K 个候选 Token。
- `max-new-tokens`：最多生成多少个新 Token。

### 8.3 检查 Tokenizer

```bash
python scripts/inspect_tokenizer.py \
    --tokenizer artifacts/imdb/transformer_encoder/<run_id>/tokenizer.json \
    --text "A small Transformer model."
```

## 9. Checkpoint 与实验记录

每次运行使用独立 UTC Run ID，不覆盖已有实验：

```text
artifacts/
├── imdb/
│   └── transformer_encoder/
│       └── <run_id>/
│           ├── best.pt
│           ├── tokenizer.json
│           ├── experiment_config.json
│           ├── data_fingerprint.json
│           ├── training_report.json
│           ├── history.json
│           ├── history.jsonl
│           ├── history.csv
│           ├── checkpoint_index.json
│           └── checkpoints/
│               ├── epoch_0001.pt
│               ├── epoch_0002.pt
│               └── latest.pt
│
└── wikitext2/
    └── gpt/
        └── <run_id>/
            └── ...
```

每个 Epoch 的 Checkpoint 保存：

- Model State。
- Optimizer State。
- Scheduler State。
- Epoch 编号。
- Train / Validation 指标。
- 最佳 Validation Loss。
- 模型配置和实验配置。
- Python、NumPy、PyTorch 和 CUDA 随机数状态。

Encoder 分类记录：

- Cross Entropy Loss。
- Accuracy。
- Macro Precision / Recall / F1。
- Per-class 指标。
- Confusion Matrix。
- Epoch 耗时、样本吞吐和 CUDA 峰值显存。

GPT 记录：

- Next Token Cross Entropy。
- Perplexity。
- Token Accuracy。
- Epoch 耗时、Token 吞吐和 CUDA 峰值显存。

`best.pt` 根据 Validation Loss 选择。训练结束后才加载最佳模型进行官方 Test 评估。

## 10. 测试与代码检查

```bash
pytest -q
ruff check transformer_chapter scripts tests
```

测试覆盖：

- 第一章 DatasetEnvelope 读取。
- BPE 合并、编码、解码和保存/加载。
- Multi-Head Attention 的输出维度。
- Causal Mask 是否阻断未来信息。
- Padding Mask 是否生效。
- Encoder 分类器和 GPT 的输出维度。
- GPT 自回归生成。
- 两条训练线的逐 Epoch Checkpoint 保存。

## 11. 设计边界

- **最小性：** 先完成 BPE、Encoder 分类和 Decoder-only GPT，不急于引入更多变体。
- **统一性：** 两条任务线共享数据读取、Tokenizer、实验记录和 Checkpoint 约定。
- **求同存异：** Encoder 使用双向上下文；GPT 使用因果 Mask，不能把二者的注意力规则混为一谈。
- **依赖倒置：** 本章只依赖第一章公开的 JSONL 数据契约，不导入第一章内部实现。
- **防止泄漏：** Tokenizer 只在训练数据拟合；Validation 用于选择模型；Test 只用于最终评估。
- **可复现：** 记录数据指纹、Tokenizer、配置、随机种子、训练历史和 Checkpoint。
- **不夸大结果：** 当前是教学和实验基线，不等同于完整复刻 GPT-2、LLaMA 或其他工业级模型。

## 本章完成标准

- [ ] 能解释 Tokenizer、Vocabulary、BPE Merge Rules 和 Token ID。
- [ ] 能推导 Scaled Dot-Product Attention。
- [ ] 能解释 Q、K、V 和 Multi-Head 的作用。
- [ ] 能解释 Padding Mask 与 Causal Mask 的区别。
- [ ] 能解释 Positional Encoding 的必要性。
- [ ] 能逐步跟踪 Encoder Block 的 Residual、LayerNorm 和 FFN。
- [ ] 能使用 Transformer Encoder 完成 IMDb 分类。
- [ ] 能使用 Decoder-only GPT 完成 Next Token Prediction。
- [ ] 能加载 Checkpoint 并执行文本预测和生成。
- [ ] 能分析 Loss、Perplexity、Accuracy、吞吐和显存成本。

---

**本章不是为了简单地把一个 Transformer 跑起来，而是要真正理解：Token 是如何进入模型的，信息是如何在 Attention 中交互的，以及模型又是如何通过下一个 Token 的预测逐步学习语言分布的。**


---

新增 ViT 和多来源语料实验，见下节。


## 新增：ViT 与多来源语料

ViT 复用第三章的 CIFAR-10 数据适配、划分、增强、指标和逐 Epoch 权重管理；图像分成不重叠 4×4 Patch，再进入 Encoder。默认 128 维、4 层。

```bash
cd 04_transformer
python scripts/train_vision_transformer.py --model vit --epochs 1 --batch-size 32
```

GPT 可以通过可重复指定的 `--extra-train` 融合第一章的其他文本训练语料。与单一 WikiText-2 语料对照，保持 Validation/Test 不变；仅对融合训练数据做精确文本去重和与保留集的精确重复过滤，不保证发现语义近重复。不要将其他数据集的 Test 当作额外训练集。

```bash
python scripts/train_language_model.py --extra-train ../01_data_collection/data/processed/processed/imdb/train.jsonl --epochs 1
```

06 复用 GPT 权重，07 复用 Tokenizer 并蒸馏草稿模型，08 对比 KV Cache 与投机解码。05 可以按 Epoch 重放。
