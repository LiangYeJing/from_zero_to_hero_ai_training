# 第四章服务器验证清单

本文档用于在真实服务器上做首次验证。建议先使用一张 GPU 和较小配置，确认数据、依赖、训练、Checkpoint 与推理全部正常，再运行正式配置。

## 1. 检查运行环境

在项目根目录：

```bash
cd ~/Projects/from_zero_to_hero_ai_training
source .venv/bin/activate

python - <<'PY'
import sys
import torch
import numpy

print("Python:", sys.version)
print("PyTorch:", torch.__version__)
print("NumPy:", numpy.__version__)
print("CUDA available:", torch.cuda.is_available())
print("CUDA runtime:", torch.version.cuda)

if torch.cuda.is_available():
    for index in range(torch.cuda.device_count()):
        props = torch.cuda.get_device_properties(index)
        print(
            f"GPU {index}: {props.name}, "
            f"memory={props.total_memory / 1024**3:.1f} GiB, "
            f"compute_capability={props.major}.{props.minor}"
        )
PY
```

不要为了安装第四章而覆盖服务器已经验证可用的 PyTorch/CUDA 组合。确认 PyTorch、NumPy 已经存在后，安装本章代码。命令不会自动替换 PyTorch/CUDA；如果环境缺少 pytest，再按后文单独安装：

```bash
python -m pip install -e "./04_transformer[dev]" --no-deps --no-build-isolation
```

如果缺少 `pytest`，单独安装：

```bash
python -m pip install pytest
```

## 2. 确认第一章数据已准备

IMDb：

```bash
cd 01_data_collection
python scripts/run_dataset_recipe.py imdb
python scripts/run_dataset_recipe.py imdb --process --split train
python scripts/run_dataset_recipe.py imdb --process --split test
```

WikiText-2：

```bash
python scripts/run_dataset_recipe.py wikitext2
python scripts/run_dataset_recipe.py wikitext2 --process --split train
python scripts/run_dataset_recipe.py wikitext2 --process --split validation
python scripts/run_dataset_recipe.py wikitext2 --process --split test
```

确认以下文件存在：

```text
01_data_collection/data/processed/processed/
├── imdb/
│   ├── train.jsonl
│   └── test.jsonl
└── wikitext2/
    ├── train.jsonl
    ├── validation.jsonl
    └── test.jsonl
```

不要将 WikiText-2 的 validation/test 合并进 train。

## 3. 运行单卡 Smoke Test

先运行本章测试：

```bash
cd ../04_transformer
python -m pytest -q
```

### 3.1 IMDb Encoder

```bash
python scripts/train_text_classifier.py \
    --tokenizer-vocab-size 512 \
    --tokenizer-max-training-words 20000 \
    --max-length 256 \
    --d-model 64 \
    --num-heads 4 \
    --num-layers 1 \
    --ffn-dim 128 \
    --batch-size 8 \
    --epochs 1 \
    --device cuda:0 \
    --num-workers 0
```

检查是否出现：

- Tokenizer 训练完成；
- Epoch 训练和 Validation 指标；
- `best.pt` 和 `checkpoints/epoch_0001.pt`；
- 最终 Test 指标；
- `training_report.json`。

### 3.2 WikiText-2 GPT

```bash
python scripts/train_language_model.py \
    --tokenizer-vocab-size 512 \
    --tokenizer-max-training-words 20000 \
    --block-size 64 \
    --d-model 64 \
    --num-heads 4 \
    --num-layers 1 \
    --ffn-dim 128 \
    --batch-size 8 \
    --epochs 1 \
    --device cuda:0 \
    --num-workers 0
```

检查是否出现：

- Tokenizer 训练完成；
- Train / Validation Loss 与 Perplexity；
- `best.pt` 和逐 Epoch Checkpoint；
- 最终 Test Loss、Perplexity 和 Token Accuracy。

### 3.3 推理验证

从上一步的输出中复制实际 Run ID：

```bash
python scripts/predict_sentiment.py \
    --checkpoint artifacts/imdb/transformer_encoder/<run_id>/best.pt \
    --text "This movie is surprisingly good." \
    --device cuda:0

python scripts/generate_text.py \
    --checkpoint artifacts/wikitext2/gpt/<run_id>/best.pt \
    --prompt "The history of" \
    --max-new-tokens 50 \
    --temperature 0.8 \
    --top-k 40 \
    --device cuda:0
```

## 4. 观察 GPU 资源

另开一个终端：

```bash
watch -n 1 nvidia-smi
```

训练脚本会记录每个 Epoch 的：

- Epoch 实际耗时；
- Samples/s 或 Tokens/s；
- CUDA Peak Allocated Memory。

计时结束前会同步 CUDA，避免只统计 Kernel 提交时间。

## 5. 正式训练起点

Smoke Test 完成后，再使用第四章 README 中的完整训练命令。先固定数据、Seed 和模型配置，保存第一轮结果，再逐项调整：

1. `max-length` / `block-size`；
2. `d-model`、`num-layers` 和 `ffn-dim`；
3. `batch-size`；
4. `learning-rate` 和 `epochs`。

一次不要同时改动所有变量，否则难以判断性能变化来自哪里。

## 6. 当前实现边界

- 当前训练入口是**单 GPU、FP32**实现；`--device cuda:0` 使用第一张可见 GPU，不会自动使用两张 P100。
- 当前没有实现 DDP、DataParallel、AMP、梯度累积或 KV Cache。
- Attention 使用显式矩阵计算，目的是清楚展示机制，不是追求极限吞吐。
- 当前模型是教学规模的 Transformer Encoder 和 Decoder-only GPT，不应将小规模 WikiText-2 结果解释为工业级语言模型能力。
- 本地合成数据 Smoke Test 只验证程序链路，不代表真实 IMDb/WikiText-2 的精度或生成质量。

完成本清单后，第四章才算通过目标服务器的环境验证。
