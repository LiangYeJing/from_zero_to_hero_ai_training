# 03 · 卷积神经网络（CNN）

本章使用第一章已经完成处理的 CIFAR-10 数据，学习 CNN 的图像分类流程。**不重新下载数据、不复制第一章的图像、不修改原始 Asset。**

## 本章目标

1. 理解卷积、通道、卷积核、步幅、填充、池化和感受野。
2. 从 LeNet 风格网络入手，理解 CNN 如何从局部特征逐层形成高层表示。
3. 使用一个更深的 SmallCNN，比较网络深度、Batch Normalization 和 Global Average Pooling 的影响。
4. 建立训练、验证、测试分离的图像分类实验。
5. 每个 Epoch 保存完整 Checkpoint，供第五章 Evaluation 直接比较。

本章先聚焦 CNN，不提前引入 ViT。ViT 属于后续视觉 Transformer 研究，不应把卷积模型和注意力模型混成一个实现。

## 1. 数据来源与第一章契约

第一章已确定 CIFAR-10：

- Hugging Face：`p2pfl/CIFAR10`
- 60,000 张 RGB 图像，10 个类别
- 官方 Train：50,000 张
- 官方 Test：10,000 张
- 图像尺寸：32 × 32
- 类别 ID：0–9，类别名称由第一章记录

第一章输出采用统一 Envelope，图像二进制文件单独存储：

```text
01_data_collection/data/processed/
├── processed/
│   └── cifar10/
│       ├── train.jsonl
│       └── test.jsonl
└── assets/
    └── <sha-prefix>/
        └── <sha256>.png
```

JSONL 每行的核心结构：

```json
{
  "sample_id": "cifar10:train:...",
  "modality": "image",
  "payload": {
    "asset_ref": "ab/abcdef....png",
    "width": 32,
    "height": 32,
    "mode": "RGB",
    "label": 0
  },
  "provenance": {
    "source_dataset_id": "p2pfl/CIFAR10",
    "source_split": "train"
  },
  "metadata": {
    "label_name": "airplane"
  }
}
```

这里的 `asset_ref` 是相对于 `data/processed/assets/` 的路径。**不要把图片二进制内容塞进 JSONL，也不要在第二章重新下载图片。**

## 2. 环境安装

建议继续复用项目根目录的 `.venv`：

```bash
cd ~/Projects/from_zero_to_hero_ai_training
source .venv/bin/activate

cd 03_convolutional_neural_networks
uv pip install -e ".[dev]"
```

如果当前 PyTorch/torchvision 已经按机器 CUDA 环境安装，先检查二者版本匹配，不要为了安装本章依赖而无条件覆盖已有 CUDA 版本：

```bash
python - <<'PY'
import torch
import torchvision
print("torch:", torch.__version__)
print("torchvision:", torchvision.__version__)
print("CUDA available:", torch.cuda.is_available())
if torch.cuda.is_available():
    print("GPU:", torch.cuda.get_device_name(0))
PY
```

## 3. 准备第一章数据

如果第一章尚未处理 CIFAR-10，在第一章目录执行：

```bash
cd ../01_data_collection

# 第一步：只预览，确认真实 Schema 和两个样本
python scripts/run_dataset_recipe.py cifar10

# 第二步：检查 reports/raw_inspection/cifar10/dataset_preview.html
# 第三步：处理官方训练集
python scripts/run_dataset_recipe.py cifar10 --process --split train

# 第四步：处理官方测试集
python scripts/run_dataset_recipe.py cifar10 --process --split test
```

默认输出位置：

```text
data/processed/processed/cifar10/train.jsonl
data/processed/processed/cifar10/test.jsonl
data/processed/assets/
```

第二章不会自动触发第一章处理流程。如果文件不存在，先回到第一章完成处理。

## 4. 先检查两张真实图像

回到第三章：

```bash
cd ../03_convolutional_neural_networks

python scripts/inspect_images.py     --split train     --output reports/cifar10_sample_preview.png
```

脚本会：
- 读取两条真实 JSONL 记录；
- 显示 sample ID、标签、类别名称、图像尺寸和 Asset 路径；
- 从第一章 Asset Store 加载图片；
- 保存两张图的预览图。

也可以检查官方测试集：

```bash
python scripts/inspect_images.py --split test     --output reports/cifar10_test_preview.png
```

## 5. 模型结构

### LeNet

```text
RGB 32×32
   |
Conv(5×5) + Tanh
   |
AvgPool(2×2)
   |
Conv(5×5) + Tanh
   |
AvgPool(2×2)
   |
Flatten
   |
FC 120 -> FC 84 -> FC 10
```

LeNet 用于理解卷积特征提取、池化和全连接分类头。这里针对 RGB 32×32 输入进行了适配。

### SmallCNN

```text
RGB 32×32
   |
Conv + BatchNorm + ReLU + MaxPool
   |
Conv + BatchNorm + ReLU + MaxPool
   |
Conv + BatchNorm + ReLU + MaxPool
   |
Conv + BatchNorm + ReLU
   |
Global Average Pooling
   |
Linear -> 10 classes
```

SmallCNN 是本章稍深一点的对照模型，用来观察 BatchNorm、网络深度和全局平均池化的作用。它不是 ResNet，也不引入残差连接。

## 6. 训练与评估协议

第一章提供官方 Train 和 Test。本章从官方 Train 内部按类别分层抽取 10% 作为 Validation：

- Train：官方训练数据中约 90%
- Validation：官方训练数据中约 10%
- Test：官方测试集，训练和模型选择过程中不使用

分层划分由 `--seed` 控制。训练集使用随机裁剪和随机水平翻转；Validation/Test 不做随机增强。归一化使用固定 CIFAR-10 通用统计量，训练与评估使用相同参数。

### 训练 LeNet

```bash
python scripts/train_cnn.py     --model lenet     --epochs 20     --batch-size 128     --learning-rate 1e-3     --weight-decay 1e-4     --seed 42
```

### 训练 SmallCNN

```bash
python scripts/train_cnn.py     --model small_cnn     --epochs 20     --batch-size 128     --learning-rate 1e-3     --weight-decay 1e-4     --seed 42
```

### CPU 或自定义数据路径

```bash
python scripts/train_cnn.py     --data-dir ../01_data_collection/data/processed/processed/cifar10     --asset-dir ../01_data_collection/data/processed/assets     --model lenet     --device cpu     --num-workers 0     --epochs 2
```

`--epochs 2` 适合先做 smoke test，不代表正式实验配置。

## 7. 每个 Epoch 的 Checkpoint（强制保留）

每次运行使用独立 UTC Run ID，不覆盖之前实验：

```text
artifacts/
└── cifar10/
    └── small_cnn/
        └── <run_id>/
            ├── best.pt
            ├── experiment_config.json
            ├── data_fingerprint.json
            ├── training_report.json
            ├── history.json
            ├── history.jsonl
            ├── history.csv
            ├── checkpoint_index.json
            └── checkpoints/
                ├── epoch_0001.pt
                ├── epoch_0002.pt
                ├── ...
                └── latest.pt
```

每个 Epoch Checkpoint 保存：
- 模型参数；
- 优化器状态；
- Epoch 编号；
- Train/Validation Loss、Accuracy、Macro Precision/Recall/F1；
- 最佳 Validation Loss；
- 配置、随机种子和 RNG 状态。

`best.pt` 按 Validation Loss 最低选择。训练结束后只加载 Best Checkpoint，在官方 Test 上进行一次最终评估。

`history.csv` 只保留标量指标，适合第五章批量读取和绘图；完整混淆矩阵、分类别指标保存在 `history.json`。最终 Test 的混淆矩阵和分类别指标写入 `training_report.json`。

`data_fingerprint.json` 记录 JSONL 与引用图像 Asset 的内容指纹。数据文件或图像内容变化后，指纹也会变化。

## 8. 产物指标

分类任务记录：
- Cross Entropy Loss
- Accuracy
- Macro Precision
- Macro Recall
- Macro F1
- Per-class Precision / Recall / F1 / Support
- Confusion Matrix

不能只看 Accuracy。类别不平衡时，Macro-F1 和混淆矩阵能提供额外信息。

## 9. 测试

```bash
pytest -q
ruff check cnn_chapter scripts tests
```

## 10. 设计边界

- **最小性：** 先实现 LeNet 和一个 SmallCNN，不为了模型数量堆砌结构。
- **统一性：** 两个模型共用 Dataset、训练循环、指标、Checkpoint 和报告格式。
- **依赖倒置：** 本章只依赖第一章公开的 JSONL Envelope 与 Asset 路径契约，不导入第一章内部模块。
- **求同存异：** 图像读取和实验管理共用；训练增强与模型结构按任务和模型明确配置。
- **数据边界：** 不修改第一章数据、不覆盖原图、不把增强后的图片保存回原始 Asset Store。
- **防止泄漏：** Validation 从 Train 分层划分；官方 Test 只用于最终评估。
- **可复现：** 记录 seed、数据指纹、配置、指标和每个 Epoch 的完整状态。

## 本章完成标准

- [ ] 能解释卷积核、步幅、填充、通道和感受野。
- [ ] 能手算简单卷积层的输出尺寸。
- [ ] 能解释池化与全连接分类头。
- [ ] 能读懂 LeNet 和 SmallCNN 的前向传播。
- [ ] 能比较两种 CNN 的收敛、泛化和计算成本。
- [ ] 能分析混淆矩阵和各类别指标。
- [ ] 所有 Epoch Checkpoint 可供第五章独立加载和比较。

---

**本章不是为了追求一个漂亮的 CIFAR-10 Accuracy，而是通过真实数据把卷积神经网络从输入、特征提取、分类、训练到评估完整走一遍。**


---

本版图像训练入口支持注入模型工厂，第四章 ViT 复用此训练逻辑，不在第三章引入对 Transformer 的依赖。第五章支持重评估。
