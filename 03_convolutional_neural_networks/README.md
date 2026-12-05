# 03 · Convolutional Neural Networks (CNN)

This chapter trains CNN image classifiers on the CIFAR-10 artifacts produced by Chapter 01. It does not download the dataset again, duplicate image files, or modify original assets.

## Goals

- Understand convolution, channels, kernels, stride, padding, pooling, and receptive fields.
- Study a LeNet-style network and a deeper SmallCNN.
- Use a clean train/validation/test protocol.
- Preserve a complete checkpoint and metrics after every epoch for Chapter 05 Evaluation.

ViT is intentionally out of scope here; it belongs to the later Transformer/vision-Transformer work.

## 1. Chapter 01 data contract

The selected dataset is `p2pfl/CIFAR10`: 60,000 RGB 32×32 images across 10 classes. Chapter 01 stores image bytes separately from JSONL metadata:

```text
01_data_collection/data/processed/
├── processed/cifar10/
│   ├── train.jsonl
│   └── test.jsonl
└── assets/<prefix>/<sha256>.png
```

Each JSONL record uses the shared envelope. The image payload contains `asset_ref`, `width`, `height`, `mode`, and `label`; `metadata.label_name` contains the human-readable class name. `asset_ref` is relative to `data/processed/assets/`.

## 2. Install

Reuse the project-root virtual environment:

```bash
cd ~/Projects/from_zero_to_hero_ai_training
source .venv/bin/activate
cd 03_convolutional_neural_networks
uv pip install -e ".[dev]"
```

If PyTorch and torchvision are already installed for the machine's CUDA setup, check their compatibility before installing; do not blindly replace a working CUDA build.

```bash
python - <<'PY'
import torch, torchvision
print("torch:", torch.__version__)
print("torchvision:", torchvision.__version__)
print("CUDA:", torch.cuda.is_available())
if torch.cuda.is_available():
    print("GPU:", torch.cuda.get_device_name(0))
PY
```

## 3. Prepare Chapter 01 data

If CIFAR-10 has not been processed yet:

```bash
cd ../01_data_collection

# Preview the actual schema and two examples first.
python scripts/run_dataset_recipe.py cifar10

# Review reports/raw_inspection/cifar10/dataset_preview.html.
# Then process the official train and test splits.
python scripts/run_dataset_recipe.py cifar10 --process --split train
python scripts/run_dataset_recipe.py cifar10 --process --split test
```

Expected outputs:

```text
data/processed/processed/cifar10/train.jsonl
data/processed/processed/cifar10/test.jsonl
data/processed/assets/
```

Chapter 03 only consumes these local artifacts.

## 4. Inspect two actual images

```bash
cd ../03_convolutional_neural_networks

python scripts/inspect_images.py     --split train     --output reports/cifar10_sample_preview.png
```

The script prints two real records and saves a small image preview. It resolves the image bytes through Chapter 01's asset store.

## 5. Models

### LeNet

A compact LeNet-style CNN adapted to RGB 32×32 inputs: two convolution/pooling stages followed by a three-layer classifier.

### SmallCNN

A deeper baseline using Conv-BatchNorm-ReLU blocks, max pooling, global average pooling, and a linear classification head. It is not a ResNet and does not use residual connections.

Both models use the same training and evaluation pipeline.

## 6. Training protocol

Chapter 01 provides the official train and test splits. Chapter 03 creates a deterministic, class-stratified validation split from the official training split (10% by default):

- Train: approximately 90% of official train
- Validation: approximately 10% of official train
- Test: official test, held out until final evaluation

Training uses random crop and random horizontal flip. Validation and test use deterministic transforms. All splits use the same CIFAR-10 normalization statistics.

Train LeNet:

```bash
python scripts/train_cnn.py     --model lenet     --epochs 20     --batch-size 128     --learning-rate 1e-3     --weight-decay 1e-4     --seed 42
```

Train SmallCNN:

```bash
python scripts/train_cnn.py     --model small_cnn     --epochs 20     --batch-size 128     --learning-rate 1e-3     --weight-decay 1e-4     --seed 42
```

CPU smoke test:

```bash
python scripts/train_cnn.py     --model lenet --device cpu --num-workers 0 --epochs 2
```

## 7. Per-epoch checkpoints

Each run receives a unique UTC Run ID and never overwrites earlier experiments:

```text
artifacts/cifar10/<model>/<run_id>/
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
    └── latest.pt
```

Each epoch checkpoint stores model and optimizer states, epoch number, train/validation metrics, best validation loss, config, seed, and RNG states. `best.pt` is selected by minimum validation loss. Only the best checkpoint is evaluated on the official test split after training.

Metrics include cross-entropy loss, accuracy, macro precision/recall/F1, per-class scores, and confusion matrix. Scalar metrics are also written to CSV for Chapter 05; detailed class metrics and confusion matrices remain in JSON.

`data_fingerprint.json` includes the JSONL hash and a content fingerprint over all referenced image assets.

## 8. Tests

```bash
pytest -q
ruff check cnn_chapter scripts tests
```

## Design constraints

- Minimality: start with LeNet and one SmallCNN rather than accumulating architectures.
- Consistency: models share the data adapter, training loop, metrics, checkpoint policy, and report contract.
- Dependency inversion: this chapter consumes only Chapter 01's public JSONL envelope and asset-path contract; it does not import Chapter 01 internals.
- Preserve differences: model-specific architecture and task-time augmentation remain explicit.
- Data integrity: original assets are immutable; augmentations are applied in memory only.
- Leakage prevention: validation comes from a stratified split of train; official test is held out until final evaluation.
- Reproducibility: record seed, config, data fingerprints, metrics, and every epoch state.


---

The image trainer accepts injected model factories; Chapter 04 ViT reuses it without making Chapter 03 depend on Transformers. Chapter 05 supports replay.
