# Chapter 03 completion record

## Scope
- CIFAR-10 image classification using Chapter 01 JSONL envelopes and external image assets.
- LeNet-style and SmallCNN baselines.
- Stratified validation split from the official training split.
- In-memory training augmentation; original Chapter 01 assets remain unchanged.
- Cross-entropy, accuracy, macro precision/recall/F1, per-class metrics, confusion matrix.
- Full per-epoch checkpoints, latest/best checkpoints, history files, config and dataset fingerprints.

## Validation performed
- Unit tests cover the Chapter 01 image adapter, asset path safety, model output shapes,
  deterministic stratified split, and per-epoch checkpoint persistence.
- A synthetic end-to-end smoke run completed one LeNet epoch and produced the expected
  test report and checkpoint artifacts.

## Deliberate non-goals
- No ViT, transfer learning, pretrained model download, or inference optimization.
- No image resizing or mutation of source assets.
- No modification of Chapter 01 data.
