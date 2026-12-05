# Chapter 04 completion record

## Implemented scope

### Shared data and tokenizer
- Reads Chapter 01 text `DatasetEnvelope` JSONL without importing Chapter 01 internals.
- Supports labeled text and unlabeled language-model corpora.
- Implements a deterministic, serializable, word-boundary Byte-BPE tokenizer with reservoir sampling over the training corpus.
- Fits the tokenizer on training text only and records the tokenizer configuration.

### Encoder classification
- Custom Multi-Head Self-Attention with Q/K/V projections.
- Padding mask semantics (`True` means blocked).
- Sinusoidal positional encoding.
- Pre-LN Encoder blocks, residual connections, GELU FFN.
- `[CLS]` classification head.
- IMDb train/validation/test pipeline and per-class metrics.

### Decoder-only language model
- Causal self-attention and upper-triangular future mask.
- Next Token Prediction dataset and loss.
- Tied token embedding / LM head weights.
- Autoregressive generation with greedy or temperature/top-k sampling.
- WikiText-2 train/validation/test pipeline.

### Experiment management
- Unique UTC run directories.
- Per-epoch model, optimizer, scheduler, metric, configuration, and RNG checkpoints.
- `best.pt`, `latest.pt`, epoch checkpoints, JSON/JSONL/CSV history.
- Input JSONL SHA-256 fingerprints.
- Epoch duration, throughput, and CUDA peak memory metrics.
- Standalone classification and generation inference scripts.

## Validation performed

- Chapter 04 unit tests: 18 passed.
- Synthetic end-to-end IMDb classification smoke run: completed one epoch and final test evaluation.
- Synthetic end-to-end WikiText-2 GPT smoke run: completed one epoch and final test evaluation.
- Synthetic checkpoint loading and inference smoke runs: classification prediction and GPT generation completed.
- Both training entry points were also invoked from the repository root to verify working-directory-independent paths.
- Default IMDb validation split reproduces Chapter 02's exact random split algorithm; stratified splitting remains optional.
- Final regression run across all four chapters: Chapter 01 = 36, Chapter 02 = 23, Chapter 03 = 7, Chapter 04 = 18 tests passed (84 total).

## Server validation guide

See `SERVER_VALIDATION.md` for the single-GPU smoke-test sequence, dependency precautions, and the current FP32 implementation boundaries.

## Not yet validated

- Full IMDb training on the user's target server.
- Full WikiText-2 GPT training on the user's target server.
- GPU memory and throughput under the user's actual CUDA / PyTorch / driver stack.
- Accuracy, perplexity, or generation quality on the full datasets.

These are intentionally left for server-side validation. Synthetic smoke-test metrics are not model-quality claims.
