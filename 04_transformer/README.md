# 04 · Transformer: From Tokenization to a Small Language Model

This chapter does not call `nn.TransformerEncoder` or load a pretrained GPT. Instead, it implements the essential Transformer computations explicitly. The IMDb runs share the official train/test splits and, by default, the exact train/validation sample partition with Chapter 02's character-level RNN/LSTM/GRU baselines. Tokenization (character-level versus BPE) and optimizer settings still differ, so this is a task-level baseline comparison, not a strictly controlled architecture-only ablation.

It contains two separate experiments:

1. **Encoder-only Transformer:** IMDb sentiment classification, compared with the RNN/LSTM/GRU baselines from Chapter 02.
2. **Decoder-only GPT:** Next-token prediction on WikiText-2, covering the training and generation loop of a small autoregressive language model.

The two experiments share the BPE tokenizer, attention implementation, experiment records, and checkpoint conventions. Their objectives and attention masks remain distinct.

## 1. Questions addressed in this chapter

Chapter 02 introduced MLP, RNN, LSTM, and GRU. This chapter moves on to the following questions:

- Why does an RNN pass state from one time step to the next, while a Transformer can process a sequence in parallel?
- What exactly does Self-Attention compute? What roles do Q, K, and V play?
- Why use multiple attention heads?
- Why does a Transformer need positional information?
- How do residual connections and LayerNorm participate in each block?
- What is the difference between bidirectional Encoder attention and causal GPT attention?
- How does Next Token Prediction train an autoregressive language model?
- How are tokenizer vocabulary IDs connected to the model's embedding matrix?

The goal is to answer these questions through executable code rather than a call to a prebuilt model.

## 2. Relationship to previous chapters

```text
01_data_collection
    |
    | DatasetEnvelope / JSONL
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

This chapter reads the processed text JSONL files produced by Chapter 01. It does not download the datasets again, modify Chapter 01 files, or import Chapter 01 internal Python modules.

## 3. Environment

Reuse the project-root virtual environment:

```bash
cd ~/Projects/from_zero_to_hero_ai_training
source .venv/bin/activate

cd 04_transformer
uv pip install -e ".[dev]" --no-deps --no-build-isolation
```

If PyTorch is already installed for the server's CUDA environment, check it before installing dependencies. Do not blindly replace a working CUDA build.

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

## 4. Prepare Chapter 01 data

### 4.1 IMDb: Encoder classification

Run in Chapter 01:

```bash
cd ../01_data_collection

python scripts/run_dataset_recipe.py imdb
python scripts/run_dataset_recipe.py imdb --process --split train
python scripts/run_dataset_recipe.py imdb --process --split test
```

Expected artifacts:

```text
01_data_collection/data/processed/processed/imdb/
├── train.jsonl
└── test.jsonl
```

By default, the validation split exactly reproduces Chapter 02's random split rule (same seed, ratio, sample order, and floor-based count), so both chapters use the same train/validation examples. Use `--validation-split stratified` to opt into stratification. The official test split is not used for tokenizer fitting, training, or model selection.

### 4.2 WikiText-2: Decoder-only GPT

Run in Chapter 01:

```bash
python scripts/run_dataset_recipe.py wikitext2

python scripts/run_dataset_recipe.py wikitext2 --process --split train
python scripts/run_dataset_recipe.py wikitext2 --process --split validation
python scripts/run_dataset_recipe.py wikitext2 --process --split test
```

Expected artifacts:

```text
01_data_collection/data/processed/processed/wikitext2/
├── train.jsonl
├── validation.jsonl
└── test.jsonl
```

The dataset's original train/validation/test split is preserved.

## 5. Tokenizer: Byte-level BPE

The tokenizer maps text into Token IDs. The Embedding layer receives integer IDs; it does not directly process the original strings.

This chapter implements a transparent Byte-level BPE:

1. UTF-8 bytes form the initial symbols, covering byte values 0–255.
2. Count adjacent symbol pairs in the training corpus.
3. Merge the most frequent pair.
4. Save the merge rules and vocabulary.
5. Replay the learned merge ranks during encoding.

The core operation is:

\[
D_{\mathrm{bytes}} \rightarrow V_0
\]

\[
(a,b)=\arg\max_{(x,y)}\operatorname{Frequency}(x,y)
\]

\[
V_{t+1}=V_t\cup\{a\Vert b\}
\]

### Implementation boundary

This is a **simplified word-boundary Byte-BPE**. Whitespace is preserved as raw bytes, while merges are learned within non-whitespace segments.

It can represent arbitrary UTF-8 bytes, but it is not an exact implementation of GPT-2, tiktoken, or SentencePiece. Their pre-tokenization rules, vocabulary organization, and special-token conventions differ.

The purpose here is to understand BPE statistics and merge rules, not to claim a full reproduction of an industrial tokenizer.

### Preventing data leakage

- IMDb BPE is fitted only on the training portion of the official training split.
- WikiText-2 BPE is fitted only on the official training split.
- Validation and test data are encoded with the already-fitted tokenizer.
- Each run stores its complete merge rules in `tokenizer.json`.

The default target vocabulary size is 2,048. The actual size may be smaller if there are not enough mergeable pairs. To control the cost of the pure-Python BPE trainer, at most 200,000 words are selected from across the training corpus with deterministic reservoir sampling; this avoids bias toward the beginning of the corpus. Adjust the limit with `--tokenizer-max-training-words`.

## 6. Transformer Encoder: IMDb sentiment classification

### Architecture

```text
Raw Text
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
CLS Representation
   |
Linear Classification Head
   |
Positive / Negative
```

Multi-Head Attention, FFN, residual connections, and LayerNorm are implemented directly rather than delegated to PyTorch's Transformer Encoder wrapper.

### Scaled Dot-Product Attention

\[
\operatorname{Attention}(Q,K,V)
=
\operatorname{Softmax}
\left(
\frac{QK^\top}{\sqrt{d_k}}+M
\right)V
\]

Here \(M\) is an optional mask. The padding mask hides invalid tokens; the causal mask hides future tokens.

### Multi-Head Attention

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

The implementation explicitly performs Q/K/V projections, head splitting, scaled dot-product attention, head concatenation, and output projection.

### Positional encoding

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

This chapter starts with fixed sinusoidal positional encoding. RoPE is intentionally left for a later extension.

### Encoder block

The implementation uses a Pre-LN block:

\[
X'=X+\operatorname{MHA}(\operatorname{LN}(X))
\]

\[
Y=X'+\operatorname{FFN}(\operatorname{LN}(X'))
\]

The classifier reads the final representation at the `[CLS]` position.

### Smoke test configuration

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

After confirming data loading, tokenization, forward/backward passes, checkpointing, and test evaluation, increase the training budget.

A possible starting point for a longer experiment:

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

These are starting configurations, not claimed optimal settings. The current training entry points use a single GPU in FP32; they do not automatically use multiple GPUs. See `SERVER_VALIDATION.md` for the target-server validation sequence.

## 7. Decoder-only GPT: Next Token Prediction

The Encoder classification experiment does not cover generative language-model training. This chapter therefore includes a separate autoregressive experiment.

### Architecture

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

GPT uses a causal attention mask:

\[
M_{ij}=
\begin{cases}
0,&j\le i\
-\infty,&j>i
\end{cases}
\]

Position \(i\) can only read the current and previous positions, never future tokens.

### Next Token Prediction

Input:

```text
[BOS] The model learns from
```

Target:

```text
The model learns from data
```

The training objective is:

\[
\mathcal{L}
=
-\sum_{t=1}^{T-1}
\log P(x_{t+1}\mid x_{\le t})
\]

The dataset concatenates documents separated by BOS/EOS markers and creates fixed-length blocks. Inputs and targets are shifted by one token.

### Smoke test configuration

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

A possible longer experiment:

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

This is a small GPT for understanding and experimentation, not a claim of industrial-level language generation quality on WikiText-2. The current implementation uses a single GPU in FP32 and does not include DDP, AMP, or KV Cache.

## 8. Inference and generation

IMDb prediction:

```bash
python scripts/predict_sentiment.py \
    --checkpoint artifacts/imdb/transformer_encoder/<run_id>/best.pt \
    --text "This movie is surprisingly good."
```

GPT generation:

```bash
python scripts/generate_text.py \
    --checkpoint artifacts/wikitext2/gpt/<run_id>/best.pt \
    --prompt "The history of" \
    --max-new-tokens 100 \
    --temperature 0.8 \
    --top-k 40
```

- `temperature=0`: greedy decoding.
- `temperature>0`: sampling after temperature scaling.
- `top-k`: keep only the K highest-probability candidates per step.
- `max-new-tokens`: maximum number of generated tokens.

Inspect BPE tokenization:

```bash
python scripts/inspect_tokenizer.py \
    --tokenizer artifacts/imdb/transformer_encoder/<run_id>/tokenizer.json \
    --text "A small Transformer model."
```

## 9. Checkpoints and experiment records

Each run gets a unique UTC Run ID and never overwrites an earlier run:

```text
artifacts/
├── imdb/transformer_encoder/<run_id>/
│   ├── best.pt
│   ├── tokenizer.json
│   ├── experiment_config.json
│   ├── data_fingerprint.json
│   ├── training_report.json
│   ├── history.json
│   ├── history.jsonl
│   ├── history.csv
│   ├── checkpoint_index.json
│   └── checkpoints/
│       ├── epoch_0001.pt
│       ├── epoch_0002.pt
│       └── latest.pt
└── wikitext2/gpt/<run_id>/
    └── ...
```

Every epoch checkpoint stores model, optimizer, and scheduler states; epoch number; train/validation metrics; best validation loss; model and experiment configuration; and Python, NumPy, PyTorch, and CUDA RNG states.

Encoder metrics include loss, accuracy, macro precision/recall/F1, per-class metrics, confusion matrix, epoch time, sample throughput, and peak CUDA memory.

GPT metrics include next-token cross-entropy, perplexity, token accuracy, epoch time, token throughput, and peak CUDA memory.

`best.pt` is selected by validation loss. The official test split is evaluated only after the best checkpoint has been selected.

## 10. Tests

```bash
pytest -q
ruff check transformer_chapter scripts tests
```

Tests cover the Chapter 01 envelope adapter, BPE merges and serialization, attention masks, encoder/GPT output shapes, autoregressive generation, and per-epoch checkpoint persistence.

## Design constraints

- Minimality: implement BPE, Encoder classification, and decoder-only GPT before adding more variants.
- Consistency: both task pipelines share data reading, tokenization, experiment records, and checkpoint conventions.
- Preserve differences: the Encoder uses bidirectional context; GPT uses a causal mask.
- Dependency inversion: consume Chapter 01's persisted JSONL contract, not its internal implementation.
- Prevent leakage: fit tokenizers on training data only; use validation for model selection; hold out test for final evaluation.
- Reproducibility: record data fingerprints, tokenizer, configuration, seed, history, and checkpoints.
- No overclaiming: this is an educational baseline, not a full reproduction of GPT-2, LLaMA, or another industrial model.

## Completion criteria

- [ ] Explain Tokenizer, Vocabulary, BPE Merge Rules, and Token IDs.
- [ ] Derive Scaled Dot-Product Attention.
- [ ] Explain Q, K, V, and Multi-Head Attention.
- [ ] Distinguish Padding Mask from Causal Mask.
- [ ] Explain why positional encoding is needed.
- [ ] Trace Residual, LayerNorm, and FFN through an Encoder Block.
- [ ] Train an Encoder classifier on IMDb.
- [ ] Train a decoder-only GPT with Next Token Prediction.
- [ ] Load checkpoints for classification and generation.
- [ ] Analyze loss, perplexity, accuracy, throughput, and memory cost.

---

**The goal is not merely to make a Transformer run. It is to understand how text becomes tokens, how information interacts through attention, and how a model learns a language distribution by predicting the next token.**


---

ViT and multi-source language-model training are now included; see below.


## New: ViT and multi-source corpora

ViT reuses Chapter 03 image data, transforms, splits, metrics, and checkpointing. The default ViT uses 4×4 patches, width 128 and four encoder blocks.

```bash
cd 04_transformer
python scripts/train_vision_transformer.py --model vit --epochs 1 --batch-size 32
python scripts/train_language_model.py --extra-train ../01_data_collection/data/processed/processed/imdb/train.jsonl --epochs 1
```

Repeat `--extra-train` to add more training-only JSONL files. Validation/test remain unchanged; exact duplicate texts are removed from the merged training data, including exact matches against held-out splits. Semantic near-duplicates are not detected. Chapter 06 loads GPT weights, Chapter 07 distills a draft and optional MTP heads, and Chapter 08 benchmarks decoding. Chapter 05 replays individual epochs.
