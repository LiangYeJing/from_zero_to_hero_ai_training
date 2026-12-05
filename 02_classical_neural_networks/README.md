# 02 · Classical Neural Networks

This chapter consumes the processed artifacts produced by `01_data_collection`.
It does not download datasets or duplicate data cleaning and storage logic.

## Scope

- MLP: feed-forward computation and backpropagation.
- Vanilla RNN: recurrent state and backpropagation through time.
- LSTM: input, forget, and output gates plus cell state.
- GRU: update and reset gates.
- A shared training/evaluation loop for comparable experiments.

## Chapter 01 integration

The adapter reads the persisted JSONL envelope contract (`sample_id`, `modality`,
`payload`, `provenance`, `metadata`) without importing Chapter 01 internals.

Default artifact layout:

```text
01_data_collection/data/processed/processed/<dataset>/<split>.jsonl
```

Install:

```bash
cd ~/Projects/from_zero_to_hero_ai_training
source .venv/bin/activate
cd 02_classical_neural_networks
uv pip install -e ".[dev]"
```

Install a PyTorch build matching your CPU/CUDA environment using the official
PyTorch selector if it is not already installed.

## Prepare Chapter 01 artifacts

For Weather, inspect first, then process each chronological split:

```bash
cd ../01_data_collection
python scripts/run_dataset_recipe.py weather
python scripts/run_dataset_recipe.py weather --process --split train
python scripts/run_dataset_recipe.py weather --process --split validation
python scripts/run_dataset_recipe.py weather --process --split test
```

For IMDb:

```bash
python scripts/run_dataset_recipe.py imdb
python scripts/run_dataset_recipe.py imdb --process --split train
python scripts/run_dataset_recipe.py imdb --process --split test
```

## Train a time-series model

```bash
cd ../02_classical_neural_networks
python scripts/train_timeseries.py \
  --data-dir ../01_data_collection/data/processed/processed/weather \
  --dataset weather --model lstm --window-size 24 --horizon 1 \
  --epochs 20 --batch-size 64
```

Supported models: `rnn`, `lstm`, `gru`, `mlp`.

## Train a character-level text classifier

```bash
python scripts/train_text_classifier.py \
  --train ../01_data_collection/data/processed/processed/imdb/train.jsonl \
  --test ../01_data_collection/data/processed/processed/imdb/test.jsonl \
  --model lstm --max-length 512 --epochs 5
```

Character-level encoding is a deliberately simple sequence representation for
this chapter, not the project's final tokenizer design.

## Outputs

Checkpoints and JSON training reports are written under `artifacts/`.
Reports include epoch-level train/validation metrics, final test metrics,
configuration, seed, and train-only time-series scaling statistics.

## Verification

```bash
pytest -q
ruff check classical_nn scripts tests
```

See [README_ZH.md](README_ZH.md) for the full Chinese guide and equations.

## From-scratch recurrent cells

`classical_nn/models/cells.py` contains explicit one-step Vanilla RNN, LSTM,
and GRU cells for studying gate equations and gradients. The training scripts
use PyTorch's optimized recurrent modules; the manual cells are the transparent
learning implementation, not a second production training stack.


## Per-epoch checkpoints and experiment history

Every training run gets a unique UTC timestamp directory, so repeated runs
never overwrite earlier experiments. Every epoch saves a full checkpoint:

```text
artifacts/<dataset>/<model>/<run_id>/
├── best.pt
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

Each epoch checkpoint contains model weights, optimizer state, train and
validation metrics, epoch number, task, and RNG states. `best.pt` is selected
by minimum validation loss. The history files preserve all epoch metrics for
Chapter 05 Evaluation, which can compare convergence, generalization,
overfitting onset, and best-epoch selection without rerunning training.


## Time-series preprocessing: missing values and scaling

Missing-value handling and scaling are explicit preprocessing components in
`classical_nn/data/preprocessing/`; they are not hidden inside the Dataset or
the model.

The default policy is:

1. Fit per-feature medians on the training split only.
2. Forward-fill chronologically within each split. If a split begins with a
   missing value, use the corresponding training median.
3. Preserve the original observation mask (`True` = observed, `False` = imputed).
4. Fit `StandardScaler` on the imputed training split only; transform validation
   and test with those same parameters.
5. Imputed values may appear in historical input windows, but a window is
   excluded if any target feature at its prediction position was originally
   missing. Imputed values are never silently used as ground-truth labels.

Chapter 01 JSONL artifacts remain unchanged. Every run writes
`preprocessing_report.json` with per-split missing-value diagnostics,
usable/excluded window counts, fitted imputation/scaling parameters, and
SHA-256 fingerprints of the input split files. Chapter 05 can use these
records to compare preprocessing choices without guessing how a run was built.


---

This release records experiment configs, text-data fingerprints and timing/throughput. Chapter 05 replays epochs; regression metrics remain in standardized space.
