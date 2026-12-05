# Chapter 02 Completion Record — Classical Neural Networks

## Scope delivered

- MLP regressor baseline for flattened time-series windows.
- Vanilla RNN, LSTM, and GRU regressors for multivariate next-step forecasting.
- Vanilla RNN, LSTM, and GRU classifiers for character-level text classification.
- Explicit one-step RNN/LSTM/GRU cells for studying the recurrence and gate equations.
- One shared training/evaluation engine with validation-loss checkpoint selection.
- Chapter 01 JSONL envelope reader adapter.
- Tests for data contracts, window generation, scaling, model forward passes, gradients, and training.

## Data reuse

This chapter reads (does not modify) the persisted Chapter 01 artifacts:

```text
01_data_collection/data/processed/processed/weather/{train,validation,test}.jsonl
01_data_collection/data/processed/processed/imdb/{train,test}.jsonl
```

The adapter depends on the persisted envelope shape, not on Chapter 01 Python modules or acquisition providers.

## Validation performed for this package

- Automated unit tests: 19 passed.
- Synthetic end-to-end time-series training smoke test: passed.
- Synthetic end-to-end character-level text training smoke test: passed.
- Editable package installation without build isolation: passed.
- Both training CLI help commands: passed.

These checks validate code paths and the data contract. They are not claimed as benchmark results on the full Weather or IMDb datasets.

## Known limitations intentionally retained

- Forecasting baseline is next-step prediction, not long-horizon forecasting.
- Missing/non-finite time-series values must be handled before window generation; the model dataset fails explicitly rather than silently imputing.
- Validation/test windows are built within their own split and do not borrow historical context from preceding splits.
- Text baseline is character-level and intentionally not a production tokenizer.
- No CNN, Transformer, RL, distillation, or inference optimization is included here.

## Handoff to Chapter 03

Chapter 03 should reuse the same Chapter 01 image artifacts and establish CNN-specific transforms and image batches. It should not duplicate the Chapter 01 image ingestion, validation, or asset storage.


## Per-epoch experiment preservation

All training scripts use the shared training engine, which writes a full
checkpoint after every epoch, plus `latest.pt`, validation-selected `best.pt`,
`history.json`, `history.jsonl`, `history.csv`, and `checkpoint_index.json`.
Each invocation receives a unique UTC run directory to prevent overwriting
previous experiments. This establishes the artifact contract expected by
Chapter 05 Evaluation.


## Time-series missing-value policy

Added explicit `ForwardFillMedianImputer` and `StandardScaler` preprocessing
components. Both fit parameters on train only. The imputer preserves original
observation masks; windows with originally missing prediction targets are
excluded, while imputed historical inputs remain usable. Each run records
per-split missing diagnostics, window exclusions, fitted parameters, and
SHA-256 fingerprints in `preprocessing_report.json`.
