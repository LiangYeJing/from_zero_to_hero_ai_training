# Chapter 02 Design Notes

## Minimality

- Reuse Chapter 01's persisted JSONL artifacts; no second dataset acquisition or cleaning stack.
- One adapter reads the stable outer envelope and exposes task-specific payloads.
- One training engine handles regression and classification.
- PyTorch supplies tensor/autograd/optimizer primitives; this chapter focuses on model structures and experiments, not a second tensor framework.

## Uniformity with preserved differences

- RNN, LSTM and GRU share input/output conventions but keep their native recurrent cells.
- MLP shares the training engine but receives flattened windows.
- Text and time-series datasets have separate task adapters because their payload semantics differ.
- The chapter does not import `data_pipeline` internals. The persisted envelope is the integration contract.

## Dependency direction

`Chapter 02 -> Chapter 01 artifacts (data contract)`

Chapter 02 does not call Chapter 01 code at runtime. This avoids a hard package dependency and allows users to generate artifacts through another source/provider while preserving the same envelope format.


## Experiment artifact contract

The shared trainer persists every epoch, not just the best model. A run is
immutable by default and stored under a unique timestamped directory. Epoch
checkpoints include model/optimizer state, metrics, and RNG state; structured
history files and a checkpoint index make the run consumable by Chapter 05.


## Time-series preprocessing boundary

Missing-value handling and scaling are separate components, not responsibilities
of `SlidingWindowDataset`. The imputer/scaler fit only on train. Original
observation masks are retained, and imputed values are not accepted as target
labels. The raw Chapter 01 artifacts remain immutable.
