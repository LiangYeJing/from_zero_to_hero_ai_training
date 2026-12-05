# Experiment Protocol — Chapter 02

## Controlled comparisons

For a meaningful RNN/LSTM/GRU/MLP comparison, hold constant:

- the Chapter 01 dataset revision and processed artifact;
- chronological train/validation/test boundaries;
- feature columns and missing-value policy;
- window size and prediction horizon;
- batch size, optimizer, learning rate, epoch budget and random seed;
- evaluation metrics and checkpoint-selection rule.

The MLP receives a flattened version of the same input window. Recurrent models
receive the same window as a sequence. This isolates the effect of sequence
structure, although parameter counts should also be reported because equal
hidden sizes do not imply equal model capacity.

## Metrics

For forecasting, report MSE loss, MAE and RMSE in the standardized feature
space. For interpretable physical-unit metrics, inverse-transform predictions
using the training-only scaler before reporting them.

For text classification, report cross-entropy and accuracy at minimum. Later,
Chapter 05 will own the comprehensive evaluation framework, benchmark
governance, calibration and statistical analysis.

## What this baseline does not claim

- It is not a state-of-the-art forecasting benchmark implementation.
- It does not perform automatic missing-value imputation.
- It does not implement multistep autoregressive rollout.
- Character-level text encoding is not a replacement for BPE/WordPiece.
- A lower training loss alone does not establish a better model.
