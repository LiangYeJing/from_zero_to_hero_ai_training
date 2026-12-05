# 05 · Evaluation: What actually makes a model good?

Do not rerun training merely to recreate a curve. Read saved histories and replay individual checkpoints. Validation selects models; the held-out test set must not be used to tune hyperparameters.

From the repository root:

```bash
python 05_evaluation/scripts/evaluate.py scan --plot
RUN=$(find 02_classical_neural_networks/artifacts/weather/lstm -name best.pt | sort | tail -1 | xargs dirname)
python 05_evaluation/scripts/evaluate.py replay --run "$RUN" --epoch all --split validation
python 05_evaluation/scripts/evaluate.py replay --run "$RUN" --epoch best --split test
```

The scanner exports CSV, JSON and per-run plots. Replay supports all implemented model families using saved model/preprocessing state, tokenizer and data fingerprints. Missing historical fingerprints are disclosed; older Chapter 02 text runs may require `--legacy-max-length` and `--legacy-ratio`. Override local data paths with `--data-dir` and `--asset-dir`.

RL reward loss, language-model CE, classification CE and standardized regression MSE are different quantities. Perplexity across tokenizers is not directly comparable. A training curve averages changing minibatch weights; it is not a fresh evaluation of the final epoch weights. Compare compatible runs, not arbitrary loss numbers.
