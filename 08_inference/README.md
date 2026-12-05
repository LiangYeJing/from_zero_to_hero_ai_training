# 08 · Inference: Training is not all you need

Compare four decoding strategies using the same target, prompt and greedy token-selection rules: full-context greedy, per-layer KV caching, autoregressive draft speculation, and multi-head MTP speculation. The target verifies candidates; a rejected token is replaced with the target's greedy token. A full sliding window requires cache rebuild or single-token fallback to preserve Chapter 04's positional semantics.

```bash
TARGET=$(find 04_transformer/artifacts/wikitext2/gpt -name best.pt | sort | tail -1)
DRAFT=$(find 07_distillation/artifacts/wikitext2/draft_gpt -name best.pt | sort | tail -1)
python 08_inference/scripts/benchmark.py --target "$TARGET" --draft "$DRAFT" --prompt "The history of" --max-new-tokens 64 --k 4 --repeats 5
```

Use the RL checkpoint as target if it was the distillation teacher. Omit `--draft` for greedy/cache comparison. Warm up, synchronize CUDA, time end-to-end decoding, and record token throughput, forward counts, acceptance rate and exact token equality. Numerical ties can differ across kernels/hardware; a mismatch is reported as a failure. This is a single-request, single-device FP32 reference, not a production serving engine or sampling-based speculative decoder. Actual speedup is an experimental question.
