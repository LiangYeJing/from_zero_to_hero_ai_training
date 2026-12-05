# 07 · Distillation: Smaller models under real constraints

Freeze the teacher and train a configurable student with exactly the same tokenizer and token IDs. Combine hard-label CE with temperature-scaled teacher-to-student KL. Optional independent MTP heads predict t+2, t+3 and later tokens from the same hidden state; positions without labels are excluded. This is a direct multi-step teaching baseline, not a reproduction of DeepSeek MTP.

```bash
TEACHER=$(find 04_transformer/artifacts/wikitext2/gpt -name best.pt | sort | tail -1)
python 07_distillation/scripts/train_distill.py --teacher "$TEACHER" --d-model 64 --num-layers 2 --num-heads 4 --ffn-dim 128 --epochs 1 --max-blocks 128
```

The Chapter 06 model can also be the teacher. Remove `--max-blocks` for the full corpus. `--alpha 0 --mtp-heads 0` provides the hard-label-only control. Select checkpoints by validation next-token CE, record the actual objective, CE, KD and MTP losses, and save all epoch weights, auxiliary heads and optimizer states. Chapter 08 consumes these artifacts. Compare both backbone and auxiliary-head parameter cost; actual speedup must be measured.
