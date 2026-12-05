# v0.3.0 验证记录 / Validation

- 01: 36 tests passed; 02: 23; 03: 7; 04: 18; cross-chapter: 4. Total 88.
- CPU synthetic-envelope CLI smoke: 04 GPT training → 06 REINFORCE → 07 logit distillation with MTP heads → 08 four greedy modes (all token IDs matched) → 05 per-epoch checkpoint replay. Synthetic data only, not benchmark results.
- ViT forward shape and shared image trainer integration included; full CIFAR-10 training not performed.
- Tests used CPU PyTorch 2.10.0; real datasets, CUDA performance and full dependency installation on target server remain unverified. No claim of RL reward improvement, draft acceptance rate, or speedup. Static lint was not part of this validation.
- Chapters 01–04 retain the preceding project's implementation and historical documentation; newly written core logic and key updated comments are Chinese. Legacy code retains some English comments/docstrings.
