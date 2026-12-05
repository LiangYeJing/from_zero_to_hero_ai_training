# 06 · Reinforcement Learning: What is the policy optimizing?

Initialize the policy from Chapter 04 GPT and use real corpus prefixes with fixed-length continuations. Reward is the fraction of exact positional token matches. REINFORCE uses a detached greedy baseline and a KL penalty against the frozen starting policy.

```bash
GPT=$(find 04_transformer/artifacts/wikitext2/gpt -name best.pt | sort | tail -1)
python 06_reinforcement_learning/scripts/train_rl.py --checkpoint "$GPT" --epochs 1 --max-blocks 128 --prompt-tokens 16 --response-tokens 4 --batch-size 8
```

Remove `--max-blocks` for full-data training. This is a verifiable, sparse-reward teaching task, not PPO or RLHF. Zero reward is a possible experimental outcome. Validation selection uses `1 - greedy reward`; policy objective, KL and reward are recorded separately. The fixed-length rollout includes corpus control tokens and is not a conversational policy. Each epoch is saved. Use the resulting checkpoint, or the original GPT, as the Chapter 07 teacher.
