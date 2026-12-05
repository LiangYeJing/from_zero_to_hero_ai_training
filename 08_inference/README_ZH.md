# 08 · Inference：Train is all you need？当然不是。

模型训出来了，我们又回到最开始的问题：它到底有没有用？对于生成模型，一个 Token 一个 Token 地计算，真的每次都需要重新计算整个历史吗？如果草稿模型猜对了几个 Token，能不能一次让 Target 验证？

本章使用相同 Target、相同 Prompt 和相同贪心解码规则进行对照：

- Greedy：逐 Token 重算完整上下文。
- KV Cache：保存每层历史 K/V，仅计算新 Token；上下文溢出后重建缓存，以匹配第四章绝对位置编码的滑窗语义。
- Draft speculative：小模型自回归提出候选，Target 一次前向验证；拒绝位置使用 Target 的正确 Token。
- MTP speculative：用第七章学生的主 head 与多个辅助 head 一次提出多个候选，Target 进行相同的验证。

```bash
TARGET=$(find 04_transformer/artifacts/wikitext2/gpt -name best.pt | sort | tail -1)
DRAFT=$(find 07_distillation/artifacts/wikitext2/draft_gpt -name best.pt | sort | tail -1)
python 08_inference/scripts/benchmark.py --target "$TARGET" --draft "$DRAFT" --prompt "The history of" --max-new-tokens 64 --k 4 --repeats 5
```

如果教师用了 06 的权重，将 `TARGET` 对应改成 06 的 checkpoint，以便公平研究教师与草稿。只指定 `--target` 也能比较 Greedy 与 KV Cache。每种模式先预热，再同步 CUDA 进行端到端计时，报告 Tokens/s、Target/Draft forward 次数、候选接受率、输出 token IDs 及 `exact_match`。如果任何模式与基线 Token 序列不同，脚本退出非零并保留报告。浮点精度可能影响近似并列的 argmax，不能声称所有硬件必然一致。

这是单请求、单设备、FP32 的可读参考实现，不是生产 serving 引擎；不支持连续批处理、随机采样的投机接受算法，也没有承诺加速。滑窗满后，当前投机实现退回逐 Token 验证，KV Cache 需要重建。真正的性能结论必须来自实际服务器。
