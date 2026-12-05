# 07 · 蒸馏：没有那么大的力，怎么四两拨千斤？

如果一个 Teacher 的计算开销太大，我们有没有办法让一个更小的 Student 学到它的输出分布？Ground Truth 与 Teacher Logits 不一定给出相同的监督信号。这次把两者放在同一个实验里。

Teacher 冻结，Student 使用同一个 Tokenizer 和相同的词表 ID。改变 Student 的模型宽度和深度，不改变目标 token 的含义。训练使用硬标签 CE 和温度缩放的 KL 散度：

\[L=(1-\alpha)L_{CE}+\alpha T^2D_{KL}(p_T\Vert p_S)+\lambda L_{MTP}\]

另外可训练多个独立 MTP 预测头，基于同一隐藏状态预测 t+2、t+3 等未来 Token。越界标签不参与计算。这是直接多步预测的教学基线，不声称复刻 DeepSeek 的逐深度 MTP 模块。普通 next-token head 和辅助头共同训练；验证集 CE 负责模型选择。`--alpha 0 --mtp-heads 0` 是无蒸馏、无 MTP 的硬标签对照。`--mtp-heads 0` 只关闭辅助头。

```bash
TEACHER=$(find 04_transformer/artifacts/wikitext2/gpt -name best.pt | sort | tail -1)
python 07_distillation/scripts/train_distill.py --teacher "$TEACHER" --d-model 64 --num-layers 2 --num-heads 4 --ffn-dim 128 --epochs 1 --max-blocks 128
```

可将教师路径换成 06 的 best.pt。去掉 `--max-blocks` 使用全量数据。每 Epoch 保存 Student、MTP 头、优化器、CE/KD/MTP loss 和实际优化目标。记录师生参数量与数据指纹，08 直接读取 best 或任意 Epoch。Student 参数量和辅助头开销都要计算，不能只看主干规模。蒸馏能否提高草稿接受率，要等真实推理对照才能回答。
