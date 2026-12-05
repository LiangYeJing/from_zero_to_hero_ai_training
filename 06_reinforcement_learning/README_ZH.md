# 06 · 强化学习：模型究竟在优化什么？

Pretrain 做的是预测下一个 Token。那如果我们不直接告诉模型每一步应该输出什么，而是让模型自己生成，再根据生成结果给一个 Reward，会发生什么？

本章以第四章的 GPT 为初始策略，使用 WikiText-2 的真实训练语料构造前缀与后续真实 Token。策略自由采样固定长度的续写，Reward 是逐位置匹配比例。使用 REINFORCE，贪心续写作为不参与梯度计算的 baseline，并加上对冻结初始策略的 KL 正则。

\[L=-\mathbb E[(R-b)\sum_t\log\pi_\theta(a_t|s_t)] + \beta\mathbb E[D_{KL}(\pi_\theta\Vert\pi_{ref})]\]

不是 PPO，也不是 RLHF；没有人类偏好数据，Reward 很稀疏，因此可能出现奖励始终为零。这本身就是需要观察的现象，不要把跑通说成能力提升。固定长度任务包含 EOS 等真实语料 token，不等于面向聊天的生成策略。默认用验证集贪心 Reward 选择模型，loss 定义为 `1-reward`。

```bash
# 在项目根目录，替换成自己想使用的 GPT checkpoint。
GPT=$(find 04_transformer/artifacts/wikitext2/gpt -name best.pt | sort | tail -1)
python 06_reinforcement_learning/scripts/train_rl.py --checkpoint "$GPT" --epochs 1 --max-blocks 128 --prompt-tokens 16 --response-tokens 4 --batch-size 8
```

去掉 `--max-blocks` 才是全量实验。每个 Epoch 保留权重、优化器、随机数状态、Reward、KL、Policy Loss。比较奖励与通用语言模型 CE 时可以使用 05。训练后的 best.pt 可以作为第七章教师，也可以选择未经强化学习的 GPT 做教师，对照 RL 的作用。
