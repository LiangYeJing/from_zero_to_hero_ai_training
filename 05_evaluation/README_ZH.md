# 05 · Evaluation：到底什么叫训练得好？

跑完二十个 Epoch，保存了二十个 Checkpoint，然后呢？如果我们只看最后一次 Loss，其实还是没有回答第一章提出的问题：模型究竟学到了什么？

本章不重新训练任何模型。我们要从 02、03、04、06、07 的实验目录里，把每个 Epoch 的证据拿出来。Validation 用于选择模型；Test 只用于最终验证，事后查看每个 Epoch 的 Test 不能再反过来决定超参数。

在项目根目录运行：

```bash
python 05_evaluation/scripts/evaluate.py scan --plot
```

生成 `05_evaluation/artifacts/summary/epochs.csv`、`epochs.json`，以及每次实验的 Loss 曲线 PNG。`checkpoint_exists` 会指出是否仍然有对应权重。不同任务、不同数据和 Tokenizer 的 Loss 不要混在一起排名。训练 Loss 是训练过程中各批次的平均值，而不是固定 Epoch 权重在训练集上的一次重评估。

## 从权重重新评估

```bash
RUN=$(find 02_classical_neural_networks/artifacts/weather/lstm -name best.pt | sort | tail -1 | xargs dirname)
python 05_evaluation/scripts/evaluate.py replay --run "$RUN" --epoch all --split validation
python 05_evaluation/scripts/evaluate.py replay --run "$RUN" --epoch best --split test
```

也可以指定 `--epoch 3`，`--data-dir` 和 `--asset-dir`。重放支持 Weather MLP/RNN/LSTM/GRU、IMDb RNN/LSTM/GRU/Encoder、CIFAR-10 LeNet/SmallCNN/ViT、GPT、RL 和蒸馏模型。使用原有 scaler、词表、模型配置和数据指纹。旧第二章文本实验缺少 max_length 或划分比例时，显式提供当时的 `--legacy-max-length 512 --legacy-ratio 0.1`；没有指纹的历史实验会提示无法证明数据版本相同。

RL 的 loss 是 1 - reward，不是语言模型 CE；重放另给 CE 和 token-match reward。蒸馏用 CE 选择 checkpoint，KD 和 MTP 仅用于分析训练目标。不同 tokenizer 的 perplexity 不是直接可比的量。

第五章的核心不是自动把最高的指标涂成绿色，而是让我们知道每次比较的前提是什么。统一的是实验记录，不是把所有任务强行塞进一个评价指标。
