from __future__ import annotations

from typing import Sequence

import torch
from torch.utils.data import Dataset

from .bpe_tokenizer import ByteBPETokenizer


class TextClassificationDataset(Dataset):
    """Transformer Encoder 情感分类数据集，动态 Padding 在 collate 中完成。"""

    def __init__(
        self,
        rows: Sequence[tuple[str, int]],
        tokenizer: ByteBPETokenizer,
        *,
        max_length: int = 512,
    ) -> None:
        if max_length < 3:
            raise ValueError("分类 max_length 至少为 3，需要容纳 CLS、内容和 EOS。")
        self.rows = list(rows)
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int):
        text, label = self.rows[index]
        token_ids = self.tokenizer.encode(
            text,
            add_cls=True,
            add_eos=True,
            max_length=self.max_length,
        )
        if len(token_ids) < 2:
            token_ids = [self.tokenizer.CLS_ID, self.tokenizer.EOS_ID]
        return (
            torch.tensor(token_ids, dtype=torch.long),
            torch.tensor(int(label), dtype=torch.long),
        )


def collate_classification(batch, *, pad_id: int = ByteBPETokenizer.PAD_ID):
    """将不同长度的评论补齐为同一批次，并保留真实长度。"""
    sequences, labels = zip(*batch)
    max_length = max(len(sequence) for sequence in sequences)
    input_ids = torch.full(
        (len(sequences), max_length),
        fill_value=pad_id,
        dtype=torch.long,
    )
    lengths = torch.zeros(len(sequences), dtype=torch.long)

    for row_index, sequence in enumerate(sequences):
        input_ids[row_index, :len(sequence)] = sequence
        lengths[row_index] = len(sequence)

    return input_ids, torch.stack(labels), lengths


class CausalLanguageModelingDataset(Dataset):
    """
    Decoder-only GPT 的 Next Token Prediction 数据集。

    每篇文档使用 BOS/EOS 标记，随后拼接成 Token Stream，再切成固定长度块。
    输入为 x[t]，监督目标为 x[t+1]，不会把未来 Token 暴露给模型。
    """

    def __init__(
        self,
        texts: Sequence[str],
        tokenizer: ByteBPETokenizer,
        *,
        block_size: int = 128,
    ) -> None:
        if block_size < 2:
            raise ValueError("block_size 至少为 2。")
        self.block_size = block_size
        token_stream: list[int] = []

        for text in texts:
            encoded = tokenizer.encode(text, add_bos=True, add_eos=True)
            if len(encoded) > 2:
                token_stream.extend(encoded)

        if len(token_stream) <= block_size:
            raise ValueError(
                f"语料 Token 数量不足：共 {len(token_stream)}，"
                f"至少需要大于 block_size={block_size}。"
            )

        # 每个样本长度固定，避免在 GPT 训练中额外引入 Padding Mask。
        self.inputs: list[torch.Tensor] = []
        self.targets: list[torch.Tensor] = []
        for start in range(0, len(token_stream) - block_size, block_size):
            chunk = token_stream[start:start + block_size + 1]
            if len(chunk) != block_size + 1:
                continue
            self.inputs.append(torch.tensor(chunk[:-1], dtype=torch.long))
            self.targets.append(torch.tensor(chunk[1:], dtype=torch.long))

        if not self.inputs:
            raise ValueError("没有构造出有效语言模型训练窗口。")

    def __len__(self) -> int:
        return len(self.inputs)

    def __getitem__(self, index: int):
        return self.inputs[index], self.targets[index]
