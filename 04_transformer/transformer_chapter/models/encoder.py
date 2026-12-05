from __future__ import annotations

import math

import torch
from torch import nn

from .attention import MultiHeadAttention, PositionwiseFeedForward
from .positional import SinusoidalPositionalEncoding


class TransformerEncoderBlock(nn.Module):
    """Pre-LN Encoder Block：Attention 和 FFN 前归一化，残差保留原始信息。"""

    def __init__(
        self,
        d_model: int,
        num_heads: int,
        ffn_dim: int,
        *,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.norm_attention = nn.LayerNorm(d_model)
        self.attention = MultiHeadAttention(
            d_model, num_heads, dropout=dropout
        )
        self.norm_ffn = nn.LayerNorm(d_model)
        self.feed_forward = PositionwiseFeedForward(
            d_model, ffn_dim, dropout=dropout
        )
        self.residual_dropout = nn.Dropout(dropout)

    def forward(
        self,
        x: torch.Tensor,
        *,
        key_padding_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        normalized = self.norm_attention(x)
        attended = self.attention(
            normalized,
            normalized,
            normalized,
            key_padding_mask=key_padding_mask,
        )
        x = x + self.residual_dropout(attended)
        x = x + self.residual_dropout(
            self.feed_forward(self.norm_ffn(x))
        )
        return x


class TransformerEncoderClassifier(nn.Module):
    """用于文本分类的 Encoder-only Transformer。"""

    def __init__(
        self,
        vocab_size: int,
        num_classes: int,
        *,
        pad_id: int = 0,
        d_model: int = 128,
        num_heads: int = 4,
        num_layers: int = 2,
        ffn_dim: int = 512,
        max_length: int = 512,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        if num_layers < 1:
            raise ValueError("num_layers 至少为 1。")

        self.model_config = {
            "vocab_size": vocab_size,
            "num_classes": num_classes,
            "pad_id": pad_id,
            "d_model": d_model,
            "num_heads": num_heads,
            "num_layers": num_layers,
            "ffn_dim": ffn_dim,
            "max_length": max_length,
            "dropout": dropout,
        }
        self.pad_id = pad_id
        self.token_embedding = nn.Embedding(
            vocab_size, d_model, padding_idx=pad_id
        )
        self.position_encoding = SinusoidalPositionalEncoding(
            d_model, max_length=max_length, dropout=dropout
        )
        self.embedding_dropout = nn.Dropout(dropout)
        self.layers = nn.ModuleList([
            TransformerEncoderBlock(
                d_model, num_heads, ffn_dim, dropout=dropout
            )
            for _ in range(num_layers)
        ])
        self.final_norm = nn.LayerNorm(d_model)
        self.classifier = nn.Linear(d_model, num_classes)

        nn.init.normal_(self.token_embedding.weight, mean=0.0, std=0.02)
        with torch.no_grad():
            self.token_embedding.weight[pad_id].zero_()

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        # True 表示 Padding；Attention 不允许其他位置读取 Padding 的 Key/Value。
        padding_mask = input_ids.eq(self.pad_id)

        x = self.token_embedding(input_ids) * math.sqrt(
            self.token_embedding.embedding_dim
        )
        x = self.embedding_dropout(self.position_encoding(x))

        for layer in self.layers:
            x = layer(x, key_padding_mask=padding_mask)

        x = self.final_norm(x)

        # 数据集在第 0 位加入 CLS，分类头只读取 CLS 的最终表示。
        cls_representation = x[:, 0]
        return self.classifier(cls_representation)
