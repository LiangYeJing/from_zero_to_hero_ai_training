from __future__ import annotations

import math

import torch
from torch import nn


class SinusoidalPositionalEncoding(nn.Module):
    """正弦/余弦位置编码，将 Token 的顺序信息注入 Embedding。"""

    def __init__(
        self,
        d_model: int,
        *,
        max_length: int = 2048,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        if d_model < 2:
            raise ValueError("d_model 至少为 2。")

        positions = torch.arange(max_length, dtype=torch.float32).unsqueeze(1)
        dimensions = torch.arange(0, d_model, 2, dtype=torch.float32)
        scale = torch.exp(-math.log(10000.0) * dimensions / d_model)

        encoding = torch.zeros(max_length, d_model, dtype=torch.float32)
        encoding[:, 0::2] = torch.sin(positions * scale)
        # d_model 为奇数时，Cos 维度比 Sin 少一维，需要截断 scale。
        odd_width = encoding[:, 1::2].shape[1]
        encoding[:, 1::2] = torch.cos(positions * scale[:odd_width])

        self.register_buffer("encoding", encoding.unsqueeze(0), persistent=True)
        self.dropout = nn.Dropout(dropout)
        self.max_length = max_length

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        sequence_length = x.size(1)
        if sequence_length > self.max_length:
            raise ValueError(
                f"输入长度 {sequence_length} 超过位置编码上限 {self.max_length}。"
            )
        return self.dropout(x + self.encoding[:, :sequence_length].to(x.dtype))
