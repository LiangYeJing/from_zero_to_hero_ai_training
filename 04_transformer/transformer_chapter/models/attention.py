from __future__ import annotations

import math

import torch
from torch import nn


class MultiHeadAttention(nn.Module):
    """手写多头注意力：显式完成 Q/K/V 投影、分头、缩放点积和拼接。"""

    def __init__(
        self,
        d_model: int,
        num_heads: int,
        *,
        dropout: float = 0.1,
        bias: bool = True,
    ) -> None:
        super().__init__()
        if d_model % num_heads != 0:
            raise ValueError(
                f"d_model={d_model} 必须能被 num_heads={num_heads} 整除。"
            )

        self.d_model = d_model
        self.num_heads = num_heads
        self.head_dim = d_model // num_heads

        # 分别投影 Q、K、V，便于观察三个向量空间的作用。
        self.q_proj = nn.Linear(d_model, d_model, bias=bias)
        self.k_proj = nn.Linear(d_model, d_model, bias=bias)
        self.v_proj = nn.Linear(d_model, d_model, bias=bias)
        self.out_proj = nn.Linear(d_model, d_model, bias=bias)
        self.attention_dropout = nn.Dropout(dropout)

    def _split_heads(self, tensor: torch.Tensor) -> torch.Tensor:
        """[B, T, D] -> [B, H, T, D/H]。"""
        batch_size, sequence_length, _ = tensor.shape
        tensor = tensor.view(
            batch_size, sequence_length, self.num_heads, self.head_dim
        )
        return tensor.transpose(1, 2)

    def forward(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        *,
        key_padding_mask: torch.Tensor | None = None,
        attention_mask: torch.Tensor | None = None,
        need_weights: bool = False,
    ):
        """
        key_padding_mask 中 True 表示需要屏蔽的 Padding 位置。
        attention_mask 中 True 表示该 query-key 位置不允许建立注意力。
        """
        q = self._split_heads(self.q_proj(query))
        k = self._split_heads(self.k_proj(key))
        v = self._split_heads(self.v_proj(value))

        # Scaled Dot-Product Attention：除以 sqrt(d_k) 稳定 Softmax。
        scores = torch.matmul(q, k.transpose(-2, -1))
        scores = scores / math.sqrt(self.head_dim)

        if attention_mask is not None:
            mask = attention_mask.to(device=scores.device)
            if mask.dtype == torch.bool:
                scores = scores.masked_fill(mask, torch.finfo(scores.dtype).min)
            else:
                scores = scores + mask

        if key_padding_mask is not None:
            padding_mask = key_padding_mask.to(
                device=scores.device, dtype=torch.bool
            )
            scores = scores.masked_fill(
                padding_mask[:, None, None, :],
                torch.finfo(scores.dtype).min,
            )

        weights = torch.softmax(scores, dim=-1)
        dropped_weights = self.attention_dropout(weights)
        context = torch.matmul(dropped_weights, v)

        # [B, H, T, D/H] -> [B, T, D]，再映射回模型维度。
        context = context.transpose(1, 2).contiguous()
        context = context.view(
            context.size(0), context.size(1), self.d_model
        )
        output = self.out_proj(context)

        if need_weights:
            return output, weights
        return output


class PositionwiseFeedForward(nn.Module):
    """Transformer 中逐 Token 独立应用的两层前馈网络。"""

    def __init__(
        self,
        d_model: int,
        hidden_dim: int,
        *,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(d_model, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, d_model),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.network(x)
