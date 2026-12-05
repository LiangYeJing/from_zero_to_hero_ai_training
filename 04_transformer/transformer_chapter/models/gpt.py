from __future__ import annotations

import math

import torch
from torch import nn

from .attention import MultiHeadAttention, PositionwiseFeedForward
from .positional import SinusoidalPositionalEncoding


class CausalTransformerBlock(nn.Module):
    """带因果注意力掩码的 Decoder Block，当前位置不能读取未来 Token。"""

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

    def forward(self, x: torch.Tensor, *, causal_mask: torch.Tensor) -> torch.Tensor:
        normalized = self.norm_attention(x)
        attended = self.attention(
            normalized,
            normalized,
            normalized,
            attention_mask=causal_mask,
        )
        x = x + self.residual_dropout(attended)
        x = x + self.residual_dropout(
            self.feed_forward(self.norm_ffn(x))
        )
        return x


class GPTLanguageModel(nn.Module):
    """小型 Decoder-only GPT：通过 Next Token Prediction 学习语言序列。"""

    def __init__(
        self,
        vocab_size: int,
        *,
        pad_id: int = 0,
        eos_id: int = 3,
        d_model: int = 128,
        num_heads: int = 4,
        num_layers: int = 4,
        ffn_dim: int = 512,
        block_size: int = 128,
        dropout: float = 0.1,
        tie_weights: bool = True,
    ) -> None:
        super().__init__()
        if num_layers < 1:
            raise ValueError("num_layers 至少为 1。")

        self.model_config = {
            "vocab_size": vocab_size,
            "pad_id": pad_id,
            "eos_id": eos_id,
            "d_model": d_model,
            "num_heads": num_heads,
            "num_layers": num_layers,
            "ffn_dim": ffn_dim,
            "block_size": block_size,
            "dropout": dropout,
            "tie_weights": tie_weights,
        }
        self.pad_id = pad_id
        self.eos_id = eos_id
        self.block_size = block_size

        self.token_embedding = nn.Embedding(vocab_size, d_model)
        self.position_encoding = SinusoidalPositionalEncoding(
            d_model, max_length=block_size, dropout=dropout
        )
        self.embedding_dropout = nn.Dropout(dropout)
        self.layers = nn.ModuleList([
            CausalTransformerBlock(
                d_model, num_heads, ffn_dim, dropout=dropout
            )
            for _ in range(num_layers)
        ])
        self.final_norm = nn.LayerNorm(d_model)
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)

        if tie_weights:
            # 权重绑定：Embedding 与输出 LM Head 共用参数矩阵。
            self.lm_head.weight = self.token_embedding.weight

        nn.init.normal_(self.token_embedding.weight, mean=0.0, std=0.02)

    def hidden_states(self, input_ids: torch.Tensor) -> torch.Tensor:
        sequence_length = input_ids.size(1)
        if sequence_length > self.block_size:
            raise ValueError(
                f"输入长度 {sequence_length} 超过 GPT block_size={self.block_size}。"
            )

        # 上三角为 True，表示当前位置禁止关注未来位置。
        causal_mask = torch.triu(
            torch.ones(
                sequence_length,
                sequence_length,
                device=input_ids.device,
                dtype=torch.bool,
            ),
            diagonal=1,
        )

        x = self.token_embedding(input_ids) * math.sqrt(
            self.token_embedding.embedding_dim
        )
        x = self.embedding_dropout(self.position_encoding(x))

        for layer in self.layers:
            x = layer(x, causal_mask=causal_mask)

        return self.final_norm(x)

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        return self.lm_head(self.hidden_states(input_ids))

    @torch.no_grad()
    def generate(
        self,
        input_ids: torch.Tensor,
        *,
        max_new_tokens: int = 100,
        temperature: float = 1.0,
        top_k: int | None = 40,
        eos_id: int | None = None,
    ) -> torch.Tensor:
        """自回归生成：每一步只根据已经生成的上下文预测下一个 Token。"""
        if temperature < 0:
            raise ValueError("temperature 不能小于 0。")
        if max_new_tokens < 0:
            raise ValueError("max_new_tokens 不能小于 0。")

        was_training = self.training
        self.eval()
        generated = input_ids

        for _ in range(max_new_tokens):
            # 上下文超过窗口时只保留最近 block_size 个 Token。
            context = generated[:, -self.block_size:]
            logits = self(context)[:, -1, :]

            # 生成阶段不输出 PAD、UNK、BOS 和 CLS；EOS 仍然允许模型主动结束。
            forbidden_ids = (self.pad_id, 1, 2, 4)
            for token_id in forbidden_ids:
                if 0 <= token_id < logits.size(-1):
                    logits[:, token_id] = torch.finfo(logits.dtype).min

            if temperature == 0:
                next_token = logits.argmax(dim=-1, keepdim=True)
            else:
                logits = logits / temperature
                if top_k is not None and top_k > 0:
                    k = min(top_k, logits.size(-1))
                    threshold = torch.topk(logits, k, dim=-1).values[:, -1:]
                    logits = logits.masked_fill(
                        logits < threshold,
                        torch.finfo(logits.dtype).min,
                    )
                probabilities = torch.softmax(logits, dim=-1)
                next_token = torch.multinomial(probabilities, num_samples=1)

            generated = torch.cat([generated, next_token], dim=1)
            stop_id = self.eos_id if eos_id is None else eos_id
            if stop_id is not None and torch.all(next_token.squeeze(-1) == stop_id):
                break

        if was_training:
            self.train()
        return generated
