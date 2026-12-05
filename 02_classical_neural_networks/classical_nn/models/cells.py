from __future__ import annotations

import torch
from torch import nn


class VanillaRNNCell(nn.Module):
    """手写单步 Vanilla RNN，直接表达循环递推。"""

    def __init__(self, input_size: int, hidden_size: int) -> None:
        super().__init__()
        self.input_projection = nn.Linear(input_size, hidden_size, bias=True)
        self.hidden_projection = nn.Linear(hidden_size, hidden_size, bias=False)

    def forward(self, x: torch.Tensor, h_prev: torch.Tensor) -> torch.Tensor:
        return torch.tanh(self.input_projection(x) + self.hidden_projection(h_prev))


class ManualLSTMCell(nn.Module):
    """显式实现输入门、遗忘门、候选状态和输出门。"""

    def __init__(self, input_size: int, hidden_size: int) -> None:
        super().__init__()
        self.gates = nn.Linear(input_size + hidden_size, 4 * hidden_size)
        self.hidden_size = hidden_size

    def forward(self, x: torch.Tensor, state: tuple[torch.Tensor, torch.Tensor]):
        h_prev, c_prev = state
        i, f, g, o = self.gates(torch.cat([x, h_prev], dim=-1)).chunk(4, dim=-1)
        i, f, o = torch.sigmoid(i), torch.sigmoid(f), torch.sigmoid(o)
        g = torch.tanh(g)
        c = f * c_prev + i * g
        h = o * torch.tanh(c)
        return h, c


class ManualGRUCell(nn.Module):
    """显式实现 GRU 的重置门和更新门。"""

    def __init__(self, input_size: int, hidden_size: int) -> None:
        super().__init__()
        self.x_gates = nn.Linear(input_size, 3 * hidden_size)
        self.h_gates = nn.Linear(hidden_size, 3 * hidden_size, bias=False)

    def forward(self, x: torch.Tensor, h_prev: torch.Tensor) -> torch.Tensor:
        x_r, x_z, x_n = self.x_gates(x).chunk(3, dim=-1)
        h_r, h_z, h_n = self.h_gates(h_prev).chunk(3, dim=-1)
        reset = torch.sigmoid(x_r + h_r)
        update = torch.sigmoid(x_z + h_z)
        candidate = torch.tanh(x_n + reset * h_n)
        return (1.0 - update) * candidate + update * h_prev
