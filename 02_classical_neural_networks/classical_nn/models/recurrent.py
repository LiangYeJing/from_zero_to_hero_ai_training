from __future__ import annotations

import torch
from torch import nn


class RecurrentClassifier(nn.Module):
    """RNN/LSTM/GRU text classifier with masked last-valid-state pooling."""

    def __init__(self, vocab_size: int, num_classes: int, *, cell: str = "lstm",
                 embedding_dim: int = 64, hidden_size: int = 128,
                 num_layers: int = 1, dropout: float = 0.0,
                 bidirectional: bool = False, padding_idx: int = 0) -> None:
        super().__init__()
        cell = cell.lower()
        cells = {"rnn": nn.RNN, "lstm": nn.LSTM, "gru": nn.GRU}
        if cell not in cells:
            raise ValueError(f"Unsupported recurrent cell {cell!r}")
        self.embedding = nn.Embedding(vocab_size, embedding_dim, padding_idx=padding_idx)
        self.encoder = cells[cell](
            embedding_dim, hidden_size, num_layers=num_layers,
            batch_first=True, dropout=dropout if num_layers > 1 else 0.0,
            bidirectional=bidirectional,
            nonlinearity="tanh" if cell == "rnn" else "tanh",
        ) if cell == "rnn" else cells[cell](
            embedding_dim, hidden_size, num_layers=num_layers,
            batch_first=True, dropout=dropout if num_layers > 1 else 0.0,
            bidirectional=bidirectional,
        )
        self.output = nn.Linear(hidden_size * (2 if bidirectional else 1), num_classes)

    def forward(self, token_ids: torch.Tensor, lengths: torch.Tensor | None = None):
        embedded = self.embedding(token_ids)
        outputs, state = self.encoder(embedded)
        if lengths is None:
            representation = outputs[:, -1]
        else:
            index = (lengths.to(outputs.device) - 1).clamp_min(0)
            representation = outputs[torch.arange(outputs.size(0), device=outputs.device), index]
        return self.output(representation)


class RecurrentRegressor(nn.Module):
    """RNN/LSTM/GRU next-step forecaster for multivariate time series."""

    def __init__(self, input_size: int, output_size: int, *, cell: str = "lstm",
                 hidden_size: int = 64, num_layers: int = 1,
                 dropout: float = 0.0) -> None:
        super().__init__()
        cell = cell.lower()
        cells = {"rnn": nn.RNN, "lstm": nn.LSTM, "gru": nn.GRU}
        if cell not in cells:
            raise ValueError(f"Unsupported recurrent cell {cell!r}")
        kwargs = dict(input_size=input_size, hidden_size=hidden_size,
                      num_layers=num_layers, batch_first=True,
                      dropout=dropout if num_layers > 1 else 0.0)
        self.encoder = cells[cell](**kwargs)
        self.output = nn.Linear(hidden_size, output_size)

    def forward(self, values: torch.Tensor):
        outputs, _ = self.encoder(values)
        return self.output(outputs[:, -1])


class MLPRegressor(nn.Module):
    def __init__(self, input_size: int, output_size: int, *, hidden_sizes=(128, 64),
                 dropout: float = 0.0) -> None:
        super().__init__()
        layers = []
        previous = input_size
        for hidden in hidden_sizes:
            layers.extend([nn.Linear(previous, hidden), nn.ReLU()])
            if dropout:
                layers.append(nn.Dropout(dropout))
            previous = hidden
        layers.append(nn.Linear(previous, output_size))
        self.network = nn.Sequential(*layers)

    def forward(self, values: torch.Tensor):
        return self.network(values.flatten(start_dim=1))
