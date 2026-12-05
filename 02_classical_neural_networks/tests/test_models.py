import pytest
import torch

from classical_nn.models.recurrent import (
    MLPRegressor, RecurrentClassifier, RecurrentRegressor,
)


@pytest.mark.parametrize("cell", ["rnn", "lstm", "gru"])
def test_recurrent_regressor_forward(cell):
    model = RecurrentRegressor(5, 5, cell=cell, hidden_size=8)
    output = model(torch.randn(4, 6, 5))
    assert output.shape == (4, 5)


@pytest.mark.parametrize("cell", ["rnn", "lstm", "gru"])
def test_recurrent_classifier_forward(cell):
    model = RecurrentClassifier(30, 2, cell=cell, embedding_dim=8, hidden_size=12)
    output = model(torch.randint(0, 30, (4, 7)), torch.tensor([7, 6, 5, 4]))
    assert output.shape == (4, 2)


def test_mlp_forward():
    model = MLPRegressor(20, 5, hidden_sizes=(16, 8))
    assert model(torch.randn(3, 4, 5)).shape == (3, 5)


def test_invalid_recurrent_cell():
    with pytest.raises(ValueError, match="Unsupported"):
        RecurrentRegressor(2, 2, cell="transformer")
