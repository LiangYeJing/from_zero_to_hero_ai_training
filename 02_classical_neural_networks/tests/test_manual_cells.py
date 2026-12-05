import torch

from classical_nn.models.cells import ManualGRUCell, ManualLSTMCell, VanillaRNNCell


def test_manual_rnn_cell_shape_and_gradients():
    cell = VanillaRNNCell(3, 5)
    x, h = torch.randn(4, 3), torch.randn(4, 5)
    y = cell(x, h)
    y.square().mean().backward()
    assert y.shape == (4, 5)
    assert cell.input_projection.weight.grad is not None


def test_manual_lstm_cell_shape_and_state():
    cell = ManualLSTMCell(3, 5)
    h, c = cell(torch.randn(4, 3), (torch.zeros(4, 5), torch.zeros(4, 5)))
    assert h.shape == c.shape == (4, 5)


def test_manual_gru_cell_shape():
    cell = ManualGRUCell(3, 5)
    y = cell(torch.randn(4, 3), torch.zeros(4, 5))
    assert y.shape == (4, 5)
