import json

import torch
from torch.utils.data import DataLoader, TensorDataset

from cnn_chapter.models import LeNet
from cnn_chapter.training.engine import fit


def test_fit_saves_every_epoch_and_history(tmp_path):
    x = torch.randn(12, 3, 32, 32)
    y = torch.tensor([0, 1] * 6)
    loader = DataLoader(TensorDataset(x, y), batch_size=4, shuffle=False)
    model = LeNet(num_classes=2)
    fit(
        model, loader, loader, epochs=2, learning_rate=1e-3,
        weight_decay=0.0, device="cpu", num_classes=2,
        output_dir=tmp_path, config={"model": "lenet"}, seed=123,
    )
    assert (tmp_path / "best.pt").is_file()
    assert (tmp_path / "checkpoints/epoch_0001.pt").is_file()
    assert (tmp_path / "checkpoints/epoch_0002.pt").is_file()
    assert (tmp_path / "checkpoints/latest.pt").is_file()
    history = json.loads((tmp_path / "history.json").read_text())
    assert len(history) == 2
    state = torch.load(tmp_path / "checkpoints/epoch_0001.pt",
                       map_location="cpu", weights_only=False)
    assert state["epoch"] == 1
    assert "optimizer_state" in state
    assert "rng_state" in state
