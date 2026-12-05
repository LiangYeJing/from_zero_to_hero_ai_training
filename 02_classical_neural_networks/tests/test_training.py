import torch
from torch.utils.data import DataLoader, TensorDataset

from classical_nn.training.engine import fit, evaluate
from classical_nn.models.recurrent import MLPRegressor


def test_training_engine_runs_and_saves_checkpoint(tmp_path):
    x = torch.randn(32, 4, 2)
    y = x[:, -1, :]
    loader = DataLoader(TensorDataset(x, y), batch_size=8)
    model = MLPRegressor(8, 2, hidden_sizes=(8,))
    checkpoint = tmp_path / "best.pt"
    history = fit(model, loader, loader, epochs=2, learning_rate=1e-2,
                  checkpoint=checkpoint)
    assert len(history) == 2
    assert checkpoint.exists()
    checkpoint_dir = tmp_path / "checkpoints"
    assert (checkpoint_dir / "epoch_0001.pt").exists()
    assert (checkpoint_dir / "epoch_0002.pt").exists()
    assert (checkpoint_dir / "latest.pt").exists()
    assert (tmp_path / "history.json").exists()
    assert (tmp_path / "history.jsonl").exists()
    assert (tmp_path / "history.csv").exists()
    index = __import__("json").loads((tmp_path / "checkpoint_index.json").read_text())
    assert len(index["epochs"]) == 2
    epoch_state = torch.load(checkpoint_dir / "epoch_0001.pt", map_location="cpu", weights_only=False)
    assert epoch_state["epoch"] == 1
    assert "optimizer_state" in epoch_state
    metrics = evaluate(model, loader)
    assert "mae" in metrics and "rmse" in metrics
