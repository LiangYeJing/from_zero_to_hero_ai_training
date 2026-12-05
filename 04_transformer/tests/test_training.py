import json

import torch
from torch.utils.data import DataLoader, TensorDataset

from transformer_chapter.models import GPTLanguageModel, TransformerEncoderClassifier
from transformer_chapter.training.engine import (
    fit_classifier,
    fit_language_model,
)


def test_classifier_saves_each_epoch(tmp_path):
    input_ids = torch.randint(5, 40, (12, 8))
    input_ids[:, 0] = 4
    labels = torch.tensor([0, 1] * 6)
    lengths = torch.full((12,), 8)
    loader = DataLoader(
        TensorDataset(input_ids, labels, lengths),
        batch_size=4,
        shuffle=False,
    )
    model = TransformerEncoderClassifier(
        vocab_size=40,
        num_classes=2,
        d_model=16,
        num_heads=4,
        num_layers=1,
        ffn_dim=32,
        max_length=8,
        dropout=0.0,
    )
    history, best_epoch = fit_classifier(
        model,
        loader,
        loader,
        epochs=2,
        learning_rate=1e-3,
        weight_decay=0.0,
        device="cpu",
        num_classes=2,
        output_dir=tmp_path,
        experiment_config={"task": "classification"},
    )
    assert len(history) == 2
    assert 1 <= best_epoch <= 2
    assert (tmp_path / "best.pt").is_file()
    assert (tmp_path / "checkpoints/epoch_0001.pt").is_file()
    assert (tmp_path / "checkpoints/epoch_0002.pt").is_file()
    assert (tmp_path / "checkpoints/latest.pt").is_file()
    assert len(json.loads((tmp_path / "history.json").read_text())) == 2


def test_gpt_training_saves_each_epoch(tmp_path):
    input_ids = torch.randint(5, 40, (8, 8))
    targets = torch.randint(5, 40, (8, 8))
    loader = DataLoader(TensorDataset(input_ids, targets), batch_size=4)
    model = GPTLanguageModel(
        vocab_size=40,
        d_model=16,
        num_heads=4,
        num_layers=1,
        ffn_dim=32,
        block_size=8,
        dropout=0.0,
    )
    history, best_epoch = fit_language_model(
        model,
        loader,
        loader,
        epochs=1,
        learning_rate=1e-3,
        weight_decay=0.0,
        device="cpu",
        output_dir=tmp_path,
        experiment_config={"task": "language_modeling"},
    )
    assert len(history) == 1
    assert best_epoch == 1
    assert (tmp_path / "best.pt").is_file()
    assert (tmp_path / "checkpoints/epoch_0001.pt").is_file()
    assert history[0]["validation"]["perplexity"] > 0
