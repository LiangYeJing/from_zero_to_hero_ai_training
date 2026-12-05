import pytest
import torch

from classical_nn.data.sequence import (
    CharacterVocabulary, SlidingWindowDataset, TextClassificationDataset,
    fit_feature_scaler, apply_feature_scaler,
)


def test_character_vocab_and_text_dataset():
    vocab = CharacterVocabulary.build(["aba", "bbc"])
    dataset = TextClassificationDataset([("aba", 1)], vocab)
    tokens, label = dataset[0]
    assert tokens.dtype == torch.long
    assert label.item() == 1
    assert len(vocab) >= 4


def test_sliding_window_next_step_shapes():
    rows = [[float(i), float(i * 2)] for i in range(10)]
    dataset = SlidingWindowDataset(rows, window_size=4, horizon=1)
    x, y = dataset[0]
    assert x.shape == (4, 2)
    assert y.shape == (2,)
    assert torch.equal(y, torch.tensor([4.0, 8.0]))


def test_sliding_window_rejects_missing_values_and_short_series():
    with pytest.raises(ValueError, match="missing/non-finite"):
        SlidingWindowDataset([[1.0], [float("nan")], [2.0]], window_size=1)
    with pytest.raises(ValueError, match="Not enough observations"):
        SlidingWindowDataset([[1.0], [2.0]], window_size=2)


def test_scaler_fit_on_train_and_apply():
    scaler = fit_feature_scaler([[1.0, 2.0], [3.0, 4.0]])
    transformed = apply_feature_scaler([[5.0, 6.0]], scaler)
    assert transformed == [[3.0, 3.0]]


def test_sliding_window_excludes_imputed_target_but_allows_imputed_input():
    rows = [[float(i)] for i in range(8)]
    observed = [[True] for _ in rows]
    observed[4] = [False]  # target at index 4 is not a valid label
    dataset = SlidingWindowDataset(
        rows, window_size=2, horizon=1, target_valid_mask=observed
    )
    # Candidate target indices are 2..7; target 4 is excluded.
    assert len(dataset) == 5
    targets = [dataset[i][1].item() for i in range(len(dataset))]
    assert 4.0 not in targets
