import torch

from transformer_chapter.data.bpe_tokenizer import ByteBPETokenizer
from transformer_chapter.data.split import baseline_random_split
from transformer_chapter.data.datasets import (
    CausalLanguageModelingDataset,
    TextClassificationDataset,
    collate_classification,
)


def build_tokenizer():
    return ByteBPETokenizer.train(
        ["good movie", "bad movie", "small model", "language model"],
        vocab_size=300,
        min_frequency=1,
    )


def test_classification_dataset_and_padding():
    tokenizer = build_tokenizer()
    dataset = TextClassificationDataset(
        [("good movie", 1), ("bad", 0)],
        tokenizer,
        max_length=32,
    )
    batch = collate_classification(
        [dataset[0], dataset[1]],
        pad_id=tokenizer.PAD_ID,
    )
    input_ids, labels, lengths = batch
    assert input_ids.shape[0] == 2
    assert labels.tolist() == [1, 0]
    assert lengths[0] >= lengths[1]
    assert input_ids[0, 0].item() == tokenizer.CLS_ID


def test_causal_dataset_shifts_targets_by_one_token():
    tokenizer = build_tokenizer()
    dataset = CausalLanguageModelingDataset(
        ["good movie", "bad movie", "small model"],
        tokenizer,
        block_size=8,
    )
    inputs, targets = dataset[0]
    assert inputs.shape == (8,)
    assert targets.shape == (8,)
    assert torch.equal(inputs[1:], targets[:-1])



def test_baseline_split_matches_chapter02_random_rule():
    import random

    labels = [index % 2 for index in range(100)]
    expected = list(range(len(labels)))
    random.Random(42).shuffle(expected)
    expected_validation = expected[:10]
    expected_train = expected[10:]

    train_indices, validation_indices = baseline_random_split(
        labels,
        validation_ratio=0.1,
        seed=42,
    )
    assert train_indices == expected_train
    assert validation_indices == expected_validation
