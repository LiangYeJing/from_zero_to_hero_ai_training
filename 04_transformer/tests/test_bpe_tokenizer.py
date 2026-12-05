import json

from transformer_chapter.data.bpe_tokenizer import ByteBPETokenizer


def test_byte_bpe_round_trip_with_spaces_and_unicode():
    texts = [
        "hello hello world",
        "hello transformer",
        "你好，世界！",
        "a small language model",
    ]
    tokenizer = ByteBPETokenizer.train(
        texts,
        vocab_size=320,
        min_frequency=1,
    )

    for text in texts:
        ids = tokenizer.encode(text)
        assert tokenizer.decode(ids) == text


def test_tokenizer_save_and_load_are_identical(tmp_path):
    tokenizer = ByteBPETokenizer.train(
        ["the quick brown fox", "the quick blue fox"],
        vocab_size=300,
        min_frequency=1,
    )
    path = tmp_path / "tokenizer.json"
    tokenizer.save(path)

    restored = ByteBPETokenizer.load(path)
    sample = "the quick fox!"
    assert restored.encode(sample) == tokenizer.encode(sample)
    assert restored.decode(restored.encode(sample)) == sample
    assert json.loads(path.read_text(encoding="utf-8"))["format"] == "byte_bpe_word_boundary_v1"


def test_special_tokens_and_truncation():
    tokenizer = ByteBPETokenizer.train(["hello world"], vocab_size=270, min_frequency=1)
    ids = tokenizer.encode("hello world", add_cls=True, add_eos=True, max_length=5)
    assert ids[0] == tokenizer.CLS_ID
    assert ids[-1] == tokenizer.EOS_ID


def test_tokenizer_rejects_invalid_training_word_limit():
    import pytest

    with pytest.raises(ValueError, match="max_training_words"):
        ByteBPETokenizer.train(["some text"], max_training_words=0)


def test_bpe_reservoir_sampling_is_reproducible():
    corpus = [f"word{i} common tokens appear here" for i in range(40)]
    first = ByteBPETokenizer.train(
        corpus,
        vocab_size=300,
        min_frequency=1,
        max_training_words=20,
        sampling_seed=123,
    )
    second = ByteBPETokenizer.train(
        corpus,
        vocab_size=300,
        min_frequency=1,
        max_training_words=20,
        sampling_seed=123,
    )
    assert first.merges == second.merges
