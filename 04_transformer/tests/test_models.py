import torch

from transformer_chapter.models import GPTLanguageModel, TransformerEncoderClassifier


def test_encoder_classifier_shape():
    model = TransformerEncoderClassifier(
        vocab_size=300,
        num_classes=2,
        d_model=16,
        num_heads=4,
        num_layers=2,
        ffn_dim=32,
        max_length=16,
        dropout=0.0,
    )
    input_ids = torch.tensor([
        [4, 10, 11, 3, 0, 0],
        [4, 20, 21, 22, 3, 0],
    ])
    logits = model(input_ids)
    assert logits.shape == (2, 2)


def test_gpt_logits_and_generation_shape():
    model = GPTLanguageModel(
        vocab_size=300,
        d_model=16,
        num_heads=4,
        num_layers=2,
        ffn_dim=32,
        block_size=8,
        dropout=0.0,
    )
    input_ids = torch.randint(5, 300, (2, 6))
    logits = model(input_ids)
    assert logits.shape == (2, 6, 300)

    generated = model.generate(
        input_ids[:1, :3],
        max_new_tokens=4,
        temperature=0.0,
    )
    assert generated.shape[1] == 7


def test_weight_tying_is_enabled_by_default():
    model = GPTLanguageModel(
        vocab_size=300,
        d_model=16,
        num_heads=4,
        num_layers=1,
        ffn_dim=32,
        block_size=8,
    )
    assert model.lm_head.weight.data_ptr() == model.token_embedding.weight.data_ptr()
