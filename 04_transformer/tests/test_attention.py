import torch

from transformer_chapter.models.attention import MultiHeadAttention


def test_multihead_attention_output_shape():
    module = MultiHeadAttention(d_model=16, num_heads=4, dropout=0.0)
    x = torch.randn(2, 7, 16)
    output = module(x, x, x)
    assert output.shape == (2, 7, 16)


def test_causal_mask_prevents_future_information_flow():
    torch.manual_seed(7)
    module = MultiHeadAttention(d_model=8, num_heads=2, dropout=0.0).eval()
    original = torch.randn(1, 4, 8)
    changed = original.clone()
    changed[:, 3, :] += 100.0

    causal_mask = torch.triu(
        torch.ones(4, 4, dtype=torch.bool),
        diagonal=1,
    )
    output_a = module(
        original, original, original, attention_mask=causal_mask
    )
    output_b = module(
        changed, changed, changed, attention_mask=causal_mask
    )

    # 前三个位置不能读取第 4 个位置，因此其输出不应受到影响。
    assert torch.allclose(output_a[:, :3], output_b[:, :3], atol=1e-6)


def test_padding_mask_is_applied():
    module = MultiHeadAttention(d_model=8, num_heads=2, dropout=0.0)
    x = torch.randn(2, 4, 8)
    padding_mask = torch.tensor([
        [False, False, True, True],
        [False, False, False, True],
    ])
    output = module(
        x, x, x,
        key_padding_mask=padding_mask,
    )
    assert output.shape == x.shape
    assert torch.isfinite(output).all()
