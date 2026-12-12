"""Tests for the from-scratch PyPatchTransformer architecture."""

import pytest
import torch

from pypatch_lm.settings import ModelSpec
from pypatch_lm.transformer import ManualGELU, ManualLayerNorm, PyPatchTransformer


def test_manual_layernorm_and_gelu() -> None:
    ln = ManualLayerNorm(16)
    x = torch.randn(2, 5, 16)
    y = ln(x)
    assert y.shape == x.shape
    assert torch.allclose(y.mean(dim=-1), torch.zeros(2, 5), atol=1e-5)

    gelu = ManualGELU()
    z = gelu(torch.tensor([-3.0, 0.0, 3.0]))
    assert z[0] < 0.0 and torch.isclose(z[1], torch.tensor(0.0)) and z[2] > 2.9


def test_causal_mask_prevents_future_leakage() -> None:
    spec = ModelSpec(vocab_size=64, embed_dim=32, num_heads=4, num_layers=2, mlp_dim=64, context_length=16, dropout=0.0)
    model = PyPatchTransformer(spec)
    model.eval()

    seq_a = torch.tensor([[1, 2, 3, 4, 5, 6]])
    seq_b = torch.tensor([[1, 2, 3, 40, 50, 60]])

    logits_a, _ = model(seq_a)
    logits_b, _ = model(seq_b)

    # Logits at positions 0, 1, 2 depend only on tokens 0..2 and must match identically.
    assert torch.allclose(logits_a[:, :3, :], logits_b[:, :3, :], atol=1e-6)
    assert not torch.allclose(logits_a[:, 3:, :], logits_b[:, 3:, :])


def test_forward_loss_and_generation() -> None:
    spec = ModelSpec(vocab_size=48, embed_dim=32, num_heads=4, num_layers=1, mlp_dim=64, context_length=16, dropout=0.0)
    model = PyPatchTransformer(spec)

    inputs = torch.tensor([[1, 4, 5, 0], [1, 7, 0, 0]])
    targets = torch.tensor([[4, 5, 2, 0], [7, 2, 0, 0]])
    logits, loss = model(inputs, targets=targets, pad_id=0)
    assert logits.shape == (2, 4, 48)
    assert loss is not None and loss.item() > 0.0

    prompt = torch.tensor([[1, 4, 5]])
    generated = model.generate(prompt, max_new_tokens=6, temperature=0.0, eos_id=2)
    assert generated.shape[0] == 1
    assert 3 <= generated.shape[1] <= 9


def test_invalid_head_divisibility_raises() -> None:
    with pytest.raises(ValueError):
        ModelSpec(embed_dim=30, num_heads=4)
