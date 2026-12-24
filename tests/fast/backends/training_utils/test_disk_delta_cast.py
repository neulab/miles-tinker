"""disk-delta: trainer tensors emitted in another float dtype than the checkpoint stores are upcast before the diff."""

import torch

from miles.backends.training_utils.weight_update.protocols.delta import checkpoint_cast


def test_float_mismatch_casts_to_the_checkpoint_dtype():
    assert checkpoint_cast("F32", "BF16") is torch.float32       # Qwen3.5 linear_attn.A_log / norm weights
    assert checkpoint_cast("BF16", "F32") is torch.bfloat16


def test_same_dtype_missing_or_non_float_do_not_cast():
    assert checkpoint_cast("BF16", "BF16") is None
    assert checkpoint_cast(None, "BF16") is None
    assert checkpoint_cast("I64", "BF16") is None
    assert checkpoint_cast("F32", "I32") is None


def test_upcast_is_lossless():
    x = torch.randn(64).to(torch.bfloat16)
    assert torch.equal(x.to(checkpoint_cast("F32", "BF16")).to(torch.bfloat16), x)
