import pytest
import torch

from tests.conftest import HAS_TIMM, requires_timm, requires_torch


@requires_torch
@requires_timm
def test_hybrid_forward_and_param_budget():
    from src.models.hybrid import DRHybridNet, count_params

    m = DRHybridNet(pretrained=False, transformer_depth=2)
    c = count_params(m)
    assert c["total"] < 10_000_000, c
    x = torch.randn(2, 3, 384, 384)
    m.eval()
    with torch.no_grad():
        logits, quality = m(x, return_quality=True)
    assert logits.shape == (2, 5)
    assert quality.shape == (2,)
    assert torch.isfinite(logits).all()


@requires_torch
@requires_timm
def test_swin_block_output_shape_and_gradient():
    from src.models.swin import ShiftedWindowTransformer

    t = ShiftedWindowTransformer(dim=256, depth=2, num_heads=4, window_size=7)
    x = torch.randn(2, 16 * 16, 256, requires_grad=True)
    out = t(x)
    assert out.shape == x.shape
    out.sum().backward()
    assert x.grad is not None and torch.isfinite(x.grad).all()
