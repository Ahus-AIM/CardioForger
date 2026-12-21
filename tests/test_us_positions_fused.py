"""Guarded tetrahedral interpolation keeps the original derivative path."""

import pytest
import torch

from cardioforger.imaging.us.positions_fused import positions


def test_cpu_retains_reference():
    vertices = torch.randn(4, 3, dtype=torch.float64, requires_grad=True)
    indices = torch.tensor([[0, 1, 2, 3]])
    weights = torch.full((1, 4), 0.25, dtype=torch.float64)
    assert positions(vertices, indices, weights) is None


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable")
def test_fused_preserves_fp64_reduction_and_empty():
    torch.manual_seed(18)
    vertices = torch.randn(32, 3, device="cuda", dtype=torch.float64)
    indices = torch.randint(32, (1025, 4), device="cuda")
    weights = torch.rand(1025, 4, device="cuda", dtype=torch.float64)
    indices[:4] -= len(vertices)  # Advanced indexing also accepts negative aliases.
    with torch.no_grad():
        actual = positions(vertices, indices, weights)
        reference = (vertices[indices] * weights[..., None]).sum(1)
        torch.testing.assert_close(actual, reference, rtol=0, atol=0)
        assert positions(vertices, indices[:0], weights[:0]).shape == (0, 3)
    assert positions(vertices, indices, weights) is None
