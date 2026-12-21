"""Invariant trace denominators may be reused without changing FP arithmetic."""

import pytest
import torch

from cardioforger.flow.vortical_flow import VorticalFlow
from cardioforger.flow.vortical_transfer import TraceTransfer


@pytest.mark.parametrize("device", ("cpu", "cuda:0"))
@pytest.mark.parametrize("dtype", (torch.float32, torch.float64))
def test_cached_normal_block_is_bitwise_equal_and_rebuilt_for_new_trace(device, dtype):
    if device.startswith("cuda") and not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    torch.manual_seed(81)
    solver = VorticalFlow(
        (9, 9, 9), [0, 0, 0], 0.01, device=device, dtype=dtype, interpolation_kernel="cbs4-3"
    )
    positions = 0.025 + 0.03 * torch.rand((12, 3), device=device, dtype=dtype)
    physical = solver._physical_transfer(positions)
    normals = torch.randn((12, 3), device=device, dtype=dtype)
    normals /= normals.norm(dim=1, keepdim=True)
    normal_only = torch.arange(12, device=device) % 3 != 0
    weights = torch.linspace(0.3, 2, 12, device=device, dtype=dtype)
    outputs = []
    for factor in (1.0, 1.7):
        trace = TraceTransfer(
            physical, normal=normals, normal_only=normal_only, weights=weights * factor
        )
        diagonal = trace.diagonal_proxy * (2 / 3) + 1e-4
        cached = trace.prepare_normal_block(diagonal, 1e-4)
        for _ in range(4):
            residual = torch.randn((12, 3), device=device, dtype=dtype)
            expected = trace.precondition_normal_block(residual, diagonal, 1e-4)
            actual = cached(residual)
            assert torch.equal(actual, expected)
            assert float((actual * residual).sum()) > 0
        outputs.append(cached(torch.ones_like(normals)))
    assert not torch.equal(*outputs)
