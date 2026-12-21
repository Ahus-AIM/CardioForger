"""Spatial blocks retain the actual weighted mixed CBS trace Gram."""

import pytest
import torch

from cardioforger.flow.vortical_flow import VorticalFlow
from cardioforger.flow.vortical_patch import SpatialPatch
from cardioforger.flow.vortical_transfer import TraceTransfer


@pytest.mark.parametrize("device", ("cpu", "cuda:0"))
@pytest.mark.parametrize("dtype", (torch.float32, torch.float64))
def test_patch_inverse_matches_exact_trace_gram_and_is_spd(device, dtype):
    if device.startswith("cuda") and not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    torch.manual_seed(94)
    solver = VorticalFlow(
        (9, 9, 9), [0, 0, 0], 0.01, device=device, dtype=dtype, interpolation_kernel="cbs4-3"
    )
    position = 0.025 + 0.025 * torch.rand((9, 3), device=device, dtype=dtype)
    normal = torch.randn_like(position)
    normal /= normal.norm(dim=1, keepdim=True)
    trace = TraceTransfer(
        solver._physical_transfer(position),
        normal=normal,
        normal_only=torch.arange(9, device=device) % 3 != 0,
        weights=torch.linspace(0.3, 1.2, 9, device=device, dtype=dtype),
    )
    epsilon = 1e-3
    patch = SpatialPatch(trace, solver, epsilon, patch_size=4)
    # Explicit reference uses the production interpolation and its adjoint,
    # independently of the pair-stencil construction in SpatialPatch.
    columns = []
    for index in range(27):
        unit = torch.zeros_like(position)
        unit.flatten()[index] = 1
        columns.append((trace.interpolate(trace.spread(unit)) * (2 / 3)).flatten())
    gram = torch.stack(columns, 1) + epsilon * torch.eye(27, device=device, dtype=dtype)
    expected = torch.zeros_like(gram)
    for begin in range(0, 9, 4):
        markers = patch.order[begin : min(begin + 4, 9)]
        indices = (markers[:, None] * 3 + torch.arange(3, device=device)).flatten()
        expected[indices[:, None], indices[None, :]] = gram[indices[:, None], indices[None, :]]
    residual = torch.randn_like(position)
    actual = patch(residual)
    reference = torch.linalg.solve(expected.double(), residual.flatten().double()).reshape_as(
        residual
    )
    torch.testing.assert_close(
        actual.double(),
        reference,
        rtol=2e-4 if dtype == torch.float32 else 1e-10,
        atol=3e-3 if dtype == torch.float32 else 1e-9,
    )
    assert float((actual * residual).sum()) > 0
    other = torch.randn_like(residual)
    torch.testing.assert_close(
        (patch(other) * residual).sum(),
        (other * actual).sum(),
        rtol=1e-4 if dtype == torch.float32 else 1e-11,
        atol=1e-3 if dtype == torch.float32 else 1e-10,
    )
