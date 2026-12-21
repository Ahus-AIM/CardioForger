"""Full-domain fused transport preserves the original RK2 and random history."""

import pytest
import torch

from cardioforger.imaging.us.flow import FlowField, FlowSeries, SubgridMotion
from cardioforger.imaging.us.flow_fused import advect_segment


def fixture(device, execution):
    generator = torch.Generator(device=device).manual_seed(44)
    field = FlowField(
        0.0,
        torch.randn(3, 7, 8, 9, device=device, generator=generator) * 0.3,
        torch.tensor([-0.03, 0.01, -0.02], dtype=torch.float64, device=device),
        0.001,
        (7, 8, 9),
        torch.ones(7, 8, 9, dtype=torch.bool, device=device),
    )
    series = object.__new__(FlowSeries)
    series.execution = execution
    series.segments = lambda begin, end: [(end - begin, 0)] if end > begin else []
    series.field = lambda index: field
    return series, field


def test_cpu_fallback_preserves_rng_and_gradients():
    _, field = fixture("cpu", "reference")
    points = field.origin_m[None] + torch.full((3, 3), 0.002, dtype=torch.float64)
    motion = SubgridMotion(0.17, torch.Generator().manual_seed(7))
    before = motion.generator.get_state().clone()
    field.augmented = torch.cat((field.velocity, field.velocity[:1]))
    assert advect_segment(field, points, 0.0002, motion) is None
    assert torch.equal(motion.generator.get_state(), before)
    assert motion.velocity is None


@pytest.mark.parametrize("stochastic", [False, True])
def test_cuda_transport_matches_reference_and_rng(stochastic):
    if not torch.cuda.is_available():
        pytest.skip("CUDA transport oracle requires an available GPU")
    device = "cuda:0"
    reference, field = fixture(device, "reference")
    fused, _ = fixture(device, "fused")
    fused.field = lambda index: field
    g = torch.Generator(device=device).manual_seed(21)
    points = field.origin_m + torch.rand(513, 3, generator=g, device=device).double() * 0.01
    # Exact faces, grid corners, outside points, and non-power-of-two count.
    points[:3] = field.origin_m
    points[3:6] = field.origin_m + torch.tensor(field.shape, device=device) * 0.001 - 0.001
    motions = (
        [SubgridMotion(0.17, torch.Generator(device=device).manual_seed(7)) for _ in range(2)]
        if stochastic
        else [None, None]
    )
    expected, actual = points, points.clone()
    for step in range(3):
        expected = reference.advect(expected, step * 0.0002, (step + 1) * 0.0002, motions[0])
        actual = fused.advect(actual, step * 0.0002, (step + 1) * 0.0002, motions[1])
        torch.testing.assert_close(actual, expected, atol=2e-10, rtol=0)
        if stochastic:
            assert torch.equal(motions[0].generator.get_state(), motions[1].generator.get_state())
            torch.testing.assert_close(
                motions[1].velocity, motions[0].velocity, atol=1e-6, rtol=1e-5
            )
    # Fitted route must retain Torch's graph and consume no hidden draw.
    differentiated = points.clone().requires_grad_()
    result = fused.advect(differentiated, 0, 0.0001)
    assert result.requires_grad
    assert torch.isfinite(torch.autograd.grad(result.sum(), differentiated)[0]).all()
