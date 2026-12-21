"""Exact AD scalar-chain and same-query pair-reuse checks for the cached wall."""

from types import SimpleNamespace

import pytest
import torch
from test_shell_wall_execution import wall_fixture

from cardioforger.components.shell_rounded_wall import StaticWallPairStep


class PrescribedDistance(torch.autograd.Function):
    @staticmethod
    def forward(ctx, query, signed, gradient):
        ctx.save_for_backward(gradient)
        return signed

    @staticmethod
    def backward(ctx, upstream):
        return upstream[..., None] * ctx.saved_tensors[0], None, None


def fixture(count=64, stiffness=2e9):
    if not torch.cuda.is_available():
        pytest.skip("CUDA required for exact cached-wall assembly")
    pytest.importorskip("cupy")
    wall = wall_fixture("cuda:0", torch.float32, nodes=count)
    generator = torch.Generator(device="cuda:0").manual_seed(183)
    area = torch.rand(count, device="cuda:0", generator=generator) * 0.0003
    thickness = torch.rand(count, device="cuda:0", generator=generator) * 0.0005
    fixed = torch.rand(count, device="cuda:0", generator=generator) > 0.8
    wall.half_thickness.copy_(0.5 * thickness)
    wall.set_execution_backend("static_closest_cached")
    shell = SimpleNamespace(
        native_wall=wall,
        dtype=torch.float32,
        moving_supports=False,
        device=torch.device("cuda:0"),
        nodal_area=area,
        vertex_thickness=thickness,
        fixed=fixed,
        options=SimpleNamespace(wall_stiffness_pa_per_m=stiffness),
    )
    return shell, StaticWallPairStep(shell), generator


@pytest.mark.parametrize("stiffness", [1.0, 17.3, 2e9, 2.123456789e9])
def test_scalar_assembly_matches_original_ad_bits_including_zero_and_nonfinite(stiffness):
    shell, helper, generator = fixture(stiffness=stiffness)
    wall, nodes = shell.native_wall, len(shell.fixed)
    signed = (torch.rand((1, nodes), device=shell.device, generator=generator) - 0.5) * 0.001
    signed[:, :16] = 0.5 * shell.vertex_thickness[:16]
    signed[:, 20:24] = torch.tensor(
        [float("nan"), float("inf"), -float("inf"), -2e38], device=shell.device
    )
    gradient = torch.randn((1, nodes, 3), device=shell.device, generator=generator)
    gradient[:, 24:27] = torch.tensor(
        [[float("nan"), 0.0, 0.0], [float("inf"), 0.0, 0.0], [0.0, -float("inf"), 0.0]],
        device=shell.device,
    )
    wall.start_inside.copy_(torch.rand((1, nodes), device=shell.device, generator=generator) > 0.5)
    wall.start_distance.fill_(1.0)
    wall.path_bound.zero_()
    wall._pairs = lambda x, **kwargs: (
        PrescribedDistance.apply(x, signed, gradient),
        None,
        None,
        None,
    )
    query = torch.zeros((1, nodes, 3), device=shell.device, requires_grad=True)
    expected = torch.autograd.grad(
        wall.energy(query, shell.nodal_area, shell.vertex_thickness, shell.fixed, stiffness), query
    )[0]
    actual, active = helper.gradient_and_active((signed, None, None, None, gradient))
    expected_active = (
        (signed < 0.5 * shell.vertex_thickness[None]) & ~shell.fixed[None] & ~wall._inactive()
    )
    assert torch.equal(active, expected_active)
    assert torch.equal(torch.isnan(actual), torch.isnan(expected))
    assert torch.equal(torch.isinf(actual), torch.isinf(expected))
    finite = torch.isfinite(expected) & torch.isfinite(actual)
    assert torch.equal(actual[finite].view(torch.int32), expected[finite].view(torch.int32))


def test_actual_pairs_force_and_normal_damping_are_bitwise_reused():
    shell, helper, generator = fixture(count=7)
    wall = shell.native_wall
    query = torch.tensor(
        [
            [
                [0, 0, 0.0001],
                [0, 0, -0.0001],
                [0, 0, 0],
                [0.011, 0, -0.0001],
                [0.011, 0.011, -0.0001],
                [0, 0, 0.0003],
                [0.0021, -0.0042, 0.0002],
            ]
        ],
        device=shell.device,
        dtype=torch.float64,
    )
    wall.update_candidates(query)
    differentiable = query.to(shell.dtype).requires_grad_(True)
    expected_gradient = torch.autograd.grad(
        wall.energy(
            differentiable,
            shell.nodal_area,
            shell.vertex_thickness,
            shell.fixed,
            shell.options.wall_stiffness_pa_per_m,
        ),
        differentiable,
    )[0]
    pairs = helper.pairs(query)
    actual_gradient = helper.gradient(pairs)
    assert torch.equal(actual_gradient.view(torch.int32), expected_gradient.view(torch.int32))
    velocity = (
        torch.randn(query.shape, device=shell.device, dtype=torch.float64, generator=generator)
        * 0.01
    )
    expected = wall.damp(query, velocity, shell.vertex_thickness, shell.fixed, 12345.0, 2e-6)
    actual = helper.damp(pairs, velocity, 12345.0, 2e-6)
    assert torch.equal(actual.view(torch.int64), expected.view(torch.int64))


def test_half_thickness_dtype_guard_prevents_unsafe_pointer_interpretation():
    shell, _, _ = fixture()
    shell.native_wall.half_thickness = shell.native_wall.half_thickness.double()
    with pytest.raises(ValueError, match="dtype/device"):
        StaticWallPairStep(shell)


@pytest.mark.parametrize("count", [64, 714])
@pytest.mark.parametrize("rate", [0.0, -12345.0, 12345.0, float("nan")])
def test_root_damping_preserves_original_reductions_bits_and_nonfinite_masks(count, rate):
    shell, helper, generator = fixture(count=count)
    wall = shell.native_wall
    signed = (torch.rand((1, count), device=shell.device, generator=generator) - 0.5) * 0.001
    normal = torch.randn((1, count, 3), device=shell.device, generator=generator)
    normal /= normal.norm(dim=-1, keepdim=True)
    weights = torch.rand((1, count, 3), device=shell.device, generator=generator)
    weights /= weights.sum(-1, keepdim=True)
    ids = torch.zeros((1, count), device=shell.device, dtype=torch.int64)
    velocity = (
        torch.randn((1, count, 3), device=shell.device, dtype=torch.float64, generator=generator)
        * 0.01
    )
    velocity[:, :8] = torch.tensor([0.0, -0.0, 0.0], device=shell.device, dtype=torch.float64)
    normal[:, :4] = torch.tensor([-0.0, 0.0, -0.0], device=shell.device)
    weights[:, 24:27] = float("nan")
    normal[:, 27:30] = float("nan")
    velocity[:, 30:33] = float("nan")
    normal[:, 33:35] = float("inf")
    velocity[:, 35:37] = float("inf")
    wall.start_inside.copy_(torch.rand((1, count), device=shell.device, generator=generator) > 0.5)
    wall.start_distance.fill_(1.0)
    wall.path_bound.zero_()
    wall._pairs = lambda x: (signed, normal, ids, weights)
    expected = wall.damp(
        torch.zeros_like(velocity), velocity, shell.vertex_thickness, shell.fixed, rate, 2e-6
    )
    active = (signed < 0.5 * shell.vertex_thickness[None]) & ~shell.fixed[None] & ~wall._inactive()
    actual = helper.damp((signed, normal, ids, weights, None), velocity, rate, 2e-6, active=active)
    assert torch.equal(torch.isnan(actual), torch.isnan(expected))
    assert torch.equal(torch.isinf(actual), torch.isinf(expected))
    finite = torch.isfinite(expected) & torch.isfinite(actual)
    assert torch.equal(actual[finite].view(torch.int64), expected[finite].view(torch.int64))


def test_pair_reuse_retains_native_wall_capture_lifecycle_lock():
    shell, helper, _ = fixture(count=7)
    query = torch.zeros((1, 7, 3), device=shell.device, dtype=torch.float64)
    shell.native_wall.update_candidates(query)
    helper.pairs(query)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        helper.pairs(query)
    with pytest.raises(ValueError, match="new wall before graph capture"):
        shell.native_wall.set_execution_backend("reference")
    shell.native_wall.set_execution_backend("static_closest_cached")
