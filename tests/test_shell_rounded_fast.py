"""FP64 active-pair damping checks against the original independent tensor law."""

from dataclasses import replace

import pytest
import torch
from test_shell_rounded_execution import fixture, triangle_case

from cardioforger.components.leaflet_shell import ShellMaterial
from cardioforger.components.shell_rounded_fast import RoundedFastGraphRunner


def candidate_damping(obj, x, velocity):
    import cupy

    with cupy.cuda.ExternalStream(torch.cuda.current_stream().cuda_stream):
        return obj._contact_velocity(x, velocity)


@pytest.mark.parametrize("seed", [3, 19])
@pytest.mark.parametrize("friction", [0.0, 350.0])
def test_fp64_active_impulses_match_reference_and_conserve_momentum(seed, friction):
    shell = triangle_case(ShellMaterial(), paired=True)
    shell.options = replace(shell.options, contact_friction_per_s=friction)
    obj = RoundedFastGraphRunner(shell, 1)
    obj._refresh()
    assert shell._contact_pairs(obj.x.to(shell.dtype))[0].any()
    generator = torch.Generator(device=shell.device).manual_seed(seed)
    velocity = (
        torch.randn(obj.v.shape, device=shell.device, dtype=torch.float64, generator=generator)
        * 0.013
    )
    expected = shell.contact_damping(obj.x, velocity)
    actual = candidate_damping(obj, obj.x, velocity)
    assert actual.dtype == torch.float64
    torch.testing.assert_close(actual, expected, rtol=2e-13, atol=2e-15)
    before = (velocity * shell.mass64[None, :, None]).sum(1)
    after = (actual * shell.mass64[None, :, None]).sum(1)
    torch.testing.assert_close(after, before, rtol=2e-13, atol=2e-15)


def test_inactive_pairs_do_not_change_input_velocity_or_owned_outputs():
    shell = triangle_case(ShellMaterial(), paired=True)
    obj = RoundedFastGraphRunner(shell, 1)
    obj.x[:, 3:, 2] = 0.01
    obj._refresh()
    velocity = torch.full_like(obj.v, 0.003)
    expected = shell.contact_damping(obj.x, velocity)
    actual = candidate_damping(obj, obj.x, velocity)
    assert torch.equal(actual, expected)
    snapshot = actual.clone()
    candidate_damping(obj, obj.x, velocity * 2)
    assert torch.equal(actual, snapshot)
    assert torch.equal(velocity, torch.full_like(velocity, 0.003))


@pytest.mark.parametrize("steps", [1, 3])
def test_fast_graph_retains_original_wall_path_fixed_supports_and_fusion(steps):
    reference, candidate = fixture(fusion=True), fixture(fusion=True)
    rrun, rx, rv, rp = reference.graph_runner(steps)
    obj = RoundedFastGraphRunner(candidate, steps)
    run, x, v, pressure = obj.runner()
    rp.fill_(7.0)
    pressure.copy_(rp)
    rrun()
    run()
    assert torch.isfinite(x).all() and torch.isfinite(v).all()
    torch.testing.assert_close(x, rx, rtol=0, atol=2e-9)
    torch.testing.assert_close(v, rv, rtol=2e-3, atol=2e-5)
    assert torch.equal(x[:, candidate.fixed], candidate.X_start64[None, candidate.fixed])
    pairs = candidate.commissural_fusion.pairs
    assert torch.equal(x[:, pairs[:, 0]], x[:, pairs[:, 1]])
    assert torch.equal(v[:, pairs[:, 0]], v[:, pairs[:, 1]])
    torch.testing.assert_close(
        candidate.native_wall.path_bound, reference.native_wall.path_bound, rtol=2e-3, atol=2e-9
    )


@pytest.mark.parametrize("bad", ["nan", "overflow"])
def test_nonfinite_geometry_remains_visible_without_invalid_index_access(bad):
    shell = triangle_case(ShellMaterial(), paired=True)
    obj = RoundedFastGraphRunner(shell, 1)
    obj._refresh()
    if bad == "nan":
        obj.x[:, 0, 0] = float("nan")
    else:
        obj.x[:, 1, 0] = 1e30
        obj.x[:, 2, 1] = 1e30
    velocity = torch.full_like(obj.v, 0.003)
    expected = shell.contact_damping(obj.x, velocity)
    actual = candidate_damping(obj, obj.x, velocity)
    assert torch.isnan(expected).any()
    assert torch.isnan(actual).any()
