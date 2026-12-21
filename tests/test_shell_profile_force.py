"""Sloped root-wall energy gradient and both CUDA executor update paths."""

import numpy as np
import pytest
import torch

from cardioforger.components.leaflet_shell import (
    BenchOptions,
    LeafletShell,
    ShellMaterial,
    disc_mesh,
)

PROFILE = ((-0.001, 0.006), (0.001, 0.008), (0.003, 0.007))
SLOPE_CASES = (
    (-0.002, 0.0),
    (-0.001, 1.0),
    (0.0, 1.0),
    (0.001, 1.0),
    (0.002, -0.5),
    (0.003, -0.5),
    (0.004, 0.0),
)


def wall_model(device, z, profile):
    # A stress-free sheet with zero material coefficients isolates wall contact.
    # It has both free nodes contacting the wall and fixed rim nodes that must
    # remain fixed. The center node lies on-axis and does not contact the wall.
    return LeafletShell(
        disc_mesh(0.020, rings=2, sectors=8, z=z),
        ShellMaterial(c0_pa=0, c1_pa=0, bending_modulus_pa=0),
        BenchOptions(
            wall_profile=profile,
            wall_radius_m=0.007,
            wall_stiffness_pa_per_m=1e8,
            damping_per_s=0,
            edge_viscosity_per_s=0,
            dt_s=1e-6,
        ),
        device=device,
        dtype=torch.float32,
    )


@pytest.mark.parametrize("z,slope", SLOPE_CASES)
def test_sloped_wall_force_has_the_energy_gradient_axial_component(z, slope):
    model = wall_model("cpu", z, PROFILE)
    x, _ = model.initial_state()
    x = x.to(model.dtype).requires_grad_(True)
    force = -torch.autograd.grad(model.wall_energy(x), x)[0]
    vertex = 1  # r=10 mm, phi=0, a free node in active radial contact.
    radial_force = -float(force[0, vertex, 0])
    assert radial_force > 0
    assert float(force[0, vertex, 2]) == pytest.approx(radial_force * slope, rel=2e-6, abs=1e-7)
    assert not torch.any(force[:, model.fixed])


@pytest.mark.skipif(
    not torch.cuda.is_available(), reason="shell profile executor parity needs CUDA"
)
@pytest.mark.parametrize("executor", ["fused", "kernels"])
@pytest.mark.parametrize("z,_slope", SLOPE_CASES)
def test_sloped_wall_cuda_step_matches_autograd_at_knots_and_clamped_ends(executor, z, _slope):
    from cardioforger.components.shell_bench import make_runner

    model = wall_model("cuda:0", z, PROFILE)
    initial_x, initial_v = model.initial_state()
    pressure = torch.zeros(1, dtype=torch.float64, device=model.device)
    expected_x, expected_v = model.step(initial_x, initial_v, pressure)
    run, x, v, _ = make_runner(model, 1, executor)
    run()
    torch.cuda.synchronize(model.device)
    torch.testing.assert_close(v, expected_v, rtol=1e-5, atol=1e-10)
    torch.testing.assert_close(x, expected_x, rtol=0, atol=1e-12)
    assert torch.equal(x[:, model.fixed], initial_x[:, model.fixed])


@pytest.mark.skipif(
    not torch.cuda.is_available(), reason="shell profile executor parity needs CUDA"
)
@pytest.mark.parametrize("executor", ["fused", "kernels"])
@pytest.mark.parametrize(
    "profile", [None, ((-0.001, 0.007), (0.003, 0.007))], ids=["cylinder", "constant-profile"]
)
def test_constant_wall_cuda_step_retains_zero_axial_force(executor, profile):
    from cardioforger.components.shell_bench import make_runner

    model = wall_model("cuda:0", 0, profile)
    initial_x, initial_v = model.initial_state()
    pressure = torch.zeros(1, dtype=torch.float64, device=model.device)
    expected_x, expected_v = model.step(initial_x, initial_v, pressure)
    run, x, v, _ = make_runner(model, 1, executor)
    run()
    torch.cuda.synchronize(model.device)
    torch.testing.assert_close(v, expected_v, rtol=1e-5, atol=1e-10)
    torch.testing.assert_close(x, expected_x, rtol=0, atol=1e-12)
    np.testing.assert_array_equal(v[..., 2].cpu().numpy(), 0)
