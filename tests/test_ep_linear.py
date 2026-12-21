"""Conditional PCG: real termination, fresh feedback coefficients and owned outputs."""

import os
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from test_electrophysiology import tiny_case  # noqa: F401

from cardioforger.electrical.electrophysiology import Electrophysiology
from cardioforger.electrical.ep_linear import ConditionalDiffusionSolve


def test_conditional_diffusion_rejects_cpu_explicitly():
    with pytest.raises(ValueError, match="requires CUDA"):
        ConditionalDiffusionSolve.signature(SimpleNamespace(device=torch.device("cpu")))


@pytest.mark.parametrize(
    "backend", ("conditional", "conditional_fused", "conditional_fused_scalar")
)
def test_conditional_diffusion_refreshes_feedback_and_configuration(tiny_case, backend):  # noqa: F811
    path, mass, stiffness = tiny_case
    device = os.environ.get("CARDIAC_TEST_DEVICE", "cuda:0")
    ep = Electrophysiology.from_prepared(path, device, cg_iterations=32)
    assert ep.diffusion_solver == "fixed"
    with pytest.raises(ValueError, match="Diffusion solver"):
        Electrophysiology.from_prepared(path, device, diffusion_solver="host-check")
    voltage = torch.linspace(-0.085, 0.025, mass.shape[0], device=device, dtype=torch.float64)
    # A substantially coupled SPD system needs multiple iterations on this tiny mesh.
    changed_stiffness = torch.as_tensor(stiffness.data * 1e8, device=device)
    changed_mass = torch.as_tensor(mass.data, device=device)
    ep.replace_operators(changed_stiffness, changed_mass)
    expected = ep.diffuse(voltage)
    ep.diffusion_solver = backend
    actual = ep.diffuse(voltage)
    graph = ep._conditional_diffusion
    saved = actual.clone()
    torch.testing.assert_close(actual, expected, atol=2e-12, rtol=1e-10)
    scale = ep.operator_scale
    independent_left = (scale * mass + 0.5 * stiffness * 1e8).toarray()
    independent_rhs = (scale * mass - 0.5 * stiffness * 1e8) @ voltage.cpu().numpy()
    np.testing.assert_allclose(
        actual.cpu(), np.linalg.solve(independent_left, independent_rhs), atol=2e-11, rtol=1e-10
    )
    true_relative = np.linalg.norm(independent_left @ actual.cpu().numpy() - independent_rhs)
    true_relative /= np.linalg.norm(independent_rhs)
    assert ep.relative_residual.item() == pytest.approx(true_relative, abs=1e-15)
    assert 0 < ep.last_diffusion_iterations_device.item() < 32
    assert ep.relative_residual.item() < 1e-10
    # Zero input executes no loop bodies and must not mutate a prior returned result.
    zero = ep.diffuse(torch.zeros_like(voltage))
    assert ep.last_diffusion_iterations_device.item() == 0
    assert torch.count_nonzero(zero).item() == 0
    torch.testing.assert_close(actual, saved, atol=0, rtol=0)
    # FULL feedback and rollback restore values in place; replay must see both matrices
    # and the updated inverse diagonal rather than captured stale coefficients.
    ep.replace_operators(changed_stiffness * 1.7, changed_mass * 0.9)
    moved = voltage.roll(2)
    actual = ep.diffuse(moved)
    assert ep._conditional_diffusion is graph
    ep.diffusion_solver = "fixed"
    expected = ep.diffuse(moved)
    torch.testing.assert_close(actual, expected, atol=2e-12, rtol=1e-10)
    ep.replace_operators(changed_stiffness, changed_mass)
    ep.diffusion_solver = backend
    restored = ep.diffuse(voltage)
    torch.testing.assert_close(restored, saved, atol=0, rtol=0)
    ep.cg_iterations = 1
    truncated = ep.diffuse(voltage)
    assert ep._conditional_diffusion is not graph
    assert ep.last_diffusion_iterations_device.item() == 1
    ep.diffusion_solver = "fixed"
    torch.testing.assert_close(truncated, ep.diffuse(voltage), atol=2e-12, rtol=1e-10)
    np.testing.assert_array_equal(ep.voltage.cpu(), -0.085)


def test_switching_conditional_backend_rebuilds_the_graph(tiny_case):  # noqa: F811
    from cardioforger.electrical.ep_linear_fused import (
        FusedDiffusionSolve,
        FusedScalarDiffusionSolve,
    )

    path, mass, stiffness = tiny_case
    device = os.environ.get("CARDIAC_TEST_DEVICE", "cuda:0")
    ep = Electrophysiology.from_prepared(path, device, diffusion_solver="conditional")
    ep.replace_operators(
        torch.as_tensor(stiffness.data * 1e8, device=device),
        torch.as_tensor(mass.data, device=device),
    )
    voltage = torch.linspace(-0.085, 0.025, mass.shape[0], device=device, dtype=torch.float64)
    expected = ep.diffuse(voltage)
    previous = ep._conditional_diffusion
    for backend, solver_type in (
        ("conditional_fused", FusedDiffusionSolve),
        ("conditional_fused_scalar", FusedScalarDiffusionSolve),
        ("conditional", ConditionalDiffusionSolve),
    ):
        ep.diffusion_solver = backend
        actual = ep.diffuse(voltage)
        assert ep._conditional_diffusion is not previous
        assert type(ep._conditional_diffusion) is solver_type
        torch.testing.assert_close(actual, expected, atol=2e-12, rtol=1e-10)
        previous = ep._conditional_diffusion


def test_conditional_diffusion_rejects_float32_explicitly():
    ep = SimpleNamespace(device=torch.device("cuda:0"), voltage=torch.zeros(2))
    with pytest.raises(ValueError, match="float64"):
        ConditionalDiffusionSolve.signature(ep)
