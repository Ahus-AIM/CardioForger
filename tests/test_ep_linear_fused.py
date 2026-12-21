"""Conditioning, refreshed operator, owned outputs, zero RHS and NaN visibility."""

import json
import os

import numpy as np
import pytest
import torch
from scipy import sparse

from cardioforger.electrical.electrophysiology import Electrophysiology
from cardioforger.electrical.ep_linear import ConditionalDiffusionSolve
from cardioforger.electrical.ep_linear_fused import (
    FusedDiffusionSolve,
    FusedScalarDiffusionSolve,
)

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable")


@pytest.mark.parametrize("n", [16, 35, 513])
@pytest.mark.parametrize("scale", [1.0, 1e8, 1e10])
@pytest.mark.parametrize("solver_type", [FusedDiffusionSolve, FusedScalarDiffusionSolve])
def test_fused_matches_independent_spd_and_live_operator(tmp_path, n, scale, solver_type):
    mass = sparse.diags([np.ones(n - 1), np.full(n, 4.0), np.ones(n - 1)], [-1, 0, 1]).tocsr()
    stiffness = sparse.diags(
        [-np.ones(n - 1), np.full(n, 2.0), -np.ones(n - 1)], [-1, 0, 1]
    ).tocsr()
    sparse.save_npz(tmp_path / "mass.npz", mass)
    sparse.save_npz(tmp_path / "stiffness.npz", stiffness)
    np.save(tmp_path / "material.npy", np.zeros(n, np.int32))
    np.save(tmp_path / "points.npy", np.zeros((n, 3)))
    np.save(tmp_path / "stimulation.npy", np.zeros((0, 5)))
    (tmp_path / "manifest.json").write_text(
        json.dumps(
            {
                "dt_seconds": 1e-5,
                "theta": 0.5,
                "surface_to_volume": 140000,
                "membrane_capacitance": 0.01,
            }
        )
    )
    ep = Electrophysiology.from_prepared(
        tmp_path,
        os.environ.get("CARDIOFORGER_TEST_DEVICE", "cuda:0"),
        cg_iterations=64,
        diffusion_solver="conditional",
    )
    control = ConditionalDiffusionSolve(ep)
    fused = solver_type(ep)
    scalar_reference = FusedDiffusionSolve(ep) if solver_type is FusedScalarDiffusionSolve else None
    fused_backend = (
        "conditional_fused_scalar"
        if solver_type is FusedScalarDiffusionSolve
        else "conditional_fused"
    )
    voltage = torch.linspace(-0.085, 0.025, n, device=ep.device, dtype=torch.float64)
    for factor in [scale, scale * 0.7]:
        ep.replace_operators(
            torch.as_tensor(stiffness.data * factor, device=ep.device),
            torch.as_tensor(mass.data, device=ep.device),
        )
        a = (ep.operator_scale * mass + 0.5 * stiffness * factor).toarray()
        b = (ep.operator_scale * mass - 0.5 * stiffness * factor) @ voltage.cpu().numpy()
        ep.diffusion_solver = "conditional"
        ep._conditional_diffusion = control
        expected = ep.diffuse(voltage)
        ep.diffusion_solver = fused_backend
        ep._conditional_diffusion = fused
        actual = ep.diffuse(voltage)
        if scalar_reference is not None:
            original, original_residual, original_iterations = scalar_reference.solve(voltage)
            torch.testing.assert_close(actual, original, rtol=0, atol=0)
            torch.testing.assert_close(ep.relative_residual, original_residual, rtol=0, atol=0)
            torch.testing.assert_close(ep.last_diffusion_iterations_device, original_iterations)
        np.testing.assert_allclose(actual.cpu(), np.linalg.solve(a, b), rtol=1e-8, atol=2e-10)
        torch.testing.assert_close(actual, expected, rtol=1e-8, atol=2e-10)
        assert ep.relative_residual < 1e-10
        saved = actual.clone()
        ep.diffuse(voltage * 0.5)
        torch.testing.assert_close(saved, actual, rtol=0, atol=0)
        zero = ep.diffuse(torch.zeros_like(voltage))
        assert ep.last_diffusion_iterations_device == 0
        assert torch.count_nonzero(zero) == 0 and ep.relative_residual == 0
    # Invalid coefficients must remain visible to the public true-residual guard.
    torch.from_dlpack(ep.left.data)[0] = float("nan")
    ep.diffuse(voltage)
    assert not torch.isfinite(ep.relative_residual)


@pytest.mark.parametrize("n", [1, 31, 32, 33, 32769])
def test_fused_scalar_preserves_matvec_and_distributed_dot(n):
    """Check partial rows and a large distributed dot with exact scalar parity."""
    import cupy as cp

    device = torch.device(os.environ.get("CARDIOFORGER_TEST_DEVICE", "cuda:0"))
    # The solve's matvec/alpha kernels can be checked without graph construction.
    # A nonconstant direction exposes indexing or padding mistakes.
    diagonal = np.linspace(1.0, 4.0, n)
    matrix = sparse.diags(
        [-np.full(n - 1, 0.1), diagonal, -np.full(n - 1, 0.1)], [-1, 0, 1]
    ).tocsr()
    direction = torch.linspace(-0.8, 1.3, n, device=device, dtype=torch.float64)
    solver = object.__new__(FusedScalarDiffusionSolve)
    solver.device = device
    solver.cp = cp
    solver.rows = n
    solver.product_blocks = (n + 31) // 32
    solver.left = tuple(
        torch.as_tensor(a, device=device) for a in (matrix.indptr, matrix.indices, matrix.data)
    )
    solver.direction = direction
    solver.work = torch.empty_like(direction)
    solver.product_dot = direction.new_empty(())
    solver.rz = direction.new_tensor(1.7)
    solver.squared = direction.new_tensor(2.0)
    solver.threshold = direction.new_tensor(1e-20)
    solver.alpha = direction.new_empty(())
    from pathlib import Path

    import cardioforger.electrical.ep_linear as ep_linear
    import cardioforger.electrical.ep_linear_fused as ep_linear_fused

    with torch.cuda.device(device), cp.cuda.Device(device.index or 0):
        module = cp.RawModule(
            code=Path(ep_linear_fused.__file__).with_suffix(".cu").read_text(),
            options=("--std=c++17", "--fmad=false"),
        )
        solver.fused_kernels = {
            name: module.get_function(name) for name in solver.extra_kernel_names
        }
        csr_module = cp.RawModule(code=ep_linear._KERNELS, options=("--std=c++17", "--fmad=false"))
        solver.matvec_kernel = csr_module.get_function("csr_apply")
        solver._compute_alpha()
        expected = matrix @ direction.cpu().numpy()
        np.testing.assert_allclose(solver.work.cpu(), expected, atol=2e-15, rtol=2e-15)
        expected_alpha = 1.7 / np.dot(direction.cpu().numpy(), expected)
        assert solver.alpha.item() == pytest.approx(expected_alpha, rel=2e-14)
        original_dot = torch.dot(direction, solver.work)
        torch.testing.assert_close(solver.product_dot, original_dot, rtol=0, atol=0)
        original_alpha = torch.where(
            solver.squared > solver.threshold,
            solver.rz / original_dot.clamp_min(torch.finfo(torch.float64).tiny),
            0.0,
        )
        torch.testing.assert_close(solver.alpha, original_alpha, rtol=0, atol=0)
        solver.squared.zero_()
        solver._compute_alpha()
        assert solver.alpha.item() == 0.0
