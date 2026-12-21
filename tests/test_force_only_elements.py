"""Scalar constitutive residuals retain force/J and omit tangent-only work."""

import os
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from cardioforger.mechanics.fem import Mechanics
from cardioforger.mechanics.newmark_options import NewmarkOptions


def tiny_problem(material, basis_mode, deformation, device):
    nodes = np.array([[0, 0, 0], [1, 0, 0], [0.15, 0.9, 0], [0.1, 0.05, 1.1]], dtype=float)
    edge = (nodes[1:] - nodes[:1]).T
    inverse = np.linalg.inv(edge)
    gradient = np.r_[-inverse.sum(0)[None], inverse]
    angle = 0.41
    basis = np.array(
        [[np.cos(angle), -np.sin(angle), 0], [np.sin(angle), np.cos(angle), 0], [0, 0, 1]]
    )
    if basis_mode == "sheared":
        basis = basis @ np.array([[1, 0.15, 0.05], [0, 0.78, 0.07], [0, 0, 0.91]])
    parameters = np.array([[0, 1e6, 650e3, 8, 6, 3, 12, 3, 3, 1082, 34, -1 / 3]], dtype=float)
    if material == "usyk":
        parameters[0, :2] = [1, 880]
    elif material == "upstream":
        parameters[0, 11] = 0
    affine = (
        np.array([[1.4, 0.35, -0.12], [0.1, 0.72, 0.22], [0.05, -0.08, 1.18]])
        if deformation == "distorted"
        else np.array([[0.7, 0.1, 0], [0, 1.2, 0.08], [0.03, 0, 1.05]])
    )
    position = nodes @ affine.T + [0.2, -0.3, 0.1]

    def tensor(value):
        return torch.as_tensor(value, dtype=torch.float64, device=device)

    case = SimpleNamespace(
        nodes=tensor(nodes),
        cells=torch.arange(4, device=device)[None],
        gradient=tensor(gradient[None]),
        basis=tensor(basis[None]),
        volume=tensor([np.linalg.det(edge) / 6]),
        original_volume=None,
        parameters=tensor(parameters),
        fixed=torch.zeros((4, 3), dtype=torch.bool, device=device),
    )
    return case, tensor(position)


def independent_force(case, position, active):
    """Matrix-form stress reference on CPU; independent of dual-number CUDA code."""
    x, g, q, p = [
        value.detach().cpu()
        for value in (position, case.gradient[0], case.basis[0], case.parameters[0])
    ]
    inverse_basis = torch.linalg.inv(q)
    local_f = q.T @ (x.T @ g) @ inverse_basis.T
    c = local_f.T @ local_f
    ci, jac = torch.linalg.inv(c), torch.linalg.det(local_f)
    identity = torch.eye(3, dtype=x.dtype)
    if p[0] > 0.5:
        weights = torch.stack((p[3], p[6], p[7], p[6], p[4], p[8], p[7], p[8], p[5])).reshape(3, 3)
        strain = (c - identity) / 2
        stress = p[1] * torch.exp((weights * strain.square()).sum()) * weights * strain
        stress = stress + p[2] * torch.log(jac) * ci
    else:
        factor = torch.ones_like(jac) if p[11] == 0 else jac ** (2 * p[11])
        stress = p[1] * factor * (identity - torch.trace(c) * ci / 3)
        stress = stress + p[2] * (jac - 1) * jac * ci
    stress[0, 0] += active / torch.sqrt(c[0, 0])
    piola = q @ local_f @ stress @ inverse_basis
    force = case.volume.cpu()[0] * g @ piola.T
    return force.masked_fill(case.fixed.cpu(), 0), jac


@pytest.mark.parametrize("material", ("upstream", "energy", "usyk"))
@pytest.mark.parametrize("basis_mode", ("orthonormal", "sheared"))
@pytest.mark.parametrize("deformation", ("distorted", "compressed"))
def test_force_only_kernel_matches_full_and_independent_stress(material, basis_mode, deformation):
    if not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    device = os.environ.get("CARDIOFORGER_TEST_DEVICE", "cuda:0")
    case, position = tiny_problem(material, basis_mode, deformation, device)
    case.fixed[0, 1] = True
    solver = Mechanics(case)
    for active in (0.0, 5000.0):
        tension = torch.full_like(case.volume, active)
        derivative = torch.full_like(tension, 7500.0)
        full_force, tangent, full_jac = solver.elements(position, (tension, derivative))
        force, omitted, jac = solver.elements(position, (tension, derivative), tangent=False)
        assert omitted is None
        assert tangent.shape == (1, 12, 12)
        assert torch.isfinite(tangent).all()
        torch.testing.assert_close(force, full_force, rtol=2e-14, atol=1e-8)
        torch.testing.assert_close(jac, full_jac, rtol=2e-14, atol=1e-14)
        expected_force, expected_jac = independent_force(case, position, active)
        torch.testing.assert_close(force.cpu(), expected_force, rtol=2e-12, atol=1e-7)
        torch.testing.assert_close(jac.cpu()[0], expected_jac, rtol=2e-14, atol=1e-14)
        assert force[case.fixed].count_nonzero() == 0


def test_residual_dispatch_leaves_newton_tangents_full_and_preserves_history():
    from test_newton_globalization import make_solver

    outputs = []
    for enabled in (False, True):
        solver, state, prepared, _ = make_solver(globalize=True, iterations=5)
        solver.newton_solve_options = replace(
            solver.newton_solve_options, force_only_residuals=enabled
        )
        original_elements = solver.elements
        calls, newton_tangents = [], []

        def elements(
            position,
            tension,
            *,
            tangent=True,
            tangent_fp32=False,
            calls=calls,
            newton_tangents=newton_tangents,
            original=original_elements,
        ):
            calls.append(tangent)
            newton_tangents.append(tangent_fp32)
            force, stiffness, jac = original(position, tension)
            return force, stiffness if tangent else None, jac

        solver.elements = elements
        result, diagnostics = solver.advance(state, 0.001, {}, prepared_dynamics=prepared)
        outputs.append(
            (result, diagnostics, solver.last_newton_residuals, solver.last_linear_residuals)
        )
        assert calls.count(True) == (5 if enabled else 36)
        assert calls.count(False) == (31 if enabled else 0)
        # Only the Newton iterations request the FP32 tangent.
        assert newton_tangents.count(True) == 5
        torch.testing.assert_close(state.position[1, 0], torch.tensor(0.1, dtype=torch.float64))
    for name in ("position", "velocity", "acceleration"):
        torch.testing.assert_close(
            getattr(outputs[0][0], name), getattr(outputs[1][0], name), rtol=0, atol=0
        )
    for ordinary, optimized in zip(outputs[0][1:], outputs[1][1:], strict=True):
        torch.testing.assert_close(ordinary, optimized, rtol=0, atol=0)


def test_force_only_path_has_no_tangent_allocation_or_kernel_argument(monkeypatch):
    case, position = tiny_problem("energy", "sheared", "distorted", "cpu")
    solver = Mechanics.__new__(Mechanics)
    solver.newmark_options = NewmarkOptions()
    solver.case, solver.indices, solver.free = case, case.cells.flatten(), ~case.fixed
    solver.tension = torch.zeros_like(case.volume)
    solver.basis_inverse = torch.linalg.inv(case.basis)

    def call(name, size, *arguments):
        assert name == "element_force"
        assert not any(tuple(value.shape) == (1, 12, 12) for value in arguments)
        arguments[-2].zero_()
        arguments[-1].fill_(1)

    solver.kernels = SimpleNamespace(call=call)
    original_empty = torch.empty

    def bounded_empty(shape, **kwargs):
        assert tuple(shape) != (1, 12, 12), "residual-only path allocated a discarded tangent"
        return original_empty(shape, **kwargs)

    monkeypatch.setattr(torch, "empty", bounded_empty)
    force, tangent, jac = solver.elements(position, tangent=False)
    assert tangent is None
    assert force.count_nonzero() == 0
    assert jac.tolist() == [1]
