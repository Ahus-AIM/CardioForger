"""Neo-Hookean source parity mode and explicitly selected conservative alternative."""

import json

import numpy as np
import pytest
import torch

from cardioforger.core.case import load_case
from cardioforger.mechanics.kernels import Kernels


def raw_element(mode, basis_mode="orthonormal"):
    if not torch.cuda.is_available():
        pytest.skip("Requires CUDA")
    device = "cuda:0"
    nodes = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.15, 0.9, 0.0], [0.1, 0.05, 1.1]])
    edges = (nodes[1:] - nodes[:1]).T
    inv = np.linalg.inv(edges)
    gradient = np.r_[-inv.sum(0)[None], inv]
    angle = 0.41
    basis = np.array(
        [[np.cos(angle), -np.sin(angle), 0], [np.sin(angle), np.cos(angle), 0], [0, 0, 1.0]]
    )
    if basis_mode == "scaled":
        basis = basis @ np.diag([1.0, 0.78, 0.91])
    elif basis_mode == "sheared":
        basis = basis @ np.array([[1.0, 0.15, 0.05], [0.0, 0.78, 0.07], [0.0, 0.0, 0.91]])
    affine = np.array([[1.4, 0.35, -0.12], [0.1, 0.72, 0.22], [0.05, -0.08, 1.18]])
    position = nodes @ affine.T + [0.2, -0.3, 0.1]
    params = np.array(
        [[0.0, 1e6, 650e3, 0, 0, 0, 0, 0, 0, 1082, 34, 0 if mode == "upstream" else -1 / 3]]
    )

    def gpu(a):
        return torch.as_tensor(a, dtype=torch.float64, device=device)

    x = gpu(position)
    cells = torch.arange(4, device=device, dtype=torch.int64)[None]
    g, b, bi, volume, p = [
        gpu(a)
        for a in (
            gradient[None],
            basis[None],
            np.linalg.inv(basis)[None],
            np.array([np.linalg.det(edges) / 6]),
            params,
        )
    ]
    zero = torch.zeros(1, dtype=torch.float64, device=device)
    kernels = Kernels()

    def evaluate(current):
        force = torch.empty((1, 12), dtype=torch.float64, device=device)
        tangent = torch.empty((1, 12, 12), dtype=torch.float64, device=device)
        jacobian = torch.empty(1, dtype=torch.float64, device=device)
        kernels.call(
            "element", 1, current, cells, g, b, bi, volume, p, zero, zero, force, tangent, jacobian
        )
        return force[0], tangent[0], jacobian[0]

    return position, gradient, basis, np.linalg.det(edges) / 6, x, evaluate


@pytest.mark.parametrize("mode", ["upstream", "energy"])
@pytest.mark.parametrize("basis_mode", ["orthonormal", "scaled", "sheared"])
def test_raw_neo_hooke_tangent_derivative_and_asymmetry(mode, basis_mode):
    _, _, _, _, x, evaluate = raw_element(mode, basis_mode)
    force, tangent, jacobian = evaluate(x)
    perturbation = torch.tensor(
        [[0.1, -0.2, 0.3], [0.4, 0.1, -0.3], [-0.2, 0.3, 0.2], [0.2, -0.1, 0.1]],
        dtype=torch.float64,
        device=x.device,
    )
    eps = 1e-6
    plus, _, _ = evaluate(x + eps * perturbation)
    minus, _, _ = evaluate(x - eps * perturbation)
    finite_difference = (plus - minus) / (2 * eps)
    derivative = tangent @ perturbation.flatten()
    torch.testing.assert_close(derivative, finite_difference, rtol=3e-8, atol=0.002)
    assert bool(torch.isfinite(force).all()) and float(jacobian) > 0
    asymmetry = float(
        torch.linalg.matrix_norm(tangent - tangent.T) / torch.linalg.matrix_norm(tangent)
    )
    print(f"{mode}/{basis_mode} relative Frobenius tangent asymmetry: {asymmetry:.12g}")
    assert asymmetry > 0.01 if mode == "upstream" else asymmetry < 2e-14


@pytest.mark.parametrize("basis_mode", ["orthonormal", "scaled", "sheared"])
def test_energy_mode_matches_independent_energy_gradient_and_hessian(basis_mode):
    position, gradient, basis, volume, x, evaluate = raw_element("energy", basis_mode)
    force, tangent, _ = evaluate(x)
    coordinates = torch.tensor(position, dtype=torch.float64, requires_grad=True)
    grad, q = [torch.tensor(a, dtype=torch.float64) for a in (gradient, basis)]

    def energy(current):
        global_f = current.T @ grad
        local_f = q.T @ global_f @ torch.linalg.inv(q).T
        determinant = torch.linalg.det(local_f)
        trace = (local_f * local_f).sum()
        return volume * (
            1e6 / 2 * (determinant ** (-2 / 3) * trace - 3) + 650e3 / 2 * (determinant - 1) ** 2
        )

    expected_force = torch.autograd.functional.jacobian(energy, coordinates).flatten()
    expected_tangent = torch.autograd.functional.hessian(energy, coordinates).reshape(12, 12)
    torch.testing.assert_close(force.cpu(), expected_force, rtol=2e-12, atol=1e-8)
    torch.testing.assert_close(tangent.cpu(), expected_tangent, rtol=2e-12, atol=1e-8)


def test_case_always_loads_current_energy_law(tmp_path):
    np.savez(
        tmp_path / "case.npz",
        nodes=np.zeros((4, 3)),
        cells=np.arange(4)[None],
        gradient=np.zeros((1, 4, 3)),
        volume=np.ones(1),
        basis=np.eye(3)[None],
        parameters=np.zeros((1, 12)),
        fixed=np.zeros((4, 3), dtype=bool),
        triangles=np.empty((0, 3), dtype=np.int64),
        surface_ids=np.empty(0, dtype=np.int64),
    )
    (tmp_path / "case.json").write_text(json.dumps({"neo_hooke_isochoric_exponent": 0}))
    default = load_case(tmp_path, device="cpu")
    assert default.metadata["constitutive_mode"] == "energy"
    assert default.parameters[0, 11] == -1 / 3
