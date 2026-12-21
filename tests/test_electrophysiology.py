"""Finite-element diffusion parity and real-case GPU smoke tests."""

import json
import os
from pathlib import Path

import numpy as np
import pytest
import torch
from scipy import sparse
from scipy.sparse.linalg import cg

from cardioforger.electrical.electrophysiology import Electrophysiology
from cardioforger.electrical.ep_prepare import read_petsc_matrix, read_petsc_vector


def test_petsc_native_binary_reader(tmp_path):
    matrix_path = tmp_path / "matrix"
    with matrix_path.open("wb") as stream:
        np.array([1211216, 2, 2, 4, 2, 2, 0, 1, 0, 1], dtype=">i4").tofile(stream)
        np.array([2.0, -1.0, -1.0, 3.0], dtype=">f8").tofile(stream)
    np.testing.assert_array_equal(read_petsc_matrix(matrix_path).toarray(), [[2, -1], [-1, 3]])
    vector_path = tmp_path / "vector"
    with vector_path.open("wb") as stream:
        np.array([1211214, 2], dtype=">i4").tofile(stream)
        np.array([1.0, 3.0], dtype=">f8").tofile(stream)
    np.testing.assert_array_equal(read_petsc_vector(vector_path), [1, 3])
    matrix_path.write_bytes(matrix_path.read_bytes()[:-1])
    with pytest.raises(ValueError, match="Truncated"):
        read_petsc_matrix(matrix_path)


@pytest.fixture
def tiny_case(tmp_path):
    if not torch.cuda.is_available():
        pytest.skip("Requires CUDA")
    count = 16
    mass = sparse.diags(
        [np.ones(count - 1), np.full(count, 4.0), np.ones(count - 1)], [-1, 0, 1]
    ).tocsr()
    stiffness = sparse.diags(
        [-np.ones(count - 1), np.full(count, 2.0), -np.ones(count - 1)], [-1, 0, 1]
    ).tocsr()
    sparse.save_npz(tmp_path / "mass.npz", mass)
    sparse.save_npz(tmp_path / "stiffness.npz", stiffness)
    np.save(tmp_path / "material.npy", np.zeros(count, dtype=np.int32))
    np.save(tmp_path / "points.npy", np.zeros((count, 3)))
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
    return tmp_path, mass, stiffness


def test_diffusion_matches_independent_scipy(tiny_case):
    path, mass, stiffness = tiny_case
    solver = Electrophysiology.from_prepared(path)
    voltage = np.linspace(-0.085, 0.025, mass.shape[0])
    scale = 140000 * 0.01 / 1e-5
    left = scale * mass + 0.5 * stiffness
    rhs = (scale * mass - 0.5 * stiffness) @ voltage
    expected, info = cg(left, rhs, x0=voltage, rtol=1e-12, atol=0)
    assert info == 0
    actual = solver.diffuse(torch.tensor(voltage, device="cuda:0"))
    np.testing.assert_allclose(actual.cpu().numpy(), expected, atol=2e-11, rtol=1e-10)
    assert float(solver.relative_residual) < 1e-10
    assert torch.all(solver.voltage == -0.085)
    with pytest.raises(ValueError, match="integer multiple"):
        solver.advance(1.5e-5)


@pytest.mark.parametrize("microseconds", (5, 10, 20, 40))
def test_explicit_diffusion_timestep_rebuilds_both_operators(tiny_case, microseconds):
    path, mass, stiffness = tiny_case
    fixtures = Path(os.environ.get("CARDIAC_TIMESTEP_FIXTURES", "/tmp/karlsruhe-ep-dt"))
    fixtures /= f"cells-{microseconds}us"
    if not fixtures.exists():
        pytest.skip("Requires timestep-specific pinned C++ fixture exports")
    stiffness = stiffness * 1e8  # Make changing dt materially affect this independent solve.
    sparse.save_npz(path / "stiffness.npz", stiffness)
    dt = float(f"{microseconds}e-6")
    solver = Electrophysiology.from_prepared(
        path, dt_seconds=dt, cell_fixtures=fixtures, clock_mode="endpoint"
    )
    voltage = np.linspace(-0.085, 0.025, mass.shape[0])
    scale = 140000 * 0.01 / dt
    expected = np.linalg.solve(
        (scale * mass + 0.5 * stiffness).toarray(),
        (scale * mass - 0.5 * stiffness) @ voltage,
    )
    actual = solver.diffuse(torch.tensor(voltage, device="cuda:0"))
    np.testing.assert_allclose(actual.cpu().numpy(), expected, atol=2e-11, rtol=1e-10)
    assert solver.metadata["dt_seconds"] == dt
    assert solver.metadata["prepared_dt_seconds"] == 1e-5
    assert solver.metadata["experimental_time_integration"]["clock_mode"] == "endpoint"


def test_full_feedback_matches_source_tensor_formula(tmp_path):
    """Independent NumPy transcription of upstream Prepare/AssembleMatrix."""
    from cardioforger.coupling.feedback import DeformationFeedback

    if not torch.cuda.is_available():
        pytest.skip("Requires CUDA")
    original = (
        np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]) * 0.001
    )
    angle = 0.4
    basis = np.array(
        [[np.cos(angle), -np.sin(angle), 0], [np.sin(angle), np.cos(angle), 0], [0, 0, 1.0]]
    )
    reference = original @ np.array([[0.9, 0.04, 0], [0, 0.85, 0.03], [0, 0, 0.95]]).T + np.array(
        [0.001, -0.002, 0.003]
    )
    current = reference @ np.array([[1.1, 0.03, 0], [0, 0.95, 0.02], [0, 0, 1.03]]).T
    mass = sparse.csr_matrix((np.ones((4, 4)) + np.eye(4)) / 120)
    sparse.save_npz(tmp_path / "mass.npz", mass)
    sparse.save_npz(tmp_path / "stiffness.npz", mass * 0.1)
    np.save(tmp_path / "material.npy", np.zeros(4, dtype=np.int32))
    np.save(tmp_path / "points.npy", original * 1000)
    np.save(tmp_path / "stimulation.npy", np.empty((0, 5)))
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
    np.save(tmp_path / "cells.npy", np.arange(4, dtype=np.int32)[None])
    np.save(tmp_path / "basis.npy", basis[None])
    np.save(tmp_path / "materials.npy", np.zeros(1, dtype=np.int32))
    conductivity = np.array([[0.28, 0.182, 0.098]])
    np.save(tmp_path / "conductivity.npy", conductivity)
    (tmp_path / "feedback.json").write_text("{}")
    ep = Electrophysiology.from_prepared(tmp_path)

    def gpu(a):
        return torch.as_tensor(a, dtype=torch.float64, device="cuda:0")

    feedback = DeformationFeedback(ep, tmp_path, gpu(reference))
    feedback.update(gpu(current))

    def gradients(points):
        edges = (points[1:] - points[:1]).T
        inv = np.linalg.inv(edges)
        return np.r_[-inv.sum(0)[None], inv], np.linalg.det(edges) / 6

    g0, _ = gradients(original)
    f0 = basis.T @ (reference.T @ g0) @ np.linalg.inv(basis).T
    q = f0 @ basis
    q[:, 0] /= np.linalg.norm(q[:, 0])
    q[:, 1] /= np.linalg.norm(q[:, 1])
    q[:, 1] -= np.dot(q[:, 0], q[:, 1]) * q[:, 0]
    q[:, 2] /= np.linalg.norm(q[:, 2])
    q[:, 2] -= np.dot(q[:, 0], q[:, 2]) * q[:, 0] + np.dot(q[:, 1], q[:, 2]) * q[:, 1]
    grad, volume = gradients(reference)
    f = q.T @ (current.T @ grad) @ np.linalg.inv(q).T
    moved = f @ q
    diffusion = sum(
        conductivity[0, k] * np.outer(moved[:, k], moved[:, k]) / np.linalg.norm(moved[:, k]) ** 2
        for k in range(3)
    )
    inv = np.linalg.inv(f)
    pullback = np.linalg.det(f) * inv @ diffusion @ inv.T
    expected = volume * grad @ pullback @ grad.T
    np.testing.assert_allclose(
        feedback.stiffness.cpu().numpy().reshape(4, 4), expected, rtol=2e-12, atol=1e-14
    )
    expected_mass = volume * (np.ones((4, 4)) + np.eye(4)) / 20
    np.testing.assert_allclose(
        feedback.mass.cpu().numpy().reshape(4, 4), expected_mass, rtol=2e-12, atol=1e-20
    )
    assert feedback.invalid_elements.item() == 0
    feedback.update(gpu(current))
    np.testing.assert_allclose(
        feedback.mass.cpu().numpy().reshape(4, 4), expected_mass, rtol=2e-12, atol=1e-20
    )
    inverted = current.copy()
    inverted[[1, 2]] = inverted[[2, 1]]
    feedback.update(gpu(inverted))
    assert feedback.invalid_elements.item() == 1


def test_native_inclusive_coupling_clock():
    """Counts independently reproduced with original acltTime.h and <= loop."""
    from types import MethodType

    solver = Electrophysiology.__new__(Electrophysiology)
    solver.dt_seconds = 1e-5
    solver.steps = solver.requested_steps = 0
    solver.voltage = None
    solver.relative_residual = torch.zeros((), dtype=torch.float64)

    def native_step(self):
        self.steps += 1
        self.time_seconds = (self.steps * 100000) * 1e-10

    solver.step = MethodType(native_step, solver)
    for endpoint, expected in ((0.001, 101), (0.002, 201), (0.003, 301)):
        solver.advance(0.001)
        assert solver.steps == expected
        assert solver.requested_steps == round(endpoint / 1e-5)
        assert solver.time_seconds == expected * 100000 * 1e-10
    solver.advance(0)
    assert solver.steps == 301


@pytest.mark.parametrize("microseconds", (5, 10, 20, 40))
def test_experimental_endpoint_clock_preserves_fork_origin(microseconds):
    solver = Electrophysiology.__new__(Electrophysiology)
    solver.dt_seconds = microseconds * 1e-6
    solver.steps = solver.requested_steps = 0
    solver.voltage = None
    solver.relative_residual = torch.tensor(0.0)
    solver.clock_mode = "endpoint"
    solver.time_origin_seconds = 0.00501
    solver.time_seconds = solver.time_origin_seconds
    stimulus_times = []

    def step():
        stimulus_times.append(solver.time_seconds)
        solver.steps += 1
        solver.time_seconds = solver.time_origin_seconds + solver.steps * solver.dt_seconds

    solver.step = step
    solver.advance(0.001)
    assert solver.steps == round(0.001 / solver.dt_seconds)
    assert stimulus_times[0] == 0.00501
    assert solver.time_seconds == pytest.approx(0.00601, abs=1e-15)
    solver.advance(0.001)
    assert solver.time_seconds == pytest.approx(0.00701, abs=1e-15)


def test_native_preparation_rejects_non_native_fixture_before_writing(tmp_path, monkeypatch):
    from types import SimpleNamespace

    import cardioforger.electrical.ep_prepare as ep_prepare

    monkeypatch.setattr(
        ep_prepare.CellData, "load", lambda *args: SimpleNamespace(metadata={"dt_seconds": 2e-5})
    )
    output = tmp_path / "prepared"
    with pytest.raises(ValueError, match="Native preparation requires 10us"):
        ep_prepare.prepare_electrophysiology(tmp_path / "case", tmp_path / "cells", output)
    assert not output.exists()


@pytest.mark.parametrize("offset", [0, 0.16, 0.165, 0.172])
def test_native_stimulus_boundaries(offset):
    """Golden booleans from compiled original acltTime + SetConditionStatus.

    Upstream uses double subtraction at the duration edge. Its nonzero-offset
    pulses end one native sample earlier due to roundoff; preserve that
    behavior when comparing the original solver, rather than adding tolerance.
    """
    from cardioforger.electrical.electrophysiology import source_stimulus_active

    ticks = round(offset * 1e10)
    actual = [
        source_stimulus_active(
            (ticks + step * 100000) * 1e-10, 0.8, 30000000 * 1e-10, ticks * 1e-10
        )
        for step in (-1, 0, 299, 300, 301)
    ]
    assert actual == [False, True, True, offset == 0, False]
