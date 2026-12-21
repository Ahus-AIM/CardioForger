"""FP32 diffusion policy: live operators, guess, audit cadence/honesty, output buffers."""

from contextlib import contextmanager

import numpy as np
import pytest
import torch
from scipy import sparse

from cardioforger.electrical.ep_linear_fp32 import (
    AUDIT_INTERVAL,
    FP32_RECURSIVE_RTOL,
    FP32_TRUE_RTOL,
    INITIAL_GUESS_ORDER,
    AuditedFloat32DiffusionSolve,
    _sources,
)


class SmallEP:
    def __init__(self, count=73):
        import cupy as cp
        from cupyx.scipy import sparse as cs

        self.cp = cp
        self.device = torch.device("cuda:0")
        self.count = count
        self.cg_iterations = 32
        self.rtol = 1e-12
        self.voltage = torch.linspace(-0.085, 0.03, count, device=self.device, dtype=torch.float64)
        lap = sparse.diags(
            [-np.ones(count - 1), np.r_[1, np.full(count - 2, 2), 1], -np.ones(count - 1)],
            [-1, 0, 1],
        ).tocsr()
        self.a = (sparse.eye(count) + 0.05 * lap).tocsr()
        self.b = (sparse.eye(count) - 0.05 * lap).tocsr()
        self.left = cs.csr_matrix(self.a)
        self.right = cs.csr_matrix(self.b)
        self.inverse_diagonal = torch.tensor(1 / self.a.diagonal(), device=self.device)

    @contextmanager
    def _stream(self):
        with (
            self.cp.cuda.Device(0),
            self.cp.cuda.ExternalStream(torch.cuda.current_stream(self.device).cuda_stream),
        ):
            yield


def every_solve_audit(solver):
    """Audit-visibility tests check each solve, not the production cadence."""
    solver.audit_every = 1
    return solver


def test_explicit_limits_and_consistent_float_kernel_abi():
    assert FP32_RECURSIVE_RTOL == 1e-7 and FP32_TRUE_RTOL == 1e-6
    assert AUDIT_INTERVAL == 10 and INITIAL_GUESS_ORDER == 2
    csr, vec = _sources()
    assert "const float* values" in csr and "const double*" not in csr
    assert "0x1p-126f" in vec and "0x1p-1022" not in vec
    for kwargs in [{"audit_rtol": 0}, {"recursive_rtol": float("nan")}, {"audit_rtol": 1}]:
        with pytest.raises(ValueError):
            AuditedFloat32DiffusionSolve(None, **kwargs)


@pytest.mark.skipif(
    not torch.cuda.is_available(), reason="Experimental adaptive diffusion requires CUDA"
)
def test_original_true_residual_audit_live_operator_and_alternating_output():
    ep = SmallEP()
    original_rtol = ep.rtol
    solver = AuditedFloat32DiffusionSolve(ep)
    first, residual, iterations = solver.solve(ep.voltage)
    held = first.clone()
    rhs = ep.b @ ep.voltage.cpu().numpy()
    expected = np.linalg.solve(ep.a.toarray(), rhs)
    np.testing.assert_allclose(first.cpu(), expected, rtol=0, atol=1e-7)
    true = np.linalg.norm(rhs - ep.a @ first.cpu().numpy()) / np.linalg.norm(rhs)
    assert float(residual) == pytest.approx(true, abs=1e-14)
    assert bool(solver.audit_failed) == (true > FP32_TRUE_RTOL)
    assert bool(solver.original_limit_failed) == (true > original_rtol)
    assert ep.rtol == original_rtol
    assert 0 <= int(iterations) <= 32
    # Raw CUDA/CuPy mutation does not increment a Torch version; every-solve
    # conversion must still observe changed live operators.
    with ep._stream():
        ep.left.data *= 1.1
    actual, _, _ = solver.solve(ep.voltage)
    np.testing.assert_allclose(actual.cpu(), expected / 1.1, rtol=0, atol=1e-7)
    # The previous output survives one further solve; the next one reuses its buffer.
    torch.testing.assert_close(first, held, rtol=0, atol=0)
    assert actual.data_ptr() != first.data_ptr()
    third, _, _ = solver.solve(ep.voltage)
    assert third.data_ptr() == first.data_ptr()
    # Never the caller's previous voltage, even where the parity would select it.
    fourth, _, _ = solver.solve(ep.voltage, previous=actual)
    assert fourth.data_ptr() != actual.data_ptr()


@pytest.mark.skipif(
    not torch.cuda.is_available(), reason="Experimental audit visibility requires CUDA"
)
def test_zero_rhs_and_nonfinite_audit_visibility():
    ep = SmallEP(17)
    solver = every_solve_audit(AuditedFloat32DiffusionSolve(ep))
    output, residual, iterations = solver.solve(torch.zeros_like(ep.voltage))
    assert torch.equal(output, torch.zeros_like(output))
    assert float(residual) == 0 and int(iterations) == 0
    assert not bool(solver.audit_failed)
    bad = ep.voltage.clone()
    bad[3] = float("nan")
    _, residual, _ = solver.solve(bad)
    assert not bool(torch.isfinite(residual))
    assert bool(solver.audit_failed) and int(solver.audit_failures) == 1


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Tiny RHS audit requires CUDA")
def test_underflow_range_fails_closed_without_rejecting_exact_zero_rhs():
    ep = SmallEP(17)
    solver = every_solve_audit(AuditedFloat32DiffusionSolve(ep))
    for magnitude in (1e-50, 1e-200, 1e-310):
        _, residual, _ = solver.solve(torch.full_like(ep.voltage, magnitude))
        assert bool(solver.audit_failed)
        if magnitude < 1e-160:
            assert bool(solver.unsupported_rhs_range)
            assert float(residual) == float("inf")
        else:
            assert not bool(solver.unsupported_rhs_range)
            assert float(residual) > 0.99
    _, residual, _ = solver.solve(torch.zeros_like(ep.voltage))
    assert float(residual) == 0 and not bool(solver.audit_failed)
    assert not bool(solver.unsupported_rhs_range)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Adaptive cap/stream checks require CUDA")
def test_cap_visibility_inverse_refresh_and_nondefault_stream():
    ep = SmallEP(73)
    ep.cg_iterations = 1
    solver = AuditedFloat32DiffusionSolve(ep)
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        torch.manual_seed(10)
        value = torch.randn_like(ep.voltage)
        ep.inverse_diagonal.mul_(0.8)
        output, residual, iterations = solver.solve(value)
    torch.cuda.current_stream().wait_stream(stream)
    assert int(iterations) == 1 and float(residual) > FP32_TRUE_RTOL
    assert bool(solver.audit_failed)
    assert torch.equal(solver.float_operators.inverse_diagonal, ep.inverse_diagonal.float())
    rhs = ep.b @ value.cpu().numpy()
    independent = np.linalg.norm(rhs - ep.a @ output.cpu().numpy()) / np.linalg.norm(rhs)
    assert float(residual) == pytest.approx(independent, abs=1e-14)


def tracked(ep):
    from types import MethodType

    from cardioforger.electrical.electrophysiology import Electrophysiology

    ep.operator_revision = 0
    ep.mark_operators_changed = MethodType(Electrophysiology.mark_operators_changed, ep)
    return ep


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Revision parity requires CUDA")
def test_revision_cache_bitwise_parity_feedback_rollback_and_fallback():
    from cardioforger.coupling.coupled import CoupledHeart, _StepSnapshot

    ep = tracked(SmallEP())
    cached = AuditedFloat32DiffusionSolve(ep, refresh_policy="operator_revision")
    control = AuditedFloat32DiffusionSolve(ep, refresh_policy="every_solve")

    def compare():
        actual = [x.clone() for x in cached.solve(ep.voltage)]
        expected = control.solve(ep.voltage)
        for a, b in zip(actual, expected, strict=True):
            torch.testing.assert_close(a, b, rtol=0, atol=0)
        return actual

    original = compare()[0]
    compare()
    assert cached.refresh_count == 1 and control.refresh_count == 2
    heart = object.__new__(CoupledHeart)
    heart.electrical = ep
    heart.feedback = None
    snapshot = _StepSnapshot()
    heart._capture_electrical(snapshot)
    with ep._stream():
        ep.left.data *= 1.1
    ep.inverse_diagonal.mul_(0.9)
    ep.mark_operators_changed()
    compare()
    assert cached.refresh_count == 2
    revision = ep.operator_revision
    snapshot.restore()
    assert ep.operator_revision == revision + 1
    for solver in (cached, control):
        # Start from the reaction voltage again, as the first solve did.
        solver.inner.increment.zero_()
        solver.inner.previous_increment.zero_()
    restored = compare()[0]
    torch.testing.assert_close(restored, original, rtol=0, atol=0)
    assert cached.refresh_count == 3
    cached.invalidate_operator_cache()
    compare()
    assert cached.refresh_count == 4
    # A revisionless owner explicitly falls back to every-solve refresh.
    owner = SmallEP()
    untracked = AuditedFloat32DiffusionSolve(owner, refresh_policy="operator_revision")
    untracked.solve(owner.voltage)
    untracked.solve(owner.voltage)
    assert untracked.effective_refresh_policy == "every_solve" and untracked.refresh_count == 2


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Runtime selector requires CUDA")
def test_tissue_selector_rebuilds_changed_storage_and_refresh_policy():
    from cardioforger.electrical.electrophysiology import Electrophysiology

    original = SmallEP()
    ep = object.__new__(Electrophysiology)
    ep.__dict__.update(original.__dict__)
    ep.operator_revision = 0
    ep.diffusion_solver = "conditional_fp32_audited"
    ep.diffusion_refresh = "operator_revision"
    ep._conditional_diffusion = None
    ep.diffuse(ep.voltage)
    graph = ep._conditional_diffusion
    assert isinstance(graph, AuditedFloat32DiffusionSolve)
    ep.diffuse(ep.voltage)
    assert graph.refresh_count == 1
    with ep._stream():
        ep.left = ep.left.copy()
    ep.diffuse(ep.voltage)
    assert ep._conditional_diffusion is not graph
    graph = ep._conditional_diffusion
    ep.diffusion_refresh = "every_solve"
    ep.diffuse(ep.voltage)
    assert ep._conditional_diffusion is not graph
    assert ep.rtol == original.rtol


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Cable selector requires CUDA")
def test_cable_selector_revision_forwarding_and_strict_reference_switch():
    from cardioforger.electrical.purkinje import PurkinjeNetwork

    source = SmallEP()
    cable = object.__new__(PurkinjeNetwork)
    cable.device = source.device
    cable.count = source.count
    cable.cg_iterations = 32
    cable.rtol = 1e-12
    cable.voltage = source.voltage
    cable.inverse_diagonal = source.inverse_diagonal
    cable.left = cable._csr(source.a)
    cable.right = cable._csr(source.b)
    cable.diffusion_solver = "conditional_fp32_audited"
    cable.diffusion_refresh = "operator_revision"
    cable.operator_revision = 0
    cable._conditional_diffusion = None
    actual = cable._diffuse(cable.voltage).clone()
    adapter = cable._conditional_diffusion
    assert isinstance(adapter.graph, AuditedFloat32DiffusionSolve)
    cable._diffuse(cable.voltage)
    assert adapter.graph.refresh_count == 1
    cable.inverse_diagonal.mul_(0.8)
    cable.mark_operators_changed()
    cable._diffuse(cable.voltage)
    assert adapter.graph.refresh_count == 2
    cable.diffusion_solver = "conditional_fused_scalar"
    strict = cable._diffuse(cable.voltage)
    assert not isinstance(cable._conditional_diffusion.graph, AuditedFloat32DiffusionSolve)
    assert cable.rtol == 1e-12
    torch.testing.assert_close(actual, strict, rtol=0, atol=1e-7)


def test_per_instance_fp32_policy_changes_solver_signature(monkeypatch):
    from types import SimpleNamespace

    from cardioforger.electrical.ep_linear_fused import FusedScalarDiffusionSolve

    monkeypatch.setattr(
        FusedScalarDiffusionSolve, "signature", staticmethod(lambda owner: ("abi",))
    )
    legacy = SimpleNamespace()
    configured = SimpleNamespace(
        numerical_policy={
            "groups": {"electrical": {"fp32_recursive_relative": 2e-7, "fp32_true_relative": 3e-6}}
        }
    )
    baseline = AuditedFloat32DiffusionSolve.signature(legacy)
    changed = AuditedFloat32DiffusionSolve.signature(configured)
    assert baseline[-3:-1] == (FP32_RECURSIVE_RTOL, FP32_TRUE_RTOL)
    assert changed[-3:-1] == (2e-7, 3e-6)
    assert AuditedFloat32DiffusionSolve.signature(legacy) == baseline


def test_per_instance_fp32_policy_validation_precedes_cuda_allocation():
    from types import SimpleNamespace

    owner = SimpleNamespace(
        numerical_policy={"groups": {"electrical": {"fp32_recursive_relative": 0}}}
    )
    with pytest.raises(ValueError, match="strictly between"):
        AuditedFloat32DiffusionSolve(owner)


def _reference_solves(ep, reactions, order):
    """Independent eager FP32 Jacobi PCG with the same guess, cap and stopping rule."""
    left, right = (
        torch.tensor(m.toarray(), dtype=torch.float32, device=ep.device) for m in (ep.a, ep.b)
    )
    inverse = ep.inverse_diagonal.float()
    increment = torch.zeros(ep.count, dtype=torch.float32, device=ep.device)
    previous = torch.zeros_like(increment)
    results = []
    for reaction in reactions:
        r32 = reaction.float()
        rhs = right @ r32
        x = r32.clone()
        if order:
            x = r32 + increment
            if order == 2:
                x = (x + increment) - previous
        residual = rhs - left @ x
        z = residual * inverse
        direction, rz = z.clone(), torch.dot(residual, z)
        threshold = torch.dot(rhs, rhs) * FP32_RECURSIVE_RTOL**2
        iterations = 0
        while iterations < ep.cg_iterations and torch.dot(residual, residual) > threshold:
            product = left @ direction
            alpha = rz / torch.dot(direction, product)
            x += alpha * direction
            residual -= alpha * product
            z = residual * inverse
            next_rz = torch.dot(residual, z)
            direction = z + (next_rz / rz) * direction
            rz = next_rz
            iterations += 1
        previous, increment = increment, x - r32
        results.append((x.double(), iterations))
    return results


def _sequence(ep, steps=12):
    nodes = torch.arange(ep.count, device=ep.device, dtype=torch.float64)
    return [ep.voltage + 1e-3 * torch.sin(0.1 * nodes + 0.05 * k) for k in range(steps)]


@pytest.mark.skipif(not torch.cuda.is_available(), reason="FP32 PCG requires CUDA")
@pytest.mark.parametrize("order", (0, INITIAL_GUESS_ORDER))
def test_fused_start_and_guess_match_independent_eager_pcg(order):
    ep = SmallEP(301)
    solver = AuditedFloat32DiffusionSolve(ep)
    solver.inner.guess_order = order
    reactions = _sequence(ep)
    expected = _reference_solves(ep, reactions, order)
    for reaction, (reference, reference_iterations) in zip(reactions, expected, strict=True):
        voltage, _, iterations = solver.solve(reaction)
        # Partial-sum blocking of the fused start differs: roundoff, not a new tolerance.
        torch.testing.assert_close(voltage, reference, rtol=0, atol=1e-6)
        assert abs(int(iterations) - reference_iterations) <= 1
    assert int(solver.audit_failures) == 0


@pytest.mark.skipif(not torch.cuda.is_available(), reason="FP32 PCG requires CUDA")
def test_extrapolated_guess_saves_iterations_and_recovers_from_nonfinite_history():
    totals = {}
    for order in (0, INITIAL_GUESS_ORDER):
        ep = SmallEP(301)
        solver = AuditedFloat32DiffusionSolve(ep)
        solver.inner.guess_order = order
        totals[order] = sum(int(solver.solve(r)[2]) for r in _sequence(ep))
    assert totals[INITIAL_GUESS_ORDER] < totals[0]
    # Increments of a failed (rolled-back) attempt must not poison later solves.
    ep = SmallEP(301)
    solver = AuditedFloat32DiffusionSolve(ep)
    solver.inner.increment.fill_(float("nan"))
    solver.inner.previous_increment.fill_(float("inf"))
    voltage, residual, _ = solver.solve(ep.voltage)
    assert bool(torch.isfinite(voltage).all()) and float(residual) < FP32_TRUE_RTOL


@pytest.mark.skipif(not torch.cuda.is_available(), reason="FP32 audit cadence requires CUDA")
def test_audit_cadence_reports_the_latest_audited_residual():
    ep = SmallEP(73)
    ep.cg_iterations = 1
    solver = AuditedFloat32DiffusionSolve(ep)
    # One iteration from the reaction voltage fails every audit (the extrapolated guess
    # would converge within this sequence).
    solver.inner.guess_order = 0
    residuals = [float(solver.solve(r)[1]) for r in _sequence(ep, 2 * AUDIT_INTERVAL + 1)]
    assert int(solver.audit_failures) == 3  # Solves 0, 10 and 20.
    assert solver.replay_count == 2 * AUDIT_INTERVAL + 1
    for k, value in enumerate(residuals):
        audited = k - k % AUDIT_INTERVAL
        assert value == residuals[audited] and value > FP32_TRUE_RTOL


@pytest.mark.skipif(not torch.cuda.is_available(), reason="FP32 PCG requires CUDA")
def test_fused_start_requires_one_shared_csr_topology():
    from cupyx.scipy import sparse as cs

    ep = SmallEP(17)
    ep.b = sparse.eye(ep.count, format="csr")
    ep.right = cs.csr_matrix(ep.b)
    with pytest.raises(ValueError, match="shared CSR topology"):
        AuditedFloat32DiffusionSolve(ep)
