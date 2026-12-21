"""POD representation error is distinct from the certified full linear solution."""

import pytest
import torch

from cardioforger.solvers.reduced_order import PODInitialGuess


def trained():
    return PODInitialGuess.fit(
        torch.tensor([[1.0, 0, 0], [0, 2, 0], [1, 1, 0]], dtype=torch.float64),
        2,
        training_ids=["train-a", "train-b", "train-c"],
    )


def test_held_out_error_cannot_be_reported_on_training_samples():
    pod = trained()
    held_out = torch.tensor([[1.0, 3, 0], [0, 0, 2]], dtype=torch.float64)
    errors = pod.projection_errors(held_out, sample_ids=["held-a", "held-b"])
    assert errors["relative_l2"][0] < 1e-14
    assert errors["relative_l2"][1] == pytest.approx(1)
    with pytest.raises(ValueError, match="overlap"):
        pod.projection_errors(held_out[:1], sample_ids=["train-a"])


def test_current_nonsymmetric_operator_and_full_correction_cover_unseen_direction():
    pod = trained()
    rhs = torch.tensor([1.0, -2, 3], dtype=torch.float64)
    free = torch.ones(3, dtype=torch.bool)
    for matrix in (
        torch.tensor([[4.0, 2, -1], [-1, 3, 0], [2, 1, 5]], dtype=rhs.dtype),
        torch.tensor([[2.0, -1, 0], [3, 7, 1], [-1, 4, 3]], dtype=rhs.dtype),
    ):
        initial, remaining = pod.initial_guess(rhs, lambda x, matrix=matrix: matrix @ x, free)
        assert remaining.norm() <= rhs.norm()
        torch.testing.assert_close(remaining, rhs - matrix @ initial)
        result = pod.solve(
            rhs,
            lambda x, matrix=matrix: matrix @ x,
            free,
            lambda b, matrix=matrix: torch.linalg.solve(matrix, b),
        )
        torch.testing.assert_close(result, torch.linalg.solve(matrix, rhs))
        assert pod.last_relative_residual < 1e-14


def test_bad_full_correction_exposes_uncertified_residual_without_host_decision():
    pod = trained()
    matrix = torch.diag(torch.tensor([2.0, 3, 4], dtype=torch.float64))
    rhs = torch.ones(3, dtype=matrix.dtype)
    result = pod.solve(rhs, lambda x: matrix @ x, torch.ones(3, dtype=torch.bool), torch.zeros_like)
    assert pod.last_relative_residual > 0.5
    assert (rhs - matrix @ result).norm() > 0.5


def test_constraints_and_degenerate_training_are_explicit():
    pod = trained()
    rhs = torch.tensor([0.0, 2, 3], dtype=torch.float64)
    guess, residual = pod.initial_guess(rhs, lambda x: x, torch.tensor([False, True, True]))
    assert guess[0] == 0
    assert residual.norm() <= rhs.norm()
    with pytest.raises(ValueError, match="nonzero"):
        PODInitialGuess.fit(torch.zeros(2, 3), 1, training_ids=["a", "b"])
    with pytest.raises(ValueError, match="unique"):
        PODInitialGuess.fit(torch.ones(2, 3), 1, training_ids=["a", "a"])


def test_basis_roundtrip_preserves_training_provenance(tmp_path):
    pod = trained()
    path = tmp_path / "basis.pt"
    pod.save(path)
    restored = PODInitialGuess.load(path, device="cpu")
    torch.testing.assert_close(restored.basis, pod.basis, rtol=0, atol=0)
    assert restored.metadata["training_ids"] == pod.metadata["training_ids"]
    assert len(restored.metadata["basis_sha256"]) == 64
    assert not path.with_suffix(".pt.partial").exists()


def test_mechanics_pod_dispatch_uses_full_operator_and_forwards_tolerance():
    from types import MethodType, SimpleNamespace

    from cardioforger.mechanics.fem import Mechanics
    from cardioforger.solvers.linear_options import LinearSolveOptions

    matrix = torch.tensor([[4.0, 1, -2], [-1, 3, 2], [2, -1, 5]], dtype=torch.float64)
    extra = torch.diag(torch.tensor([1.0, 2, 3], dtype=matrix.dtype))
    rhs = torch.tensor([1.0, -3, 2], dtype=matrix.dtype)
    calls = []

    def full_solve(matrix, remaining, operator, *, relative_tolerance):
        calls.append(relative_tolerance)
        return torch.linalg.solve(matrix + extra, remaining)

    solver = SimpleNamespace(
        linear_solve_options=LinearSolveOptions(),
        pod_predictor=trained(),
        free=torch.ones_like(rhs, dtype=torch.bool),
        apply=lambda matrix, value: matrix @ value,
        _linear_solve_impl=full_solve,
    )
    solver._linear_solve_entry = MethodType(Mechanics._linear_solve_entry, solver)
    tolerance = torch.tensor(2e-7, dtype=rhs.dtype, device=rhs.device)
    result = Mechanics.linear_solve(
        solver, matrix, rhs, lambda x: extra @ x, relative_tolerance=tolerance
    )
    torch.testing.assert_close(result, torch.linalg.solve(matrix + extra, rhs))
    assert len(calls) == 1 and calls[0] is tolerance
    assert solver.last_linear_relative_residual < 1e-14


def test_pod_predictor_replays_on_cuda_without_host_decisions():
    if not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    device = torch.device("cuda")
    pod = trained().to(device=device)
    matrix = torch.tensor(
        [[4.0, 1, -2], [-1, 3, 2], [2, -1, 5]], device=device, dtype=torch.float64
    )
    rhs = torch.tensor([1.0, -3, 2], device=device, dtype=matrix.dtype)
    free = torch.ones_like(rhs, dtype=torch.bool)

    def solve():
        return pod.solve(
            rhs,
            lambda x: matrix @ x,
            free,
            lambda b: torch.linalg.solve_ex(matrix, b, check_errors=False).result,
        )

    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(3):
            solve()
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        result = solve()
    for value in (2.0, 5.0):
        matrix[0, 0] = value
        rhs[1] = -value
        graph.replay()
        torch.testing.assert_close(result, torch.linalg.solve(matrix, rhs))
        assert pod.last_relative_residual < 1e-12


def test_external_scaled_basis_reports_the_orthonormal_span_error():
    pod = PODInitialGuess(torch.tensor([[2.0, 0], [1.0, 3]], dtype=torch.float64), {})
    error = pod.projection_errors(
        torch.tensor([[1.0, 0], [2.0, -1]], dtype=torch.float64), sample_ids=["a", "b"]
    )
    assert max(error["relative_l2"]) < 1e-14
    one = PODInitialGuess(torch.tensor([[2.0, 0]], dtype=torch.float64), {})
    error = one.projection_errors(torch.tensor([[1.0, 0]], dtype=torch.float64), sample_ids=["a"])
    assert error["relative_l2"] == [0.0]
    for basis in ([[0.0, 0]], [[1.0, 0], [2.0, 0]], [[1.0], [2.0]]):
        with pytest.raises(ValueError, match="zero or dependent"):
            PODInitialGuess(torch.tensor(basis, dtype=torch.float64), {})
