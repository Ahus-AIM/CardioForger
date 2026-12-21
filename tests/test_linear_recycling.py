import pytest
import torch

from cardioforger.solvers.linear_recycling import RecycledInitialGuess


def test_recycling_solves_repeated_nonsymmetric_system_and_refreshes_changed_operator():
    matrix = torch.tensor([[4.0, 1, 0], [-2, 3, 1], [1, 0, 2]], dtype=torch.float64)
    free = torch.ones(3, dtype=torch.bool)
    recycle = RecycledInitialGuess(3)
    for rhs in torch.eye(3, dtype=matrix.dtype):
        solution = torch.linalg.solve(matrix, rhs)
        recycle.remember(solution, rhs, matrix @ solution - rhs)
    # The images must be recomputed after a matrix change, including nonsymmetry.
    matrix = matrix + torch.tensor([[1.0, 0, 2], [0, -0.5, 0], [-1, 1, 0]])
    rhs = torch.tensor([1.0, -2, 0.3], dtype=matrix.dtype)
    guess, residual = recycle.initial_guess(rhs, lambda x: matrix @ x, free)
    torch.testing.assert_close(guess, torch.linalg.solve(matrix, rhs), rtol=1e-12, atol=1e-12)
    assert residual.norm() < 1e-12


def test_dependent_and_nonfinite_history_cannot_worsen_residual():
    recycle = RecycledInitialGuess(4)
    rhs = torch.tensor([2.0, -1, 3], dtype=torch.float64)
    first = torch.tensor([1.0, 0, 0], dtype=rhs.dtype)
    for direction in (first, first * 2, first * 1e-40):
        recycle.remember(direction, rhs, rhs - direction)
    recycle.remember(rhs * float("nan"), rhs, rhs * float("nan"))
    guess, residual = recycle.initial_guess(rhs, lambda x: x, torch.ones(3, dtype=torch.bool))
    assert torch.isfinite(guess).all()
    assert residual.norm() <= rhs.norm()
    torch.testing.assert_close(guess, torch.tensor([2.0, 0, 0], dtype=rhs.dtype))


def test_fixed_components_and_shape_changes_are_respected():
    recycle = RecycledInitialGuess(2)
    rhs = torch.ones(3, dtype=torch.float64)
    recycle.remember(rhs, rhs, rhs * 0)
    free = torch.tensor([False, True, True])
    guess, residual = recycle.initial_guess(rhs * free, lambda x: x * free, free)
    assert guess[0] == 0
    torch.testing.assert_close(residual, rhs * 0)
    changed = torch.ones(4, dtype=rhs.dtype)
    guess, residual = recycle.initial_guess(changed, lambda x: x, torch.ones(4, dtype=torch.bool))
    assert not recycle.directions
    torch.testing.assert_close(guess, changed * 0)
    torch.testing.assert_close(residual, changed)
    recycle.remember(changed, changed, changed * 0)
    recycle.clear()
    assert not recycle.directions


def test_history_owns_storage_and_capacity_is_bounded():
    recycle = RecycledInitialGuess(1)
    rhs = torch.ones(3, dtype=torch.float64)
    solution = rhs.clone()
    recycle.remember(solution, rhs, rhs * 0)
    solution.zero_()
    torch.testing.assert_close(recycle.directions[0], rhs)
    recycle.remember(rhs * 2, rhs, rhs * 0)
    assert len(recycle.directions) == 1
    for invalid in (0, 9, 1.2, True):
        with pytest.raises(ValueError, match="capacity"):
            RecycledInitialGuess(invalid)
