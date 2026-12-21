"""Fixed-budget, device-only Newton feasibility and residual backtracking.

This changes only the nonlinear search, not the Newmark equations, physical
history, material model or acceptance tolerance. Invalid geometries are masked
before a caller evaluates constitutive inverses/logarithms. Every ladder entry
still evaluates one safe residual; no host scalar or conditional GPU allocation
is needed. Full solver acceptance remains necessary.
"""

from dataclasses import dataclass

import torch


def deformation_jacobians(position, cells, gradient):
    """T4 det(F), with no inverse or material evaluation at the trial position."""
    corners = position[cells]
    edges = corners[:, 1:] - corners[:, :1]
    deformation = edges.transpose(1, 2) @ gradient[:, 1:]
    # Explicit determinant avoids factorization/error handling at singular trials.
    return (deformation[:, 0] * torch.linalg.cross(deformation[:, 1], deformation[:, 2])).sum(1)


def feasible_geometry(position, cells, gradient):
    jac = deformation_jacobians(position, cells, gradient)
    return torch.isfinite(position).all() & torch.isfinite(jac).all() & (jac > 0).all()


def feasible_seed(proposed, accepted, reference, cells, gradient, *, free, constrained):
    """Fallback on free accepted coordinates, preserving prescribed coordinates.

    Reference is the already prepared, valid material reference mesh and is used
    only for safe evaluation if neither initial guess is feasible. Invalid
    accepted history or two infeasible seeds makes ``usable`` false, so this
    reference fallback cannot certify a physical solution. Predictors are intact.
    """
    proposed_valid = feasible_geometry(proposed, cells, gradient)
    accepted_valid = feasible_geometry(accepted, cells, gradient)
    fallback_position = torch.where(free, accepted, constrained)
    fallback_valid = feasible_geometry(fallback_position, cells, gradient)
    fallback = ~proposed_valid & fallback_valid
    usable = accepted_valid & (proposed_valid | fallback_valid)
    safe = torch.where(
        proposed_valid, proposed, torch.where(fallback_valid, fallback_position, reference)
    )
    return safe, usable, fallback, accepted_valid


@dataclass(frozen=True)
class BacktrackingResult:
    position: torch.Tensor
    factor: torch.Tensor
    accepted: torch.Tensor
    feasible: torch.Tensor
    relative_residuals: torch.Tensor


def backtrack(position, direction, residual_norm, scale, geometry, evaluate, options):
    """Select the first feasible Armijo decrease, retaining position if none pass.

    ``evaluate`` returns the actual assembled residual vector. Use one fixed
    force scale across a ladder so increased loads cannot manufacture descent by
    changing the denominator. ``geometry`` is checked before ``evaluate``; an
    infeasible trial evaluates the original safe position instead. All entries
    execute, including after selection, and their cost must be reported.
    """
    selected = position.clone()
    accepted = torch.zeros((), dtype=torch.bool, device=position.device)
    chosen_factor = position.new_zeros(())
    feasibility, relative = [], []
    denominator = scale.clamp_min(1e-30)
    baseline = residual_norm / denominator
    for factor in options.backtracking_factors:
        candidate = position + factor * direction
        feasible = geometry(candidate)
        evaluated_candidate = feasible & ~accepted
        safe = torch.where(evaluated_candidate, candidate, position)
        norm = evaluate(safe).norm() / denominator
        decrease = norm <= (1 - options.sufficient_decrease * factor) * baseline
        take = ~accepted & feasible & torch.isfinite(norm) & decrease
        selected = torch.where(take, candidate, selected)
        chosen_factor = torch.where(take, factor, chosen_factor)
        accepted = accepted | take
        feasibility.append(feasible)
        # Mask fallback evaluations: they do not measure the infeasible trial.
        relative.append(torch.where(evaluated_candidate, norm, float("inf")))
    return BacktrackingResult(
        selected, chosen_factor, accepted, torch.stack(feasibility), torch.stack(relative)
    )
