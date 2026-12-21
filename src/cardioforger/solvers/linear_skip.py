"""Device-only nonlinear convergence guard for optional zero-RHS solves."""

import torch


def converged_linear_rhs(residual, force, external, *, relative_tolerance=1e-8):
    """Default is tenfold stricter than original final mechanics acceptance."""
    scale = torch.maximum(force.norm(), external.norm()).clamp_min(1e-30)
    converged = residual.norm() <= relative_tolerance * scale
    return torch.where(converged, torch.zeros_like(residual), -residual), converged
