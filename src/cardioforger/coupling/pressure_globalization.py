"""Optional bounded, device-resident globalization of four-pressure Broyden.

One full mechanical/circulation trial is evaluated per outer iteration. A
rejection keeps the previous trial and shrinks the next increment. This changes
only the nonlinear solution algorithm, never accepted integration histories.
"""

import math
from dataclasses import asdict, dataclass, replace
from numbers import Real

import torch

PRESSURE_GLOBALIZATION_LABELS = (
    "accepted_corrections",
    "rejected_trials",
    "invalid_systems",
    "rejected_jacobian_updates",
    "bounded_increments",
    "maximum_condition_bound",
    "rebuild_requested",
)


@dataclass(frozen=True)
class PressureGlobalizationOptions:
    enabled: bool = False
    max_increment_mmhg: float = 10.0
    max_condition: float = 1e6
    shrink_factor: float = 0.5
    sufficient_decrease: float = 1e-4

    def __post_init__(self):
        if not isinstance(self.enabled, bool):
            raise ValueError("Pressure globalization enabled must be Boolean")
        for name, value in asdict(self).items():
            if name == "enabled":
                continue
            if (
                isinstance(value, bool)
                or not isinstance(value, Real)
                or not math.isfinite(value)
                or value <= 0
            ):
                raise ValueError(f"Pressure globalization {name} must be finite and positive")
            object.__setattr__(self, name, float(value))
        if self.max_condition < 4:
            raise ValueError("A four-pressure Frobenius condition bound is at least four")
        if self.shrink_factor >= 1 or self.sufficient_decrease >= 1:
            raise ValueError("Pressure shrink_factor and sufficient_decrease must be below one")


@dataclass
class PressureSolveResult:
    pressure: torch.Tensor
    mechanical: object
    circulation: torch.Tensor
    residual: torch.Tensor
    mechanical_diagnostics: torch.Tensor
    jacobian: torch.Tensor
    residual_history: torch.Tensor
    diagnostics: torch.Tensor


def _factor(matrix, rhs, maximum_condition):
    """One asynchronous 4x4 factorization supplies a direction and inverse.

    The Frobenius product bounds the spectral condition number. solve_ex's info
    remains on the device; SVD and host scalar condition checks are unnecessary.
    """
    finite = torch.isfinite(matrix).all() & torch.isfinite(rhs).all()
    safe_matrix = torch.where(torch.isfinite(matrix), matrix, 0)
    identity = torch.eye(4, dtype=matrix.dtype, device=matrix.device)
    right = torch.cat((-torch.nan_to_num(rhs)[:, None], identity), dim=1)
    solution, info = torch.linalg.solve_ex(safe_matrix, right, check_errors=False)[:2]
    inverse = solution[:, 1:]
    condition = safe_matrix.norm() * inverse.norm()
    valid = (
        finite
        & (info == 0)
        & torch.isfinite(solution).all()
        & torch.isfinite(condition)
        & (condition <= maximum_condition)
    )
    direction = torch.where(valid, solution[:, 0], 0)
    condition = torch.where(torch.isfinite(condition), condition, float("inf"))
    return direction, valid, condition


def _trial_valid(trial, mechanical_tolerance):
    mechanical, circulation, residual, diagnostics = trial
    finite = torch.isfinite(circulation).all() & torch.isfinite(residual).all()
    finite = finite & torch.isfinite(diagnostics).all()
    for name in ("position", "velocity", "acceleration"):
        finite = finite & torch.isfinite(getattr(mechanical, name)).all()
    return finite & (diagnostics[1] > 0) & (diagnostics[0] <= mechanical_tolerance)


def _select_trial(accept, candidate, previous):
    mechanical, circulation, residual, diagnostics = candidate
    old, old_circulation, old_residual, old_diagnostics = previous
    updates = {
        name: torch.where(accept, getattr(mechanical, name), getattr(old, name))
        for name in ("position", "velocity", "acceleration")
    }
    if mechanical.damping is not None and old.damping is not None:
        # Pressure trials normally share one immutable prepared damping matrix.
        # Avoid copying that large matrix when it is already the same object.
        updates["damping"] = (
            old.damping
            if mechanical.damping is old.damping
            else torch.where(accept, mechanical.damping, old.damping)
        )
    elif mechanical.damping is not old.damping:
        raise ValueError("Pressure trial damping presence must remain consistent")
    return (
        replace(old, **updates),
        torch.where(accept, circulation, old_circulation),
        torch.where(accept, residual, old_residual),
        torch.where(accept, diagnostics, old_diagnostics),
    )


def safeguarded_pressure_solve(
    trial,
    pressure,
    initial,
    jacobian,
    iterations,
    *,
    options,
    mechanical_tolerance=1e-7,
    volume_tolerance_ml=1e-8,
    remember=None,
):
    """All trial acceptance and backtracking decisions stay on the input device.

    ``trial`` must always integrate from the same accepted histories. ``remember``
    may record only the selected mechanical iterate as a numerical initial guess.
    No fresh compliance trials are hidden here: unresolved poor systems request
    a rebuild in a restored outer retry. Gauge pressure itself is never clipped.
    """
    if not isinstance(options, PressureGlobalizationOptions) or not options.enabled:
        raise ValueError("Safeguarded pressure solve requires enabled options")
    if pressure.shape != (4,) or jacobian.shape != (4, 4):
        raise ValueError("Pressure globalization requires four chamber pressures")
    current = initial
    history = [initial[2]]
    scale = pressure.new_ones(())
    zero = pressure.new_zeros(())
    accepted = zero.clone()
    rejected = zero.clone()
    invalid = zero.clone()
    bad_update = zero.clone()
    bounded = zero.clone()
    maximum_condition = zero.clone()
    rebuild = ~_trial_valid(initial, mechanical_tolerance)
    for _ in range(iterations):
        residual = current[2]
        norm = residual.abs().max()
        active = (~torch.isfinite(norm)) | (norm > volume_tolerance_ml)
        direction, system_valid, condition = _factor(jacobian, residual, options.max_condition)
        base_valid = _trial_valid(current, mechanical_tolerance)
        valid = system_valid & base_valid
        maximum_condition = torch.maximum(maximum_condition, condition)
        raw_norm = direction.norm()
        trust_scale = (options.max_increment_mmhg / raw_norm.clamp_min(1e-30)).clamp(max=1)
        bounded = bounded + (active & valid & (trust_scale < 1)).to(pressure.dtype)
        step = torch.where(active & valid, scale * trust_scale * direction, 0)
        proposal = pressure + step
        candidate = trial(proposal)
        next_norm = candidate[2].abs().max()
        # The Armijo factor can round to one for a strongly bounded direction.
        # Require actual decrease as well; an unchanged residual is not progress.
        decrease = (next_norm < norm) & (
            next_norm <= (1 - options.sufficient_decrease * scale * trust_scale) * norm
        )
        accept = active & valid & _trial_valid(candidate, mechanical_tolerance) & decrease
        accepted = accepted + accept.to(pressure.dtype)
        rejected = rejected + (active & ~accept).to(pressure.dtype)
        invalid = invalid + (active & ~valid).to(pressure.dtype)
        rebuild = rebuild | (active & ~valid)

        difference = candidate[2] - residual - jacobian @ step
        denominator = step.square().sum()
        correction = difference[:, None] * step[None] / denominator.clamp_min(1e-30)
        proposed_jacobian = jacobian + correction
        _, update_valid, update_condition = _factor(
            proposed_jacobian, residual, options.max_condition
        )
        needs_update = accept & (denominator > 1e-24)
        maximum_condition = torch.maximum(
            maximum_condition, torch.where(needs_update, update_condition, 0)
        )
        bad_update = bad_update + (needs_update & ~update_valid).to(pressure.dtype)
        rebuild = rebuild | (needs_update & ~update_valid)
        jacobian = torch.where(needs_update & update_valid, proposed_jacobian, jacobian)
        current = _select_trial(accept, candidate, current)
        pressure = torch.where(accept, proposal, pressure)
        scale = torch.where(accept, torch.ones_like(scale), scale * options.shrink_factor)
        history.append(current[2])
        if remember is not None:
            remember(current[0])
    unfinished = (~_trial_valid(current, mechanical_tolerance)) | (
        current[2].abs().max() > volume_tolerance_ml
    )
    rebuild = unfinished & (rebuild | (rejected > 0))
    return PressureSolveResult(
        pressure,
        *current,
        jacobian,
        torch.stack(history),
        torch.stack((accepted, rejected, invalid, bad_update, bounded, maximum_condition, rebuild)),
    )
