"""Explicit coupled-step error policy; changing it requires a recorded fork.

These thresholds decide numerical acceptance. They are not physical error bounds,
and do not replace finite-state, positive-Jacobian or compartment-bound checks.
"""

import math
from dataclasses import asdict, dataclass
from numbers import Real


class InterfaceConvergenceError(RuntimeError):
    """A rejected fluid trial, eligible only for bounded work-budget recovery.

    Diagnostics are read at the existing failure boundary, never within the
    nonlinear or Krylov iterations. Invalid valve/hydraulic trials, nonfinite
    quantities and inverted mechanics cannot use this recovery path.
    """

    def __init__(self, message, *, diagnostics, trial_valid):
        super().__init__(message)
        self.diagnostics = tuple(diagnostics)
        self.trial_valid = bool(trial_valid)
        self.retryable = (
            self.trial_valid
            and len(self.diagnostics) == 5
            and all(math.isfinite(value) for value in self.diagnostics)
            and self.diagnostics[1] > 0
        )


@dataclass(frozen=True)
class AcceptanceTolerances:
    """Default thresholds reproduce the original public coupled-step checks."""

    mechanical_relative: float = 1e-7
    cavity_volume_ml: float = 1e-7
    electrical_relative: float = 2e-10

    def __post_init__(self):
        for name, value in asdict(self).items():
            if (
                isinstance(value, bool)
                or not isinstance(value, Real)
                or not math.isfinite(value)
                or value <= 0
            ):
                raise ValueError(f"{name} must be a finite positive real number")
            # Keep serialized policy identity independent of int/NumPy scalar types.
            object.__setattr__(self, name, float(value))

    def metadata(self):
        """Record the full error policy even when all thresholds are default."""
        return {"policy": "coupled-acceptance-v1", **asdict(self)}
