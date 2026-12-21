"""Explicit Newton search options; physical Newmark equations remain unchanged."""

import math
from dataclasses import dataclass
from itertools import pairwise


@dataclass(frozen=True)
class NewtonSolveOptions:
    initial_guess: str = "predictor"
    globalization: str = "none"
    backtracking_factors: tuple[float, ...] = (1.0, 0.5, 0.25, 0.125, 0.0625, 0.03125)
    sufficient_decrease: float = 1e-4
    force_only_residuals: bool = False
    # Stop the fixed-count Newton loop once the converged-solve guard fires. The
    # remaining iterations would only repeat the same assembly with a zero step, so
    # the iterate is unchanged; histories are padded to the full length.
    exit_when_converged: bool = False

    def __post_init__(self):
        if not isinstance(self.force_only_residuals, bool):
            raise ValueError("force_only_residuals must be Boolean")
        if not isinstance(self.exit_when_converged, bool):
            raise ValueError("exit_when_converged must be Boolean")
        if self.initial_guess not in ("predictor", "accepted"):
            raise ValueError("Newton initial guess must be 'predictor' or 'accepted'")
        if self.globalization not in ("none", "backtracking"):
            raise ValueError("Newton globalization must be 'none' or 'backtracking'")
        factors = self.backtracking_factors
        if (
            not isinstance(factors, tuple)
            or not 1 <= len(factors) <= 16
            or factors[0] != 1
            or any(not math.isfinite(f) or not 0 < f <= 1 for f in factors)
            or any(a <= b for a, b in pairwise(factors))
        ):
            raise ValueError(
                "Backtracking factors must be 1 followed by decreasing positive factors"
            )
        if not math.isfinite(self.sufficient_decrease) or not 0 <= self.sufficient_decrease < 1:
            raise ValueError("Newton sufficient_decrease must be finite in [0, 1)")
