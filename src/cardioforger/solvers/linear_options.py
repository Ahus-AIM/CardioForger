"""Explicit, extensible linear-solver experiments; defaults preserve fixed work."""

import math
from dataclasses import dataclass, field

# Execution precisions recorded with the options (``asdict`` in run metrics). The Newton
# tangent element matrices come from the FP32 directional dual-number kernel and the AMG
# V-cycle runs in FP32 on FP64 setup values. With the AMG preconditioner and inexact
# Newton, the inner BiCGSTAB iterates in FP32 (FP32 operator values and vectors, FP64
# scalars and reduction partials) under the FP64 true-residual guard, with one in-graph
# refinement before the eager FP64 fallback; other solves iterate in FP64. Forces, J, the
# damping tangent, assembled values, the true residual that decides acceptance and the
# Newton residual are FP64.
NEWTON_TANGENT_PRECISION = "float32"
AMG_CYCLE_PRECISION = "float32"
AMG_KRYLOV_PRECISION = "float32"


@dataclass(frozen=True)
class LinearSolveOptions:
    termination: str = "fixed"
    preconditioner: str = "element"
    preconditioner_reuse: int = 1
    recycle_directions: int = 0
    inexact_newton: bool = False
    skip_converged_linear_solves: bool = False
    forcing_min: float = 1e-3
    forcing_max: float = 0.1
    forcing_gamma: float = 0.9
    forcing_power: float = 1.5
    operator_backend: str = "element"
    vector_backend: str = "torch"
    amg_sweeps: int = 2
    # Derived records, not constructor inputs; the AMG cycle precision is None without
    # the AMG preconditioner.
    newton_tangent_precision: str = field(init=False, default=NEWTON_TANGENT_PRECISION)
    amg_cycle_precision: str | None = field(init=False, default=None)
    krylov_precision: str = field(init=False, default="float64")

    def __post_init__(self):
        object.__setattr__(
            self,
            "amg_cycle_precision",
            AMG_CYCLE_PRECISION if self.preconditioner == "amg" else None,
        )
        object.__setattr__(
            self,
            "krylov_precision",
            AMG_KRYLOV_PRECISION
            if self.preconditioner == "amg" and self.inexact_newton
            else "float64",
        )
        if self.vector_backend not in ("torch", "fused", "fused_reduce"):
            raise ValueError("Mechanical vector backend must be 'torch', 'fused' or 'fused_reduce'")
        if self.vector_backend == "fused_reduce" and self.operator_backend not in (
            "assembled",
            "assembled_full",
        ):
            raise ValueError("Fused reductions require an assembled element operator")
        if self.vector_backend in ("fused", "fused_reduce") and (
            self.termination != "conditional" or self.preconditioner == "spatial8"
        ):
            raise ValueError(
                "Fused mechanical vectors require conditional termination and nodal preconditioning"
            )
        if self.operator_backend not in ("element", "assembled", "assembled_full"):
            raise ValueError("Operator backend must be element, assembled or assembled_full")
        if self.termination not in ("fixed", "conditional"):
            raise ValueError("Linear termination must be 'fixed' or 'conditional'")
        if self.inexact_newton and self.termination != "conditional":
            raise ValueError("Inexact Newton requires explicit conditional termination")
        if self.skip_converged_linear_solves and self.termination != "conditional":
            raise ValueError("Skipping converged linear solves requires conditional termination")
        if not all(
            math.isfinite(value)
            for value in (
                self.forcing_min,
                self.forcing_max,
                self.forcing_gamma,
                self.forcing_power,
            )
        ):
            raise ValueError("Forcing parameters must be finite")
        if not 0 < self.forcing_min <= self.forcing_max < 1:
            raise ValueError("Forcing bounds must satisfy 0 < min <= max < 1")
        if not 0 < self.forcing_gamma <= 1 or not 1 < self.forcing_power <= 2:
            raise ValueError("Forcing requires 0 < gamma <= 1 and 1 < power <= 2")
        if self.preconditioner not in ("element", "boundary_aware", "spatial8", "amg"):
            raise ValueError(
                "Preconditioner must be 'element', 'boundary_aware', 'spatial8' or 'amg'"
            )
        if self.preconditioner == "amg" and self.vector_backend != "fused_reduce":
            raise ValueError("The AMG preconditioner requires the fused_reduce vector backend")
        if (
            not isinstance(self.amg_sweeps, int)
            or isinstance(self.amg_sweeps, bool)
            or not 1 <= self.amg_sweeps <= 4
        ):
            raise ValueError("AMG sweeps must be an integer between 1 and 4")
        if self.amg_sweeps != 2 and self.preconditioner != "amg":
            raise ValueError("AMG sweeps apply only to the AMG preconditioner")
        if self.preconditioner == "spatial8" and (
            self.operator_backend != "assembled_full"
            or self.termination != "conditional"
            or self.preconditioner_reuse != 1
            or self.inexact_newton
            or self.recycle_directions
        ):
            raise ValueError(
                "spatial8 requires assembled_full, conditional termination, reuse=1, "
                "no recycling and no inexact Newton"
            )
        if (
            not isinstance(self.preconditioner_reuse, int)
            or isinstance(self.preconditioner_reuse, bool)
            or not 1 <= self.preconditioner_reuse <= 32
        ):
            raise ValueError("Preconditioner reuse must be an integer between 1 and 32")
        if (
            not isinstance(self.recycle_directions, int)
            or isinstance(self.recycle_directions, bool)
            or not 0 <= self.recycle_directions <= 8
        ):
            raise ValueError("Recycle directions must be an integer between 0 and 8")
