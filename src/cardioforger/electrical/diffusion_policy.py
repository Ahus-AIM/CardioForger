"""Checkpoint identity for the audited FP32 diffusion arithmetic policy.

Schema 2 (``FP32_DIFFUSION_POLICY``) states the initial-guess extrapolation order and
the FP64 audit interval explicitly. Schema 1 identities (every-solve audit, reaction
voltage as initial guess) of earlier checkpoints still validate when read; resuming
one with the current solver differs and therefore needs an explicit diffusion-policy
fork (``allow_electrical_diffusion_policy_change``). FP64 solvers add no identity.
"""

import math
from copy import deepcopy

from cardioforger.core.numerical_policy import numerical_value
from cardioforger.electrical.ep_linear_fp32 import (
    AUDIT_INTERVAL,
    FP32_DIFFUSION_POLICY,
    FP32_RECURSIVE_RTOL,
    FP32_TRUE_RTOL,
    INITIAL_GUESS_ORDER,
)

KEY = "electrical_diffusion_policy"
SOLVER = "conditional_fp32_audited"
SCHEMA = 2
PRECISION = (
    f"FP32 PCG from the reaction voltage plus the order-{INITIAL_GUESS_ORDER} extrapolated "
    f"diffusion increment; original live FP64 operator/RHS true-residual audit every "
    f"{AUDIT_INTERVAL}th native solve"
)
# Earlier checkpoints (schema 1): read and compared only, never produced.
LEGACY_POLICY = "experimental-fp32-pcg-fp64-audit-v1"
LEGACY_PRECISION = (
    "FP32 PCG; original live FP64 operator/RHS true-residual audit every native solve"
)
_LIMITS = {
    "solver",
    "policy",
    "precision",
    "recursive_rtol",
    "true_audit_rtol",
    "original_reference_rtol",
    "maximum_iterations",
}
_FIELDS = {
    1: (_LIMITS, LEGACY_POLICY, LEGACY_PRECISION),
    2: (_LIMITS | {"audit_interval", "initial_guess_order"}, FP32_DIFFUSION_POLICY, PRECISION),
}


def diffusion_policy_identity(electrical):
    """Identity of the audited FP32 tissue/cable solvers; ``None`` for FP64 solvers.

    Refresh generations/graph buffers are execution caches, never scientific
    state or configuration identity. Each numerical limit remains explicit.
    """
    operators = {}
    for name, owner in (("tissue", electrical), ("cable", getattr(electrical, "conduction", None))):
        if owner is None or getattr(owner, "diffusion_solver", None) != SOLVER:
            continue
        operators[name] = {
            "solver": SOLVER,
            "policy": FP32_DIFFUSION_POLICY,
            "precision": PRECISION,
            "recursive_rtol": numerical_value(
                owner, "electrical", "fp32_recursive_relative", FP32_RECURSIVE_RTOL
            ),
            "true_audit_rtol": numerical_value(
                owner, "electrical", "fp32_true_relative", FP32_TRUE_RTOL
            ),
            "original_reference_rtol": owner.rtol,
            "maximum_iterations": owner.cg_iterations,
            "audit_interval": AUDIT_INTERVAL,
            "initial_guess_order": INITIAL_GUESS_ORDER,
        }
    if not operators:
        return None
    result = {"schema": SCHEMA, "operators": operators}
    _validate(result)
    return result


def _integer(value, minimum):
    return not isinstance(value, bool) and isinstance(value, int) and value >= minimum


def _validate(value):
    if (
        not isinstance(value, dict)
        or set(value) != {"schema", "operators"}
        or type(value["schema"]) is not int
        or value["schema"] not in _FIELDS
    ):
        raise ValueError("Checkpoint electrical diffusion policy is malformed")
    expected, policy, precision = _FIELDS[value["schema"]]
    operators = value["operators"]
    if not isinstance(operators, dict) or not operators or set(operators) - {"tissue", "cable"}:
        raise ValueError("Checkpoint electrical diffusion operators are malformed")
    for entry in operators.values():
        if not isinstance(entry, dict) or set(entry) != expected:
            raise ValueError("Checkpoint electrical diffusion policy limits are malformed")
        if (
            entry["solver"] != SOLVER
            or entry["policy"] != policy
            or entry["precision"] != precision
        ):
            raise ValueError("Checkpoint electrical diffusion policy is unknown")
        for key in ("recursive_rtol", "true_audit_rtol", "original_reference_rtol"):
            number = entry[key]
            if (
                isinstance(number, bool)
                or not isinstance(number, (int, float))
                or not (math.isfinite(number) and 0 < number < 1)
            ):
                raise ValueError("Checkpoint electrical diffusion residual limit is malformed")
        if not _integer(entry["maximum_iterations"], 1):
            raise ValueError("Checkpoint electrical diffusion iteration cap is malformed")
        if "audit_interval" in entry and (
            not _integer(entry["audit_interval"], 1)
            or not _integer(entry["initial_guess_order"], 0)
            or entry["initial_guess_order"] > 2
        ):
            raise ValueError("Checkpoint electrical diffusion audit/guess policy is malformed")


def pop_diffusion_policy(configuration):
    if KEY not in configuration:
        return None
    value = configuration.pop(KEY)
    _validate(value)
    return deepcopy(value)
