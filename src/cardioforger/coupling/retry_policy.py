"""Bounded retries chosen from diagnostics already reported at public acceptance.

The pressure-first option changes work budgets only. Every attempt starts from
the same snapshot and must pass the original acceptance and physical checks.
"""

import math

RETRY_POLICIES = ("conservative", "pressure_first", "pressure_first_reuse")


def validate_retry_policy(policy):
    if policy not in RETRY_POLICIES:
        raise ValueError(f"Retry policy must be one of {RETRY_POLICIES}")
    return policy


class RetryController:
    """At most one pressure-only retry, then the existing conservative retry."""

    def __init__(self, configured, policy):
        self.configured = dict(configured)
        self.policy = validate_retry_policy(policy)
        self.pressure_used = False
        self.conservative_used = False

    def _conservative_budgets(self):
        budgets = dict(self.configured)
        for key, minimum in (
            ("newton", 6),
            ("bicgstab", 240),
            ("electrical_pcg", 32),
            ("pressure_coupling", 8),
        ):
            budgets[key] = max(budgets[key], minimum)
        return budgets

    def next_interface_budgets(self):
        """A coarse-interface failure needs a complete conservative replay.

        Pressure-only work and electrical reuse do not repair an exhausted
        mechanical solve. Do not repeat an already maximal work budget.
        """
        if self.conservative_used:
            return None
        budgets = self._conservative_budgets()
        if all(
            budgets[key] == self.configured[key] for key in ("newton", "bicgstab", "electrical_pcg")
        ):
            return None
        self.conservative_used = True
        return "interface_conservative", budgets

    def next_budgets(
        self, diagnostics, tolerances, *, physical_ok, feedback_ok, rebuild_requested=False
    ):
        """Return (strategy, budgets), or None when the bounded retries are spent."""
        if self.conservative_used:
            return None
        mechanical, jacobian, volume, electrical, _ = diagnostics
        pressure_only = (
            all(math.isfinite(value) for value in diagnostics)
            and mechanical <= tolerances.mechanical_relative
            and jacobian > 0
            and volume > tolerances.cavity_volume_ml
            and electrical <= tolerances.electrical_relative
            and physical_ok
            and feedback_ok
            and not rebuild_requested
        )
        budgets = dict(self.configured)
        if (
            self.policy in ("pressure_first", "pressure_first_reuse")
            and not self.pressure_used
            and pressure_only
            and budgets["pressure_coupling"] < 8
        ):
            self.pressure_used = True
            budgets["pressure_coupling"] = 8
            return "pressure_only", budgets
        self.conservative_used = True
        return "conservative", self._conservative_budgets()
