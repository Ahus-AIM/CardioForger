"""Opt-in outer pressure scheduling; all trial certification stays on device.

The host reads one Boolean after a complete pressure trial. This is a numerical
stopping policy, not an exact-history or long-run-accuracy guarantee.
"""

from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class PressureStoppingOptions:
    mode: str = "fixed"

    def __post_init__(self):
        if self.mode not in ("fixed", "host_guarded"):
            raise ValueError("Pressure stopping must be fixed or host_guarded")

    @property
    def enabled(self):
        return self.mode == "host_guarded"

    def metadata(self):
        return {"policy": "pressure-stopping-v1", "mode": self.mode}

    @classmethod
    def from_metadata(cls, value):
        if value is None:
            return cls()
        if (
            not isinstance(value, dict)
            or set(value) != {"policy", "mode"}
            or value["policy"] != "pressure-stopping-v1"
        ):
            raise ValueError("Invalid checkpoint pressure stopping policy")
        return cls(value["mode"])


def validate_pressure_stopping(options, *, globalization=False, corrections=None):
    if not isinstance(options, PressureStoppingOptions):
        raise TypeError("pressure_stopping must be PressureStoppingOptions")
    if options.enabled and globalization:
        raise ValueError("Host-guarded pressure stopping does not support pressure globalization")
    if options.enabled and (
        not isinstance(corrections, int) or isinstance(corrections, bool) or corrections < 1
    ):
        raise ValueError(
            "Host-guarded pressure stopping requires a positive integer correction budget"
        )


def trial_converged(
    pressure,
    mechanics,
    circulation,
    volumes,
    residual,
    diagnostics,
    tolerances,
    *,
    pressure_jacobian,
):
    """Return one Boolean tensor, with no scalar/field copies to the host.

    EP and ionic/activation/feedback acceptance remain mandatory in the public step.
    The volume/valve roundoff guards match the existing endpoint-health policy.
    """
    arrays = [
        pressure,
        mechanics.position,
        mechanics.velocity,
        mechanics.acceleration,
        circulation,
        volumes,
        residual,
        diagnostics,
        pressure_jacobian,
    ]
    if mechanics.damping is not None:
        arrays.append(mechanics.damping)
    finite = torch.stack([torch.isfinite(value).all() for value in arrays]).all()
    valves = circulation[12:16]
    return (
        finite
        & (diagnostics[0] >= 0)
        & (diagnostics[0] <= tolerances.mechanical_relative)
        & (diagnostics[1] > 0)
        & (residual.abs().max() <= tolerances.cavity_volume_ml)
        & (circulation[:8].min() >= -1e-10)
        & (valves.min() >= -1e-10)
        & (valves.max() <= 1 + 1e-10)
        & (volumes.min() >= -1e-10)
    )


def read_decision(flag):
    """The sole synchronizing scheduling read; never called inside Newton/BiCG."""
    if flag.dtype != torch.bool or flag.ndim != 0:
        raise ValueError("Pressure scheduling requires one Boolean tensor")
    return bool(flag)
