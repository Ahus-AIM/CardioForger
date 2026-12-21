"""Optional prescribed pressure-boundary sources, separate from volume amplitudes.

The signed canonical area vector W=-gain*R*dA_mm2*n(first->second) includes final
endpoint amplitude factors, including shadowing. It has no chief-ray lobe. Its
linear endpoint interpolation is an area-coefficient surrogate, not intermediate
mesh geometry or unit-normal interpolation. Unresolved sources carry W=0 and
retain their scalar amplitude.
"""

from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class PressureBoundarySources:
    """Contiguous surface rows in the full point cloud, in probe coordinates."""

    source_start: int
    coefficient_vectors: torch.Tensor
    fixed_zero_scalar: torch.Tensor | None = None

    def validate(self, positions):
        vectors = self.coefficient_vectors
        if (
            not isinstance(self.source_start, int)
            or self.source_start < 0
            or vectors.ndim != 2
            or vectors.shape[1] != 3
            or self.source_start + len(vectors) != len(positions)
            or vectors.device != positions.device
            or vectors.dtype != torch.float32
        ):
            raise ValueError(
                "Pressure boundary needs float32 probe-coordinate vectors for trailing surface rows"
            )
        fixed = self.fixed_zero_scalar
        if fixed is not None and (
            fixed.shape != (len(vectors),)
            or fixed.dtype != torch.bool
            or fixed.device != positions.device
        ):
            raise ValueError("Fixed zero scalar mask must match the trailing surface rows")


def mix_pressure_boundary(scalar_amplitude, coefficient_vectors, eligible, strength):
    """Crossfade the scalar law to pressure, preserving fallback rows.

    At one, only the vector channel carries surfaces. Above one, scale that vector coefficient while
    keeping the replaced scalar channel zero. This scales source pressure; it is not a change of
    material impedance. Caller applies the same endpoint shadow and probe rotation to both channels.
    """
    import math

    trainable = isinstance(strength, torch.Tensor) and strength.requires_grad
    if trainable and strength.ndim != 0:
        raise ValueError("pressure_boundary strength must be scalar")
    value = float(strength.detach()) if trainable else float(strength)
    if not math.isfinite(value) or value < 0:
        raise ValueError("pressure_boundary must be finite and nonnegative")
    if (
        coefficient_vectors.shape != (*scalar_amplitude.shape, 3)
        or eligible.shape != scalar_amplitude.shape
        or eligible.dtype != torch.bool
        or coefficient_vectors.device != scalar_amplitude.device
        or eligible.device != scalar_amplitude.device
    ):
        raise ValueError("Pressure channels need matching surface rows and devices")
    if trainable:
        # Retain both channels at zero so d(vector)/d(strength) is not pruned.
        # One is a clamp kink; Torch supplies its standard one-sided subgradient.
        scalar = torch.where(
            eligible, scalar_amplitude * (1 - strength).clamp_min(0), scalar_amplitude
        )
        vector = (coefficient_vectors * strength).masked_fill(~eligible[:, None], 0)
        return scalar, vector
    strength = value
    if strength == 0:
        return scalar_amplitude, None
    scalar = scalar_amplitude.clone()
    scalar[eligible] *= max(0.0, 1.0 - strength)
    vector = coefficient_vectors * strength
    vector = vector.masked_fill(~eligible[:, None], 0)
    return scalar, vector
