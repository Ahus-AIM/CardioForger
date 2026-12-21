"""Opt-in coherent 3D receive equalization; no tissue/geometry or default changes.

All gains operate on the canonical complex fields before envelope detection.
Depth terms affect coherent echo/returns before receiver noise; equalization
filters affect their sum. This is receiver response control, not material-path
attenuation or a matrix-array PSF re-simulation.
"""

import math

import torch

from .volume_receive import filter_axis

CONTROL_LIMITS = {
    "signal_gain_db": 10.0,
    "noise_db": 10.0,
    "lung_returns_db": 8.0,
    "chest_returns_db": 8.0,
    "signal_depth_slope_db_per_cm": 0.8,
    "signal_depth_curve_db": 6.0,
    "axial_equalization": 0.8,
    "azimuth_equalization": 0.8,
    "elevation_equalization": 0.8,
}


def validate_controls(document):
    if (
        not isinstance(document, dict)
        or document.get("schema") != 1
        or set(document) != {"schema", "values"}
    ):
        raise ValueError("Version1 receiver controls require schema and values")
    values = document["values"]
    if not isinstance(values, dict) or set(values) != set(CONTROL_LIMITS):
        raise ValueError("Receiver controls must declare every supported control exactly once")
    for name, value in values.items():
        if (
            isinstance(value, bool)
            or not math.isfinite(value)
            or abs(value) > CONTROL_LIMITS[name] + 1e-6
        ):
            raise ValueError(f"Invalid bounded receiver control {name}")
    return values


def controlled_iq(polar, lung, chest, noise, radius, carrier, values):
    """Differentiable FP32 complex receive response; supports leading batch axes.

    Fixed symmetric FIR [1/4,1/2,1/4] blended with identity. Positive coefficients
    smooth, negative coefficients apply bounded unsharp receive equalization.
    Axial filtering is in baseband, preserving the declared coherent carrier.
    """

    def value(name):
        return torch.as_tensor(values[name], dtype=polar.real.dtype, device=polar.device)

    def amplitude(name):
        return torch.pow(10.0, value(name) / 20)

    signal = (
        amplitude("signal_gain_db") * polar
        + amplitude("lung_returns_db") * lung
        + amplitude("chest_returns_db") * chest
    )
    depth_db = (
        value("signal_depth_slope_db_per_cm") * (radius * 100 - 5)
        + value("signal_depth_curve_db") * ((radius - 0.05) / 0.10).square()
    )
    shape = [1] * (polar.ndim - 3) + [len(radius), 1, 1]
    iq = signal * torch.pow(10.0, depth_db.reshape(shape) / 20) + amplitude("noise_db") * noise
    weights = polar.real.new_tensor([0.25, 0.5, 0.25])
    for offset, name in enumerate(
        ("axial_equalization", "azimuth_equalization", "elevation_equalization")
    ):
        axis = polar.ndim - 3 + offset
        base = iq * carrier.conj() if offset == 0 else iq
        control = value(name)
        from .volume_fir_cuda import eligible, equalize

        if eligible(base, control):
            equalized = equalize(base, control, axis)
        else:
            equalized = base + control * (filter_axis(base, weights, axis) - base)
        iq = equalized * carrier if offset == 0 else equalized
    return iq
