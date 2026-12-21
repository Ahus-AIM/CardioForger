"""Live tensor overrides for CT, in the same physical units as configuration files.

Topology, quadrature counts, kVp, gating and saved-frame selection stay discrete.
These objects never own a cache or detach a value used in the calculation.
"""

import math
from collections.abc import Mapping
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field

import torch

_CONTROL_SCOPE = ContextVar("ct_tensor_control_scope", default=None)


@contextmanager
def control_scope():
    """Resolve/validate each scalar and Gaussian support once per fresh forward.

    This scope is local to its calling context and owns no persistent graph.
    Never span multiple fitting forwards/backwards with a single scope. The
    context manager can also decorate a public renderer forward method.
    """
    token = _CONTROL_SCOPE.set({"scalars": {}, "supports": {}})
    try:
        yield
    finally:
        _CONTROL_SCOPE.reset(token)


def gaussian_radius(sigma, spacing=1.0, multiplier=1.0):
    """Local fixed support, cached only within one ``control_scope``."""
    scope = _CONTROL_SCOPE.get()
    key = (id(sigma), spacing, multiplier)
    if scope is not None and key in scope["supports"]:
        return scope["supports"][key][1]
    radius = max(1, math.ceil(3 * float(sigma.detach()) * multiplier / spacing))
    if scope is not None:
        # Retain the source so Python cannot reuse its identity within the scope.
        scope["supports"][key] = (sigma, radius)
    return radius


@dataclass(frozen=True)
class CTMaterialControls:
    """Absolute role properties; texture scales are dimensionless (default one).

    Contrast overrides apply to an existing blood contrast model, retaining its
    linear/gamma-variate family and explicitly named compartments. Iodine remains
    an additive concentration in mg elemental I/ml, distinct from carrier HU.
    """

    hu_by_role: Mapping = field(default_factory=dict)
    iodine_mg_ml_by_role: Mapping = field(default_factory=dict)
    contrast_peak_hu: torch.Tensor | None = None
    contrast_rise_s: torch.Tensor | None = None
    contrast_peak_time_s: torch.Tensor | None = None
    contrast_washout_s: torch.Tensor | None = None
    contrast_delays_s: Mapping = field(default_factory=dict)
    texture_scales: Mapping = field(default_factory=dict)
    iodine_mg_ml_by_role_compartment: Mapping = field(default_factory=dict)


@dataclass(frozen=True)
class CTScannerControls:
    """Continuous scanner/effect quantities, with unchanged discrete acquisition.

    Gaussian support is piecewise: radius = max(1, ceil(3 sigma)) at each call.
    The stencil is fixed within each support interval; its weights differentiate
    through sigma. At sigma zero a three-point identity limit gives zero slope.
    """

    filtration_mm_al: torch.Tensor | None = None
    photons_per_ray: torch.Tensor | None = None
    bowtie_mm_al: torch.Tensor | None = None
    heel_mm_al: torch.Tensor | None = None
    scatter_strength: torch.Tensor | None = None
    scatter_sigma_m: torch.Tensor | None = None
    scatter_thickness_scale_m: torch.Tensor | None = None
    blur_sigma_px: torch.Tensor | None = None
    electronic_noise_counts: torch.Tensor | None = None


def scalar(value, default, *, device, dtype=torch.float64, minimum=None, maximum=None):
    """Resolve/validate one scalar without breaking its computational graph.

    Validation inspects detached values, never substitutes them into computation.
    The device synchronization is setup validation, not numerical CPU execution.
    """
    value = default if value is None else value
    scope = _CONTROL_SCOPE.get()
    tensor = isinstance(value, torch.Tensor)
    if not tensor and (
        not isinstance(value, int | float)
        or isinstance(value, bool)
        or not math.isfinite(value)
        or abs(value) > torch.finfo(dtype).max
        or (minimum is not None and value < minimum)
        or (maximum is not None and value > maximum)
    ):
        raise ValueError("CT control is nonfinite or outside its physical range")
    if tensor and (value.is_complex() or value.dtype == torch.bool):
        raise ValueError("CT controls must be real numeric scalars")
    key = (id(value) if tensor else value, tensor, str(device), dtype, minimum, maximum)
    if scope is not None and key in scope["scalars"]:
        return scope["scalars"][key][1]
    result = torch.as_tensor(value, device=device, dtype=dtype)
    if result.numel() != 1:
        raise ValueError("CT controls must be scalar tensors")
    result = result.reshape(())
    if tensor:
        valid = torch.isfinite(result)
        if minimum is not None:
            valid = valid & (result >= minimum)
        if maximum is not None:
            valid = valid & (result <= maximum)
        if not bool(valid.detach()):
            raise ValueError("CT control is nonfinite or outside its physical range")
    if scope is not None:
        scope["scalars"][key] = (value, result)
    return result


def scanner_value(acquisition, controls, name, *, device, dtype=torch.float64):
    """Resolve one public scanner control against its frozen configuration."""
    paths = {
        "filtration_mm_al": (acquisition.filtration_mm_al, 0, None),
        "photons_per_ray": (acquisition.photons_per_ray, torch.finfo(dtype).tiny, None),
        "bowtie_mm_al": (acquisition.fluence_profile.bowtie_mm_al, 0, None),
        "heel_mm_al": (acquisition.fluence_profile.heel_mm_al, 0, None),
        "scatter_strength": (acquisition.scatter.strength, 0, 1),
        "scatter_sigma_m": (acquisition.scatter.sigma_m, torch.finfo(dtype).tiny, None),
        "scatter_thickness_scale_m": (
            acquisition.scatter.thickness_scale_m,
            torch.finfo(dtype).tiny,
            None,
        ),
        "blur_sigma_px": (acquisition.detector.blur_sigma_px, 0, None),
        "electronic_noise_counts": (acquisition.detector.electronic_noise_counts, 0, None),
    }
    default, minimum, maximum = paths[name]
    value = None if controls is None else getattr(controls, name)
    return scalar(value, default, device=device, dtype=dtype, minimum=minimum, maximum=maximum)


def has_trainable(controls):
    """Whether a controls object contains a live parameter requiring a gradient."""
    if controls is None:
        return False

    def live(value):
        if isinstance(value, Mapping):
            return any(live(item) for item in value.values())
        return isinstance(value, torch.Tensor) and value.requires_grad

    return any(live(value) for value in vars(controls).values())


def has_overrides(controls):
    """Whether a controls object declares any actual override.

    Empty mappings and absent scalars mean the exact original configuration.
    A declared scalar zero remains an override, independent of its value or
    whether it currently requires gradients.
    """
    if controls is None:
        return False
    return any(
        bool(value) if isinstance(value, Mapping) else value is not None
        for value in vars(controls).values()
    )
