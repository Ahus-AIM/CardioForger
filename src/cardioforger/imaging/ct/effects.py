"""Optional count-domain CT approximations, all strengths are declared priors.

Scatter is a two-kernel, thickness-weighted superposition inspired by Sun &
Star-Lack (2010), doi:10.1088/0031-9155/55/22/007, not their fitted ASKS model.
No transport, grid, off-focus radiation or scanner calibration is claimed.
"""

import math
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as F

from cardioforger.imaging.ct import projector


def _nonnegative(value, name):
    if (
        isinstance(value, bool)
        or not isinstance(value, int | float)
        or not math.isfinite(value)
        or value < 0
    ):
        raise ValueError(f"{name} must be finite and nonnegative")


@dataclass(frozen=True)
class ScatterModel:
    strength: float = 0.0
    sigma_m: float = 0.02  # detector-plane standard deviation at zero thickness
    thickness_scale_m: float = 0.1

    def __post_init__(self):
        for key in ("strength", "sigma_m", "thickness_scale_m"):
            _nonnegative(getattr(self, key), key)
        if self.strength > 1 or self.sigma_m == 0 or self.thickness_scale_m == 0:
            raise ValueError("scatter strength <= 1 and positive length scales required")


@dataclass(frozen=True)
class FluenceProfile:
    bowtie_mm_al: float = 0.0  # extra edge Al thickness, quadratic across columns
    heel_mm_al: float = 0.0  # extra anode-side Al-equivalent thickness across rows

    def __post_init__(self):
        _nonnegative(self.bowtie_mm_al, "bowtie_mm_al")
        _nonnegative(self.heel_mm_al, "heel_mm_al")

    @property
    def active(self):
        return self.bowtie_mm_al > 0 or self.heel_mm_al > 0


@dataclass(frozen=True)
class ExposureModel:
    duration_s: float = 0.0
    samples: int = 1

    def __post_init__(self):
        _nonnegative(self.duration_s, "duration_s")
        if (
            isinstance(self.samples, bool)
            or not isinstance(self.samples, int)
            or not 1 <= self.samples <= 16
        ):
            raise ValueError("exposure samples must be an integer in [1, 16]")
        if (self.duration_s == 0) != (self.samples == 1):
            raise ValueError("zero exposure needs one sample; finite exposure needs 2-16")

    def offsets_s(self):
        return self.duration_s * ((np.arange(self.samples) + 0.5) / self.samples - 0.5)


def spectral_profile(acquisition, model, device):
    """Air transmission (energy,row,col). Heel uses an Al-equivalent spectral ramp.

    This is a bounded analytic spectral hardening surrogate, not an anode model.
    photons_per_ray is upstream of these extra filters; no renormalized dose.
    """
    from cardioforger.imaging.ct.spectrum import AL_DENSITY_G_CM3, mass_attenuation_cm2_g

    u, v = projector.detector_coordinates(acquisition, device)
    # Physical detector coordinates divided by half the full detector extent.
    un = u / (acquisition.detector_cols * acquisition.detector_pitch_m[0] / 2)
    vn = v / (acquisition.detector_rows * acquisition.detector_pitch_m[1] / 2)
    profile = acquisition.fluence_profile
    mm = profile.bowtie_mm_al * un[None, :] ** 2 + profile.heel_mm_al * (1 + vn[:, None]) / 2
    mu = torch.as_tensor(
        mass_attenuation_cm2_g("aluminium", model.energies_kev) * AL_DENSITY_G_CM3, device=device
    )
    return torch.exp(-mu[:, None, None] * mm[None] / 10)


def _blur_zero(counts, sigma_m, pitch):
    """Unit-integral Gaussian; zero outside the detector, no edge renormalization."""
    image = counts[None, None]
    for axis, spacing in ((-1, pitch[0]), (-2, pitch[1])):
        sigma = sigma_m / spacing
        radius = max(1, math.ceil(3 * sigma))
        x = torch.arange(-radius, radius + 1, dtype=counts.dtype, device=counts.device)
        kernel = torch.exp(-0.5 * (x / sigma) ** 2)
        kernel /= kernel.sum()
        if axis == -1:
            image = F.conv2d(F.pad(image, (radius, radius, 0, 0)), kernel[None, None, None])
        else:
            image = F.conv2d(F.pad(image, (0, 0, radius, radius)), kernel[None, None, :, None])
    return image[0, 0]


def scatter_counts(primary, air, line_integrals, acquisition):
    """S = strength sum_j K_j * [I_air (1-exp(-p)) exp(-p/2) w_j(t)].

    t=p/mu_water is water-equivalent thickness, not true geometric thickness.
    w_broad=t/(t+scale), w_narrow=1-w_broad; sigma_broad=2 sigma.
    Nonnegative, zero for an empty object; detector truncation loses scatter.
    """
    from cardioforger.imaging.ct.acquisition import mu_water_per_m

    model = acquisition.scatter
    if model.strength == 0:
        return primary
    p = line_integrals.clamp(min=0)
    thickness = p / mu_water_per_m(acquisition.kvp)
    broad = thickness / (thickness + model.thickness_scale_m)
    source = air * (-torch.expm1(-p)) * torch.exp(-0.5 * p)
    scatter = _blur_zero(source * (1 - broad), model.sigma_m, acquisition.detector_pitch_m)
    scatter += _blur_zero(source * broad, 2 * model.sigma_m, acquisition.detector_pitch_m)
    return primary + model.strength * scatter


def exposure_frames(acquisition, frame_times, max_gap_s):
    """Midpoint count quadrature using actual nearest saved geometry; no extrapolation."""
    from cardioforger.imaging.ct.gating import nearest_frames

    centres = acquisition.times_s
    duration = acquisition.exposure.duration_s
    if duration and (
        centres.min() - duration / 2 < np.nextafter(frame_times[0], -np.inf)
        or centres.max() + duration / 2 > np.nextafter(frame_times[-1], np.inf)
    ):
        raise ValueError("Finite exposure extends outside saved geometry history")
    times = centres[:, None] + acquisition.exposure.offsets_s()[None]
    indices = nearest_frames(times.ravel(), frame_times, max_gap_s).reshape(times.shape)
    angles = acquisition.angles_rad[:, None] + (times - centres[:, None]) * (
        2 * np.pi / acquisition.rotation_time_s
    )
    return times, angles, indices
