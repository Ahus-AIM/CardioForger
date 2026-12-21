"""Optional MR effect specifications; all field and tissue values are explicit priors."""

from dataclasses import asdict, dataclass

import numpy as np
import torch

from cardioforger.imaging.materials import MR_ONLY_ROLES, ROLES, _finite

GAMMA_HZ_PER_T = 42.577478518e6  # proton gamma / (2 pi), Hz/T


@dataclass(frozen=True)
class MRChemicalShift:
    enabled: bool = True

    def __post_init__(self):
        if not isinstance(self.enabled, bool):
            raise ValueError("chemical_shift enabled must be boolean")

    def to_dict(self):
        return asdict(self)


@dataclass(frozen=True)
class MRSusceptibility:
    """SI volume susceptibility contrasts in ppm relative to the exterior reference.

    Missing roles have zero contrast; no implicit lung/fat/blood susceptibility is inferred.
    Coarsening uses volume averages, then zero padding before FFT. DC is zero (Lorentz
    sphere convention). The finite padded box approximates an unbounded reference medium;
    omitted anatomy outside the raster remains unknown, not a measured zero field.
    """

    role_ppm: dict
    b0_axis: tuple = (0.0, 0.0, 1.0)  # scanner/world coordinates
    coarse_factor: int = 2
    padding_factor: int = 2

    def __post_init__(self):
        if not isinstance(self.role_ppm, dict) or set(self.role_ppm) - set(ROLES + MR_ONLY_ROLES):
            raise ValueError("susceptibility role_ppm requires known material roles")
        for value in self.role_ppm.values():
            if abs(_finite(value, "susceptibility ppm")) > 100:
                raise ValueError("first-order susceptibility contrast must be <=100 ppm")
        axis = np.asarray(self.b0_axis, dtype=float)
        if axis.shape != (3,) or not np.isfinite(axis).all() or np.linalg.norm(axis) == 0:
            raise ValueError("susceptibility b0_axis must be a finite nonzero vector")
        object.__setattr__(self, "b0_axis", tuple((axis / np.linalg.norm(axis)).tolist()))
        for key, minimum in (("coarse_factor", 1), ("padding_factor", 2)):
            value = getattr(self, key)
            if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
                raise ValueError(f"susceptibility {key} must be integer >= {minimum}")

    @property
    def is_zero(self):
        return not any(self.role_ppm.values())

    def to_dict(self):
        return asdict(self)


@dataclass(frozen=True)
class MRPhaseFold:
    """Static object outside the phase-encode FOV folds in (see ``phase_fold``).

    The object within ``extent_m`` beyond the FOV edge on each of ``sides`` (-1: toward negative
    phase coordinate, +1: positive) is included; the FOV itself is unchanged and there is no phase
    oversampling. The extent must stay inside the prepared anatomy's coverage. Absent: nothing
    outside the FOV enters the signal (the previous behavior).
    """

    extent_m: float = 0.06
    sides: tuple = (-1, 1)

    def __post_init__(self):
        _finite(self.extent_m, "phase_fold extent_m", positive=True)
        if self.extent_m > 0.2:
            raise ValueError("phase_fold extent_m must not exceed 0.2 m")
        sides = tuple(int(v) for v in self.sides)
        if not sides or any(v not in (-1, 1) for v in sides) or len(set(sides)) != len(sides):
            raise ValueError("phase_fold sides must be a nonempty subset of (-1, 1)")
        object.__setattr__(self, "sides", sides)

    def to_dict(self):
        return {"extent_m": self.extent_m, "sides": list(self.sides)}


@dataclass(frozen=True)
class MRRFInterference:
    """Narrow-band RF interference in the receive chain (zipper artifact).

    A continuous tone at ``frequency_hz`` from the center frequency leaks into every receive
    channel during the ADC: ``amplitude_sigma`` is its peak amplitude per sample in units of the
    receiver noise SD per component. ``phase_jitter_rad`` is the SD of an independent phase
    draw per readout (0: a stable tone, whose phase follows the acquisition clock; a few radians:
    an incoherent source that spreads over the phase-encode direction as the classic zipper).
    The per-channel coupling (amplitude 0.5-1.0, phase uniform) comes from ``seed``.
    """

    frequency_hz: float
    amplitude_sigma: float
    phase_jitter_rad: float = 0.0
    seed: int = 0

    def __post_init__(self):
        _finite(self.frequency_hz, "rf_interference frequency_hz")
        _finite(self.amplitude_sigma, "rf_interference amplitude_sigma", nonnegative=True)
        _finite(self.phase_jitter_rad, "rf_interference phase_jitter_rad", nonnegative=True)
        if isinstance(self.seed, bool) or not isinstance(self.seed, int) or self.seed < 0:
            raise ValueError("rf_interference seed must be a nonnegative integer")

    def to_dict(self):
        return asdict(self)


RHYTHM_GATING = ("retrospective", "prospective")


@dataclass(frozen=True)
class MRRhythm:
    """Beat-to-beat variability of the acquisition: RR series, ectopics, gating, rejection.

    The one recorded beat (period P) is re-timed per beat: its systolic part up to
    ``fixed_until_s`` keeps its duration and the diastasis absorbs the RR change (the whole beat
    is scaled when RR is too short for that). ``mean_rr_s`` (default P) and a Gaussian
    ``rr_sd_fraction`` set the sinus rhythm; every beat index in ``ectopic_beats`` (counted from
    the first beat of the scan, dummy beats included) is premature, RR = ``ectopic_coupling``
    times the mean, followed by a full compensatory pause. ``gating``: retrospective bins each
    readout by its fraction of the beat, prospective by absolute time after the R wave within
    ``window_fraction`` of P. ``rejection_window``: beats whose RR differs from P by more than
    this fraction are not read and their lines are acquired in later beats. No distinct
    contraction is simulated for an ectopic beat: only its timing differs.
    """

    mean_rr_s: float | None = None
    rr_sd_fraction: float = 0.0
    ectopic_beats: tuple = ()
    ectopic_coupling: float = 0.6
    fixed_until_s: float = 0.55
    gating: str = "retrospective"
    window_fraction: float = 1.0
    rejection_window: float | None = None
    seed: int = 0

    def __post_init__(self):
        if self.mean_rr_s is not None:
            _finite(self.mean_rr_s, "rhythm mean_rr_s", positive=True)
        _finite(self.rr_sd_fraction, "rhythm rr_sd_fraction", nonnegative=True)
        if not 0 <= self.rr_sd_fraction <= 0.3:
            raise ValueError("rhythm rr_sd_fraction must lie in [0, 0.3]")
        beats = tuple(int(b) for b in self.ectopic_beats)
        if any(b < 0 for b in beats) or len(set(beats)) != len(beats):
            raise ValueError("rhythm ectopic_beats must be distinct nonnegative indices")
        object.__setattr__(self, "ectopic_beats", beats)
        if not 0.3 <= _finite(self.ectopic_coupling, "rhythm ectopic_coupling") < 1:
            raise ValueError("rhythm ectopic_coupling must lie in [0.3, 1)")
        _finite(self.fixed_until_s, "rhythm fixed_until_s", positive=True)
        if self.gating not in RHYTHM_GATING:
            raise ValueError(f"rhythm gating must be one of {RHYTHM_GATING}")
        if not 0.5 <= _finite(self.window_fraction, "rhythm window_fraction") <= 1:
            raise ValueError("rhythm window_fraction must lie in [0.5, 1]")
        if (
            self.rejection_window is not None
            and not _finite(self.rejection_window, "rhythm rejection_window") > 0
        ):
            raise ValueError("rhythm rejection_window must be positive")
        if isinstance(self.seed, bool) or not isinstance(self.seed, int) or self.seed < 0:
            raise ValueError("rhythm seed must be a nonnegative integer")

    def to_dict(self):
        out = asdict(self)
        out["ectopic_beats"] = list(self.ectopic_beats)
        return out


@dataclass(frozen=True)
class MRExcitation:
    """Bounded analytic B1+ scale and RF flip profile, peak-normalized at slice center.

    B1 = clip(scale + linear . (u,v,w), minimum, maximum). Profile cosine:
    cos(pi*w/thickness)^2 inside the slab, zero outside. No T2* multiplier is used.
    """

    b1_scale: float = 1.0
    linear_per_m: tuple = (0.0, 0.0, 0.0)
    minimum: float = 0.5
    maximum: float = 1.5
    slice_profile: str = "box"

    def __post_init__(self):
        for key in ("b1_scale", "minimum", "maximum"):
            _finite(getattr(self, key), f"excitation {key}", positive=True)
        if self.minimum > self.maximum or not self.minimum <= self.b1_scale <= self.maximum:
            raise ValueError("excitation minimum <= b1_scale <= maximum required")
        linear = np.asarray(self.linear_per_m, dtype=float)
        if linear.shape != (3,) or not np.isfinite(linear).all():
            raise ValueError("excitation linear_per_m must contain three finite numbers")
        object.__setattr__(self, "linear_per_m", tuple(linear.tolist()))
        if self.slice_profile not in ("box", "cosine"):
            raise ValueError("excitation slice_profile must be box or cosine")

    @property
    def is_identity(self):
        return self.b1_scale == 1 and not any(self.linear_per_m) and self.slice_profile == "box"

    def to_dict(self):
        return asdict(self)


@dataclass(frozen=True)
class MRAcquisition:
    """One Cartesian phase line per TR, centered at TE; no segmented/repeated beats."""

    readout_duration_ms: float

    def __post_init__(self):
        _finite(self.readout_duration_ms, "acquisition readout_duration_ms", positive=True)

    def to_dict(self):
        return asdict(self)


class ExcitationModel:
    def __init__(self, spec, plane, thickness_m, flip_deg, device):
        self.spec, self.thickness_m, self.flip_deg = spec, thickness_m, flip_deg
        self.centre = torch.tensor(plane.center_m, dtype=torch.float64, device=device)
        self.axes = torch.tensor(
            [plane.readout_axis, plane.phase_axis, plane.normal], dtype=torch.float64, device=device
        )
        self.linear = torch.tensor(spec.linear_per_m, dtype=torch.float64, device=device)

    def __call__(self, points):
        rel = (points.double() - self.centre) @ self.axes.T
        b1 = (self.spec.b1_scale + (rel * self.linear).sum(-1)).clamp(
            self.spec.minimum, self.spec.maximum
        )
        if self.spec.slice_profile == "cosine":
            w = rel[..., 2] / self.thickness_m
            b1 = b1 * torch.where(w.abs() < 0.5, torch.cos(torch.pi * w) ** 2, 0.0)
        return (self.flip_deg * b1).to(points.dtype)


@dataclass(frozen=True)
class MRFatSpectrum:
    """Multi-peak adipose spectrum in the steady state (see ``fat_spectrum``); absent: single peak.

    ``config`` names a declared spectrum file (relative to the package ``configs`` directory or an
    absolute path) in which every number carries its source; ``water_fraction`` (signal fraction of
    a water compartment in fat voxels) and ``t2_ms`` (one T2 for all components) override the
    config, ``None`` keeps the config / the fat material.
    """

    config: str
    water_fraction: float | None = None
    t2_ms: float | None = None

    def __post_init__(self):
        if not isinstance(self.config, str) or not self.config:
            raise ValueError("fat_spectrum config must be a nonempty path string")
        if self.water_fraction is not None and not 0 <= self.water_fraction < 1:
            raise ValueError("fat_spectrum water_fraction must be in [0, 1)")
        if self.t2_ms is not None:
            _finite(self.t2_ms, "fat_spectrum t2_ms", positive=True)

    def to_dict(self):
        return {
            "config": self.config,
            "water_fraction": self.water_fraction,
            "t2_ms": self.t2_ms,
        }
