"""Frozen cone-beam CT acquisition description (circular, full rotation about +z)."""

import hashlib
import json
import math
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np

from cardioforger.imaging.ct.effects import ExposureModel, FluenceProfile, ScatterModel

SCHEMA = 1

# Monoenergetic water attenuation at a nominal effective energy per tube voltage.
# NIST XCOM water mu/rho (cm^2/g) at 50/60/70/80 keV = 0.2269/0.2059/0.1928/0.1837 with
# density 1 g/cm^3. The effective energy for each kVp is an ASSUMED convention (about 0.4 kVp
# to 0.6 kVp); beam hardening and scatter are not modeled.
WATER_MU_PER_M = {80: 22.69, 100: 20.59, 120: 19.28, 140: 18.37}
WATER_MU_PROVENANCE = (
    "NIST XCOM water mu/rho at assumed effective energies 50/60/70/80 keV for 80/100/120/140 kVp"
)


_OPTIONAL_DEFAULTS = {
    "scan": "full",
    "sources": 1,
    "source_offset_deg": None,
    "spectrum": "mono",
    "spectrum_bins": 10,
    "filtration_mm_al": 6.0,
    "water_correction": True,
}


def mu_water_per_m(kvp):
    if kvp not in WATER_MU_PER_M:
        raise ValueError(f"No water attenuation constant for {kvp} kVp")
    return WATER_MU_PER_M[kvp]


def hu_to_mu_per_m(hu, kvp):
    """Linear attenuation (1/m) from HU: mu = mu_water * (1 + HU / 1000)."""
    return mu_water_per_m(kvp) * (1.0 + hu / 1000.0)


def mu_to_hu(mu, kvp):
    return 1000.0 * (mu / mu_water_per_m(kvp) - 1.0)


SCANS = ("full", "short")
SPECTRA = ("mono", "poly")


@dataclass(frozen=True)
class DetectorModel:
    """Optional detector imperfections; the defaults (0, 0) are the ideal photon counter.

    ``blur_sigma_px``: Gaussian point-spread function (standard deviation in detector pixels)
    applied to the detected counts (scintillator spread acts after photon absorption, so it
    also correlates the Poisson noise). ``electronic_noise_counts``: standard deviation of
    additive Gaussian electronic noise in counts, added after the blur. Both are ASSUMED
    values, not measurements of a scanner.
    """

    blur_sigma_px: float = 0.0
    electronic_noise_counts: float = 0.0

    def __post_init__(self):
        for value in (self.blur_sigma_px, self.electronic_noise_counts):
            if isinstance(value, bool) or not isinstance(value, int | float):
                raise ValueError("detector values must be numbers")
            if not math.isfinite(value) or value < 0:
                raise ValueError("detector blur and electronic noise must be finite, nonnegative")

    @property
    def ideal(self):
        return self.blur_sigma_px == 0 and self.electronic_noise_counts == 0


@dataclass(frozen=True)
class CTAcquisition:
    source_to_isocenter_m: float
    source_to_detector_m: float
    isocenter_m: tuple
    detector_rows: int
    detector_cols: int
    detector_pitch_m: tuple  # (column pitch u, row pitch v) at the detector
    projections: int
    rotation_time_s: float
    start_time_s: float
    kvp: int
    photons_per_ray: float
    noise: bool
    provenance: str
    start_angle_rad: float = 0.0
    schema: int = SCHEMA
    # Optional blocks (defaults reproduce the earlier single-source, full-rotation, mono model).
    # ``scan``: "full" = 2*pi; "short" = pi + fan angle from ``start_angle_rad``. ``projections``
    # is the TOTAL number of projection images over the scan arc, all sources together, ordered
    # by acquisition instant with the sources interleaved (index = instant * sources + source).
    # ``rotation_time_s`` is always the full-rotation time, so a short arc takes its
    # proportional time. ``sources`` = 2: a second source/detector pair of identical geometry
    # (a declared simplification; real dual-source systems differ in detector size) is rotated
    # by ``source_offset_deg`` and exposes at the same instants. Each source sweeps arc / sources;
    # the default offset (None) is that sweep, so the two sweeps are contiguous.
    scan: str = "full"
    sources: int = 1
    source_offset_deg: float | None = None
    spectrum: str = "mono"  # "poly": see ct/spectrum.py
    spectrum_bins: int = 10
    filtration_mm_al: float = 6.0
    water_correction: bool = True
    detector: DetectorModel = field(default_factory=DetectorModel)
    scatter: ScatterModel = field(default_factory=ScatterModel)
    fluence_profile: FluenceProfile = field(default_factory=FluenceProfile)
    exposure: ExposureModel = field(default_factory=ExposureModel)

    def __post_init__(self):
        for key, kind in (
            ("scatter", ScatterModel),
            ("fluence_profile", FluenceProfile),
            ("exposure", ExposureModel),
        ):
            if not isinstance(getattr(self, key), kind):
                raise ValueError(f"{key} needs {kind.__name__}")
        if self.fluence_profile.active and self.spectrum != "poly":
            raise ValueError("spectral fluence profile requires poly spectrum")
        if self.schema != SCHEMA:
            raise ValueError("Unsupported CT acquisition schema")
        positives = (
            self.source_to_isocenter_m,
            self.source_to_detector_m,
            self.rotation_time_s,
            self.photons_per_ray,
            *self.detector_pitch_m,
        )
        if not all(math.isfinite(v) and v > 0 for v in positives):
            raise ValueError("Distances, pitch, rotation time and photons must be finite positive")
        if self.source_to_detector_m <= self.source_to_isocenter_m:
            raise ValueError("Detector must lie beyond the isocenter")
        if len(self.detector_pitch_m) != 2 or len(self.isocenter_m) != 3:
            raise ValueError("Pitch is (u, v); isocenter is (x, y, z) metres")
        if not all(math.isfinite(v) for v in (*self.isocenter_m, self.start_time_s)):
            raise ValueError("Isocenter and start time must be finite")
        for count in (self.detector_rows, self.detector_cols, self.projections):
            if not isinstance(count, int) or count < 1:
                raise ValueError("Detector rows/cols and projections are positive integers")
        if self.kvp not in WATER_MU_PER_M:
            raise ValueError(f"kvp must be one of {tuple(WATER_MU_PER_M)}")
        if not self.provenance.strip():
            raise ValueError("Acquisition provenance is required")
        if not isinstance(self.noise, bool):
            raise ValueError("noise must be explicit true/false")
        if self.scan not in SCANS:
            raise ValueError(f"scan must be one of {SCANS}")
        if self.sources not in (1, 2) or isinstance(self.sources, bool):
            raise ValueError("sources must be 1 or 2")
        if self.projections % self.sources:
            raise ValueError("projections must be a multiple of sources")
        if self.exposure.duration_s > self.scan_duration_s / (self.projections / self.sources):
            raise ValueError("Exposure duration cannot exceed the interval between views")
        if self.source_offset_deg is not None:
            if self.sources == 1:
                raise ValueError("source_offset_deg needs sources = 2")
            if not math.isfinite(self.source_offset_deg) or not 0 < self.source_offset_deg < 360:
                raise ValueError("source_offset_deg must lie in (0, 360)")
        if self.spectrum not in SPECTRA:
            raise ValueError(f"spectrum must be one of {SPECTRA}")
        if not isinstance(self.spectrum_bins, int) or isinstance(self.spectrum_bins, bool):
            raise ValueError("spectrum_bins must be an integer")
        if not 2 <= self.spectrum_bins <= 64:
            raise ValueError("spectrum_bins must lie in [2, 64]")
        if not math.isfinite(self.filtration_mm_al) or self.filtration_mm_al < 0:
            raise ValueError("filtration_mm_al must be finite and nonnegative")
        if not isinstance(self.water_correction, bool):
            raise ValueError("water_correction must be explicit true/false")
        if not isinstance(self.detector, DetectorModel):
            raise ValueError("detector must be a DetectorModel")
        if self.detector.electronic_noise_counts > 0 and not self.noise:
            raise ValueError("electronic_noise_counts needs noise = true")

    @property
    def fan_half_angle_rad(self):
        """Half fan angle at the source of the flat detector edge."""
        half_width = self.detector_cols * self.detector_pitch_m[0] / 2
        return math.atan(half_width / self.source_to_detector_m)

    @property
    def arc_rad(self):
        """Angular range the scan covers: 2*pi, or pi + the full fan angle for a short scan."""
        return 2 * np.pi if self.scan == "full" else np.pi + 2 * self.fan_half_angle_rad

    @property
    def sweep_rad(self):
        """Angle swept by each source."""
        return self.arc_rad / self.sources

    @property
    def source_offset_rad(self):
        if self.sources == 1:
            return 0.0
        if self.source_offset_deg is None:
            return self.sweep_rad
        return math.radians(self.source_offset_deg)

    @property
    def angular_step_rad(self):
        """Angular step of each source (equal to the union spacing for contiguous sweeps)."""
        return self.sweep_rad / (self.projections // self.sources)

    @property
    def source_index(self):
        return np.arange(self.projections) % self.sources

    @property
    def angles_rad(self):
        """Source angle of every projection (first source: start + sweep * i / M)."""
        per_source = self.projections // self.sources
        instant = np.arange(self.projections) // self.sources
        base = self.start_angle_rad + self.sweep_rad * instant / per_source
        return base + self.source_index * self.source_offset_rad

    @property
    def times_s(self):
        """Projection i is acquired at start + rotation * (angle swept) / 2*pi.

        For the default single-source full rotation this is start + rotation * i / projections.
        Both sources expose at the same instant.
        """
        per_source = self.projections // self.sources
        instant = np.arange(self.projections) // self.sources
        fraction = self.sweep_rad / (2 * np.pi)
        return self.start_time_s + self.rotation_time_s * instant * fraction / per_source

    @property
    def scan_duration_s(self):
        return self.rotation_time_s * self.arc_rad / (2 * np.pi) / self.sources

    def to_dict(self):
        """Optional blocks equal to their defaults are omitted, so old files keep their identity."""
        values = asdict(self)
        for key, default in _OPTIONAL_DEFAULTS.items():
            if values[key] == default:
                del values[key]
        if self.detector.ideal:
            values.pop("detector", None)
        for key, default in (
            ("scatter", ScatterModel()),
            ("fluence_profile", FluenceProfile()),
            ("exposure", ExposureModel()),
        ):
            if getattr(self, key) == default:
                values.pop(key, None)
        return values

    def identity(self):
        return hashlib.sha256(json.dumps(self.to_dict(), sort_keys=True).encode()).hexdigest()

    @classmethod
    def from_dict(cls, values):
        values = dict(values)
        for key in ("isocenter_m", "detector_pitch_m"):
            if key in values:
                values[key] = tuple(values[key])
        for key, kind in (
            ("scatter", ScatterModel),
            ("fluence_profile", FluenceProfile),
            ("exposure", ExposureModel),
        ):
            if key in values:
                if not isinstance(values[key], dict):
                    raise ValueError(f"{key}: object expected")
                unknown = set(values[key]) - set(kind.__dataclass_fields__)
                if unknown:
                    raise ValueError(f"{key}: unknown keys {sorted(unknown)}")
                values[key] = kind(**values[key])
        if "detector" in values:
            unknown = set(values["detector"]) - set(DetectorModel.__dataclass_fields__)
            if unknown:
                raise ValueError(f"detector: unknown keys {sorted(unknown)}")
            values["detector"] = DetectorModel(**values["detector"])
        return cls(**values)


def load_acquisition(path):
    data = Path(path).read_bytes()
    acquisition = CTAcquisition.from_dict(json.loads(data))
    return acquisition, hashlib.sha256(data).hexdigest()
