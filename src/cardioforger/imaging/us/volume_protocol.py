"""Versioned snapshot-volume geometry; independent of the earlier swept probe."""

import hashlib
import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np


@dataclass(frozen=True)
class VolumeSpec:
    """Output order is [time, range, azimuth, elevation], lengths in metres."""

    near_m: float
    far_m: float
    radial_samples: int = 512
    azimuth_lines: int = 64
    elevation_lines: int = 32
    azimuth_span_deg: float = 60.0
    elevation_span_deg: float = 60.0
    start_time_s: float = 0.0
    volumes: int = 1
    volume_interval_s: float = 0.04
    schema: int = 1
    kind: str = "coherent_psf_volume"
    time_policy: str = "volume_snapshot"
    geometry: str = "sector_stack"

    def __post_init__(self):
        if self.schema != 1 or isinstance(self.schema, bool):
            raise ValueError("Unsupported volume schema")
        if self.kind != "coherent_psf_volume" or self.time_policy != "volume_snapshot":
            raise ValueError("Unsupported volume formation/time policy")
        if self.geometry not in ("sector_stack", "gnomonic_pyramid"):
            raise ValueError("Unsupported volume beamspace geometry")
        for key in (
            "near_m",
            "far_m",
            "start_time_s",
            "volume_interval_s",
            "azimuth_span_deg",
            "elevation_span_deg",
        ):
            v = getattr(self, key)
            if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v):
                raise ValueError(f"{key}: finite number required")
        if not 0 <= self.near_m < self.far_m or self.volume_interval_s <= 0:
            raise ValueError("Invalid radial bounds or volume interval")
        for key in ("azimuth_span_deg", "elevation_span_deg"):
            if not 0 < getattr(self, key) < 120:
                raise ValueError(f"{key}: must lie in (0,120)")
        for key in ("radial_samples", "azimuth_lines", "elevation_lines", "volumes"):
            v = getattr(self, key)
            minimum = 1 if key == "volumes" else 2
            if isinstance(v, bool) or not isinstance(v, int) or v < minimum:
                raise ValueError(f"{key}: integer >= {minimum} required")

    @property
    def shape(self):
        return self.radial_samples, self.azimuth_lines, self.elevation_lines

    @property
    def times_s(self):
        return self.start_time_s + np.arange(self.volumes) * self.volume_interval_s

    def coordinates(self):
        return (
            np.linspace(self.near_m, self.far_m, self.radial_samples),
            np.linspace(-1, 1, self.azimuth_lines) * math.radians(self.azimuth_span_deg) / 2,
            np.linspace(-1, 1, self.elevation_lines) * math.radians(self.elevation_span_deg) / 2,
        )

    def require_saved_times(self, saved_times_s, tolerance_s=1e-9):
        """Return exact saved indices; never invent/interpolate missing valve states."""
        times = np.asarray(saved_times_s, dtype=float)
        if times.ndim != 1 or not len(times) or not np.isfinite(times).all():
            raise ValueError("Saved times must be a finite nonempty vector")
        if np.any(np.diff(times) <= 0):
            raise ValueError("Saved times must be strictly increasing")
        if not math.isfinite(tolerance_s) or not 0 <= tolerance_s <= 1e-9:
            raise ValueError("Exact-clock tolerance must lie in [0,1e-9] seconds")
        indices = []
        for t in self.times_s:
            i = int(np.argmin(abs(times - t)))
            if abs(times[i] - t) > tolerance_s:
                raise ValueError(f"No exact saved volume state at {t:.12g} s")
            indices.append(i)
        return np.asarray(indices, dtype=np.int64)

    def to_dict(self):
        return asdict(self)

    def identity(self):
        return hashlib.sha256(json.dumps(self.to_dict(), sort_keys=True).encode()).hexdigest()

    @classmethod
    def load(cls, path):
        return cls.from_dict(json.loads(Path(path).read_text()))

    @classmethod
    def from_dict(cls, data):
        # The initial archived acquisition predates the sector-stack prescription.
        # Never reinterpret its coordinates when checking/reading that artifact.
        return cls(**({"geometry": "gnomonic_pyramid"} | data))
