"""The continuous parameters of a shape variant (``core/shape_variant.py``); no array imports."""

import dataclasses
import hashlib
import json
import math


@dataclasses.dataclass(frozen=True)
class ShapeSpec:
    """Continuous variant parameters; the defaults reproduce the base geometry."""

    lv_wall_factor: float = 1.0
    rv_wall_factor: float = 1.0
    lv_volume_factor: float = 1.0
    rv_volume_factor: float = 1.0
    la_volume_factor: float = 1.0
    ra_volume_factor: float = 1.0
    global_scale: float = 1.0
    long_axis_factor: float = 1.0
    short_axis_factor: float = 1.0
    twist_deg: float = 0.0
    apex_shift_mm: tuple = (0.0, 0.0)  # towards the RV (septal), and anterior
    random_amplitude_mm: float = 0.0
    random_sigma_mm: float = 25.0
    random_seed: int = 0
    # fraction of a wall change taken on the endocardial side (the rest on the outer side)
    wall_endo_fraction: float = 0.6
    # LA wall and Bachmann's bundle; conduction speed goes about as its square root
    la_conductivity_factor: float = 1.0

    def __post_init__(self):
        for field in dataclasses.fields(self):
            value = getattr(self, field.name)
            for item in value if isinstance(value, (tuple, list)) else (value,):
                if not math.isfinite(float(item)):
                    raise ValueError(f"{field.name} must be finite")
        for name in (
            "lv_wall_factor",
            "rv_wall_factor",
            "lv_volume_factor",
            "rv_volume_factor",
            "la_volume_factor",
            "ra_volume_factor",
            "global_scale",
            "long_axis_factor",
            "short_axis_factor",
            "la_conductivity_factor",
        ):
            if getattr(self, name) <= 0:
                raise ValueError(f"{name} must be positive")
        if len(self.apex_shift_mm) != 2:
            raise ValueError("apex_shift_mm has two components")
        if isinstance(self.random_seed, bool) or not isinstance(self.random_seed, int):
            raise ValueError(f"random_seed must be an integer, not {self.random_seed!r}")
        if self.random_sigma_mm <= 0 or self.random_amplitude_mm < 0:
            raise ValueError("random_sigma_mm must be positive, random_amplitude_mm not negative")
        if not 0.0 <= self.wall_endo_fraction <= 1.0:
            raise ValueError("wall_endo_fraction is a fraction")

    @classmethod
    def from_dict(cls, values):
        names = {field.name for field in dataclasses.fields(cls)}
        unknown = set(values) - names
        if unknown:
            raise ValueError(f"Unknown shape parameters: {sorted(unknown)}")
        values = dict(values)
        if "apex_shift_mm" in values:
            shift = values["apex_shift_mm"]
            if not isinstance(shift, tuple | list):
                raise ValueError(f"apex_shift_mm has two components, not {shift!r}")
            values["apex_shift_mm"] = tuple(float(v) for v in shift)
        return cls(**values)

    def to_dict(self):
        record = dataclasses.asdict(self)
        record["apex_shift_mm"] = list(self.apex_shift_mm)
        return record

    def sha256(self):
        text = json.dumps(self.to_dict(), sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(text.encode()).hexdigest()

    def label(self):
        """Short description of the changed parameters, for run lists."""
        names = {
            "lv_wall_factor": "LV wall",
            "rv_wall_factor": "RV wall",
            "lv_volume_factor": "LV volume",
            "rv_volume_factor": "RV volume",
            "la_volume_factor": "LA volume",
            "ra_volume_factor": "RA volume",
            "global_scale": "scale",
            "long_axis_factor": "long axis",
            "short_axis_factor": "short axis",
            "la_conductivity_factor": "LA conductivity",
        }
        parts = [
            f"{title} \u00d7{getattr(self, name):g}"
            for name, title in names.items()
            if getattr(self, name) != 1.0
        ]
        if self.twist_deg:
            parts.append(f"twist {self.twist_deg:g}\u00b0")
        if any(self.apex_shift_mm):
            parts.append(f"apex shift {self.apex_shift_mm[0]:g}, {self.apex_shift_mm[1]:g} mm")
        if self.random_amplitude_mm:
            parts.append(
                f"random {self.random_amplitude_mm:g} mm/{self.random_sigma_mm:g} mm "
                f"seed {self.random_seed}"
            )
        return ", ".join(parts) or "base shape"

    def is_identity(self):
        return self == dataclasses.replace(
            ShapeSpec(),
            random_sigma_mm=self.random_sigma_mm,
            random_seed=self.random_seed,
            wall_endo_fraction=self.wall_endo_fraction,
        )
