"""Independent source/propagation controls for the experimental ultrasound preset.

Zero-valued additions recover the explicit reference model. These are model
parameters, not display filters or a claim of scanner calibration. Existing
protocols omit this block and retain their serialized identity.
"""

import hashlib
import json
import math
from dataclasses import asdict, dataclass, fields, replace

from cardioforger.imaging.materials import _finite, _keys


@dataclass(frozen=True)
class USRealism:
    physical_transmit: float = 0.0
    myocardial_delay: float = 0.0
    receive_shadow: float = 0.0
    finite_elevation: float = 0.0
    pressure_boundary: float = 0.0
    myocardial_compartments: float = 0.0
    pericardial_ownership: bool = False
    pericardial_outer_layer: float = 0.0
    pericardial_inner_layers: float = 1.0
    thorax_coverage: float = 0.0
    wall_blood_refill: float = 0.0
    fibre_strength: float = 1.0
    myocardial_strength: float = 1.0
    temporal_mode: str = "per_transmit"
    path_backend: str = "boundary"
    path_step_m: float = 0.0005
    voxel_m: float = 0.0005

    def __post_init__(self):
        for entry in fields(self):
            if entry.name in ("temporal_mode", "path_backend", "pericardial_ownership"):
                continue
            _finite(getattr(self, entry.name), f"realism.{entry.name}", nonnegative=True)
        for key in ("physical_transmit", "receive_shadow", "thorax_coverage"):
            if getattr(self, key) > 1:
                raise ValueError(f"realism.{key} must lie in [0, 1]")
        if self.myocardial_delay > 2:
            raise ValueError("realism.myocardial_delay must lie in [0, 2]")
        if self.wall_blood_refill >= 1:
            raise ValueError("realism.wall_blood_refill must lie in [0, 1)")
        if not isinstance(self.pericardial_ownership, bool):
            raise ValueError("realism.pericardial_ownership must be true or false")
        if self.temporal_mode not in ("per_transmit", "frame_snapshot"):
            raise ValueError("realism.temporal_mode must be per_transmit or frame_snapshot")
        if self.path_backend not in ("boundary", "voxel", "tetrahedral"):
            raise ValueError("realism.path_backend must be boundary, voxel or tetrahedral")
        for name in ("path_step_m", "voxel_m"):
            _finite(getattr(self, name), f"realism.{name}", positive=True)

    def to_dict(self):
        values = asdict(self)
        if self.pericardial_inner_layers == 1:
            # The factor is a later addition: protocols that leave it at the unscaled 1
            # keep the serialized form, and so the identity, they had before it existed.
            del values["pericardial_inner_layers"]
        return values

    @classmethod
    def from_dict(cls, values):
        _keys(values, (), tuple(f.name for f in fields(cls)), "realism")
        return cls(**values)


def source_materials(materials, settings):
    """Scale the declared myocardial source strength and fiber contrast, once.

    These alter source parameters before sampling. Tissue speed, impedance,
    geometry, exposure and receiver noise are unchanged.
    """
    if settings.fibre_strength == settings.myocardial_strength == 1:
        return materials
    properties = materials.properties
    role = properties.roles["myocardium"]
    role = replace(
        role,
        diffuse_rms_relative=role.diffuse_rms_relative * settings.myocardial_strength,
        backscatter_anisotropy_db=role.backscatter_anisotropy_db * settings.fibre_strength,
    )
    return _with_roles(materials, {**properties.roles, "myocardium": role})


def material_scales(materials, scales):
    """Apply native role scales after the fitted anatomy has bound its acoustic table."""
    roles = dict(materials.properties.roles)
    for (name, field), value in scales.items():
        if field not in (
            "density_kg_m3",
            "sound_speed_m_s",
            "attenuation_db_cm_at_1mhz",
            "attenuation_power",
            "backscatter_anisotropy_db",
        ):
            raise ValueError(f"Unsupported ultrasound material field {field}")
        factor = _finite(value, f"{name}.{field} scale", positive=True)
        role = roles[name]
        roles[name] = replace(role, **{field: getattr(role, field) * factor})
    return _with_roles(materials, roles) if scales else materials


def _with_roles(materials, roles):
    properties = materials.properties
    effective = replace(properties, roles=roles, sha256="")
    identity = hashlib.sha256(
        json.dumps(
            effective.to_dict(), sort_keys=True, separators=(",", ":"), allow_nan=False
        ).encode()
    ).hexdigest()
    return replace(materials, properties=replace(effective, sha256=identity))


# Existing effects retain their physical protocol parameters. The command-line
# aliases provide one scalar per effect; no shared strength or image blending.
SCALAR_ALIASES = {
    "myocardial_spectrum": ("myocardial_backscatter_power", 3.9),
    "receiver_rolloff": ("receive_low_frequency_rolloff_hz", 1e6),
    "blood_subgrid": ("blood_subgrid", 0.1),
    "blood_refill": ("blood_reseed_threshold", 0.75),
}


def apply_overrides(protocol, overrides):
    """Apply NAME=VALUE controls before preparation and identity hashing."""
    result = protocol
    for item in overrides:
        name, separator, text = item.partition("=")
        if not separator:
            raise ValueError("--us-effect requires NAME=VALUE")
        try:
            value = float(text)
        except ValueError as error:
            raise ValueError(f"--us-effect {name}: numeric value required") from error
        _finite(value, f"--us-effect {name}", nonnegative=True)
        if name in SCALAR_ALIASES:
            field_name, scale = SCALAR_ALIASES[name]
            result = replace(result, **{field_name: value * scale})
        elif name == "reverberation":
            result = replace(result, reverberation=replace(result.reverberation, strength=value))
        elif name == "aberration":
            result = replace(
                result, aberration=replace(result.aberration, delay_rms_s=value * 20e-9)
            )
        elif name == "receiver_noise":
            result = replace(
                result, receive_noise_db=None if value == 0 else -85 + 20 * math.log10(value)
            )
        elif name in {f.name for f in fields(USRealism)} - {"temporal_mode", "path_backend"}:
            if name == "pericardial_ownership":
                if value not in (0, 1):
                    raise ValueError("pericardial_ownership is a geometry switch: use 0 or 1")
                value = bool(value)
            result = replace(result, realism=replace(result.realism, **{name: value}))
        else:
            raise ValueError(f"Unknown ultrasound effect {name!r}")
    return result
