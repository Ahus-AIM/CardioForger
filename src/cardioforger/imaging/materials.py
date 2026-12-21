"""Role assignment (mesh part -> tissue role) and modality properties (role -> values).

Both are strict JSON schemas (schema 1). Unknown keys, unknown roles, missing
provenance and incomplete coverage fail loudly. The sha256 of each file is kept
for metadata. Role names stay compatible with the sibling ultrasound catalog
(``TISSUES`` / ``SOURCE_ROLES``); the catalog is not imported.
"""

import hashlib
import json
import math
from dataclasses import dataclass, field
from importlib import resources
from pathlib import Path

from cardioforger.imaging import parts as mesh_parts

CORE_ROLES = (
    "myocardium",
    "blood",
    "valve",
    "fat",
    "muscle",
    "skin",
    "vessel_wall",
    "connective",
    "rib",
    "lung",
    "pericardial_surface",
    "serous_fluid",
    "closure_unknown",
    "vessel_unknown",
    "surround_unknown",
    "air",
    "bone",
    "liver",
)
ROLES = CORE_ROLES + tuple(
    name for name in mesh_parts.CHEST_MATERIAL_NAMES if name not in CORE_ROLES
)
US_ONLY_ROLES = ("us_water",)
# Explicit MR ownership split; no assignment or material default uses it.
MR_ONLY_ROLES = ("chest_adipose",)
SCHEMA = 1
KVP_VALUES = (80, 100, 120, 140)
CT_IODINE_COMPARTMENTS = frozenset(
    (
        *mesh_parts.CHAMBERS,
        "aorta",
        "pulmonary",
        "portal_splenic_lumen",
        "intrahepatic_lumen_untyped",
    )
)


def default_config_path(name):
    return Path(str(resources.files("cardioforger.imaging") / "configs" / name))


def _read(path):
    data = Path(path).read_bytes()
    return json.loads(data), hashlib.sha256(data).hexdigest()


def _keys(values, required, optional, where):
    if not isinstance(values, dict):
        raise ValueError(f"{where}: object expected")
    missing = set(required) - set(values)
    unknown = set(values) - set(required) - set(optional)
    if missing or unknown:
        raise ValueError(f"{where}: missing {sorted(missing)}, unknown {sorted(unknown)}")


def _finite(value, where, *, positive=False, nonnegative=False):
    if isinstance(value, bool) or not isinstance(value, int | float) or not math.isfinite(value):
        raise ValueError(f"{where}: finite number required")
    if positive and value <= 0:
        raise ValueError(f"{where}: must be positive")
    if nonnegative and value < 0:
        raise ValueError(f"{where}: must be nonnegative")
    return float(value)


def _text(value, where):
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{where}: non-empty text required")
    return value


def _check_role(role, where, *, allow_us_only=False, allow_mr_only=False):
    known = (
        ROLES + (US_ONLY_ROLES if allow_us_only else ()) + (MR_ONLY_ROLES if allow_mr_only else ())
    )
    if role not in known:
        raise ValueError(f"{where}: unknown role {role!r}; known roles {known}")


@dataclass(frozen=True)
class PartRole:
    """``chamber`` names a cavity; ``contrast_compartment`` selects the CT contrast
    timing or explicit iodine concentration (defaults to the chamber)."""

    role: str
    chamber: str | None = None
    lumen_proxy: bool = False
    wall_band_m: float | None = None
    contrast_compartment: str | None = None

    def __post_init__(self):
        # Assignment tokens are modality-neutral; each material catalogue also
        # enforces its own modality-specific role vocabulary.
        _check_role(self.role, "part", allow_us_only=True, allow_mr_only=True)
        if self.chamber is not None and self.chamber not in mesh_parts.CHAMBERS:
            raise ValueError(f"Unknown chamber {self.chamber!r}")
        if self.contrast_compartment is not None:
            _text(self.contrast_compartment, "contrast_compartment")
        # 0 declares a wall-free passage; RoleAssignment admits it for label38 only.
        if self.lumen_proxy and (
            self.wall_band_m is None or not 0 <= self.wall_band_m < float("inf")
        ):
            raise ValueError("A lumen proxy needs an explicit positive wall_band_m")
        if not self.lumen_proxy and self.wall_band_m is not None:
            raise ValueError("wall_band_m is only valid with lumen_proxy")


@dataclass(frozen=True)
class RoleAssignment:
    parts: dict
    provenance: str
    schema: int = SCHEMA
    sha256: str = field(default="", compare=False)

    def __post_init__(self):
        if self.schema != SCHEMA:
            raise ValueError("Unsupported role assignment schema")
        _text(self.provenance, "provenance")
        known = set(mesh_parts.part_names())
        for name, part in self.parts.items():
            if name not in known:
                raise ValueError(f"Unknown mesh part {name!r}")
            if not isinstance(part, PartRole):
                raise ValueError("Parts must be PartRole")
            if part.lumen_proxy and name not in {str(x) for x in mesh_parts.LUMEN_PROXY_LABELS}:
                raise ValueError(f"lumen_proxy is only valid for labels 34-39, not {name!r}")
            if (
                part.lumen_proxy
                and part.wall_band_m == 0
                and name not in {str(x) for x in mesh_parts.WALL_FREE_PROXY_LABELS}
            ):
                raise ValueError(
                    f"A lumen proxy needs an explicit positive wall_band_m ({name!r}); "
                    "only label38 may declare 0 (no wall)"
                )
            if part.chamber is not None and name.startswith("lumen:"):
                suffix = name[6:]
                if suffix in mesh_parts.CHAMBERS and part.chamber != suffix:
                    raise ValueError(f"{name} cannot carry chamber {part.chamber}")
        for label in mesh_parts.LUMEN_PROXY_LABELS:
            proxy = self.parts.get(str(label))
            if proxy is not None and proxy.lumen_proxy and f"lumen:{label}" not in self.parts:
                raise ValueError(f"Lumen proxy {label} needs a role for 'lumen:{label}'")
        required = [str(x) for x in mesh_parts.REQUIRED_LABELS] + list(mesh_parts.CHAMBER_LUMEN_IDS)
        absent = [name for name in required if name not in self.parts]
        if absent:
            raise ValueError(f"Role assignment lacks parts {absent}")

    def wall_bands_m(self):
        return {
            int(name): part.wall_band_m for name, part in self.parts.items() if part.lumen_proxy
        }

    def used_roles(self):
        # Interiors of a proxy are only present when the proxy is declared.
        banded = {f"lumen:{label}" for label in self.wall_bands_m()}
        return sorted(
            {
                p.role
                for n, p in self.parts.items()
                if not (n.startswith("lumen:") and n[6:].isdigit() and n not in banded)
            }
        )

    def to_dict(self):
        parts = {}
        for name, part in self.parts.items():
            entry = {"role": part.role}
            if part.chamber is not None:
                entry["chamber"] = part.chamber
            if part.lumen_proxy:
                entry.update(lumen_proxy=True, wall_band_m=part.wall_band_m)
            if part.contrast_compartment is not None:
                entry["contrast_compartment"] = part.contrast_compartment
            parts[name] = entry
        return {"schema": self.schema, "provenance": self.provenance, "parts": parts}

    @classmethod
    def from_dict(cls, values, sha256=""):
        _keys(values, ("schema", "provenance", "parts"), (), "role assignment")
        parts = {}
        for name, entry in values["parts"].items():
            _keys(
                entry,
                ("role",),
                ("chamber", "lumen_proxy", "wall_band_m", "contrast_compartment"),
                f"part {name}",
            )
            band = entry.get("wall_band_m")
            parts[name] = PartRole(
                entry["role"],
                entry.get("chamber"),
                bool(entry.get("lumen_proxy", False)),
                None
                if band is None
                else _finite(
                    band,
                    f"part {name} wall_band_m",
                    positive=name not in {str(x) for x in mesh_parts.WALL_FREE_PROXY_LABELS},
                    nonnegative=True,
                ),
                entry.get("contrast_compartment"),
            )
        return cls(parts, values["provenance"], values["schema"], sha256)


def load_role_assignment(path):
    values, digest = _read(path)
    return RoleAssignment.from_dict(values, digest)


CONTRAST_CURVES = ("linear", "gamma_variate")


@dataclass(frozen=True)
class CTContrast:
    """Enhancement per blood compartment. ``chamber_delays_s`` lists the compartments
    that enhance (chambers LV/RA/RV/LA or named compartments such as ``aorta``) with their
    arrival time (the instant enhancement starts); a compartment not listed stays at the base
    HU, which is how an arterial phase leaves the right heart unenhanced. ``phase`` is a label.

    ``curve`` selects the time course after arrival, ``tau = t - arrival``:

    * ``"linear"`` (default, the earlier form): linear rise over ``rise_s`` to ``peak_hu``, then
      a plateau (a reproducible steady phase).
    * ``"gamma_variate"``: the indicator-dilution gamma variate (Thompson et al. 1964),
      ``enhancement = (peak_hu - base) * (tau / tp)^a * exp(a (1 - tau / tp))`` for ``tau >= 0``
      with ``tp = peak_time_s`` the time from arrival to the peak and ``a = tp / washout_s``,
      where ``washout_s`` is the exponential washout time constant of the decaying limb
      (``beta`` of the usual ``tau^a exp(-tau / beta)`` form, so ``tp = a * beta``). The curve
      peaks exactly at ``peak_hu`` and returns to the base HU; recirculation, mixing along the
      chamber and dispersion between compartments are not modeled (each compartment follows the
      same curve shifted by its arrival).
    """

    peak_hu: float
    chamber_delays_s: dict
    rise_s: float | None = None
    phase: str = "unspecified"
    curve: str = "linear"
    peak_time_s: float | None = None
    washout_s: float | None = None

    def __post_init__(self):
        _finite(self.peak_hu, "contrast peak_hu")
        if self.curve not in CONTRAST_CURVES:
            raise ValueError(f"contrast curve must be one of {CONTRAST_CURVES}")
        if self.curve == "linear":
            if self.rise_s is None or self.peak_time_s is not None or self.washout_s is not None:
                raise ValueError("A linear contrast curve takes rise_s only")
            _finite(self.rise_s, "contrast rise_s", positive=True)
        else:
            if self.rise_s is not None or self.peak_time_s is None or self.washout_s is None:
                raise ValueError("A gamma-variate contrast curve takes peak_time_s and washout_s")
            _finite(self.peak_time_s, "contrast peak_time_s", positive=True)
            _finite(self.washout_s, "contrast washout_s", positive=True)
        if not self.chamber_delays_s:
            raise ValueError("chamber_delays_s must list at least one enhanced compartment")
        for name, value in self.chamber_delays_s.items():
            _text(name, "contrast compartment name")
            _finite(value, "chamber delay")
        _text(self.phase, "contrast phase")

    def enhancement_fraction(self, tau_s):
        """Fraction of the peak enhancement ``tau_s`` seconds after arrival (0 before it)."""
        tau = float(tau_s)
        if self.curve == "linear":
            return min(max(tau / self.rise_s, 0.0), 1.0)
        if tau <= 0:
            return 0.0
        shape = self.peak_time_s / self.washout_s
        ratio = tau / self.peak_time_s
        return math.exp(shape * (math.log(ratio) + 1.0 - ratio))

    def hu(self, base_hu, compartment, time_s):
        """HU of a compartment at ``time_s``: base plus the enhancement curve times the peak."""
        if compartment is None or compartment not in self.chamber_delays_s:
            return base_hu
        delay = self.chamber_delays_s[compartment]
        if self.curve == "linear":
            ramp = min(max((time_s - delay) / self.rise_s, 0.0), 1.0)
            return base_hu + (self.peak_hu - base_hu) * ramp
        return base_hu + (self.peak_hu - base_hu) * self.enhancement_fraction(time_s - delay)


@dataclass(frozen=True)
class CTRole:
    hu: float
    provenance: str
    contrast: CTContrast | None = None
    iodine_mg_ml: float | None = None  # explicit additive iodine; HU is the carrier only
    iodine_mg_ml_by_compartment: dict[str, float] = field(default_factory=dict)

    def __post_init__(self):
        if not -1024 <= _finite(self.hu, "hu") <= 4000:
            raise ValueError("HU outside [-1024, 4000]")
        _text(self.provenance, "role provenance")
        if self.iodine_mg_ml is not None and _finite(self.iodine_mg_ml, "iodine_mg_ml") < 0:
            raise ValueError("iodine_mg_ml must be nonnegative")
        if not isinstance(self.iodine_mg_ml_by_compartment, dict):
            raise ValueError("iodine_mg_ml_by_compartment must be an object")
        for name, value in self.iodine_mg_ml_by_compartment.items():
            _text(name, "iodine compartment")
            if name not in CT_IODINE_COMPARTMENTS:
                raise ValueError(f"Unknown iodine compartment: {name}")
            _finite(value, "compartment iodine_mg_ml", nonnegative=True)
        if self.has_iodine and self.contrast is not None:
            raise ValueError("Explicit iodine and legacy HU contrast cannot be combined")

    @property
    def has_iodine(self):
        return self.iodine_mg_ml is not None or bool(self.iodine_mg_ml_by_compartment)

    def iodine_for(self, compartment):
        """Fixed acquisition-phase concentration; unlisted parts retain the role fallback."""
        return self.iodine_mg_ml_by_compartment.get(compartment, self.iodine_mg_ml or 0.0)


def part_contrast_compartment(name, part):
    if name.startswith("lumen:") and name[6:] in mesh_parts.CHAMBERS:
        return part.contrast_compartment or name[6:]
    return part.contrast_compartment or part.chamber


@dataclass(frozen=True)
class CTMaterials:
    kvp: int
    roles: dict
    modality: str = "ct"
    schema: int = SCHEMA
    sha256: str = field(default="", compare=False)

    def __post_init__(self):
        if self.schema != SCHEMA or self.modality != "ct":
            raise ValueError("Unsupported CT materials schema/modality")
        if self.kvp not in KVP_VALUES:
            raise ValueError(f"kvp must be one of {KVP_VALUES}")
        for name, role in self.roles.items():
            _check_role(name, "CT roles")
            if not isinstance(role, CTRole):
                raise ValueError("CT roles must be CTRole")
        for name, role in self.roles.items():
            if role.contrast is not None and name != "blood":
                raise ValueError("Contrast enhancement is defined for the blood role only")

    def to_dict(self):
        roles = {}
        for name, role in self.roles.items():
            entry = {"hu": role.hu, "provenance": role.provenance}
            if role.iodine_mg_ml is not None:
                entry["iodine_mg_ml"] = role.iodine_mg_ml
            if role.iodine_mg_ml_by_compartment:
                entry["iodine_mg_ml_by_compartment"] = dict(role.iodine_mg_ml_by_compartment)
            if role.contrast is not None:
                contrast = role.contrast
                entry["contrast"] = {
                    "peak_hu": contrast.peak_hu,
                    "chamber_delays_s": dict(contrast.chamber_delays_s),
                    "phase": contrast.phase,
                }
                if contrast.curve == "linear":
                    entry["contrast"]["rise_s"] = contrast.rise_s
                else:
                    entry["contrast"].update(
                        curve=contrast.curve,
                        peak_time_s=contrast.peak_time_s,
                        washout_s=contrast.washout_s,
                    )
            roles[name] = entry
        return {"schema": self.schema, "modality": "ct", "kvp": self.kvp, "roles": roles}

    @classmethod
    def from_dict(cls, values, sha256=""):
        _keys(values, ("schema", "modality", "kvp", "roles"), (), "CT materials")
        roles = {}
        for name, entry in values["roles"].items():
            _keys(
                entry,
                ("hu", "provenance"),
                ("contrast", "iodine_mg_ml", "iodine_mg_ml_by_compartment"),
                f"CT role {name}",
            )
            contrast = entry.get("contrast")
            if contrast is not None:
                _keys(
                    contrast,
                    ("peak_hu", "chamber_delays_s"),
                    ("rise_s", "phase", "curve", "peak_time_s", "washout_s"),
                    "contrast",
                )
                contrast = CTContrast(**contrast)
            roles[name] = CTRole(
                entry["hu"],
                entry["provenance"],
                contrast,
                entry.get("iodine_mg_ml"),
                entry.get("iodine_mg_ml_by_compartment", {}),
            )
        return cls(values["kvp"], roles, values["modality"], values["schema"], sha256)

    def hu_by_part(self, assignment, time_s):
        """Part name -> HU at ``time_s``; blood parts follow their contrast compartment."""
        table = {}
        for name, part in assignment.parts.items():
            role = self.roles[part.role]
            compartment = part_contrast_compartment(name, part)
            table[name] = (
                role.hu if role.contrast is None else role.contrast.hu(role.hu, compartment, time_s)
            )
        return table

    def iodine_by_part(self, assignment):
        return {
            name: self.roles[part.role].iodine_for(part_contrast_compartment(name, part))
            for name, part in assignment.parts.items()
        }


def load_ct_materials(path):
    values, digest = _read(path)
    return CTMaterials.from_dict(values, digest)


@dataclass(frozen=True)
class AcousticRole:
    density_kg_m3: float
    sound_speed_m_s: float
    attenuation_db_cm_at_1mhz: float
    attenuation_power: float
    diffuse_rms_relative: float
    provenance: str
    # Optional: amplitude loss (dB) of the volume backscatter when insonified along the
    # fibers relative to across them; 0 (default) means isotropic.
    backscatter_anisotropy_db: float = 0.0
    backscatter_anisotropy_model: str = "cosine_squared"

    def __post_init__(self):
        for key in ("density_kg_m3", "sound_speed_m_s", "attenuation_power"):
            _finite(getattr(self, key), key, positive=True)
        for key in (
            "attenuation_db_cm_at_1mhz",
            "diffuse_rms_relative",
            "backscatter_anisotropy_db",
        ):
            _finite(getattr(self, key), key, nonnegative=True)
        if self.backscatter_anisotropy_model not in ("cosine_squared", "yociss_fei_2021"):
            raise ValueError("Unknown backscatter anisotropy model")
        _text(self.provenance, "role provenance")


@dataclass(frozen=True)
class AcousticMaterials:
    roles: dict
    modality: str = "ultrasound"
    schema: int = SCHEMA
    sha256: str = field(default="", compare=False)

    def __post_init__(self):
        if self.schema != SCHEMA or self.modality != "ultrasound":
            raise ValueError("Unsupported acoustic materials schema/modality")
        for name, role in self.roles.items():
            _check_role(name, "acoustic roles", allow_us_only=True)
            if not isinstance(role, AcousticRole):
                raise ValueError("Acoustic roles must be AcousticRole")

    @classmethod
    def from_dict(cls, values, sha256=""):
        _keys(values, ("schema", "modality", "roles"), (), "acoustic materials")
        roles = {}
        for name, entry in values["roles"].items():
            _keys(
                entry,
                [
                    k
                    for k in AcousticRole.__dataclass_fields__
                    if k not in ("backscatter_anisotropy_db", "backscatter_anisotropy_model")
                ],
                ("backscatter_anisotropy_db", "backscatter_anisotropy_model"),
                f"acoustic role {name}",
            )
            roles[name] = AcousticRole(**entry)
        return cls(roles, values["modality"], values["schema"], sha256)

    def to_dict(self):
        return {
            "schema": self.schema,
            "modality": self.modality,
            "roles": {
                n: {
                    k: v
                    for k, v in vars(r).items()
                    if k != "backscatter_anisotropy_model" or v != "cosine_squared"
                }
                for n, r in self.roles.items()
            },
        }


def load_acoustic_materials(path):
    values, digest = _read(path)
    return AcousticMaterials.from_dict(values, digest)


FIELD_STRENGTHS_T = (1.5, 3.0)


@dataclass(frozen=True)
class MRRole:
    """Prior tissue characteriztics at the file's field strength (never measured here)."""

    pd_relative: float
    t1_ms: float
    t2_ms: float
    t2star_ms: float
    provenance: str
    chemical_shift_ppm: float = 0.0

    def __post_init__(self):
        if not 0 < _finite(self.pd_relative, "pd_relative") <= 1:
            raise ValueError("pd_relative must lie in (0, 1]")
        for key in ("t1_ms", "t2_ms", "t2star_ms"):
            _finite(getattr(self, key), key, positive=True)
        if self.t2star_ms > self.t2_ms:
            raise ValueError("t2star_ms cannot exceed t2_ms")
        _finite(self.chemical_shift_ppm, "chemical_shift_ppm")
        _text(self.provenance, "role provenance")


@dataclass(frozen=True)
class MRMaterials:
    field_t: float
    roles: dict
    modality: str = "mr"
    schema: int = SCHEMA
    sha256: str = field(default="", compare=False)

    def __post_init__(self):
        if self.schema != SCHEMA or self.modality != "mr":
            raise ValueError("Unsupported MR materials schema/modality")
        if self.field_t not in FIELD_STRENGTHS_T:
            raise ValueError(f"field_t must be one of {FIELD_STRENGTHS_T}")
        for name, role in self.roles.items():
            _check_role(name, "MR roles", allow_mr_only=True)
            if not isinstance(role, MRRole):
                raise ValueError("MR roles must be MRRole")

    def to_dict(self):
        return {
            "schema": self.schema,
            "modality": self.modality,
            "field_t": self.field_t,
            "roles": {n: dict(vars(r)) for n, r in self.roles.items()},
        }

    @classmethod
    def from_dict(cls, values, sha256=""):
        _keys(values, ("schema", "modality", "field_t", "roles"), (), "MR materials")
        roles = {}
        for name, entry in values["roles"].items():
            _keys(
                entry,
                ("pd_relative", "t1_ms", "t2_ms", "t2star_ms", "provenance"),
                ("chemical_shift_ppm",),
                f"MR role {name}",
            )
            roles[name] = MRRole(**entry)
        return cls(values["field_t"], roles, values["modality"], values["schema"], sha256)


def load_mr_materials(path):
    values, digest = _read(path)
    return MRMaterials.from_dict(values, digest)


def check_roles_defined(assignment, materials):
    """Every role used by the assignment must have properties; unknown roles fail loudly."""
    missing = [role for role in assignment.used_roles() if role not in materials.roles]
    if missing:
        raise ValueError(f"Roles used by the assignment lack properties: {missing}")


@dataclass(frozen=True)
class MaterialSet:
    """A validated assignment + modality properties pair (CT, MR or acoustic materials)."""

    assignment: RoleAssignment
    properties: CTMaterials

    def __post_init__(self):
        check_roles_defined(self.assignment, self.properties)
