"""Pericardial region as thickness fields on the epicardial surface (imaging only).

Layers outward from the epicardium: epicardial fat, pericardial fluid film (role
``serous_fluid``), fibrous pericardium shell (role ``pericardial_surface``) and an optional
connective layer (role ``connective``, painted only where the mesh's 60/61 surround band
still extends). Fluid, shell and connective thicknesses are uniform. Fat thickness per
epicardial vertex:

- regional base ``b``: ``fat_base_m`` on the LV, ``fat_rv_m`` on the RV and ``fat_atria_m`` on
  the atria (LV/RV by the nearer-cavity rule of ``epicardium``; atria = labels 32/33 only);
- groove bands ``g = max_g (t_g - fat_base_m) * exp(-0.5 (d_g / sigma_g)^2)`` with
  ``d_av = max(0, distance to the annulus ring - av_locus_offset)`` and ``d_iv`` the distance to
  the interventricular locus (Euclidean approximations, see ``epicardium``);
- groove fill ``f = fat_fill_fraction * min(depth, fat_fill_max_m)``, ``depth`` below the
  closing of radius ``fat_fill_radius_m`` (``epicardium.closing_depth``): fat fills every groove
  and notch that a sac bridging concavities narrower than about twice the radius would span;
- ``t = max(b + g, f)``, then optional lobulation ``t * (1 + a n(x))`` with ``n`` the
  unit-variance ``imaging.fields.smooth_field`` at reference positions (correlation length, seed),
  then an optional uniform scale to ``fat_volume_ml`` (prism estimate: reference triangle area
  times the mean corner thickness), clamped to ``[0, MAX_FAT_M]``.

Interatrial contact (optional ``interatrial_contact_gap_m``): the source mesh models the atrial
septum partly as two walls around a wedge-shaped slit (about 1 mm wide deep inside, opening to
about 12 mm at the outer groove) instead of one wall. Painted, the slit fills with fat (bright on
bSSFP, dark on CT) and the septum reads as two walls. Atrial epicardial vertices that face the
other atrium's epicardium across a gap of at most this width (``epicardium.interatrial_gap``) are
treated as walls in contact: no fat, fluid or shell (fat removed before the volume scaling), and a
connective band as thick as the gap, which ``paint`` writes onto background voxels too (elsewhere
connective needs the 60/61 surround). The slit then reads as one fibrous septum (connective: about
myocardial signal on bSSFP, 40 HU on CT, low scatter on US) instead of being left to later layers
(the thorax would paint it mediastinum). Interface triangles with a contact corner are dropped, so
no pericardial reflector lies inside the septum. Real interatrial grooves hold some fat near the
roof (Waterston's groove); a slit this narrow and deep has no counterpart, so it is closed. The gap
measure follows the slit out to where it is about the threshold wide, so the wider outer groove
keeps its fat.

The optional keys default to the original model (no regional base, no fill, no lobulation, no
volume target); a spec without them gives bit-identical thickness.

Everything is defined in the reference configuration on the epicardial vertices, as cumulative
layer boundaries (N, 4) = fat, fat+fluid, +shell, +connective. A frame transports the layers by
the vertex positions: surface triangles move with the mesh and the offsets are re-applied along
normals recomputed from the deformed triangles. Declared simplification: the fibrous pericardium
really moves much less than the epicardium (it is a loosely attached sac, the fluid film lets the
heart slide), whereas here every layer rides the epicardium and keeps its reference thickness. The
region is added anatomy absent from the source model; nothing is fed back to the solver.
"""

import json
import math
from dataclasses import dataclass
from importlib import resources
from pathlib import Path

import torch

from cardioforger.imaging.fields import smooth_field
from cardioforger.imaging.scene.epicardium import (
    ATRIAL,
    RV,
    EpicardialSurface,
    GrooveIndicators,
    closing_depth,
    device_positions,
    epicardial_surface,
    groove_indicators,
    interatrial_gap,
    offset_triangles_valid,
)

SCHEMA = 1
LAYER_NAMES = (
    "scene:epicardial_fat",
    "scene:pericardial_fluid",
    "scene:pericardium",
    "scene:connective",
)
THICKNESS_FIELDS = (
    "fat_base_m",
    "fat_av_groove_m",
    "fat_iv_groove_m",
    "av_groove_sigma_m",
    "iv_groove_sigma_m",
    "av_locus_offset_m",
    "fluid_m",
    "shell_m",
    "connective_m",
)
OPTIONAL_DEFAULTS = {  # optional keys and the values that reproduce the original model
    "fat_rv_m": None,  # None: fat_base_m
    "fat_atria_m": None,
    "fat_fill_radius_m": 0.0,  # 0: no groove fill
    "fat_fill_fraction": 1.0,
    "fat_fill_max_m": 0.015,
    "fat_volume_ml": None,  # None: no volume target
    "fat_lobulation": 0.0,
    "fat_lobulation_length_m": 0.008,
    "fat_lobulation_seed": 0,
    "interatrial_contact_gap_m": None,  # None: no interatrial contact
    "av_distance_method": "internal_ring",  # explicit earlier default
}
MAX_FAT_M = 0.02
MAX_LAYER_M = 0.01


def default_scene_config_path(name="scene_pericardium_default.json"):
    return Path(str(resources.files("cardioforger.imaging") / "configs" / name))


def _metres(values, name, *, positive=True, upper=MAX_LAYER_M, optional=False):
    value = values[name]
    if optional and value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, int | float) or not math.isfinite(value):
        raise ValueError(f"{name}: finite number required")
    if (value <= 0 if positive else value < 0) or value > upper:
        raise ValueError(f"{name}: value in {'(' if positive else '['}0, {upper}] required")
    return float(value)


@dataclass(frozen=True)
class PericardiumSpec:
    provenance: str
    fat_base_m: float
    fat_av_groove_m: float
    fat_iv_groove_m: float
    av_groove_sigma_m: float
    iv_groove_sigma_m: float
    av_locus_offset_m: float
    fluid_m: float
    shell_m: float
    connective_m: float
    fat_rv_m: float | None = None
    fat_atria_m: float | None = None
    fat_fill_radius_m: float = 0.0
    fat_fill_fraction: float = 1.0
    fat_fill_max_m: float = 0.015
    fat_volume_ml: float | None = None
    fat_lobulation: float = 0.0
    fat_lobulation_length_m: float = 0.008
    fat_lobulation_seed: int = 0
    interatrial_contact_gap_m: float | None = None
    av_distance_method: str = "internal_ring"
    schema: int = SCHEMA
    sha256: str = ""

    def __post_init__(self):
        if self.schema != SCHEMA:
            raise ValueError("Unsupported pericardium spec schema")
        if not isinstance(self.provenance, str) or not self.provenance.strip():
            raise ValueError("provenance: non-empty text required")
        values = {name: getattr(self, name) for name in THICKNESS_FIELDS}
        for name in ("fat_base_m", "fat_av_groove_m", "fat_iv_groove_m"):
            _metres(values, name, upper=MAX_FAT_M)
        for name in ("av_groove_sigma_m", "iv_groove_sigma_m", "fluid_m", "shell_m"):
            _metres(values, name)
        _metres(values, "av_locus_offset_m", positive=False, upper=0.05)
        _metres(values, "connective_m", positive=False)
        if self.fat_av_groove_m < self.fat_base_m or self.fat_iv_groove_m < self.fat_base_m:
            raise ValueError("Groove fat thickness must be at least the base thickness")
        values = {name: getattr(self, name) for name in OPTIONAL_DEFAULTS}
        for name in ("fat_rv_m", "fat_atria_m"):
            _metres(values, name, upper=MAX_FAT_M, optional=True)
        _metres(values, "fat_fill_radius_m", positive=False, upper=0.03)
        _metres(values, "fat_fill_fraction", positive=False, upper=1.0)
        _metres(values, "fat_fill_max_m", upper=MAX_FAT_M)
        _metres(values, "fat_volume_ml", upper=500.0, optional=True)
        _metres(values, "fat_lobulation", positive=False, upper=0.5)
        _metres(values, "fat_lobulation_length_m", upper=0.05)
        _metres(values, "interatrial_contact_gap_m", optional=True)
        seed = self.fat_lobulation_seed
        if self.av_distance_method not in ("internal_ring", "epicardial_seam"):
            raise ValueError("Unknown AV fat distance method")
        if self.av_distance_method == "epicardial_seam" and self.av_locus_offset_m != 0:
            raise ValueError("Epicardial seam uses no internal-ring offset")
        if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
            raise ValueError("fat_lobulation_seed: non-negative integer required")

    @property
    def regional_fat_m(self):
        """(LV, RV, atria) base fat thickness."""
        rv, atria = self.fat_rv_m, self.fat_atria_m
        base = self.fat_base_m
        return base, base if rv is None else rv, base if atria is None else atria

    @property
    def max_fat_m(self):
        """Upper bound of the fat thickness."""
        if self.fat_volume_ml is not None or self.fat_lobulation > 0:
            return MAX_FAT_M
        fill = self.fat_fill_fraction * self.fat_fill_max_m if self.fat_fill_radius_m > 0 else 0
        gain = max(self.fat_av_groove_m, self.fat_iv_groove_m) - self.fat_base_m
        return max(max(self.regional_fat_m) + gain, fill)

    @property
    def max_depth_m(self):
        """Largest cumulative layer depth anywhere (the painted band is at most this deep)."""
        return self.max_fat_m + self.fluid_m + self.shell_m + self.connective_m

    def to_dict(self):
        out = {"schema": self.schema, "provenance": self.provenance}
        out.update({name: getattr(self, name) for name in THICKNESS_FIELDS})
        # optional keys only when set, so an original-model spec keeps its dict and identity
        out.update(
            {k: getattr(self, k) for k, v in OPTIONAL_DEFAULTS.items() if getattr(self, k) != v}
        )
        return out

    @classmethod
    def from_dict(cls, values, sha256=""):
        required = {"schema", "provenance", *THICKNESS_FIELDS}
        if (
            not isinstance(values, dict)
            or not required <= set(values)
            or set(values) - required - set(OPTIONAL_DEFAULTS)
        ):
            keys = set(values) if isinstance(values, dict) else set()
            got = sorted((required - keys) | (keys - required - set(OPTIONAL_DEFAULTS)))
            raise ValueError(f"pericardium spec: missing or unknown keys {got}")
        fields = {
            name: values[name] for name in (*THICKNESS_FIELDS, *OPTIONAL_DEFAULTS) if name in values
        }
        return cls(values["provenance"], **fields, schema=values["schema"], sha256=sha256)


def load_pericardium_spec(path=None):
    import hashlib

    path = default_scene_config_path() if path is None else Path(path)
    data = path.read_bytes()
    return PericardiumSpec.from_dict(json.loads(data), hashlib.sha256(data).hexdigest())


@dataclass
class PericardiumScene:
    spec: PericardiumSpec
    surface: EpicardialSurface
    grooves: GrooveIndicators
    fat_m: torch.Tensor  # (N,) float64 total fat thickness, 0 off the surface
    fill_depth_m: torch.Tensor  # (N,) float64 depth below the closing (0 without fill)
    cumulative_m: torch.Tensor  # (N, 4) float64 outer boundary of each layer, 0 off the surface
    reference_triangle_area_m2: torch.Tensor  # (T,)
    interface_keep: torch.Tensor  # (T, 4) bool: offset triangle of each boundary valid (ref.)
    summary: dict
    interatrial_contact: torch.Tensor | None = None  # (N,) bool: connective band only (None: unset)

    @property
    def triangles(self):
        return self.surface.triangles

    @property
    def device(self):
        return self.surface.triangles.device


def _gaussian(distance, sigma):
    return torch.exp(-0.5 * (distance / sigma) ** 2)


def build_pericardium(parts, reference_positions, spec):
    """Epicardial triangles, per-vertex fat thickness and cumulative layer boundaries."""
    surface = epicardial_surface(parts, reference_positions)
    if len(surface.triangles) == 0:
        raise ValueError("Mesh has no epicardial surface")
    grooves = groove_indicators(parts, surface, reference_positions)
    if spec.av_distance_method == "epicardial_seam":
        from cardioforger.imaging.scene.epicardium import epicardial_av_distance

        grooves.av_m, seam = epicardial_av_distance(parts, surface, reference_positions)
        grooves.av_locus_vertices = len(seam)
    device = surface.triangles.device
    points = device_positions(reference_positions, device)
    a, b, c = (points[surface.triangles[:, i]] for i in range(3))
    area = 0.5 * torch.cross(b - a, c - a, dim=1).norm(dim=1)
    av = (grooves.av_m - spec.av_locus_offset_m).clamp(min=0)
    gain_av = (spec.fat_av_groove_m - spec.fat_base_m) * _gaussian(av, spec.av_groove_sigma_m)
    gain_iv = (spec.fat_iv_groove_m - spec.fat_base_m) * _gaussian(
        grooves.iv_m, spec.iv_groove_sigma_m
    )
    gain = torch.maximum(gain_av, gain_iv)  # inf distance -> 0 gain
    lv, rv, atria = spec.regional_fat_m
    base = torch.full_like(gain, lv)
    base[grooves.side == RV] = rv
    base[grooves.side == ATRIAL] = atria
    fat = base + gain
    depth = closing_depth(parts, points, surface.vertex_ids, spec.fat_fill_radius_m)
    if spec.fat_fill_radius_m > 0:
        fat = torch.maximum(fat, spec.fat_fill_fraction * depth.clamp(max=spec.fat_fill_max_m))
    if spec.fat_lobulation > 0:
        noise = smooth_field(
            points, correlation_m=spec.fat_lobulation_length_m, seed=spec.fat_lobulation_seed
        )
        fat = fat * (1 + spec.fat_lobulation * noise).clamp(min=0)
    on_surface = torch.zeros(surface.node_count, dtype=torch.bool, device=device)
    on_surface[surface.vertex_ids] = True
    contact = None
    if spec.interatrial_contact_gap_m is not None:
        gap = interatrial_gap(parts, surface, points, spec.interatrial_contact_gap_m)
        contact = gap <= spec.interatrial_contact_gap_m
        on_surface = on_surface & ~contact
    fat = torch.where(on_surface, fat, torch.zeros_like(fat))
    if spec.fat_volume_ml is not None:
        estimate = float((area * fat[surface.triangles].mean(1)).sum())
        fat = fat * (spec.fat_volume_ml * 1e-6 / estimate)
    if spec.fat_volume_ml is not None or spec.fat_lobulation > 0:
        fat = fat.clamp(max=MAX_FAT_M)
    layers = torch.stack(
        [
            fat,
            fat + spec.fluid_m,
            fat + spec.fluid_m + spec.shell_m,
            fat + spec.fluid_m + spec.shell_m + spec.connective_m,
        ],
        dim=1,
    )
    layers = layers * on_surface[:, None]
    if contact is not None:
        layers[contact, 3] = gap[contact]
    keep = torch.stack(
        [
            offset_triangles_valid(surface.triangles, points, layers[:, k], surface.node_count)
            for k in range(4)
        ],
        dim=1,
    )
    if contact is not None:
        keep = keep & ~contact[surface.triangles].any(1, keepdim=True)
    values = fat[surface.vertex_ids]
    summary = {
        "spec_sha256": spec.sha256,
        "epicardial": surface.summary,
        "av_locus_vertices": grooves.av_locus_vertices,
        "iv_locus_vertices": grooves.iv_locus_vertices,
        "fat_thickness_m": {
            "min": float(values.min()),
            "mean": float(values.mean()),
            "max": float(values.max()),
            "p05": float(torch.quantile(values[:: max(1, len(values) // 100000)], 0.05)),
            "p95": float(torch.quantile(values[:: max(1, len(values) // 100000)], 0.95)),
        },
        "epicardial_area_m2": float(area.sum()),
        "fat_volume_ml_prism_estimate": float((area * fat[surface.triangles].mean(1)).sum() * 1e6),
        "fill_depth_m_max": float(depth.max()),
        "interface_triangles_dropped": [int((~keep[:, k]).sum()) for k in range(4)],
        "declared": (
            "added anatomy in the reference configuration; layers ride the epicardial vertices "
            "(the real fibrous pericardium moves less than the epicardium)"
        ),
    }
    if contact is not None:
        summary["interatrial_contact_vertices"] = int(contact.sum())
    return PericardiumScene(
        spec, surface, grooves, fat, depth, layers, area, keep, summary, contact
    )
