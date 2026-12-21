"""Versioned physical inputs and common geometric state for reduced valves.

Only implemented structural mechanisms are configurable here. Hydraulic area
gains and numerical leakage floors remain explicit closure assumptions; they
are not anatomical defects. Detailed fluid consumers must use these surfaces,
not reconstruct valve motion from a circulation opening scalar.
"""

import hashlib
import json
from copy import deepcopy
from dataclasses import asdict, dataclass, replace
from types import MappingProxyType

import torch

from cardioforger.valves.passive_valves import PassiveValveOptions

# Integration, iteration counts and acceptance tolerances are deliberately absent.
PHYSICAL_FIELDS = (
    "kinematics",
    "density_kg_m3",
    "young_modulus_pa",
    "poisson_ratio",
    "damping_ratio",
    "chord_stiffness_n_m",
    "chord_young_modulus_pa",
    "chord_cross_section_m2",
    "chord_bundle_multiplicity",
    "chord_slack_fraction",
    "proximity_stiffness_n_m",
    "contact_penalty_scale",
    "angle_limit_rad",
    "stop_stiffness_nm",
)

# An instantaneous material intervention can preserve coordinates/velocities.
# Geometry, basis, inertia, stops/contact and numerical policy cannot use it.
MATERIAL_FORK_FIELDS = (
    "young_modulus_pa",
    "poisson_ratio",
    "damping_ratio",
    "chord_stiffness_n_m",
    "chord_young_modulus_pa",
    "chord_cross_section_m2",
    "chord_bundle_multiplicity",
    "chord_slack_fraction",
)


def compatible_material_parameter_fork(source, target, *, allow_tricuspid=False):
    """Allow only declared AV/MV material interventions in an unchanged basis."""
    if source is None or target is None:
        return False
    if target.get("preparation", {}).get("format") != "passive-valve-system-v2":
        return False

    def normalize(identity):
        identity = deepcopy(identity)
        preparation = identity["preparation"]
        preparation.pop("physical_parameters", None)
        preparation["format"] = "passive-valve-system-v1"
        # The shared defaults are still identified exactly. Only per-model AV/MV
        # properties may change, not a global option set. TV additionally needs
        # the explicit structural-TV hydraulic policy at the checkpoint caller.
        for model in identity["models"]:
            model.pop("physical_parameters", None)
            model.pop("physical_parameters_sha256", None)
            if model["name"] in (
                ("aortic", "mitral", "tricuspid") if allow_tricuspid else ("aortic", "mitral")
            ):
                for key in MATERIAL_FORK_FIELDS:
                    model["options"].pop(key)
        return identity

    return normalize(source) == normalize(target)


@dataclass(frozen=True)
class ValveParameterSet:
    name: str
    geometry_fingerprint: str
    thickness_m: float
    properties: dict
    provenance: str

    def __post_init__(self):
        if self.name not in ("aortic", "mitral", "tricuspid"):
            raise ValueError("Unknown valve parameter name")
        if (
            len(self.geometry_fingerprint) != 64
            or any(c not in "0123456789abcdef" for c in self.geometry_fingerprint)
            or not 0 < self.thickness_m < 0.01
            or not isinstance(self.provenance, str)
            or not self.provenance.strip()
        ):
            raise ValueError("Valve parameters require geometry identity, thickness and provenance")
        values = dict(self.properties)
        if set(values) != set(PHYSICAL_FIELDS):
            raise ValueError("Valve parameters require exactly the implemented physical properties")
        PassiveValveOptions(**values)
        # Defensive copy: mutating an input dictionary cannot change checkpoint identity.
        object.__setattr__(self, "properties", MappingProxyType(values))

    @classmethod
    def prepare(cls, geometry, options, overrides, provenance):
        if set(overrides) - set(PHYSICAL_FIELDS):
            raise ValueError(
                "Unsupported physical property or numerical option in valve parameters"
            )
        values = asdict(replace(options, **overrides))
        return cls(
            geometry.name,
            geometry.fingerprint(),
            geometry.thickness_m,
            {key: values[key] for key in PHYSICAL_FIELDS},
            provenance,
        )

    @property
    def metadata(self):
        return {
            "schema": "valve-physical-parameters-v1",
            "name": self.name,
            "geometry_fingerprint": self.geometry_fingerprint,
            "thickness_m": self.thickness_m,
            "properties": dict(self.properties),
            "provenance": self.provenance,
            "units": "m, s, kg, Pa; angles rad; reduced coordinates dimensionless",
            "unsupported": "anatomical closure defects, active papillary bodies, fluid traction",
        }

    @property
    def fingerprint(self):
        payload = json.dumps(self.metadata, sort_keys=True, allow_nan=False, separators=(",", ":"))
        return hashlib.sha256(payload.encode()).hexdigest()

    @classmethod
    def restore(cls, metadata, geometry):
        parameters = cls(
            metadata["name"],
            metadata["geometry_fingerprint"],
            metadata["thickness_m"],
            metadata["properties"],
            metadata["provenance"],
        )
        if metadata != parameters.metadata or (
            parameters.name != geometry.name
            or parameters.geometry_fingerprint != geometry.fingerprint()
            or parameters.thickness_m != geometry.thickness_m
        ):
            raise ValueError("Valve physical parameters differ from their geometry or schema")
        return parameters

    def structural_options(self, numerical_options):
        return replace(numerical_options, **self.properties)


def leaflet_surface_state(model, state, source_position, *, prepared_context=None):
    """Build the same physical surface and aperture for hydraulics/export.

    No clipping of coordinates, animation driver or host scalar read is used. The caller owns
    acceptance and physical time. Projected injectivity and inter-leaflet overlap/contact are not
    checked here.
    """
    model._validate_inputs(state, source_position)
    context = model._context(source_position) if prepared_context is None else prepared_context
    vertices = model._vertices(state.q, context)
    ring = vertices[model.annulus_ids]
    centered = ring - ring.mean(0)
    normal = context[3]
    annulus = 0.5 * (torch.linalg.cross(centered, centered.roll(-1, dims=0)).sum(0) @ normal)
    triangle = vertices[model.triangles]
    projected = 0.5 * (
        torch.linalg.cross(triangle[:, 1] - triangle[:, 0], triangle[:, 2] - triangle[:, 0])
        @ normal
    )
    shell = projected.sum()
    raw = annulus - shell
    return vertices, {
        "annular_area_m2": annulus,
        "projected_leaflet_area_m2": shell,
        "raw_projected_aperture_m2": raw,
        "geometric_aperture_m2": raw.clamp_min(0),
        "minimum_projected_triangle_area_m2": projected.min(),
        "aperture_finite": torch.isfinite(vertices).all() & torch.isfinite(raw),
        "projected_orientation_valid": (annulus > 0) & (projected > 0).all(),
    }
