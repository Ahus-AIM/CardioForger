"""Tissue texture in material coordinates: one seeded field per role, every modality (imaging only).

A texture spec (``scene_texture_default.json``) lists components per role. Each component is a
``fields.smooth_field`` evaluated at the reference (material) position of a voxel or scatterer,
so the pattern moves with the tissue, with a kind (``isotropic``, or ``fibre``: correlation
``fibre_ratio`` times longer along the local fiber axis), a correlation length and a strength
per modality quantity:

- ``ultrasound_db``: scatterer amplitude x ``10^(s n / 20)``, normalized so the role's mean
  backscattered power is unchanged (divided by ``exp((s ln10 / 20)^2)``, summed over components);
- ``ct_hu``: HU + ``s n`` (attenuation ``mu_water (1 + HU / 1000)`` is linear in HU);
- ``mr_pd``, ``mr_t1``, ``mr_t2``: relative change, value x ``(1 + s n)`` before the signal model.

``seed`` (component ``k`` uses ``seed * 1000 + k``), ``strength`` (multiplies every strength)
and ``grain`` (multiplies every correlation length) are the augmentation knobs; the same spec
gives the same texture. The texture is a scene layer (``"layer": "texture"``) that paints
nothing; renderers find it with ``find_texture`` and ``bind`` it to their role assignment and
modality. A modality without a nonzero strength gets ``None`` and runs unchanged.

Material positions: voxels inside mesh elements from the element id kept by the rasterizer
(barycentric coordinates of the voxel center in the deformed element, applied to the reference
nodes); voxels painted by a scene layer from its optional ``material_points`` (the trabecular
layer has one; voxels of other layers stay untextured and are counted); ultrasound tissue
scatterers from their vertex ids and weights, scene-layer scatterers from ``move`` of the
reference configuration. The fiber axis is the nodal average of ``f f^T`` over the elements
around each node (``parts.fibre_reference``), interpolated with the same weights; points
without an element take the tensor of the nearest reference node. Optional ``cyclic``:
ultrasound gain of the role ``db_per_relative_volume x (V / V_seed - 1)`` dB, clamped to
``+-max_db``, from the closed cavity volume ``V`` of a chamber in each saved frame
(lower in systole), after Wickline et al. 1985.
"""

import hashlib
import json
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from cardioforger.imaging import parts as mesh_parts
from cardioforger.imaging.fields import smooth_field
from cardioforger.imaging.frames import ImagingFrame
from cardioforger.imaging.materials import (
    MR_ONLY_ROLES,
    _check_role,
    _finite,
    _keys,
    _text,
    default_config_path,
)
from cardioforger.imaging.scene.epicardium import device_positions

KINDS = ("isotropic", "fibre")
QUANTITIES = ("ultrasound_db", "ct_hu", "mr_pd", "mr_t1", "mr_t2")
MODALITY_QUANTITIES = {
    "ultrasound": ("ultrasound_db",),
    "ct": ("ct_hu",),
    "mr": ("mr_pd", "mr_t1", "mr_t2"),
}
NEAREST_CHUNK = 8192
LN10_20 = math.log(10) / 20


@dataclass(frozen=True)
class Component:
    role: str
    kind: str
    correlation_m: float
    seed: int
    fibre_ratio: float = 1.0
    strengths: tuple = ()  # (quantity, value) pairs, nonzero only

    def strength(self, quantity):
        return dict(self.strengths).get(quantity, 0.0)

    def evaluate(self, points, tensor, device):
        """Unit-variance field at material ``points`` (N, 3); ``tensor`` (N, 3, 3) fiber axes."""
        anisotropy = None if self.kind == "isotropic" else (tensor, self.fibre_ratio)
        return smooth_field(
            points,
            correlation_m=self.correlation_m,
            seed=self.seed,
            anisotropy=anisotropy,
            device=device,
        )


@dataclass(frozen=True)
class TextureSpec:
    values: dict
    sha256: str = ""

    @classmethod
    def from_dict(cls, values, sha256=""):
        _keys(
            values,
            ("schema", "provenance", "seed", "roles"),
            ("strength", "grain", "cyclic", "mr_role_aliases"),
            "texture",
        )
        if values["schema"] != 1:
            raise ValueError("texture: schema 1 expected")
        _text(values["provenance"], "texture provenance")
        if isinstance(values["seed"], bool) or not isinstance(values["seed"], int):
            raise ValueError("texture: seed must be an integer")
        for key in ("strength", "grain"):
            if key in values:
                _finite(
                    values[key],
                    f"texture {key}",
                    nonnegative=key == "strength",
                    positive=key == "grain",
                )
        if not isinstance(values["roles"], dict):
            raise ValueError("texture: roles is an object")
        aliases = values.get("mr_role_aliases", {})
        if not isinstance(aliases, dict) or set(aliases) - set(MR_ONLY_ROLES):
            raise ValueError(
                "Texture aliases only admit explicitly declared MR-only material roles"
            )
        if any(target not in values["roles"] for target in aliases.values()):
            raise ValueError("MR texture alias must select an existing seeded component role")
        for role, items in values["roles"].items():
            _check_role(role, "texture roles")
            if not isinstance(items, list) or not items:
                raise ValueError(f"texture role {role}: a non-empty list of components")
            for item in items:
                _keys(
                    item,
                    ("kind", "correlation_m"),
                    ("fibre_ratio", "seed", *QUANTITIES),
                    f"texture {role}",
                )
                if "seed" in item and (
                    isinstance(item["seed"], bool) or not isinstance(item["seed"], int)
                ):
                    raise ValueError(f"texture {role}: component seed must be an integer")
                if item["kind"] not in KINDS:
                    raise ValueError(f"texture {role}: kind must be one of {KINDS}")
                _finite(item["correlation_m"], "correlation_m", positive=True)
                ratio = _finite(item.get("fibre_ratio", 1.0), "fibre_ratio", positive=True)
                if ratio < 1 or (item["kind"] == "isotropic" and "fibre_ratio" in item):
                    raise ValueError("fibre_ratio >= 1, for kind 'fibre' only")
                for quantity in QUANTITIES:
                    if quantity in item:
                        _finite(item[quantity], quantity, nonnegative=True)
        cyclic = values.get("cyclic")
        if cyclic is not None:
            _keys(cyclic, ("role", "chamber", "db_per_relative_volume", "max_db"), (), "cyclic")
            _check_role(cyclic["role"], "cyclic role")
            if cyclic["chamber"] not in mesh_parts.CHAMBERS:
                raise ValueError(f"cyclic chamber must be one of {mesh_parts.CHAMBERS}")
            _finite(cyclic["db_per_relative_volume"], "db_per_relative_volume")
            _finite(cyclic["max_db"], "max_db", nonnegative=True)
        return cls(values, sha256)

    def components(self):
        """Flatten components with scaled strengths, lengths, and stable explicit seeds.

        Components without a seed retain the older role-sorted derived seed.
        Pin older seeds before adding a role if existing fields must match.
        """
        strength, grain = self.values.get("strength", 1.0), self.values.get("grain", 1.0)
        out = []
        for role in sorted(self.values["roles"]):
            for item in self.values["roles"][role]:
                k = len(out)
                pairs = tuple(
                    (q, float(item[q]) * strength) for q in QUANTITIES if item.get(q, 0) * strength
                )
                out.append(
                    Component(
                        role,
                        item["kind"],
                        float(item["correlation_m"]) * grain,
                        item.get("seed", int(self.values["seed"]) * 1000 + k),
                        float(item.get("fibre_ratio", 1.0)),
                        pairs,
                    )
                )
        return out


def load_texture_spec(path=None):
    path = default_config_path("scene_texture_default.json") if path is None else path
    data = Path(path).read_bytes()
    return TextureSpec.from_dict(json.loads(data), hashlib.sha256(data).hexdigest())


def nodal_fibre_tensor(parts, node_count, device):
    """(V, 3, 3) mean of ``f f^T`` over the elements around each node (zero without fibers)."""
    tensor = torch.zeros(node_count, 9, dtype=torch.float64, device=device)
    if parts.fibre_reference is None:
        return tensor.reshape(-1, 3, 3)
    fibre = parts.fibre_reference.to(device=device, dtype=torch.float64)
    outer = (fibre[:, :, None] * fibre[:, None, :]).reshape(-1, 9)
    cells = parts.cells.to(device)
    count = torch.zeros(node_count, dtype=torch.float64, device=device)
    for i in range(4):
        tensor.index_add_(0, cells[:, i], outer)
        count.index_add_(0, cells[:, i], torch.ones(len(cells), dtype=torch.float64, device=device))
    return (tensor / count.clamp(min=1)[:, None]).reshape(-1, 3, 3)


def nearest_node_tensor(points, reference, tensor):
    """Fiber tensor of the nearest reference node of each point (chunked ``cdist``)."""
    out = [tensor[torch.cdist(block, reference).argmin(1)] for block in points.split(NEAREST_CHUNK)]
    return torch.cat(out) if out else tensor.new_zeros(0, 3, 3)


def barycentric(corners, points):
    """Barycentric weights (K, 4) of ``points`` (K, 3) in tetrahedra ``corners`` (K, 4, 3)
    (closed form with triple products, float64)."""
    e1, e2, e3 = (corners[:, i] - corners[:, 0] for i in (1, 2, 3))
    r = points - corners[:, 0]
    det = (e1 * torch.cross(e2, e3, dim=1)).sum(1)
    l1 = (r * torch.cross(e2, e3, dim=1)).sum(1) / det
    l2 = (e1 * torch.cross(r, e3, dim=1)).sum(1) / det
    l3 = (e1 * torch.cross(e2, r, dim=1)).sum(1) / det
    return torch.stack([1 - l1 - l2 - l3, l1, l2, l3], 1)


def cavity_volume(triangles, positions):
    """Enclosed volume (m^3) of a closed triangle surface (divergence theorem, unsigned)."""
    a, b, c = (positions[triangles[:, i]] for i in range(3))
    volume = (a * torch.cross(b, c, dim=1)).sum().abs() / 6
    # The earlier saved-frame path returns a Python scalar. Tensor geometry
    # keeps the same sum/absolute-volume law connected for acoustic calibration.
    return volume if torch.is_grad_enabled() and positions.requires_grad else float(volume)


@dataclass
class TextureVoxels:
    """Textured voxels of one raster: linear voxel index (K,), part id (K,) and the field
    of each bound component (K, C) float32 (zero where the voxel's role lacks the component)."""

    index: torch.Tensor
    part_id: torch.Tensor
    fields: torch.Tensor
    counts: dict

    def nbytes(self):
        return sum(t.numel() * t.element_size() for t in (self.index, self.part_id, self.fields))


class TextureLayer:
    """Scene layer that paints nothing and carries the texture spec."""

    name = "texture"
    part_names = ()
    epicardial_outside_role = None

    def __init__(self, spec, parts, reference_positions):
        self.spec = spec
        self.components = spec.components()
        self.mesh_identity = parts.mesh_identity
        self.parts = parts
        self.reference = device_positions(reference_positions, "cpu")
        self.identity = hashlib.sha256(
            json.dumps(
                {"layer": self.name, "spec": spec.values, "mesh": parts.mesh_identity},
                sort_keys=True,
            ).encode()
        ).hexdigest()
        self._device_cache = {}

    @classmethod
    def build(cls, parts, reference_positions, spec_path=None):
        return cls(load_texture_spec(spec_path), parts, reference_positions)

    def paint(self, part_id, grid, frame):
        return part_id, {}

    def scatterers(self, density_per_mm3, seed):
        from cardioforger.imaging.scene.layer import LayerScatterers

        device = self.parts.cells.device
        empty = torch.zeros(0, dtype=torch.int32, device=device)
        return LayerScatterers(
            empty,
            {},
            int(seed),
            lambda frame: torch.zeros(0, 3, dtype=torch.float64, device=device),
        )

    def interfaces(self, frame):
        return []

    def metadata(self):
        return {
            "name": self.name,
            "identity": self.identity,
            "spec": self.spec.values,
            "spec_sha256": self.spec.sha256,
            "components": [
                {
                    "role": c.role,
                    "kind": c.kind,
                    "correlation_m": c.correlation_m,
                    "fibre_ratio": c.fibre_ratio,
                    "seed": c.seed,
                    "strengths": dict(c.strengths),
                }
                for c in self.components
            ],
            "fibre_axis": "nodal mean of f f^T from parts.fibre_reference"
            if self.parts.fibre_reference is not None
            else "unavailable: fibre components are isotropic at the across-fibre length",
        }

    def tables(self, device):
        """Reference nodes (V, 3) and nodal fiber tensors (V, 3, 3) on ``device`` (cached)."""
        key = str(device)
        if key not in self._device_cache:
            reference = self.reference.to(device)
            tensor = nodal_fibre_tensor(self.parts, len(reference), device)
            self._device_cache[key] = (reference, tensor)
        return self._device_cache[key]

    def bind(self, assignment, modality):
        """``BoundTexture`` for this assignment and modality, or ``None`` if nothing applies."""
        quantities = MODALITY_QUANTITIES[modality]
        used = [c for c in self.components if any(c.strength(q) for q in quantities)]
        cyclic = self.spec.values.get("cyclic") if modality == "ultrasound" else None
        if not used and cyclic is None:
            return None
        return BoundTexture(self, assignment, modality, used, cyclic)


class BoundTexture:
    def __init__(self, layer, assignment, modality, components, cyclic=None):
        self.layer, self.modality, self.components = layer, modality, components
        # Isotropic CT/MR fields never read fiber axes. Keep the original path
        # for ultrasound and any explicit fiber component.
        self.needs_axis = modality == "ultrasound" or any(c.kind == "fibre" for c in components)
        self.cyclic = cyclic
        self.quantities = MODALITY_QUANTITIES[modality]
        ids = mesh_parts.part_ids()
        roles = {c.role for c in components} | ({cyclic["role"]} if cyclic else set())
        aliases = layer.spec.values.get("mr_role_aliases", {}) if modality == "mr" else {}
        self.part_roles = {
            ids[name]: aliases.get(part.role, part.role)
            for name, part in assignment.parts.items()
            if aliases.get(part.role, part.role) in roles
        }
        self.mesh_labels = tuple(sorted(p for p in self.part_roles if p in mesh_parts.LABELS))
        self.identity = hashlib.sha256(
            json.dumps(
                [layer.identity, modality, sorted(self.part_roles.items())], sort_keys=True
            ).encode()
        ).hexdigest()

    def strengths(self, quantity, device):
        return torch.tensor(
            [c.strength(quantity) for c in self.components], dtype=torch.float32, device=device
        )

    # -- material positions -------------------------------------------------------------
    def _mesh_points(self, elements, part_id, frame, grid, device):
        index, element = elements
        reference, tensor = self.layer.tables(device)
        cells = self.layer.parts.cells.to(device)[element]
        points = grid.to_grid(
            torch.as_tensor(np.array(frame.positions_m, dtype=np.float64), device=device)
        )
        shape = grid.shape
        ijk = torch.stack(
            [index // (shape[1] * shape[2]), (index // shape[2]) % shape[1], index % shape[2]], 1
        )
        centre = (ijk.double() + 0.5) * grid.spacing_m
        weights = barycentric(points[cells], centre)  # (K, 4)
        material = (weights[..., None] * reference[cells]).sum(1)
        axis = (weights[..., None, None] * tensor[cells]).sum(1) if self.needs_axis else None
        return material, axis

    def voxel_fields(self, raster, frame, grid, scene, device):
        """``TextureVoxels`` of a painted raster whose ``elements`` were kept."""
        flat = raster.part_id.reshape(-1)
        ids = torch.tensor(sorted(self.part_roles), dtype=torch.int32, device=device)
        index, material, axis = [], [], []
        if raster.elements is not None and len(raster.elements[0]):
            keep = torch.isin(flat[raster.elements[0]], ids)
            kept = (raster.elements[0][keep], raster.elements[1][keep])
            m, a = self._mesh_points(kept, flat, frame, grid, device)
            index.append(kept[0])
            material.append(m)
            if self.needs_axis:
                axis.append(a)
        if scene is not None:
            reference, tensor = self.layer.tables(device)
            for layer in scene.layers:
                provider = getattr(layer, "material_points", None)
                if provider is None:
                    continue
                at, points, *tensors = provider(raster.part_id, grid, frame)
                keep = torch.isin(flat[at], ids)
                index.append(at[keep])
                material.append(points[keep])
                if self.needs_axis:
                    axis.append(
                        tensors[0][keep]
                        if tensors
                        else nearest_node_tensor(points[keep], reference, tensor)
                    )
        if index:
            index, material = torch.cat(index), torch.cat(material)
            axis = torch.cat(axis) if self.needs_axis else None
        else:
            index = torch.zeros(0, dtype=torch.int64, device=device)
            material = torch.zeros(0, 3, dtype=torch.float64, device=device)
            axis = torch.zeros(0, 3, 3, dtype=torch.float64, device=device)
        part = flat[index]
        fields = self.evaluate(material, axis, part, device)
        total = int(torch.isin(flat, ids).sum())
        counts = {
            "textured_voxels": len(index),
            "untextured_voxels_of_textured_roles": total - len(index),
        }
        return TextureVoxels(index, part, fields, counts)

    def evaluate(self, material, axis, part, device):
        """(K, C) float32 component fields at material points of parts ``part`` (K,)."""
        fields = torch.zeros(len(part), len(self.components), dtype=torch.float32, device=device)
        for column, component in enumerate(self.components):
            ids = [p for p, role in self.part_roles.items() if role == component.role]
            mine = torch.isin(part, torch.tensor(ids, dtype=part.dtype, device=device))
            if not bool(mine.any()):
                continue
            value = component.evaluate(
                material[mine], axis[mine] if axis is not None else None, device
            )
            fields[mine, column] = value.float()
        return fields

    def delta(self, voxels, quantity):
        """(K,) float32 sum of strength x field for ``quantity``."""
        return voxels.fields @ self.strengths(quantity, voxels.fields.device)

    def add(self, volume, voxels, quantity, scale=1.0):
        """``volume`` with ``scale * delta`` added at the textured voxels (a new tensor)."""
        out = volume.clone()
        flat = out.view(-1)
        flat[voxels.index] = flat[voxels.index] + scale * self.delta(voxels, quantity)
        return out

    def metadata(self, voxels_by_frame=None):
        out = {
            "layer_identity": self.layer.identity,
            "modality": self.modality,
            "quantities": list(self.quantities),
            "cyclic": self.cyclic,
            "components": [
                {"role": c.role, "kind": c.kind, "correlation_m": c.correlation_m}
                | {q: c.strength(q) for q in self.quantities}
                for c in self.components
            ],
        }
        if voxels_by_frame:
            values = list(voxels_by_frame.values())
            out["voxels_over_frames"] = {
                key: {"min": min(v[key] for v in values), "max": max(v[key] for v in values)}
                for key in values[0]
            }
        return out

    # -- ultrasound ------------------------------------------------------------------------
    def amplitude_factor(self, material, axis, part):
        """Linear amplitude factor (N,) float32 for scatterers of parts ``part``."""
        device = part.device
        fields = self.evaluate(material, axis, part, device)
        db = fields @ self.strengths("ultrasound_db", device)
        roles = self.part_roles
        variance = torch.zeros(len(part), dtype=torch.float32, device=device)
        for component in self.components:
            s2 = (LN10_20 * component.strength("ultrasound_db")) ** 2
            ids = [p for p, role in roles.items() if role == component.role]
            variance += s2 * torch.isin(part, torch.tensor(ids, dtype=part.dtype, device=device))
        return torch.exp(LN10_20 * db - variance)

    def scatterer_factors(self, tissue, layer_clouds, imaging_scene, labels, seed_frame):
        """Factors for tissue scatterers and each kept layer cloud (``None``: unchanged)."""
        device = tissue.amplitude.device
        reference, tensor = self.layer.tables(device)
        part = labels.to(device)[tissue.element].to(torch.int32)
        factor = None
        if bool(torch.isin(part, torch.tensor(self.mesh_labels or (-1,), device=device)).any()):
            weights = tissue.barycentric
            material = (weights[..., None] * reference[tissue.vertex_ids]).sum(1)
            axis = (weights[..., None, None] * tensor[tissue.vertex_ids]).sum(1)
            factor = self.amplitude_factor(material, axis, part)
        reference_frame = ImagingFrame(
            seed_frame.time_s,
            reference.cpu().numpy(),
            np.arange(len(reference)),
            seed_frame.mesh_identity,
            "0" * 64,
        )
        layer_factors = []
        for cloud, kept, _ in layer_clouds:
            ids = cloud.part_id[kept].to(device)
            textured = torch.tensor(list(self.part_roles), dtype=ids.dtype, device=device)
            if not len(ids) or not bool(torch.isin(ids, textured).any()):
                layer_factors.append(None)
                continue
            binding = getattr(cloud, "material_coordinates", None)
            material, directions = (
                binding(reference_frame)
                if callable(binding)
                else (cloud.move(reference_frame), None)
            )
            material = material[kept].to(device)
            axis = (
                nearest_node_tensor(material, reference, tensor)
                if directions is None
                else directions[kept, :, None] * directions[kept, None, :]
            )
            layer_factors.append(self.amplitude_factor(material, axis, ids))
        return factor, layer_factors

    def cyclic_gain(self, parts, vertices, seed_vertices):
        """``(amplitude factor, gain dB)`` of the cyclic role in a frame, or ``None``."""
        if self.cyclic is None:
            return None
        triangles = parts.cavity_triangles[self.cyclic["chamber"]].to(vertices.device)
        ratio = cavity_volume(triangles, vertices) / cavity_volume(triangles, seed_vertices)
        limit = self.cyclic["max_db"]
        unbounded = self.cyclic["db_per_relative_volume"] * (ratio - 1)
        db = (
            unbounded.clamp(-limit, limit)
            if isinstance(unbounded, torch.Tensor)
            else min(max(unbounded, -limit), limit)
        )
        return 10 ** (db / 20), db

    def cyclic_index(self, part):
        """Indices of the scatterers (part ids ``part``) whose role has the cyclic gain."""
        ids = [p for p, role in self.part_roles.items() if role == self.cyclic["role"]]
        return torch.isin(part, torch.tensor(ids, dtype=part.dtype, device=part.device)).nonzero()[
            :, 0
        ]


def find_texture(scene):
    """The scene's texture layer, or ``None``."""
    if scene is None:
        return None
    for layer in scene.layers:
        if isinstance(layer, TextureLayer):
            return layer
    return None


def bind(scene, assignment, modality):
    layer = find_texture(scene)
    return None if layer is None else layer.bind(assignment, modality)
