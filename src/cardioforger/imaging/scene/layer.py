"""Scene layers: imaging-only anatomy added to the mesh, one protocol for every modality.

A layer is anatomy that the tetrahedral mesh does not contain (the pericardial region now;
prepared surrounding tissues and pinned attached details). It knows how to appear in

- voxel modalities (CT, MR): ``paint(part_id, grid, frame)`` writes scene part ids into a
  rasterized part-id volume; the role tables then give the property values like for any part;
- ultrasound: ``scatterers(density_per_mm3, seed)`` gives persistent volume scatterers that
  ``move(frame)`` places per frame, and ``interfaces(frame)`` gives specular surfaces with the
  roles on both sides.

``identity`` (sha256 of the layer's spec and the mesh identity) enters the raster cache key,
so a painted raster is never mixed with a different layer set. ``Scene`` holds an ordered
list of layers and applies them in order. Layers never feed back to the solver.

Variation (augmentation): a layers file may give any layer ``"vary": {field: [lo, hi]}`` and the
file a ``"variation_seed"`` (``load_scene(..., variation_seed=)`` overrides it). Each field is a
numeric key of that layer's spec (dotted for nested objects); values are drawn uniformly from
``numpy.random.default_rng(seed)`` in file order and sorted field order (integer-valued fields
draw integers in ``[lo, hi]``) and the layer is built from the modified spec, so the sampled
values enter its identity. They are recorded in ``Scene.metadata()["variation"]``.
"""

import contextlib
import hashlib
import json
import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from dataclasses import field as dataclass_field
from pathlib import Path
from typing import Protocol, runtime_checkable

import numpy as np
import torch

from cardioforger.imaging import parts as mesh_parts
from cardioforger.imaging.materials import default_config_path
from cardioforger.imaging.scene import paint, scatter
from cardioforger.imaging.scene.pericardium import (
    PericardiumScene,
    build_pericardium,
    load_pericardium_spec,
)

INTERFACE_ROLES = ("serous_fluid", "pericardial_surface")


@dataclass
class LayerScatterers:
    """Persistent volume scatterers of one layer; ``part_id`` names the scene part of each."""

    part_id: torch.Tensor  # (N,) int32 scene part id
    counts_by_part: dict
    seed: int
    _mover: Callable
    _fibre_provider: Callable | None = None
    amplitude_scale: torch.Tensor | None = dataclass_field(default=None, kw_only=True)
    additional_source_start: int | None = dataclass_field(default=None, kw_only=True)
    sampling_metadata: dict | None = dataclass_field(default=None, kw_only=True)
    visible: Callable | None = dataclass_field(default=None, kw_only=True)
    """Optional ``frame -> bool (N,)``: rows whose material the frame's scene owns at their place.

    A layer whose ownership changes within the beat (a moving layer vacating or covering chest
    tissue) draws a row for every material that can own the place; a row is present in a frame
    only where its material owns the place there. Without it every row is present in every
    frame. Every ultrasound consumer applies it: the native renderer to the frame's amplitudes, the
    tensor scene as a non-differentiable gate (``PreparedTensorUSScene._layer_presence``)."""

    def visibility(self, frame):
        """Bool (N,) of the rows present in ``frame``, or ``None`` when all are."""
        return None if self.visible is None else self.visible(frame)

    def move(self, frame):
        """Positions (N, 3) float64 in ``frame`` (metres), on the layer's device."""
        return self._mover(frame)

    def fibre_attachment(self):
        """Optional lazy orientation binding in the full original cloud order.

        Only an explicitly enabled acoustic consumer requests this. Painting,
        movement, RNG and non-ultrasound scene identities do not depend on it.
        """
        return None if self._fibre_provider is None else self._fibre_provider()

    def material_coordinates(self, reference_frame):
        """Reference texture positions and optional longitudinal material directions.

        Reference frames deliberately describe material geometry, not a heartbeat pose. Independent
        anatomy can override this binding while retaining strict physical-frame checks in ``move``.
        """
        return self.move(reference_frame), None


@dataclass
class LayerInterface:
    """A specular surface in one frame, with local triangle indices and its two roles."""

    name: str
    positions: torch.Tensor  # (N, 3) float64
    triangles: torch.Tensor  # (T, 3) int64
    first_role: str
    second_role: str
    # Raw triangle cross product points first -> second (True), second -> first
    # (False), or has no established material-side contract (None).
    normal_first_to_second: bool | None = None
    _normal_valid_provider: Callable | None = None
    amplitude_scale: float = 1.0
    transmission_roles: tuple[str, str] | None = None
    static_geometry: bool = False
    # Retain the RF record bound of a formerly zero-padded packet.
    rf_record_include_origin: bool = False
    outer_layer_gain: bool = False

    def __post_init__(self):
        if not isinstance(self.static_geometry, bool):
            raise ValueError("Interface static_geometry must be bool")
        if not math.isfinite(self.amplitude_scale) or self.amplitude_scale < 0:
            raise ValueError("Interface amplitude_scale must be finite and nonnegative")
        if self.normal_first_to_second is not None and not isinstance(
            self.normal_first_to_second, bool
        ):
            raise ValueError("Interface normal_first_to_second must be bool or None")

    def normal_validity(self):
        """Optional current per-face validity, evaluated only by signed US."""
        return None if self._normal_valid_provider is None else self._normal_valid_provider()


@runtime_checkable
class SceneLayer(Protocol):
    name: str
    identity: str
    part_names: tuple  # scene parts written by ``paint``
    epicardial_outside_role: str | None  # role just outside the epicardium, or None

    def paint(self, part_id, grid, frame): ...  # -> (part_id, voxel counts by part name)

    def scatterers(self, density_per_mm3, seed) -> LayerScatterers: ...

    def interfaces(self, frame) -> Sequence[LayerInterface]: ...

    def metadata(self) -> dict: ...


def native_radius_and_origin(motion_reach, origin, *, maximum=False):
    distances = getattr(motion_reach, "native_vertex_distances", None)
    if distances is not None:
        extent, norm, largest = distances
        return extent, largest if maximum else norm
    scale = origin.abs().amax() if maximum else origin.norm()
    return torch.stack((motion_reach.native_vertex_radius, scale)).tolist()


def _digest(payload):
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()


class ModelFatOverSimulatedFat(ValueError):
    """Model fat requested for a heart mesh that has its own simulated fat (label 2001)."""


class PericardiumLayer:
    """Epicardial fat, pericardial fluid, fibrous pericardium and connective layer."""

    name = "pericardium"
    part_names = mesh_parts.SCENE_PART_NAMES
    epicardial_outside_role = "fat"

    def __init__(self, scene: PericardiumScene, mesh_identity, *, paint_backend="auto"):
        self.us_outer_layer_strength = 0.0
        self.paint_backend = paint_backend
        self._passage_exclusion = None
        self.scene = scene
        self.mesh_identity = mesh_identity
        self.identity = _digest(
            {"layer": self.name, "spec": scene.spec.to_dict(), "mesh": mesh_identity}
        )

    @classmethod
    def build(cls, parts, reference_positions, spec_path=None):
        labels = getattr(parts, "labels", None)
        if labels is not None and bool((labels == 2001).any()):
            raise ModelFatOverSimulatedFat(
                "the heart mesh carries simulated fat (label 2001): this layer lays model fat "
                "(thickness prior) and is only for a mesh without fat (the Karlsruhe reference "
                "heart)"
            )
        spec = load_pericardium_spec(spec_path)
        return cls(build_pericardium(parts, reference_positions, spec), parts.mesh_identity)

    def paint(self, part_id, grid, frame):
        return paint.paint_pericardium(
            part_id,
            grid,
            self.scene,
            frame.positions_m,
            self.scene.device,
            backend=self.paint_backend,
        )

    def material_at(self, points_m, frame, base_part_id, *, backend="auto"):
        """Arbitrary world-point ownership with the same material rules as paint.

        Only base IDs0/60/61 can be replaced. This is a material query, including
        fluid, rather than a universal solid-occupancy or scatterer-prism test.
        """
        from cardioforger.imaging.scene.pericardium_query import material_at

        return material_at(points_m, frame, base_part_id, self.scene, backend=backend)

    def scatterers(self, density_per_mm3, seed):
        inner = scatter.pericardium_scatterers(self.scene, density_per_mm3, seed)
        cloud = LayerScatterers(
            inner.layer_part_id,
            inner.counts_by_part,
            int(seed),
            lambda frame: inner.move(self.scene, frame.positions_m),
        )
        return (
            cloud
            if self._passage_exclusion is None
            else self._passage_exclusion.filter_cloud(cloud)
        )

    def exclude_passages(self, parts, reference_frame, labels, *, vessel_layers=()):
        from cardioforger.imaging.scene.passage_exclusion import PassageExclusion

        self._passage_exclusion = PassageExclusion(
            parts, reference_frame, labels, vessel_layers=vessel_layers
        )
        self.identity = _digest(
            {
                "layer": self.name,
                "spec": self.scene.spec.to_dict(),
                "mesh": self.mesh_identity,
                "passage_exclusion": self._passage_exclusion.identity,
            }
        )

    def interfaces(self, frame):
        result = self._interfaces_unclipped(frame)
        if self._passage_exclusion is None:
            return result
        return self._passage_exclusion.filter_interfaces(
            result, self._interfaces_unclipped(self._passage_exclusion.reference_frame)
        )

    def _interfaces_unclipped(self, frame):
        """The fluid / fibrous-pericardium face: serous fluid inside, pericardium outside."""
        surface = scatter.pericardial_interface(self.scene, frame.positions_m, boundary="fluid")

        def normal_validity():
            points = torch.as_tensor(
                np.array(frame.positions_m, dtype=np.float64), device=surface.positions.device
            )
            ids = surface.triangles
            base, offset = points[ids], surface.positions[ids]
            first = torch.cross(base[:, 1] - base[:, 0], base[:, 2] - base[:, 0], dim=1)
            second = torch.cross(offset[:, 1] - offset[:, 0], offset[:, 2] - offset[:, 0], dim=1)
            return (first * second).sum(1) > 0

        result = [
            LayerInterface(
                "pericardium:fluid",
                surface.positions,
                surface.triangles,
                *INTERFACE_ROLES,
                normal_first_to_second=True,
                _normal_valid_provider=normal_validity,
            )
        ]
        if self.us_outer_layer_strength:
            outer = scatter.pericardial_interface(
                self.scene, frame.positions_m, boundary="pericardium"
            )

            def outer_validity():
                points = torch.as_tensor(
                    np.array(frame.positions_m, dtype=np.float64), device=outer.positions.device
                )
                ids = outer.triangles
                a, b = points[ids], outer.positions[ids]
                return (
                    torch.cross(a[:, 1] - a[:, 0], a[:, 2] - a[:, 0], dim=1)
                    * torch.cross(b[:, 1] - b[:, 0], b[:, 2] - b[:, 0], dim=1)
                ).sum(1) > 0

            result.append(
                LayerInterface(
                    "pericardium:outer",
                    outer.positions,
                    outer.triangles,
                    "pericardial_surface",
                    "connective",
                    normal_first_to_second=True,
                    _normal_valid_provider=outer_validity,
                    amplitude_scale=self.us_outer_layer_strength,
                    outer_layer_gain=True,
                    transmission_roles=("serous_fluid", "pericardial_surface"),
                )
            )
        return result

    def metadata(self):
        return {
            "name": self.name,
            "identity": self.identity,
            "spec": self.scene.spec.to_dict(),
            "spec_sha256": self.scene.spec.sha256,
            "parts": list(self.part_names),
            "epicardial_outside_role": self.epicardial_outside_role,
            "summary": self.scene.summary,
            **(
                {"passage_exclusion": self._passage_exclusion.summary}
                if self._passage_exclusion is not None
                else {}
            ),
        }


class Scene:
    """Ordered scene layers, applied in order."""

    def __init__(
        self, layers, variation=None, subvalvular_spec=None, tricuspid_subvalvular_spec=None
    ):
        self.layers = tuple(layers)
        if not self.layers:
            raise ValueError("A scene needs at least one layer")
        names = [layer.name for layer in self.layers]
        if len(set(names)) != len(names):
            raise ValueError("Scene layer names must be unique")
        self.variation = variation
        self.subvalvular_spec = subvalvular_spec
        self.tricuspid_subvalvular_spec = tricuspid_subvalvular_spec
        identities = [layer.identity for layer in self.layers]
        if subvalvular_spec is not None:
            identities.append({"subvalvular": subvalvular_spec.recipe()})
        if tricuspid_subvalvular_spec is not None:
            identities.append({"tricuspid_subvalvular": tricuspid_subvalvular_spec.recipe()})
        self.identity = _digest(identities if variation is None else [identities, variation])

    @classmethod
    def pericardium(cls, parts, reference_positions, spec_path=None):
        """Explicit earlier offset-layer reference, independent of fitted defaults."""
        return cls([PericardiumLayer.build(parts, reference_positions, spec_path)])

    @property
    def part_names(self):
        return tuple(name for layer in self.layers for name in layer.part_names)

    def native_parts(self, parts):
        """The native mesh the scanners use with this scene: the layers' left-out tetrahedra
        (a layered anatomy model's venous stubs) are not part of it. Node count and mesh identity
        stay, so recorded frames still fit."""
        for layer in self.layers:
            owner = getattr(layer, "native_parts", None)
            if callable(owner):
                parts = owner(parts)
        return parts

    def native_keep(self, n_cells):
        """Boolean per tetrahedron of the full native mesh that the scanners keep (see
        ``native_parts``), or None when no layer leaves any out."""
        keep = None
        for layer in self.layers:
            owner = getattr(layer, "native_keep", None)
            mask = owner(n_cells) if callable(owner) else None
            if mask is not None:
                keep = mask if keep is None else keep & mask
        return keep

    def native_opened(self, points, labels, frame):
        """Whether native tissue ``points`` of mesh ``labels`` at ``frame`` lie where a layer
        replaces the native heart (a layered model's vein mouths and artery tubes)."""
        opened = None
        for layer in self.layers:
            owner = getattr(layer, "native_opened", None)
            if callable(owner):
                mask = owner(points, labels, frame)
                opened = mask if opened is None else opened | mask
        return opened

    @property
    def native_opening_labels(self):
        """Native mesh labels whose sources a layer may open (empty: none)."""
        return tuple(
            sorted(
                {
                    int(label)
                    for layer in self.layers
                    for label in getattr(layer, "native_opening_labels", ())
                }
            )
        )

    def native_added_present(self, points, frame):
        """Bool per point: a layer owns the muscle it added to the mesh there at ``frame``."""
        present = None
        for layer in self.layers:
            owner = getattr(layer, "native_added_present", None)
            if callable(owner):
                mask = owner(points, frame)
                present = mask if present is None else present | mask
        return present

    def native_additions(self, density_per_mm3, seed, frame, parts):
        """Tissue sources the layers add to the native mesh (atrial muscle of a layered model's
        sleeves and caps): ``(vertex ids, barycentric weights, element)`` or None."""
        found = []
        for layer in self.layers:
            owner = getattr(layer, "native_additions", None)
            added = owner(density_per_mm3, seed, frame, parts) if callable(owner) else None
            if added is not None:
                found.append(added)
        if not found:
            return None
        return tuple(torch.cat(rows) for rows in zip(*found, strict=True))

    @property
    def layer_owned_myocardium(self):
        """Whether a layer paints native atrial muscle that no native tetrahedron owns."""
        return any(getattr(layer, "owns_native_muscle", False) for layer in self.layers)

    @property
    def native_replacement_labels(self):
        return tuple(
            sorted(
                {
                    label
                    for layer in self.layers
                    for label in getattr(layer, "native_replacement_labels", ())
                }
            )
        )

    @property
    def material_role_overrides(self):
        """Explicit source-block replacements shared by image consumers."""
        return {
            label: role
            for layer in self.layers
            for label, role in getattr(layer, "material_role_overrides", {}).items()
        }

    @property
    def epicardial_outside_role(self):
        roles = [x.epicardial_outside_role for x in self.layers if x.epicardial_outside_role]
        return roles[0] if roles else None

    def require_roles(self, assignment, properties):
        """Every scene part needs a role assignment and its role needs properties."""
        self._require_bound()
        for name in self.part_names:
            if name not in assignment.parts:
                raise ValueError(f"The role assignment has no entry for scene part {name!r}")
            if assignment.parts[name].role not in properties.roles:
                raise ValueError(f"Role of scene part {name!r} has no properties")

    def paint(self, part_id, grid, frame, *, coverage_required=None):
        """Paint the layers and require fitted anatomy where the sampler can use it."""
        self._require_bound()
        if coverage_required is not None:
            from cardioforger.imaging.scene.anatomy import AnatomyLayer

            if coverage_required.shape != part_id.shape or coverage_required.dtype != torch.bool:
                raise ValueError("Anatomy coverage mask must match the raster grid")
        counts = {}
        for layer in self.layers:
            if coverage_required is not None and isinstance(layer, AnatomyLayer):
                part_id, layer_counts = layer.paint(
                    part_id, grid, frame, coverage_required=coverage_required
                )
            else:
                part_id, layer_counts = layer.paint(part_id, grid, frame)
            for name, count in layer_counts.items():
                counts[name] = counts.get(name, 0) + count
        return part_id, counts

    def scatterers(self, density_per_mm3, seed, *, blood_density_per_mm3=None):
        self._require_bound()
        blood = {"blood_density_per_mm3": blood_density_per_mm3}
        return [
            layer.scatterers(density_per_mm3, seed, **blood)
            if blood_density_per_mm3 is not None and getattr(layer, "samples_vessel_blood", False)
            else layer.scatterers(density_per_mm3, seed)
            for layer in self.layers
        ]

    def interfaces(self, frame):
        self._require_bound()
        return [item for layer in self.layers for item in layer.interfaces(frame)]

    def _require_bound(self):
        if self.subvalvular_spec is not None or self.tricuspid_subvalvular_spec is not None:
            raise ValueError(
                "Subvalvular anatomy must bind to accepted shell sources via the runner"
            )

    @property
    def has_solid_occupancy(self):
        """Whether a layer supplies image-side exclusion for blood particles."""
        return any(callable(getattr(layer, "solid_occupancy", None)) for layer in self.layers)

    def solid_occupancy(self, points_m, frame):
        """Added solid at world positions (N, 3) in metres; device bool (N,).

        Only layers declaring this optional query contribute. This is not a
        universal scene/mesh containment test. Missing providers mean no added
        exclusion, and are listed in metadata. No input or flow is modified.
        """
        if points_m.ndim != 2 or points_m.shape[1] != 3:
            raise ValueError("solid_occupancy expects world points (N, 3) in metres")
        occupied = torch.zeros(len(points_m), dtype=torch.bool, device=points_m.device)
        if len(points_m):
            for layer in self.layers:
                query = getattr(layer, "solid_occupancy", None)
                if callable(query):
                    mask = query(points_m, frame)
                    if mask.shape != occupied.shape or mask.dtype != torch.bool:
                        raise ValueError(f"{layer.name}: solid occupancy must be bool (N,)")
                    if mask.device != occupied.device:
                        raise ValueError(f"{layer.name}: solid occupancy changed the point device")
                    occupied |= mask
        return occupied

    def metadata(self):
        out = {"identity": self.identity, "layers": [layer.metadata() for layer in self.layers]}
        if self.has_solid_occupancy:
            out["solid_exclusion"] = {
                "scope": "image-side blood contribution only; saved flow unchanged",
                "coordinates": "world metres at the supplied saved geometry frame",
                "providers": [
                    x.name for x in self.layers if callable(getattr(x, "solid_occupancy", None))
                ],
                "without_provider": [
                    x.name for x in self.layers if not callable(getattr(x, "solid_occupancy", None))
                ],
                "fallback": "no added exclusion for layers without a provider",
            }
        if self.variation is not None:
            out["variation"] = self.variation
        return out


DEFAULT_SPECS = {
    "pericardium": "scene_pericardium_default.json",
    "great_vessels": "scene_vessels_default.json",
    "coronary_arteries": "scene_coronaries_default.json",
    "texture": "scene_texture_default.json",
}
LAYER_TYPES = (*DEFAULT_SPECS, "anatomy", "native_partition")


def _vary(kind, spec_path, ranges, rng):
    """(modified spec object, sampled values) for a layer's ``vary`` entry."""
    path = spec_path or default_config_path(DEFAULT_SPECS[kind])
    spec = json.loads(Path(path).read_text())
    if not isinstance(ranges, dict) or not ranges:
        raise ValueError(f"scene file: {kind} 'vary' is a non-empty {{field: [lo, hi]}} object")
    values = {}
    for field in sorted(ranges):
        bounds = ranges[field]
        *parents, key = field.split(".")
        node = spec
        for name in parents:
            node = node.get(name) if isinstance(node, dict) else None
        current = node.get(key) if isinstance(node, dict) else None
        numbers = [current, *bounds] if isinstance(bounds, list) and len(bounds) == 2 else []
        if not numbers or any(
            isinstance(x, bool) or not isinstance(x, int | float) for x in numbers
        ):
            raise ValueError(f"scene file: {kind} cannot vary {field!r} over {bounds!r}")
        low, high = bounds
        if not low <= high:
            raise ValueError(f"scene file: {kind} vary {field!r} needs lo <= hi")
        if isinstance(current, int):
            node[key] = int(rng.integers(math.ceil(low), math.floor(high) + 1))
        else:
            node[key] = float(rng.uniform(low, high))
        values[field] = node[key]
    return spec, values


def _layer_spec_path(spec, base, stack):
    """A path for a layer's ``spec`` entry: ``None`` (packaged default), a path (relative ones
    are taken against the scene file) or an inline object (written to a temporary file, so
    every layer loads its spec like a file and records its hash)."""
    if spec is None:
        return None
    if isinstance(spec, dict):
        import tempfile

        folder = Path(stack.enter_context(tempfile.TemporaryDirectory()))
        target = folder / "spec.json"
        target.write_text(json.dumps(spec))  # order matters: a vessel's parent comes before it
        return target
    if not isinstance(spec, str):
        raise ValueError("a layer 'spec' is a path string or an inline JSON object")
    path = Path(spec)
    if path.is_absolute() or base is None:
        return path
    if (base / path).exists():
        return base / path
    packaged = default_config_path(spec)  # a bare name of a packaged config
    return packaged if packaged.exists() else base / path


def _build_layer(kind, parts, reference_positions, spec_path, built, anatomy_model=None):
    if kind == "native_partition":
        from cardioforger.imaging.scene.native_partition import NativePartitionLayer

        return NativePartitionLayer.build(parts, reference_positions, spec_path)
    if kind == "anatomy":
        from cardioforger.imaging.scene.anatomy import AnatomyLayer

        return AnatomyLayer.build(parts, reference_positions, spec_path, model_path=anatomy_model)
    if kind == "pericardium":
        return PericardiumLayer.build(parts, reference_positions, spec_path)
    if kind == "great_vessels":
        from cardioforger.imaging.scene.vessels import VesselLayer

        return VesselLayer.build(parts, reference_positions, spec_path)
    if kind == "coronary_arteries":
        from cardioforger.imaging.scene.coronaries import CoronaryLayer

        provider = built.get("pericardium")
        if provider is None and "anatomy" in built:
            provider = built["anatomy"].pericardial_attachment_scene(parts, reference_positions)
        layer = CoronaryLayer.build(parts, reference_positions, spec_path, pericardium=provider)
        from cardioforger.imaging.scene.coronary_tree import CoronaryTreeLayer

        if isinstance(layer, CoronaryTreeLayer) and "anatomy" in built:
            layer.bind_anatomy(built["anatomy"])
        return layer
    if kind == "texture":
        from cardioforger.imaging.scene.texture import TextureLayer

        return TextureLayer.build(parts, reference_positions, spec_path)
    raise ValueError(f"Unsupported scene layer {kind!r}; use fitted anatomy")


PACKAGED_SCENE_POSITIONS = (
    ("scene_full_default.json", "ct_mr"),
    ("scene_full_echo_close.json", "us"),
)


def packaged_scene_position(path):
    """Fitted position (``ct_mr`` or ``us``) whose packaged default scene file ``path`` is, or
    ``None`` for any other scene file."""
    resolved = Path(path).resolve()
    for name, position in PACKAGED_SCENE_POSITIONS:
        if resolved == default_config_path(name).resolve():
            return position
    return None


def model_default_scene(model, position):
    """The prepared model's own scene file for ``position`` (``"ct_mr"`` or ``"us"``), resolved,
    or ``None`` when its manifest names no ``default_scenes`` entry."""
    selected = model.document.get("default_scenes", {}).get(position)
    return (model.path.parent / selected).resolve() if selected else None


def default_scene_redirect(path, model):
    """Scene of the prepared ``model`` that replaces a packaged default scene file, or ``None``
    (``path`` is not a packaged default, or the model declares no scene for its position)."""
    position = packaged_scene_position(path)
    return model_default_scene(model, position) if position else None


def load_scene(path, parts, reference_positions, variation_seed=None, *, anatomy_model=None):
    """Scene of the JSON at ``path`` (``None``: the packaged fitted-anatomy default).

    Two forms. A single-layer file is a pericardial spec (the original form). A file with a
    ``"layers"`` list, ``{"schema": 1, "layers": [{"layer": "pericardium" | "great_vessels" |
    "coronary_arteries" | "anatomy" | "texture", "spec": <path or inline object,
    optional>, "vary": {field: [lo, hi]} (optional)}, ...], "variation_seed": <int, optional>}``,
    builds each layer in file order (later layers write after earlier ones; coronaries receive
    the pericardial layer built before them, so list the pericardium first). ``variation_seed``
    overrides the file's seed; see the module docstring for ``vary``."""
    if path is None:
        path = default_config_path("scene_full_default.json")
    path = Path(path)
    raw = json.loads(path.read_text())
    if not (isinstance(raw, dict) and "layers" in raw):
        return Scene.pericardium(parts, reference_positions, path)
    if packaged_scene_position(path) is not None:
        from cardioforger.anatomy.model import AnatomicalModel, prepared_model_path

        implicit = any(
            entry.get("layer") == "anatomy"
            and isinstance(entry.get("spec"), dict)
            and entry["spec"].get("model") == "@prepared"
            for entry in raw.get("layers", [])
        )
        if anatomy_model is None and implicit:
            anatomy_model = prepared_model_path()
        if anatomy_model is not None:
            redirect = default_scene_redirect(path, AnatomicalModel.load(anatomy_model))
            if redirect is not None:
                path = redirect
                raw = json.loads(path.read_text())
    extra = set(raw) - {
        "schema",
        "provenance",
        "layers",
        "variation_seed",
        "subvalvular",
        "tricuspid_subvalvular",
    }
    if extra or raw.get("schema", 1) != 1:
        raise ValueError(f"scene file: unknown keys {sorted(extra)} or schema other than 1")
    entries = raw["layers"]
    if not isinstance(entries, list) or not entries:
        raise ValueError("scene file: 'layers' is a non-empty list")
    anatomical = [
        i
        for i, entry in enumerate(entries)
        if isinstance(entry, dict) and entry.get("layer") == "anatomy"
    ]
    if anatomical and anatomical != [0]:
        raise ValueError("The one fitted anatomy layer must be first in a scene")
    seed = raw.get("variation_seed") if variation_seed is None else variation_seed
    rng = None if seed is None else np.random.default_rng(int(seed))
    built, sampled = {}, {}
    with contextlib.ExitStack() as stack:
        for entry in entries:
            if not isinstance(entry, dict) or set(entry) - {"layer", "spec", "vary"}:
                raise ValueError(
                    f"scene file: a layer entry is {{'layer', 'spec', 'vary'}}, got {entry!r}"
                )
            kind = entry.get("layer")
            if kind in ("thorax", "chest"):
                raise ValueError(
                    "Independent thorax/chest fitting is retired; use a fitted anatomy model "
                    "with ct_mr/us position"
                )
            if kind not in LAYER_TYPES:
                raise ValueError(f"scene file: unknown layer {kind!r}; known {LAYER_TYPES}")
            if kind in built:
                raise ValueError(f"scene file: layer {kind!r} listed twice")
            spec_path = _layer_spec_path(entry.get("spec"), path.parent, stack)
            if "vary" in entry:
                if kind in ("anatomy", "native_partition") or (
                    "anatomy" in built and kind != "texture"
                ):
                    raise ValueError(
                        "Anatomical geometry is fixed; only texture properties "
                        "may vary at render time"
                    )
                if rng is None:
                    raise ValueError("scene file: 'vary' needs a variation_seed")
                spec, sampled[kind] = _vary(kind, spec_path, entry["vary"], rng)
                spec_path = _layer_spec_path(spec, None, stack)
            if "anatomy" in built and kind not in ("anatomy", "texture"):
                model = built["anatomy"].model
                expected = model.document.get("attached_detail_specs", {}).get(kind)
                if kind == "native_partition" and spec_path is None:
                    raise ValueError("native_partition requires an explicit prepared recipe")
                selected = spec_path or default_config_path(DEFAULT_SPECS[kind])
                if expected is None or _digest(json.loads(Path(selected).read_text())) != expected:
                    raise ValueError(f"{kind} geometry differs from the prepared anatomy recipe")
            built[kind] = _build_layer(
                kind, parts, reference_positions, spec_path, built, anatomy_model
            )
    if "anatomy" in built and "pericardium" in built:
        raise ValueError(
            "Prepared anatomy already owns pericardial layers; do not add a second pericardium"
        )
    variation = {"seed": int(seed), "values": sampled} if sampled else None
    from cardioforger.imaging.scene.subvalvular import (
        SubvalvularSpec,
        TricuspidSubvalvularSpec,
    )

    pending = {}
    for name, spec_class in (
        ("subvalvular", SubvalvularSpec),
        ("tricuspid_subvalvular", TricuspidSubvalvularSpec),
    ):
        if name not in raw:
            continue
        spec = spec_class(**raw[name])
        if "anatomy" in built:
            expected = built["anatomy"].model.document.get("attached_detail_specs", {}).get(name)
            if expected != _digest(spec.recipe()):
                raise ValueError(f"{name} geometry differs from the prepared anatomy recipe")
        pending[name] = spec
    return Scene(
        built.values(), variation, pending.get("subvalvular"), pending.get("tricuspid_subvalvular")
    )
