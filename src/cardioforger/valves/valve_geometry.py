"""CPU preparation of passive, individually labeled leaflet shell meshes.

Generated templates are anatomical approximations, not recovered patient anatomy.
Attachments transfer source-node *displacements* about the saved reference, retaining
explicit donor/generated hinge offsets. No source mesh or mechanical cap is changed.
"""

import hashlib
import json
import weakref
from dataclasses import dataclass, field, fields, replace
from itertools import pairwise
from pathlib import Path
from types import MappingProxyType

import numpy as np

LEAFLET_NAMES = {
    "mitral": ("anterior", "posterior"),
    "tricuspid": ("anterior", "posterior", "septal"),
    "aortic": ("left_coronary", "right_coronary", "noncoronary"),
}
VALVE_MATERIAL_IDS = {"mitral": 37, "tricuspid": 36, "aortic": 35}
_SCHEMA = 1


def _array(value, dtype, *, ndim=None, columns=None):
    original = np.asarray(value)
    if np.issubdtype(np.dtype(dtype), np.integer) and not np.issubdtype(original.dtype, np.integer):
        raise ValueError("Index arrays must have integer dtype")
    out = np.array(value, dtype=dtype, copy=True)
    if ndim is not None and out.ndim != ndim:
        raise ValueError(f"Expected {ndim}-dimensional array")
    if columns is not None and (out.ndim != 2 or out.shape[1] != columns):
        raise ValueError(f"Expected array with {columns} columns")
    if not np.isfinite(out).all():
        raise ValueError("Arrays must contain finite values")
    out.flags.writeable = False
    return out


def _ids_in_range(ids, size):
    if ids.size and (ids.min() < 0 or ids.max() >= size):
        raise ValueError("Vertex/source index out of range")


def _metadata(value):
    # JSON round trip rejects objects with hidden mutable/nonserializable state.
    copied = json.loads(json.dumps(dict(value), sort_keys=True, allow_nan=False))
    if not copied.get("description"):
        raise ValueError("Geometry provenance requires a description")
    return MappingProxyType(copied)


@dataclass(frozen=True)
class SourceAttachment:
    """Fixed nonnegative interpolation weights, with explicit source-node identity."""

    vertex_ids: np.ndarray
    source_node_ids: np.ndarray
    weights: np.ndarray
    provenance: str

    def __post_init__(self):
        ids = _array(self.vertex_ids, np.int64, ndim=1)
        source = _array(self.source_node_ids, np.int64, ndim=2)
        weights = _array(self.weights, np.float64, ndim=2)
        if (
            not len(ids)
            or len(np.unique(ids)) != len(ids)
            or source.shape != weights.shape
            or source.shape[0] != len(ids)
            or source.shape[1] < 1
            or (ids < 0).any()
            or (source < 0).any()
            or (weights < 0).any()
            or not np.allclose(weights.sum(1), 1, rtol=0, atol=1e-12)
            or not self.provenance.strip()
        ):
            raise ValueError("Invalid source attachment or interpolation weights")
        object.__setattr__(self, "vertex_ids", ids)
        object.__setattr__(self, "source_node_ids", source)
        object.__setattr__(self, "weights", weights)

    def interpolate(self, source_nodes_m):
        nodes = np.asarray(source_nodes_m)
        _ids_in_range(self.source_node_ids, len(nodes))
        return np.einsum("ak,akj->aj", self.weights, nodes[self.source_node_ids])


@dataclass(frozen=True)
class ValveGeometry:
    name: str
    vertices_m: np.ndarray
    triangles: np.ndarray
    triangle_leaflet_ids: np.ndarray
    leaflet_names: tuple[str, ...]
    annulus: SourceAttachment
    free_edges: tuple[np.ndarray, ...]
    commissure_ids: np.ndarray
    reference_source_nodes_m: np.ndarray
    pressure_normal: np.ndarray
    thickness_m: float
    provenance: dict
    radial_coordinates: np.ndarray
    chord_edges: np.ndarray = field(default_factory=lambda: np.empty((0, 2), np.int64))
    roots: SourceAttachment | None = None
    chord_attachment_vertex_ids: np.ndarray = field(default_factory=lambda: np.empty(0, np.int64))
    chord_attachment_shell_vertex_ids: np.ndarray = field(
        default_factory=lambda: np.empty(0, np.int64)
    )
    chord_attachment_offsets_m: np.ndarray = field(default_factory=lambda: np.empty(0, np.float64))

    def __post_init__(self):
        if self.name not in LEAFLET_NAMES or tuple(self.leaflet_names) != LEAFLET_NAMES[self.name]:
            raise ValueError("Anatomical valve/leaflet names do not match")
        specifications = {
            "vertices_m": (np.float64, None, 3),
            "triangles": (np.int64, None, 3),
            "triangle_leaflet_ids": (np.int64, 1, None),
            "commissure_ids": (np.int64, 1, None),
            "reference_source_nodes_m": (np.float64, None, 3),
            "pressure_normal": (np.float64, 1, None),
            "radial_coordinates": (np.float64, 1, None),
            "chord_edges": (np.int64, None, 2),
            "chord_attachment_vertex_ids": (np.int64, 1, None),
            "chord_attachment_shell_vertex_ids": (np.int64, 1, None),
            "chord_attachment_offsets_m": (np.float64, 1, None),
        }
        for key, (dtype, ndim, columns) in specifications.items():
            object.__setattr__(
                self, key, _array(getattr(self, key), dtype, ndim=ndim, columns=columns)
            )
        object.__setattr__(self, "leaflet_names", tuple(self.leaflet_names))
        object.__setattr__(
            self, "free_edges", tuple(_array(x, np.int64, ndim=1) for x in self.free_edges)
        )
        object.__setattr__(self, "provenance", _metadata(self.provenance))
        n, count = len(self.vertices_m), len(self.leaflet_names)
        if not n or not len(self.triangles) or not len(self.reference_source_nodes_m):
            raise ValueError("Leaflet and source reference meshes cannot be empty")
        for ids in (self.triangles, self.chord_edges, self.commissure_ids):
            _ids_in_range(ids, n)
        if len(self.triangle_leaflet_ids) != len(self.triangles) or set(
            self.triangle_leaflet_ids.tolist()
        ) != set(range(count)):
            raise ValueError("Every anatomical leaflet needs labelled triangles")
        if (
            self.pressure_normal.shape != (3,)
            or not np.isclose(np.linalg.norm(self.pressure_normal), 1, rtol=0, atol=1e-10)
            or not 0 < self.thickness_m < 0.01
            or len(self.radial_coordinates) != n
            or (self.radial_coordinates < 0).any()
            or (self.radial_coordinates > 1).any()
            or len(self.commissure_ids) != count
            or len(np.unique(self.commissure_ids)) != count
            or len(self.free_edges) != count
        ):
            raise ValueError("Invalid normal, thickness, commissures or radial coordinates")
        tri = self.vertices_m[self.triangles]
        twice_area = np.linalg.norm(np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]), axis=1)
        if (twice_area <= 1e-14).any():
            raise ValueError("Degenerate leaflet triangles")
        canonical = np.sort(self.triangles, axis=1)
        if len(np.unique(canonical, axis=0)) != len(canonical):
            raise ValueError("Duplicate leaflet triangles")
        for attachment in (self.annulus, self.roots):
            if attachment is not None:
                _ids_in_range(attachment.vertex_ids, n)
                _ids_in_range(attachment.source_node_ids, len(self.reference_source_nodes_m))
        if not np.allclose(self.radial_coordinates[self.annulus.vertex_ids], 0, atol=1e-12):
            raise ValueError("Annular radial coordinates must be zero")
        if not set(self.commissure_ids).issubset(set(self.annulus.vertex_ids)):
            raise ValueError("Commissures must be attached to annular source supports")
        for i, edge in enumerate(self.free_edges):
            _ids_in_range(edge, n)
            if len(edge) < 3 or len(np.unique(edge)) != len(edge):
                raise ValueError("Each leaflet needs an ordered free-edge chain")
            own = set(self.triangles[self.triangle_leaflet_ids == i].ravel())
            if not set(edge).issubset(own):
                raise ValueError("Free edges must belong to their anatomical leaflet")
            own_faces = self.triangles[self.triangle_leaflet_ids == i]
            edges = np.sort(
                np.concatenate((own_faces[:, :2], own_faces[:, 1:], own_faces[:, ::2])), axis=1
            )
            unique, occurrences = np.unique(edges, axis=0, return_counts=True)
            if (occurrences > 2).any():
                raise ValueError("Nonmanifold leaflet shell")
            directed = np.concatenate(
                (own_faces[:, [0, 1]], own_faces[:, [1, 2]], own_faces[:, [2, 0]])
            )
            _, inverse = np.unique(np.sort(directed, axis=1), axis=0, return_inverse=True)
            orientation_sum = np.bincount(
                inverse, weights=np.where(directed[:, 0] < directed[:, 1], 1, -1)
            )
            if np.any(orientation_sum[occurrences == 2] != 0):
                raise ValueError("Inconsistent leaflet triangle winding")
            boundary = {tuple(x) for x in unique[occurrences == 1]}
            if not all(tuple(sorted(pair)) in boundary for pair in pairwise(edge)):
                raise ValueError("Free-edge chain must follow leaflet boundary edges")
        if self.name == "aortic" and (len(self.chord_edges) or self.roots is not None):
            raise ValueError("Semilunar aortic leaflets have no papillary chordae")
        if bool(len(self.chord_edges)) != (self.roots is not None):
            raise ValueError("Chord edges require explicit moving source-bound roots")
        if self.roots is not None:
            if np.intersect1d(self.roots.vertex_ids, self.annulus.vertex_ids).size:
                raise ValueError("Root and annulus attachments must be distinct")
            if not set(self.roots.vertex_ids).issubset(set(self.chord_edges.ravel())):
                raise ValueError("Every root must be connected by a chord")
            if (
                np.linalg.norm(np.diff(self.vertices_m[self.chord_edges], axis=1)[:, 0], axis=1)
                <= 1e-9
            ).any():
                raise ValueError("Chord lengths must be positive")
        ghosts, parents, offsets = (
            self.chord_attachment_vertex_ids,
            self.chord_attachment_shell_vertex_ids,
            self.chord_attachment_offsets_m,
        )
        if len(ghosts) != len(parents) or len(ghosts) != len(offsets):
            raise ValueError("Chord underside attachment arrays must have equal lengths")
        if len(ghosts):
            _ids_in_range(ghosts, n)
            _ids_in_range(parents, n)
            shell_ids = np.unique(self.triangles)
            if (
                len(np.unique(ghosts)) != len(ghosts)
                or np.intersect1d(ghosts, shell_ids).size
                or not np.isin(parents, shell_ids).all()
                or not np.isin(ghosts, self.chord_edges).all()
                or (offsets <= 0).any()
                or (offsets >= 0.01).any()
            ):
                raise ValueError("Invalid declared chord underside attachments")
            if self.roots is not None and np.intersect1d(ghosts, self.roots.vertex_ids).size:
                raise ValueError("Chord underside attachments cannot also be root supports")
            normals = _shell_vertex_normals(self.vertices_m, self.triangles)
            expected = self.vertices_m[parents] + offsets[:, None] * normals[parents]
            if not np.allclose(self.vertices_m[ghosts], expected, rtol=0, atol=1e-12):
                raise ValueError("Reference underside attachments must follow shell area normals")
        if "material_column_hinge_vertex_ids" in self.provenance:
            columns = _array(self.provenance["material_column_hinge_vertex_ids"], np.int64, ndim=1)
            if len(columns) != n or self.provenance.get("geometry_origin") != "generated":
                raise ValueError("Explicit material columns require a complete generated mapping")
            _ids_in_range(columns, n)
            for leaflet in range(count):
                ids = np.unique(self.triangles[self.triangle_leaflet_ids == leaflet])
                hinge = np.intersect1d(ids, self.annulus.vertex_ids)
                if not np.isin(columns[ids], hinge).all() or not np.array_equal(
                    columns[hinge], hinge
                ):
                    raise ValueError("Material columns must bind their own leaflet annular feet")

    def fingerprint(self):
        """Identity includes source reference, attachments, topology and provenance.

        The array part is hashed once per geometry object while its arrays stay
        read-only (``_array_digest``); the metadata, provenance included, every call.
        """
        digest, source_sha256 = _array_digest(self)
        digest = digest.copy()
        metadata = _serialized_metadata(self, source_sha256)
        digest.update(json.dumps(metadata, sort_keys=True, allow_nan=False).encode())
        return digest.hexdigest()

    def to_tensors(self, *, device="cpu", dtype=None):
        """Copy prepared arrays to a selected device once; never start a solver."""
        import torch

        dtype = torch.float64 if dtype is None else dtype
        arrays, _ = _serialize(self)
        result = {}
        for key, value in arrays.items():
            target_dtype = torch.long if np.issubdtype(value.dtype, np.integer) else dtype
            result[key] = torch.tensor(value.copy(), dtype=target_dtype, device=device)
        return result


# Array part of ``ValveGeometry.fingerprint`` per live geometry object: the SHA-256 state
# after the arrays and the source-reference digest. Hashing the arrays dominates the
# fingerprint (the source reference nodes of a prepared heart are about 0.8 MB, about
# 0.7 ms per call), and the reduced-valve graph runners recompute every model's identity,
# geometry fingerprint included, on each pressure trial. Reuse is safe because the arrays
# are immutable: ``_array`` stores read-only copies, so an in-place write raises instead
# of going unnoticed, and the frozen dataclasses cannot rebind them. The state is reused
# only while the geometry still holds the same array objects and every one of them is
# still read-only; a geometry whose arrays were made writeable is hashed in full on
# every call. The metadata, including the nested and mutable provenance dictionaries, is
# serialized on every call, so the fingerprint and the runner identity still follow any
# in-place change to it.
_ARRAY_DIGESTS = {}


def _held_arrays(geometry):
    """Every array the geometry holds directly, in attachments or in tuple fields."""
    held = []
    for owner in (geometry, geometry.annulus, geometry.roots):
        if owner is None:
            continue
        for item in fields(owner):
            value = getattr(owner, item.name)
            values = value if isinstance(value, tuple) else (value,)
            held.extend(array for array in values if isinstance(array, np.ndarray))
    return tuple(held)


def _array_digest(geometry):
    """(SHA-256 state after the fingerprint arrays, source-reference SHA-256)."""
    held = _held_arrays(geometry)
    immutable = not any(array.flags.writeable for array in held)
    key = id(geometry)
    entry = _ARRAY_DIGESTS.get(key)
    if (
        immutable
        and entry is not None
        and entry[0]() is geometry
        and len(entry[1]) == len(held)
        and all(a is b for a, b in zip(entry[1], held, strict=True))
    ):
        return entry[2], entry[3]
    digest = hashlib.sha256()
    for name, value in sorted(_serialized_arrays(geometry).items()):
        digest.update(name.encode())
        digest.update(str(value.dtype).encode())
        digest.update(str(value.shape).encode())
        digest.update(value.tobytes())
    source_sha256 = hashlib.sha256(geometry.reference_source_nodes_m.tobytes()).hexdigest()
    if immutable:
        # The entry dies with the geometry, before its id can be reused.
        owner = weakref.ref(geometry, lambda _, key=key: _ARRAY_DIGESTS.pop(key, None))
        _ARRAY_DIGESTS[key] = (owner, held, digest, source_sha256)
    else:
        _ARRAY_DIGESTS.pop(key, None)
    return digest, source_sha256


def _serialize(geometry):
    source_sha256 = hashlib.sha256(geometry.reference_source_nodes_m.tobytes()).hexdigest()
    return _serialized_arrays(geometry), _serialized_metadata(geometry, source_sha256)


def _serialized_arrays(geometry):
    arrays = {
        key: getattr(geometry, key)
        for key in (
            "vertices_m",
            "triangles",
            "triangle_leaflet_ids",
            "commissure_ids",
            "reference_source_nodes_m",
            "pressure_normal",
            "radial_coordinates",
            "chord_edges",
        )
    }
    for prefix, attachment in (("annulus", geometry.annulus), ("root", geometry.roots)):
        for key in ("vertex_ids", "source_node_ids", "weights"):
            arrays[f"{prefix}_{key}"] = (
                getattr(attachment, key)
                if attachment is not None
                else np.empty(
                    (0,) if key == "vertex_ids" else (0, 1),
                    dtype=np.float64 if key == "weights" else np.int64,
                )
            )
    arrays["free_edge_vertex_ids"] = np.concatenate(geometry.free_edges)
    arrays["free_edge_offsets"] = np.cumsum([0, *map(len, geometry.free_edges)], dtype=np.int64)
    # Absent bindings remain byte-for-byte compatible with the original schema
    # and fingerprint. Declared derived endpoints are explicit additional arrays.
    if len(geometry.chord_attachment_vertex_ids):
        for key in (
            "chord_attachment_vertex_ids",
            "chord_attachment_shell_vertex_ids",
            "chord_attachment_offsets_m",
        ):
            arrays[key] = getattr(geometry, key)
    return arrays


def _serialized_metadata(geometry, source_sha256):
    return {
        "schema": _SCHEMA,
        "name": geometry.name,
        "leaflet_names": geometry.leaflet_names,
        "units": "m",
        "thickness_m": geometry.thickness_m,
        "provenance": dict(geometry.provenance),
        "annulus_provenance": geometry.annulus.provenance,
        "root_provenance": None if geometry.roots is None else geometry.roots.provenance,
        "pressure_convention": (
            "positive upstream-minus-downstream pressure acts along pressure_normal"
        ),
        "attachment_convention": (
            "source displacement about saved reference; retain reference hinge offsets"
        ),
        "source_reference_sha256": source_sha256,
    }


def save_valve_geometry(path, geometry):
    """Save a complete, validated geometry artifact without pickle or source imagery."""
    arrays, metadata = _serialize(geometry)
    metadata["fingerprint"] = geometry.fingerprint()
    with Path(path).open("wb") as stream:
        np.savez_compressed(
            stream, **arrays, metadata=np.array(json.dumps(metadata, sort_keys=True))
        )


def load_valve_geometry(path):
    with np.load(path, allow_pickle=False) as archive:
        metadata = json.loads(str(archive["metadata"]))
        if metadata.get("schema") != _SCHEMA or metadata.get("units") != "m":
            raise ValueError("Unsupported valve artifact schema/units")
        arrays = {key: archive[key] for key in archive.files if key != "metadata"}
    attachments = {}
    for prefix in ("annulus", "root"):
        attachments[prefix] = (
            None
            if not len(arrays[f"{prefix}_vertex_ids"])
            else SourceAttachment(
                arrays[f"{prefix}_vertex_ids"],
                arrays[f"{prefix}_source_node_ids"],
                arrays[f"{prefix}_weights"],
                metadata[f"{prefix}_provenance"],
            )
        )
    offsets = arrays.pop("free_edge_offsets")
    free_ids = arrays.pop("free_edge_vertex_ids")
    if (
        len(offsets) != len(metadata["leaflet_names"]) + 1
        or offsets[0] != 0
        or offsets[-1] != len(free_ids)
        or (np.diff(offsets) <= 0).any()
    ):
        raise ValueError("Invalid saved free-edge offsets")
    direct = {
        key: value for key, value in arrays.items() if not key.startswith(("annulus_", "root_"))
    }
    geometry = ValveGeometry(
        **direct,
        name=metadata["name"],
        leaflet_names=tuple(metadata["leaflet_names"]),
        annulus=attachments["annulus"],
        roots=attachments["root"],
        free_edges=tuple(free_ids[a:b] for a, b in pairwise(offsets)),
        thickness_m=metadata["thickness_m"],
        provenance=metadata["provenance"],
    )
    if geometry.fingerprint() != metadata.get("fingerprint"):
        raise ValueError("Valve artifact fingerprint mismatch")
    if hashlib.sha256(geometry.reference_source_nodes_m.tobytes()).hexdigest() != metadata.get(
        "source_reference_sha256"
    ):
        raise ValueError("Valve source reference hash mismatch")
    return geometry


def source_annulus_proxy(name, nodes_m, cells, material_ids):
    """Return ordered source-node IDs of the named block's projected convex rim.

    This is an explicit coarse attachment proxy, not a recovered anatomical hinge.
    The returned order has a PCA-dependent sign; caller supplies anatomical pressure normal.
    """
    from scipy.spatial import ConvexHull

    if name not in VALVE_MATERIAL_IDS:
        raise ValueError("Unknown valve")
    points = _array(nodes_m, np.float64, columns=3)
    cells = _array(cells, np.int64, columns=4)
    tags = np.asarray(material_ids)
    if tags.shape != (len(cells),):
        raise ValueError("One material ID required per tetrahedron")
    _ids_in_range(cells, len(points))
    selected = np.unique(cells[tags == VALVE_MATERIAL_IDS[name]])
    if len(selected) < 6:
        raise ValueError(f"Missing/insufficient {name} valve block")
    relative = points[selected] - points[selected].mean(0)
    _, singular, axes = np.linalg.svd(relative, full_matrices=False)
    if singular[1] <= 1e-9:
        raise ValueError("Degenerate annular source block")
    perimeter = selected[ConvexHull(relative @ axes[:2].T).vertices]
    return perimeter, {
        "description": (
            f"Generated attachment proxy from source material {VALVE_MATERIAL_IDS[name]}"
        ),
        "method": (
            "PCA projection and convex outer source-node perimeter; not measured hinge anatomy"
        ),
        "source_material_id": VALVE_MATERIAL_IDS[name],
    }


def select_wall_root_nodes(
    name,
    source_nodes_m,
    annulus_source_node_ids,
    pressure_normal,
    wall_node_ids,
    *,
    annulus_axis=None,
):
    """Select explicit ventricular-wall supports for generated AV chordal tethers.

    Select near the generated commissural papillary-tip targets, rather than
    arbitrary equally spaced angular wall points. The source wall nodes drive
    supports; generated tip offsets retain their separate identity. Caller supplies
    nodes belonging to the correct ventricular material.
    """
    if name not in ("mitral", "tricuspid"):
        raise ValueError("Only atrioventricular valves have chordal supports")
    source = _array(source_nodes_m, np.float64, columns=3)
    ring = _array(annulus_source_node_ids, np.int64, ndim=1)
    candidates = _array(wall_node_ids, np.int64, ndim=1)
    _ids_in_range(ring, len(source))
    _ids_in_range(candidates, len(source))
    normal = np.array(pressure_normal, dtype=float, copy=True)
    if normal.shape != (3,) or not np.isfinite(normal).all() or np.linalg.norm(normal) < 1e-12:
        raise ValueError("A finite pressure direction is required")
    normal = normal / np.linalg.norm(normal)
    center = source[ring].mean(0)
    radial = source[ring] - center
    radius = np.sqrt(np.mean(np.linalg.norm(radial, axis=1) ** 2))
    delta = source[candidates] - center
    keep = ((delta @ normal) > 0.25 * radius) & (np.linalg.norm(delta, axis=1) < 3.5 * radius)
    candidates = np.unique(candidates[keep])
    count = 2 if name == "mitral" else 3
    if len(candidates) < count:
        raise ValueError("No adequate downstream ventricular-wall root supports")
    shell = prepare_template_valve(name, source, ring, normal, annulus_axis=annulus_axis)
    targets = _commissural_root_positions(
        shell.vertices_m, shell.commissure_ids, center, normal, radius
    )
    selected = []
    for target in targets:
        distances = np.linalg.norm(source[candidates] - target, axis=1)
        for index in np.argsort(distances, kind="stable"):
            if int(candidates[index]) not in selected:
                selected.append(int(candidates[index]))
                break
    return np.asarray(selected, dtype=np.int64)


def _commissural_root_positions(vertices, commissures, center, normal, radius):
    """Generated AV tips beneath commissures, with bounded anatomical scale."""
    tips = vertices[commissures].copy()
    tips += 0.9 * radius * normal
    minimum_depth = np.max((vertices - center) @ normal) + 0.35 * radius
    tips += np.maximum(0.0, minimum_depth - (tips - center) @ normal)[:, None] * normal
    return tips


def _segment_crosses_shell(start, end, triangles):
    """Reject proper transverse intersections away from chord/triangle boundaries."""
    direction = end - start
    edge1, edge2 = triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0]
    h = np.cross(direction, edge2)
    determinant = np.einsum("ij,ij->i", edge1, h)
    keep = np.abs(determinant) > 1e-14
    inverse = np.divide(1.0, determinant, out=np.zeros_like(determinant), where=keep)
    relative = start - triangles[:, 0]
    u = np.einsum("ij,ij->i", relative, h) * inverse
    q = np.cross(relative, edge1)
    v = np.einsum("j,ij->i", direction, q) * inverse
    t = np.einsum("ij,ij->i", edge2, q) * inverse
    epsilon = 1e-8
    return bool(
        np.any(
            keep
            & (u > epsilon)
            & (v > epsilon)
            & (u + v < 1 - epsilon)
            & (t > epsilon)
            & (t < 1 - epsilon)
        )
    )


def _shell_vertex_normals(vertices, triangles):
    faces = vertices[triangles]
    normals = np.cross(faces[:, 1] - faces[:, 0], faces[:, 2] - faces[:, 0])
    result = np.zeros_like(vertices, dtype=float)
    np.add.at(result, triangles.ravel(), np.repeat(normals, 3, axis=0))
    lengths = np.linalg.norm(result, axis=1)
    return np.divide(
        result, lengths[:, None], out=np.zeros_like(result), where=lengths[:, None] > 0
    )


def prepare_template_valve(
    name,
    source_nodes_m,
    annulus_source_node_ids,
    pressure_normal,
    *,
    radial_rows=4,
    segments_per_leaflet=8,
    thickness_m=0.00065,
    chord_root_source_ids=None,
    attachment_provenance="Explicit supplied source-node annular proxy",
    annulus_axis=None,
):
    """Build separate closed/coaptable passive shells with optional AV tethers.

    MV has unequal anterior/posterior arcs, a generated saddle hinge and one shared
    geometric coaptation line. TV and AV meet along three central coaptation rays.
    Leaflets have distinct free-edge vertex IDs even where their rest positions meet.
    These are generated stress-free reference shapes, not measured loaded closure.
    ``annulus_axis`` points toward the first commissure and fixes anatomical rotation;
    omitted orientation follows the first supplied rim node and is explicitly unvalidated.
    """
    if name not in LEAFLET_NAMES:
        raise ValueError("Unknown valve")
    if radial_rows < 2 or segments_per_leaflet < 4:
        raise ValueError("Template needs at least two radial rows and four segments per leaflet")
    source = _array(source_nodes_m, np.float64, columns=3)
    ring_ids = _array(annulus_source_node_ids, np.int64, ndim=1)
    _ids_in_range(ring_ids, len(source))
    if len(ring_ids) < 6 or len(np.unique(ring_ids)) != len(ring_ids):
        raise ValueError("At least six distinct ordered annular source nodes are required")
    normal = np.array(pressure_normal, dtype=float, copy=True)
    if normal.shape != (3,) or not np.isfinite(normal).all() or np.linalg.norm(normal) < 1e-12:
        raise ValueError("A finite upstream-to-downstream pressure normal is required")
    normal /= np.linalg.norm(normal)
    ring = source[ring_ids]
    center = ring.mean(0)
    axis = ring[0] - center if annulus_axis is None else np.asarray(annulus_axis, float)
    axis = axis - (axis @ normal) * normal
    if np.linalg.norm(axis) < 1e-9:
        raise ValueError("Annular axis must not be parallel to pressure normal")
    axis = axis / np.linalg.norm(axis)
    other = np.cross(normal, axis)
    angles = np.mod(np.arctan2((ring - center) @ other, (ring - center) @ axis), 2 * np.pi)
    order = np.argsort(angles, kind="stable")
    angles, ring_ids, ring = angles[order], ring_ids[order], ring[order]
    if np.min(np.diff(np.r_[angles, angles[0] + 2 * np.pi])) < 1e-7:
        raise ValueError("Annular proxy has repeated projected ray directions")
    radius = np.sqrt(np.mean(np.sum((ring - center) ** 2, axis=1)))
    if not 0.001 < radius < 0.1:
        raise ValueError("Annular source scale is outside metre-based cardiac template bounds")
    fractions = {
        "mitral": (0.43, 0.57),
        "tricuspid": (0.43, 0.27, 0.30),
        "aortic": (0.31, 0.35, 0.34),
    }[name]
    stops = np.r_[0, np.cumsum(fractions)] * (2 * np.pi)
    count, seg = len(fractions), segments_per_leaflet
    hinge_angles = np.concatenate(
        [np.linspace(stops[i], stops[i + 1], seg, endpoint=False) for i in range(count)]
    )
    extended_angles = np.r_[angles[-1] - 2 * np.pi, angles, angles[0] + 2 * np.pi]
    extended_ids = np.r_[ring_ids[-1], ring_ids, ring_ids[0]]
    lo = np.searchsorted(extended_angles, hinge_angles, side="right") - 1
    weight = (hinge_angles - extended_angles[lo]) / (extended_angles[lo + 1] - extended_angles[lo])
    support_ids = np.stack((extended_ids[lo], extended_ids[lo + 1]), axis=1)
    support_weights = np.stack((1 - weight, weight), axis=1)
    hinges = np.einsum("ak,akj->aj", support_weights, source[support_ids])
    if name == "mitral":
        hinges = hinges + (0.10 * radius * np.cos(2 * hinge_angles))[:, None] * normal
    positions = list(hinges)
    radial = [0.0] * len(hinges)
    triangles, labels, free_edges = [], [], []
    for leaflet in range(count):
        grid = np.empty((radial_rows + 1, seg + 1), dtype=np.int64)
        hinge_ids = (leaflet * seg + np.arange(seg + 1)) % len(hinges)
        grid[0] = hinge_ids
        start, end = hinges[hinge_ids[0]], hinges[hinge_ids[-1]]
        coaptation_center = center + 0.12 * radius * normal
        for row in range(1, radial_rows + 1):
            u = row / radial_rows
            grid[row, 0], grid[row, -1] = hinge_ids[0], hinge_ids[-1]
            for column in range(1, seg):
                s = column / seg
                shape = np.sin(np.pi * s)
                hinge = hinges[hinge_ids[column]]
                if name == "mitral":
                    # Both opposing free edges trace the same geometric seam,
                    # in opposite directions. Their topology remains separate.
                    free = (1 - s) * start + s * end + 0.12 * radius * shape * normal
                elif column <= seg // 2:
                    fraction = column / (seg // 2)
                    free = (1 - fraction) * start + fraction * coaptation_center
                else:
                    fraction = (column - seg // 2) / (seg - seg // 2)
                    free = (1 - fraction) * coaptation_center + fraction * end
                billow = (0.07 if name == "aortic" else 0.04) * radius * u * (1 - u) * shape
                point = (1 - u) * hinge + u * free + billow * normal
                grid[row, column] = len(positions)
                positions.append(point)
                radial.append(u)
        for row in range(radial_rows):
            for column in range(seg):
                a, b, c, d = (
                    grid[row, column],
                    grid[row, column + 1],
                    grid[row + 1, column],
                    grid[row + 1, column + 1],
                )
                for face in ((a, b, d), (a, d, c)):
                    if len(set(face)) == 3:
                        triangles.append(face)
                        labels.append(leaflet)
        free_edges.append(grid[-1].copy())
    positions, triangles = np.asarray(positions), np.asarray(triangles, dtype=np.int64)
    face_points = positions[triangles]
    signs = (
        np.cross(face_points[:, 1] - face_points[:, 0], face_points[:, 2] - face_points[:, 0])
        @ normal
    )
    triangles[signs < 0] = triangles[signs < 0, ::-1]
    annulus = SourceAttachment(
        np.arange(len(hinges)), support_ids, support_weights, attachment_provenance
    )
    roots, chords = None, np.empty((0, 2), np.int64)
    ghost_ids = np.empty(0, np.int64)
    shell_attachment_ids = np.empty(0, np.int64)
    attachment_offsets = np.empty(0, np.float64)
    if chord_root_source_ids is not None:
        if name == "aortic":
            raise ValueError("Aortic valve cannot have papillary root supports")
        root_ids = _array(chord_root_source_ids, np.int64, ndim=1)
        _ids_in_range(root_ids, len(source))
        if len(root_ids) != count or len(np.unique(root_ids)) != len(root_ids):
            raise ValueError("AV chordal templates need one distinct wall support per commissure")
        if ((source[root_ids] - center) @ normal <= 0.1 * radius).any():
            raise ValueError("AV root supports must lie downstream on the ventricular side")
        root_vertices = np.arange(len(positions), len(positions) + len(root_ids))
        # Each papillary-tip proxy projects to a generated hinge commissure, so
        # opposing leaflets can share the two MV / three TV supports without
        # routing across the opposite leaflet's projected domain. Source wall
        # attachments and generated tip positions remain explicitly separate.
        root_positions = _commissural_root_positions(
            positions, np.arange(count) * seg, center, normal, radius
        )
        from scipy.optimize import linear_sum_assignment

        _, assignment = linear_sum_assignment(
            np.linalg.norm(root_positions[:, None] - source[root_ids][None], axis=2)
        )
        root_ids = root_ids[assignment]
        offsets = root_positions - source[root_ids]
        if np.max(np.linalg.norm(offsets, axis=1)) > 1.25 * radius:
            raise ValueError(
                "Wall supports are too distant from generated commissural papillary tips"
            )
        positions = np.concatenate((positions, root_positions))
        radial.extend([0.0] * len(root_ids))
        roots = SourceAttachment(
            root_vertices,
            root_ids[:, None],
            np.ones((len(root_ids), 1)),
            "Generated papillary-tip proxies projected at hinge commissures, attached to "
            "ventricular-wall source nodes with bounded explicit rest offsets; "
            "not measured papillary muscles",
        )
        connections = []
        for edge in free_edges:
            for vertex in edge[1:-1:2]:
                candidates = np.argsort(
                    np.linalg.norm(root_positions - positions[vertex], axis=1), kind="stable"
                )
                admissible = [
                    index
                    for index in candidates
                    if not _segment_crosses_shell(
                        positions[vertex], root_positions[index], positions[triangles]
                    )
                ]
                if not admissible:
                    raise ValueError("No nonintersecting underside route for generated chord")
                nearest = admissible[0]
                connections.append((int(vertex), int(root_vertices[nearest])))
        # Include every supplied root; source binding cannot silently become an unused point.
        for vertex in root_vertices:
            if vertex not in np.asarray(connections)[:, 1]:
                edge_nodes = np.concatenate([edge[1:-1] for edge in free_edges])
                candidates = edge_nodes[
                    np.argsort(
                        np.linalg.norm(positions[edge_nodes] - positions[vertex], axis=1),
                        kind="stable",
                    )
                ]
                admissible = [
                    node
                    for node in candidates
                    if not _segment_crosses_shell(
                        positions[node], positions[vertex], positions[triangles]
                    )
                ]
                if not admissible:
                    raise ValueError("Unused root has no nonintersecting underside chord route")
                nearest = admissible[0]
                connections.append((int(nearest), int(vertex)))
        chords = np.asarray(connections, dtype=np.int64)
        # Chordae insert on the ventricular surface, not the midsurface contact
        # seam. These derived endpoints carry no independent mechanical DOFs.
        shell_attachment_ids = np.unique(chords[:, 0])
        ghost_ids = np.arange(len(positions), len(positions) + len(shell_attachment_ids))
        attachment_offsets = np.full(len(ghost_ids), thickness_m / 2)
        normals = _shell_vertex_normals(positions, triangles)
        anchors = (
            positions[shell_attachment_ids]
            + attachment_offsets[:, None] * normals[shell_attachment_ids]
        )
        positions = np.concatenate((positions, anchors))
        radial.extend(np.asarray(radial)[shell_attachment_ids].tolist())
        replacement = dict(zip(shell_attachment_ids, ghost_ids, strict=True))
        chords[:, 0] = [replacement[node] for node in chords[:, 0]]
        if any(
            _segment_crosses_shell(positions[a], positions[b], positions[triangles])
            for a, b in chords
        ):
            raise ValueError("Derived underside chord route intersects a reference leaflet")
    return ValveGeometry(
        name,
        positions,
        triangles,
        np.asarray(labels, dtype=np.int64),
        LEAFLET_NAMES[name],
        annulus,
        tuple(free_edges),
        np.arange(count, dtype=np.int64) * seg,
        source,
        normal,
        thickness_m,
        {
            "description": (
                "Generated passive anatomical leaflet template; "
                "not patient-specific recovered valve geometry"
            ),
            "geometry_origin": "generated",
            "template": f"{name}-coaptable-commissural-roots-v3",
            "active_contraction": False,
            "annular_proxy": attachment_provenance,
            "mitral_saddle": (
                "Generated normal offset of 0.10 RMS annular radius; "
                "source displacements preserve rest offset"
            )
            if name == "mitral"
            else None,
            "leaflet_order": LEAFLET_NAMES[name],
            "commissural_sector_fractions": fractions,
            "orientation": "explicit annular axis"
            if annulus_axis is not None
            else "first supplied proxy node; anatomical in-plane orientation requires review",
            "pressure_normal_meaning": "upstream to downstream; AV downstream is ventricular",
            "rest_configuration": (
                "Generated closed/coaptable reference; distinct opposing free edges meet on "
                "a central MV seam or TV/AV rays. Not measured pressure-loaded closure."
            ),
            "coaptation_topology": "central seam" if name == "mitral" else "three central rays",
            "root_policy": (
                "Two MV / three TV papillary-tip projections at generated hinge commissures; "
                "0.9 annular-radius downstream depth, wall-node supports and explicit tip offsets. "
                "No measured papillary anatomy or muscle-body mesh."
            ),
            "root_rest_offsets_m": []
            if roots is None
            else (positions[roots.vertex_ids] - roots.interpolate(source)).tolist(),
            "root_offset_limit_annular_radii": 1.25,
            "root_projection_commissure_ids": []
            if roots is None
            else (np.arange(count) * seg).tolist(),
            "rest_chord_route_check": "strict segment/triangle interiors; all leaflets tested",
            "chord_attachment_policy": (
                "Derived ventricular-surface endpoints at assumed thickness/2 along the "
                "area-weighted deformed shell normal; no independent attachment DOFs"
            ),
            "limitations": (
                "Generated shape/thickness, no measured coaptation or disease anatomy; "
                "mechanical cap retained externally"
            ),
        },
        np.asarray(radial),
        chords,
        roots,
        ghost_ids,
        shell_attachment_ids,
        attachment_offsets,
    )


def prepare_generated_clearance_patch(
    geometry,
    *,
    seed_vertex_ids,
    source_case_sha256,
    maximum_offset_m=0.00015,
    patch_radius_m=0.004,
    rationale,
):
    """Bounded upstream reference-normal patch preserving hinges and coaptation.

    This is an explicit generated geometric correction, not recovered anatomy or
    a source-wall/contact solve. It preserves the original material-column feet
    before curving their reference paths. The caller must independently check
    physical shell clearance in actual pressure-loaded moving-support frames.
    """
    if (
        geometry.name != "mitral"
        or geometry.provenance.get("geometry_origin") != "generated"
        or "coaptable" not in geometry.provenance.get("template", "")
        or "material_column_hinge_vertex_ids" in geometry.provenance
    ):
        raise ValueError("Clearance patch requires an uncorrected generated coaptable mitral")
    if (
        not np.isfinite(maximum_offset_m)
        or not 0 < maximum_offset_m <= 0.0005
        or not np.isfinite(patch_radius_m)
        or patch_radius_m <= 0
        or len(source_case_sha256) != 64
        or any(c not in "0123456789abcdef" for c in source_case_sha256)
        or not isinstance(rationale, str)
        or not rationale.strip()
    ):
        raise ValueError("Bounded physical patch, full source SHA256 and rationale required")
    seeds = _array(seed_vertex_ids, np.int64, ndim=1)
    _ids_in_range(seeds, len(geometry.vertices_m))
    shell = np.unique(geometry.triangles)
    if not len(seeds) or not np.isin(seeds, shell).all():
        raise ValueError("Clearance seeds must identify shell vertices")
    points, radial, annulus = (
        geometry.vertices_m,
        geometry.radial_coordinates,
        geometry.annulus.vertex_ids,
    )
    columns = np.zeros(len(points), dtype=np.int64)
    columns[annulus] = annulus
    normal = geometry.pressure_normal
    for leaflet, free in enumerate(geometry.free_edges):
        hinge = annulus[
            (int(geometry.commissure_ids[leaflet]) + np.arange(len(free))) % len(annulus)
        ]
        ids = np.unique(geometry.triangles[geometry.triangle_leaflet_ids == leaflet])
        for vertex in ids:
            if radial[vertex] == 0:
                continue
            candidates = (1 - radial[vertex]) * points[hinge] + radial[vertex] * points[free]
            difference = candidates - points[vertex]
            difference -= np.outer(difference @ normal, normal)
            error = (difference * difference).sum(1)
            if error.min() > 1e-16:
                raise ValueError("Original template has no unique admissible material columns")
            columns[vertex] = hinge[error.argmin()]
    columns[geometry.chord_attachment_vertex_ids] = columns[
        geometry.chord_attachment_shell_vertex_ids
    ]
    center = points[seeds].mean(0)
    distance = np.linalg.norm(points - center, axis=1)
    weights = np.exp(-np.square(distance / patch_radius_m)) * 4 * radial * (1 - radial)
    weights[np.setdiff1d(np.arange(len(points)), shell)] = 0
    weights[annulus] = 0
    weights[np.concatenate(geometry.free_edges)] = 0
    if weights.max() <= 0:
        raise ValueError("Clearance patch has no movable interior vertices")
    weights /= weights.max()
    normals = _shell_vertex_normals(points, geometry.triangles)
    positions = points - maximum_offset_m * weights[:, None] * normals
    ghosts, parents = (
        geometry.chord_attachment_vertex_ids,
        geometry.chord_attachment_shell_vertex_ids,
    )
    if len(ghosts):
        new_normals = _shell_vertex_normals(positions, geometry.triangles)
        positions[ghosts] = (
            positions[parents] + geometry.chord_attachment_offsets_m[:, None] * new_normals[parents]
        )
    triangles = positions[geometry.triangles]
    signed = np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0]) @ normal
    if (signed <= 1e-14).any() or any(
        _segment_crosses_shell(positions[a], positions[b], triangles)
        for a, b in geometry.chord_edges
    ):
        raise ValueError("Clearance patch violates projected orientation or chord routing")
    provenance = dict(geometry.provenance)
    provenance.update(
        template="mitral-coaptable-commissural-roots-v4-clearance",
        material_column_hinge_vertex_ids=columns.tolist(),
        material_column_mapping="generated-reference-column-feet-v1",
        generated_clearance_correction={
            "identity": "bounded-reference-normal-interior-patch-v1",
            "original_geometry_fingerprint": geometry.fingerprint(),
            "source_case_sha256": source_case_sha256,
            "seed_vertex_ids": seeds.tolist(),
            "patch_center_m": center.tolist(),
            "patch_radius_m": patch_radius_m,
            "maximum_shell_offset_m": maximum_offset_m,
            "vertex_weights": weights.tolist(),
            "direction": "upstream along original area-weighted reference shell vertex normal",
            "fixed_vertices": (
                "all annular hinges, full free edges/coaptation seams and root supports"
            ),
            "physical_parameters": (
                "thickness, materials, source walls and support bindings unchanged"
            ),
            "rationale": rationale,
            "validation_scope": (
                "generated correction; actual moving-support pressure-loaded clearance "
                "requires separate audit"
            ),
        },
    )
    return replace(geometry, vertices_m=positions, provenance=provenance)


def prepare_generated_secondary_chords(
    geometry, *, source_case_sha256, target_radial_coordinate=0.75, rationale
):
    """Move generated TV chord insertions to a declared interior material row.

    Straight secondary/strut chord proxies retain their root supports, count,
    cross-sectional assumptions and thickness/2 underside endpoint offsets.
    Shell geometry is unchanged. This is generated attachment anatomy, not an
    inferred patient chordal tree; it needs fresh mechanical equilibration.
    """
    if (
        geometry.name != "tricuspid"
        or geometry.provenance.get("geometry_origin") != "generated"
        or "coaptable" not in geometry.provenance.get("template", "")
        or "secondary_chord_attachment" in geometry.provenance
        or not len(geometry.chord_attachment_vertex_ids)
    ):
        raise ValueError("Secondary chord preparation requires an unmodified generated tricuspid")
    if (
        not np.isfinite(target_radial_coordinate)
        or not 0 < target_radial_coordinate < 1
        or len(source_case_sha256) != 64
        or any(c not in "0123456789abcdef" for c in source_case_sha256)
        or not isinstance(rationale, str)
        or not rationale.strip()
    ):
        raise ValueError("Interior material coordinate, full source SHA256 and rationale required")
    parents = []
    points, normal, annulus = (
        geometry.vertices_m,
        geometry.pressure_normal,
        geometry.annulus.vertex_ids,
    )
    for parent in geometry.chord_attachment_shell_vertex_ids:
        labels = np.unique(
            geometry.triangle_leaflet_ids[np.any(geometry.triangles == parent, axis=1)]
        )
        if len(labels) != 1:
            raise ValueError("Secondary chord parent must belong to one anatomical leaflet")
        leaflet = int(labels[0])
        free = geometry.free_edges[leaflet]
        where = np.flatnonzero(free == parent)
        if len(where) != 1:
            raise ValueError("Original chord insertion must be an explicit free-edge column")
        hinge = annulus[
            (int(geometry.commissure_ids[leaflet]) + np.arange(len(free))) % len(annulus)
        ]
        expected = (1 - target_radial_coordinate) * points[hinge[where[0]]]
        expected += target_radial_coordinate * points[parent]
        ids = np.unique(geometry.triangles[geometry.triangle_leaflet_ids == leaflet])
        candidates = ids[np.isclose(geometry.radial_coordinates[ids], target_radial_coordinate)]
        if not len(candidates):
            raise ValueError("Secondary chord target must be an existing material row")
        delta = points[candidates] - expected
        delta -= np.outer(delta @ normal, normal)
        errors = np.linalg.norm(delta, axis=1)
        if errors.min() > 1e-8:
            raise ValueError("Secondary insertion has no corresponding material column")
        parents.append(candidates[errors.argmin()])
    parents = np.asarray(parents, dtype=np.int64)
    if len(np.unique(parents)) != len(parents):
        raise ValueError("Secondary chord insertions must remain distinct")
    ghosts = geometry.chord_attachment_vertex_ids
    positions = points.copy()
    normals = _shell_vertex_normals(positions, geometry.triangles)
    positions[ghosts] = (
        positions[parents] + geometry.chord_attachment_offsets_m[:, None] * normals[parents]
    )
    if any(
        _segment_crosses_shell(positions[a], positions[b], positions[geometry.triangles])
        for a, b in geometry.chord_edges
    ):
        raise ValueError("Secondary chord route intersects a reference leaflet")
    radial = geometry.radial_coordinates.copy()
    radial[ghosts] = radial[parents]
    provenance = dict(geometry.provenance)
    provenance.update(
        template="tricuspid-coaptable-commissural-roots-v4-secondary-body",
        secondary_chord_attachment={
            "identity": "generated-secondary-chord-body-row-v1",
            "original_geometry_fingerprint": geometry.fingerprint(),
            "source_case_sha256": source_case_sha256,
            "target_radial_coordinate": target_radial_coordinate,
            "original_shell_parent_vertex_ids": geometry.chord_attachment_shell_vertex_ids.tolist(),
            "new_shell_parent_vertex_ids": parents.tolist(),
            "rationale": rationale,
            "limitations": (
                "Generated secondary/strut tissue insertion proxies, no marginal chord tree "
                "or measured chordal anatomy; requires fresh equilibrium and dynamic route audit"
            ),
        },
        chord_attachment_policy=(
            "Generated secondary/strut chord insertions on an interior material row; "
            "derived ventricular-surface endpoints at unchanged assumed thickness/2 along "
            "area-weighted deformed shell normal, no independent attachment DOFs"
        ),
    )
    return replace(
        geometry,
        vertices_m=positions,
        radial_coordinates=radial,
        chord_attachment_shell_vertex_ids=parents,
        provenance=provenance,
    )


def import_donor_valve(
    path,
    *,
    name,
    units,
    provenance,
    annulus,
    leaflet_label_map,
    free_edges,
    commissure_ids,
    reference_source_nodes_m,
    pressure_normal,
    thickness_m=0.00065,
    label_array="element_sets",
    transform=None,
    chord_edges=None,
    roots=None,
):
    """Import labeled donor triangles/quads with explicit physical units and identity.

    Caller supplies anatomical landmark IDs, moving source bindings and registration.
    No leaflet identities, annuli, chordal trees, age or disease are guessed from a file.
    Unreferenced donor points remain available for explicit INP-derived chord metadata.
    """
    import meshio

    if name not in LEAFLET_NAMES or units not in {"m", "mm", "cm"}:
        raise ValueError("Named valve and explicit supported donor units (m/mm/cm) required")
    provenance = dict(provenance)
    if (
        not provenance.get("description")
        or not provenance.get("source_url")
        or not provenance.get("license")
    ):
        raise ValueError("Donor source URL, license and description are required")
    if set(leaflet_label_map.values()) != set(LEAFLET_NAMES[name]):
        raise ValueError(
            "Donor labels must identify each anatomical leaflet; valves cannot be relabelled"
        )
    if provenance.get("valve_type") != name:
        raise ValueError("Donor provenance valve_type must match target valve")
    path = Path(path)
    mesh = meshio.read(path)
    scale = {"m": 1.0, "mm": 0.001, "cm": 0.01}[units]
    points = np.asarray(mesh.points, dtype=float) * scale
    matrix = np.eye(4) if transform is None else np.asarray(transform, dtype=float)
    if (
        matrix.shape != (4, 4)
        or not np.isfinite(matrix).all()
        or not np.allclose(matrix[3], [0, 0, 0, 1])
        or np.linalg.det(matrix[:3, :3]) <= 0
    ):
        raise ValueError("Donor registration needs a finite, orientation-preserving affine")
    points = points @ matrix[:3, :3].T + matrix[:3, 3]
    if label_array not in mesh.cell_data:
        raise ValueError("Explicit donor anatomical cell labels are required")
    faces, labels = [], []
    for block, values in zip(mesh.cells, mesh.cell_data[label_array], strict=True):
        if block.type not in ("triangle", "quad"):
            continue
        if np.asarray(values).shape != (len(block.data),) or not np.issubdtype(
            np.asarray(values).dtype, np.integer
        ):
            raise ValueError("Donor anatomical cell labels must be integer scalars")
        for cell, label in zip(block.data, values, strict=True):
            if int(label) not in leaflet_label_map:
                raise ValueError("Unmapped donor leaflet cell label")
            triangles = [cell] if block.type == "triangle" else [cell[[0, 1, 2]], cell[[0, 2, 3]]]
            faces.extend(triangles)
            labels.extend(
                [LEAFLET_NAMES[name].index(leaflet_label_map[int(label)])] * len(triangles)
            )
    faces, labels = np.asarray(faces, dtype=np.int64), np.asarray(labels, dtype=np.int64)
    if not len(faces):
        raise ValueError("Donor has no supported leaflet shell cells")
    normal = np.array(pressure_normal, dtype=float, copy=True)
    if normal.shape != (3,) or not np.isfinite(normal).all() or np.linalg.norm(normal) < 1e-12:
        raise ValueError("Explicit donor pressure direction required")
    normal /= np.linalg.norm(normal)
    # Preserve coherent donor winding; a whole-mesh reversal is allowed, per-face
    # flips on a curved shell would corrupt its orientation and are not performed.
    tri = points[faces]
    area_normal = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]).sum(0)
    if area_normal @ normal < 0:
        faces = faces[:, ::-1]
    from scipy.spatial import cKDTree

    distances = cKDTree(points[annulus.vertex_ids]).query(points)[0]
    radial = np.zeros(len(points))
    for leaflet in range(len(LEAFLET_NAMES[name])):
        ids = np.unique(faces[labels == leaflet])
        maximum = distances[ids].max()
        if maximum > 0:
            radial[ids] = distances[ids] / maximum
    radial[annulus.vertex_ids] = 0
    if roots is not None:
        radial[roots.vertex_ids] = 0
    provenance.update(
        {
            "geometry_origin": "external_donor",
            "input_units": units,
            "input_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            "registration_affine_after_unit_conversion": matrix.tolist(),
            "active_contraction": False,
            "radial_coordinate_method": (
                "normalized distance to supplied annular landmarks; generated mode coordinate"
            ),
        }
    )
    return ValveGeometry(
        name,
        points,
        faces,
        labels,
        LEAFLET_NAMES[name],
        annulus,
        tuple(free_edges),
        commissure_ids,
        reference_source_nodes_m,
        normal,
        thickness_m,
        provenance,
        radial,
        np.empty((0, 2), np.int64) if chord_edges is None else chord_edges,
        roots,
    )


def register_donor_to_source(
    donor,
    source_nodes_m,
    annulus_source_node_ids,
    pressure_normal,
    *,
    source_snapshot_sha256,
    wall_node_ids=None,
    in_plane_rotation_rad=0.0,
):
    """Transfer an external donor by annular PCA frames and one isotropic scale.

    This offline approximation preserves donor leaflet/chord topology and relative
    geometry. PCA major axes supply a declared proxy orientation, not recovered
    target commissures. Annular bindings use angular interpolation on the coarse
    source rim; source displacements preserve the donor's registered hinge offsets.
    Donor chord roots retain their transformed rest positions and attach to nearest
    downstream ventricular-wall supports with explicit, generated rest offsets.
    """
    from scipy.spatial import cKDTree

    if donor.provenance.get("geometry_origin") != "external_donor":
        raise ValueError("Registration requires explicitly imported external donor geometry")
    if not isinstance(source_snapshot_sha256, str) or len(source_snapshot_sha256) != 64:
        raise ValueError("Complete source snapshot SHA256 is required")
    try:
        bytes.fromhex(source_snapshot_sha256)
    except ValueError as error:
        raise ValueError("Invalid source snapshot SHA256") from error
    if not np.isfinite(in_plane_rotation_rad):
        raise ValueError("Finite explicit in-plane proxy rotation required")
    source = _array(source_nodes_m, np.float64, columns=3)
    ring_ids = _array(annulus_source_node_ids, np.int64, ndim=1)
    _ids_in_range(ring_ids, len(source))
    if len(ring_ids) < 6 or len(np.unique(ring_ids)) != len(ring_ids):
        raise ValueError("At least six distinct source annular proxy nodes required")
    normal = np.array(pressure_normal, dtype=float, copy=True)
    if normal.shape != (3,) or not np.isfinite(normal).all() or np.linalg.norm(normal) < 1e-12:
        raise ValueError("Anatomically signed target pressure normal required")
    normal /= np.linalg.norm(normal)

    def frame(points, signed_normal):
        center = points.mean(0)
        _, singular, axes = np.linalg.svd(points - center, full_matrices=False)
        if singular[1] < 1e-9:
            raise ValueError("Degenerate donor/source annulus for registration")
        axis = axes[0] - (axes[0] @ signed_normal) * signed_normal
        if np.linalg.norm(axis) < 1e-9:
            raise ValueError("Ambiguous annular PCA frame")
        axis /= np.linalg.norm(axis)
        if axis[np.argmax(np.abs(axis))] < 0:
            axis = -axis
        other = np.cross(signed_normal, axis)
        basis = np.stack((axis, other, signed_normal), axis=1)
        planar = (points - center) @ basis[:, :2]
        radius = np.sqrt(np.mean(np.sum(planar**2, axis=1)))
        return center, basis, radius

    donor_center, donor_frame, donor_radius = frame(
        donor.vertices_m[donor.annulus.vertex_ids], donor.pressure_normal
    )
    target_center, target_frame, target_radius = frame(source[ring_ids], normal)
    angle = in_plane_rotation_rad
    rotation_2d = np.array(
        [[np.cos(angle), -np.sin(angle), 0], [np.sin(angle), np.cos(angle), 0], [0, 0, 1]]
    )
    rotation = target_frame @ rotation_2d @ donor_frame.T
    scale = target_radius / donor_radius
    vertices = (donor.vertices_m - donor_center) @ rotation.T * scale + target_center
    source_xy = (source[ring_ids] - target_center) @ target_frame[:, :2]
    source_angles = np.mod(np.arctan2(source_xy[:, 1], source_xy[:, 0]), 2 * np.pi)
    order = np.argsort(source_angles, kind="stable")
    source_angles, ring_ids = source_angles[order], ring_ids[order]
    if np.min(np.diff(np.r_[source_angles, source_angles[0] + 2 * np.pi])) < 1e-7:
        raise ValueError("Source annulus has duplicate projected ray directions")
    donor_xy = (vertices[donor.annulus.vertex_ids] - target_center) @ target_frame[:, :2]
    donor_angles = np.mod(np.arctan2(donor_xy[:, 1], donor_xy[:, 0]), 2 * np.pi)
    angles = np.r_[source_angles[-1] - 2 * np.pi, source_angles, source_angles[0] + 2 * np.pi]
    ids = np.r_[ring_ids[-1], ring_ids, ring_ids[0]]
    lo = np.searchsorted(angles, donor_angles, side="right") - 1
    u = (donor_angles - angles[lo]) / (angles[lo + 1] - angles[lo])
    annulus = SourceAttachment(
        donor.annulus.vertex_ids,
        np.stack((ids[lo], ids[lo + 1]), axis=1),
        np.stack((1 - u, u), axis=1),
        "Generated angular interpolation of registered donor hinges onto source valve-block "
        "PCA convex rim; preserve donor hinge rest offsets, not measured target annular anatomy",
    )
    roots = None
    if donor.roots is not None:
        if wall_node_ids is None:
            raise ValueError("Donor chordal roots require explicit target ventricular-wall nodes")
        wall = _array(wall_node_ids, np.int64, ndim=1)
        _ids_in_range(wall, len(source))
        delta = source[wall] - target_center
        keep = ((delta @ normal) > 0.1 * target_radius) & (
            np.linalg.norm(delta, axis=1) < 4 * target_radius
        )
        wall = np.unique(wall[keep])
        if not len(wall):
            raise ValueError("No downstream ventricular-wall supports for donor roots")
        if ((vertices[donor.roots.vertex_ids] - target_center) @ normal <= 0).any():
            raise ValueError("Registered donor roots lie on the upstream side")
        nearest = cKDTree(source[wall]).query(vertices[donor.roots.vertex_ids])[1]
        roots = SourceAttachment(
            donor.roots.vertex_ids,
            wall[nearest, None],
            np.ones((len(nearest), 1)),
            "Generated nearest downstream ventricular-wall source supports for donor chord "
            "roots; preserve explicit donor rest offsets, not measured target papillary anatomy",
        )
    affine = np.eye(4)
    affine[:3, :3] = scale * rotation
    affine[:3, 3] = target_center - scale * rotation @ donor_center
    hinge_offsets = vertices[annulus.vertex_ids] - annulus.interpolate(source)
    provenance = dict(donor.provenance)
    provenance.update(
        {
            "description": "Registered external donor leaflet/chord model with explicit proxy "
            "orientation and moving source supports; not target-specific measured valve anatomy",
            "geometry_origin": "registered_external_donor",
            "donor_geometry_fingerprint": donor.fingerprint(),
            "source_snapshot_sha256": source_snapshot_sha256,
            "source_reference_sha256": hashlib.sha256(source.tobytes()).hexdigest(),
            "registration_method": "PCA annular frames and isotropic projected-RMS-radius scale",
            "registration_affine_m": affine.tolist(),
            "registration_isotropic_scale": float(scale),
            "in_plane_rotation_rad": float(in_plane_rotation_rad),
            "commissural_orientation": "unvalidated PCA major-axis proxy; anatomical "
            "anterior/posterior/septal target correspondences were not recovered",
            "annulus_binding": annulus.provenance,
            "max_hinge_rest_offset_m": float(np.linalg.norm(hinge_offsets, axis=1).max()),
            "root_binding": None if roots is None else roots.provenance,
            "max_root_rest_offset_m": 0.0
            if roots is None
            else float(
                np.linalg.norm(vertices[roots.vertex_ids] - roots.interpolate(source), axis=1).max()
            ),
            "thickness_policy": "donor assumed shell thickness scaled by same isotropic factor",
        }
    )
    return ValveGeometry(
        donor.name,
        vertices,
        donor.triangles,
        donor.triangle_leaflet_ids,
        donor.leaflet_names,
        annulus,
        donor.free_edges,
        donor.commissure_ids,
        source,
        normal,
        donor.thickness_m * scale,
        provenance,
        donor.radial_coordinates,
        donor.chord_edges,
        roots,
    )
