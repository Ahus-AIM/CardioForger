"""Exact source cavity boundaries for coarse harmonic potential-flow preparation.

No volumetric fluid mesh or Navier--Stokes model is constructed. Source closure
caps become explicit hydraulic ports; distinct LA/LV mitral caps are coupled by a
separately declared conservative junction, not relabeled as a shared surface.
All functions in this module are CPU preparation/validation/export helpers.
"""

import hashlib
import json
from dataclasses import dataclass
from itertools import pairwise
from pathlib import Path
from types import MappingProxyType

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

CHAMBER_NAMES = ("LV", "LA")
SOURCE_SURFACE_IDS = (131, 133)
PORT_NAMES = ("LV_MV", "LV_AV", "LA_MV", "LA_inlet_1", "LA_inlet_2", "LA_inlet_3", "LA_inlet_4")
LOCAL_FACES = np.array([[0, 1, 2], [0, 1, 3], [0, 2, 3], [1, 2, 3]])
ORIFICE_DISK_FORMAT = "exact-left-heart-potential-boundaries-v2-orifice-disks"
ORIFICE_SURFACES = {"mitral": 171, "aortic": 173}
# Open vein mouths: cell-less caps also listed in the cavity surfaces, owner 38 by convention.
LA_VEIN_CAP_SURFACES = (183, 184, 185, 186)
PULMONARY_VENOUS_CAPS = "pulmonary_venous_caps"


def pulmonary_venous_cap_surfaces(metadata):
    """Read the prepared vessel-table binding, or use the older four native caps."""
    if PULMONARY_VENOUS_CAPS not in metadata:
        return LA_VEIN_CAP_SURFACES
    declared = metadata[PULMONARY_VENOUS_CAPS]
    ids = declared.get("surface_ids") if isinstance(declared, dict) else None
    digest = declared.get("vessel_table_sha256") if isinstance(declared, dict) else None
    if (
        not isinstance(ids, list)
        or len(ids) not in (3, 4)
        or any(type(sid) is not int or sid not in LA_VEIN_CAP_SURFACES for sid in ids)
        or len(set(ids)) != len(ids)
        or not isinstance(digest, str)
        or len(digest) != 64
        or any(c not in "0123456789abcdef" for c in digest)
    ):
        raise ValueError("Invalid prepared pulmonary venous cap declaration")
    return tuple(ids)


# Passive vessel wall 40 may own the pulmonary vein limb of the closed LA surface.
ORIFICE_WALL_OWNERS = {"LV": {30, 31, 33, 35, 37, 42}, "LA": {31, 33, 37, 40, 42}}


def _array(value, dtype, ndim, columns=None):
    original = np.asarray(value)
    if np.issubdtype(np.dtype(dtype), np.integer) and not np.issubdtype(original.dtype, np.integer):
        raise ValueError("Integer topology arrays required")
    result = np.array(value, dtype=dtype, copy=True)
    if result.ndim != ndim or (columns is not None and result.shape[-1] != columns):
        raise ValueError("Unexpected boundary array shape")
    if not np.isfinite(result).all():
        raise ValueError("Boundary arrays must be finite")
    result.setflags(write=False)
    return result


def _hash(array):
    return hashlib.sha256(np.ascontiguousarray(array).tobytes()).hexdigest()


def _keys(faces, node_count):
    ordered = np.sort(faces, axis=1).astype(np.int64)
    return (ordered[:, 0] * node_count + ordered[:, 1]) * node_count + ordered[:, 2]


def _edges(triangles):
    return np.concatenate((triangles[:, [0, 1]], triangles[:, [1, 2]], triangles[:, [2, 0]]))


def _components(triangles):
    """Connected face components through full edges, not accidental point contacts."""
    edges = np.sort(_edges(triangles), axis=1)
    face_ids = np.tile(np.arange(len(triangles)), 3)
    _, inverse, counts = np.unique(edges, axis=0, return_inverse=True, return_counts=True)
    order = np.argsort(inverse, kind="stable")
    offsets = np.r_[0, np.cumsum(counts)]
    left, right = [], []
    for start, end in pairwise(offsets):
        ids = face_ids[order[start:end]]
        if len(ids) > 2:
            raise ValueError("Nonmanifold source boundary edge")
        if len(ids) == 2:
            left.extend((int(ids[0]), int(ids[1])))
            right.extend((int(ids[1]), int(ids[0])))
    graph = coo_matrix((np.ones(len(left)), (left, right)), shape=(len(triangles),) * 2).tocsr()
    count, labels = connected_components(graph, directed=False)
    return [np.flatnonzero(labels == label) for label in range(count)]


def _closed_oriented(triangles):
    edges = _edges(triangles)
    _, inverse, counts = np.unique(
        np.sort(edges, axis=1), axis=0, return_inverse=True, return_counts=True
    )
    signs = np.where(edges[:, 0] < edges[:, 1], 1, -1)
    winding = np.bincount(inverse, weights=signs)
    if not np.all(counts == 2) or np.any(winding != 0):
        raise ValueError("Cavity must be closed, edge manifold and coherently oriented")
    if len(_components(triangles)) != 1:
        raise ValueError("Each named source cavity must have one connected boundary")


def _rim(triangles):
    edges = _edges(triangles)
    _, inverse, counts = np.unique(
        np.sort(edges, axis=1), axis=0, return_inverse=True, return_counts=True
    )
    boundary = edges[counts[inverse] == 1]
    if not len(boundary) or np.any(counts > 2):
        raise ValueError("Port must be a disk with a nonempty manifold rim")
    outgoing = {int(a): int(b) for a, b in boundary}
    if len(outgoing) != len(boundary) or set(outgoing) != set(map(int, boundary[:, 1])):
        raise ValueError("Port rim must be one coherently directed simple cycle")
    first = min(outgoing)
    result, current = [], first
    while current not in result:
        result.append(current)
        current = outgoing[current]
    if current != first or len(result) != len(boundary):
        raise ValueError("Port has multiple boundary cycles")
    # A connected orientable surface with one rim is a disk exactly when chi=1.
    edge_count = len(np.unique(np.sort(edges, axis=1), axis=0))
    if len(np.unique(triangles)) - edge_count + len(triangles) != 1:
        raise ValueError("Port cap is not a topological disk")
    return np.asarray(result, dtype=np.int64)


def surface_geometry(nodes_m, triangles):
    """CPU exact faceted areas, outward area vectors, signed volume and centroid."""
    points = np.asarray(nodes_m, dtype=np.float64)[triangles]
    cross = np.cross(points[:, 1] - points[:, 0], points[:, 2] - points[:, 0])
    area = np.linalg.norm(cross, axis=1) / 2
    if not len(area) or np.any(area <= 1e-14):
        raise ValueError("Degenerate source cavity triangle")
    origin = points.reshape(-1, 3).mean(0)
    relative = points - origin
    wedge = np.einsum("ij,ij->i", relative[:, 0], cross)
    volume = wedge.sum() / 6
    if not np.isfinite(volume) or volume <= 1e-12:
        raise ValueError("Cavity needs positive outward-oriented signed volume")
    centroid = origin + (wedge[:, None] * relative.sum(1)).sum(0) / (24 * volume)
    return {
        "areas_m2": area,
        "area_vectors_m2": cross / 2,
        "volume_m3": float(volume),
        "centroid_m": centroid,
    }


@dataclass(frozen=True)
class FlowPort:
    group_id: int
    name: str
    chamber_id: int
    owner_material_id: int
    triangle_indices: np.ndarray
    rim_vertex_ids: np.ndarray
    reference_area_m2: float
    mate_name: str | None = None

    def __post_init__(self):
        for key in ("triangle_indices", "rim_vertex_ids"):
            object.__setattr__(self, key, _array(getattr(self, key), np.int64, 1))
        if (
            not 1 <= self.group_id <= 7
            or self.name != PORT_NAMES[self.group_id - 1]
            or self.chamber_id not in (0, 1)
            or self.owner_material_id not in (35, 37, 38)
            or not len(self.triangle_indices)
            or len(self.rim_vertex_ids) < 3
            or not np.isfinite(self.reference_area_m2)
            or self.reference_area_m2 <= 0
        ):
            raise ValueError("Invalid named hydraulic port")
        expected = ((0, 37), (0, 35), (1, 37), (1, 38), (1, 38), (1, 38), (1, 38))
        if (self.chamber_id, self.owner_material_id) != expected[self.group_id - 1]:
            raise ValueError("Port name must preserve its source chamber/material identity")


@dataclass(frozen=True)
class CoarseFlowGeometry:
    source_node_ids: np.ndarray
    triangles: np.ndarray
    source_triangle_ids: np.ndarray
    chamber_ids: np.ndarray
    boundary_group_ids: np.ndarray
    owner_material_ids: np.ndarray
    reference_source_nodes_m: np.ndarray
    ports: tuple[FlowPort, ...]
    provenance: dict

    def __post_init__(self):
        for key, ndim, columns in (
            ("source_node_ids", 1, None),
            ("triangles", 2, 3),
            ("source_triangle_ids", 1, None),
            ("chamber_ids", 1, None),
            ("boundary_group_ids", 1, None),
            ("owner_material_ids", 1, None),
        ):
            object.__setattr__(self, key, _array(getattr(self, key), np.int64, ndim, columns))
        object.__setattr__(
            self,
            "reference_source_nodes_m",
            _array(self.reference_source_nodes_m, np.float64, 2, 3),
        )
        object.__setattr__(self, "ports", tuple(self.ports))
        metadata = json.loads(json.dumps(dict(self.provenance), sort_keys=True, allow_nan=False))
        object.__setattr__(self, "provenance", MappingProxyType(metadata))
        expected_ports = PORT_NAMES[: 3 + len(pulmonary_venous_cap_surfaces(metadata))]
        count = len(self.triangles)
        if (
            not count
            or len(self.source_node_ids) != len(np.unique(self.source_node_ids))
            or self.source_node_ids.min() < 0
            or self.source_node_ids.max() >= len(self.reference_source_nodes_m)
            or self.triangles.min() < 0
            or self.triangles.max() >= len(self.source_node_ids)
            or any(
                len(value) != count
                for value in (
                    self.source_triangle_ids,
                    self.chamber_ids,
                    self.boundary_group_ids,
                    self.owner_material_ids,
                )
            )
            or len(np.unique(self.source_triangle_ids)) != count
            or self.source_triangle_ids.min() < 0
            or set(self.chamber_ids) != {0, 1}
            or set(self.boundary_group_ids) != set(range(len(expected_ports) + 1))
            or tuple(port.name for port in self.ports) != expected_ports
        ):
            raise ValueError("Incomplete or inconsistent left-heart boundary topology")
        if self.provenance.get("reference_source_nodes_sha256") != _hash(
            self.reference_source_nodes_m
        ):
            raise ValueError("Boundary reference source positions do not match their recorded hash")
        if PULMONARY_VENOUS_CAPS in metadata:
            pv_rim_nodes = np.concatenate([port.rim_vertex_ids for port in self.ports[3:]])
            if len(np.unique(pv_rim_nodes)) != len(pv_rim_nodes):
                raise ValueError("Declared pulmonary venous caps share rim nodes")
        wall = self.boundary_group_ids == 0
        if self.provenance.get("format") == ORIFICE_DISK_FORMAT:
            # Hollowed annuli: LV/LA walls include ring and trimmed-hinge faces; the
            # valve ports are the orifice interface disks (owner = ring material).
            allowed = {0: ORIFICE_WALL_OWNERS["LV"], 1: ORIFICE_WALL_OWNERS["LA"]}
            if not all(
                set(self.owner_material_ids[wall & (self.chamber_ids == c)]) <= allowed[c]
                for c in (0, 1)
            ):
                raise ValueError("Orifice-disk wall groups have an invalid LV/LA wall material")
        elif not np.all(
            self.owner_material_ids[wall] == np.where(self.chamber_ids[wall] == 0, 31, 33)
        ):
            raise ValueError("Wall groups must preserve the source LV/LA myocardium labels")
        points = self.reference_nodes_m
        for chamber in (0, 1):
            faces = self.triangles[self.chamber_ids == chamber]
            _closed_oriented(faces)
            surface_geometry(points, faces)
        for port in self.ports:
            indices = port.triangle_indices
            if (
                indices.min() < 0
                or indices.max() >= count
                or not np.array_equal(
                    indices, np.flatnonzero(self.boundary_group_ids == port.group_id)
                )
                or not np.all(self.chamber_ids[indices] == port.chamber_id)
                or not np.all(self.owner_material_ids[indices] == port.owner_material_id)
                or not np.array_equal(_rim(self.triangles[indices]), port.rim_vertex_ids)
            ):
                raise ValueError("Hydraulic port faces, chamber, source owner or rim disagree")
            tri = points[self.triangles[indices]]
            area = (
                np.linalg.norm(np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]), axis=1).sum()
                / 2
            )
            if not np.isclose(area, port.reference_area_m2, rtol=1e-12, atol=1e-16):
                raise ValueError("Hydraulic port reference area disagrees with its source faces")
        if self.ports[0].mate_name != "LA_MV" or self.ports[2].mate_name != "LV_MV":
            raise ValueError(
                "Distinct mitral cap surfaces require the declared conservative junction"
            )

    @property
    def reference_nodes_m(self):
        return self.reference_source_nodes_m[self.source_node_ids]

    def fingerprint(self):
        arrays, metadata = _serialize(self)
        digest = hashlib.sha256(json.dumps(metadata, sort_keys=True, allow_nan=False).encode())
        for key, value in sorted(arrays.items()):
            digest.update(key.encode())
            digest.update(str(value.dtype).encode())
            digest.update(str(value.shape).encode())
            digest.update(value.tobytes())
        return digest.hexdigest()


def _owners(cells, material_ids, source_triangles, node_count):
    faces = cells[:, LOCAL_FACES].reshape(-1, 3)
    keys = _keys(faces, node_count)
    order = np.argsort(keys, kind="stable")
    sorted_keys = keys[order]
    target = _keys(source_triangles, node_count)
    lower = np.searchsorted(sorted_keys, target, side="left")
    upper = np.searchsorted(sorted_keys, target, side="right")
    if np.any(upper - lower != 1):
        raise ValueError("Each source cavity face must bound exactly one mechanical tetrahedron")
    return material_ids[order[lower] // 4]


def prepare_left_heart_boundaries(
    case_path, *, reference_source_nodes_m=None, source_snapshot_sha256=None
):
    """Prepare exact LA/LV source boundaries, seven ports and explicit junction metadata."""
    case_path = Path(case_path)
    case_path = case_path / "case.npz" if case_path.is_dir() else case_path
    with np.load(case_path, allow_pickle=False) as data:
        reference = (
            data["initial_position"].copy()
            if reference_source_nodes_m is None
            else np.asarray(reference_source_nodes_m, dtype=np.float64)
        )
        if reference.shape != data["initial_position"].shape:
            raise ValueError("Flow reference must preserve the complete source node identity")
        selected = np.flatnonzero(np.isin(data["surface_ids"], SOURCE_SURFACE_IDS))
        source_faces = data["triangles"][selected].copy()
        surface_ids = data["surface_ids"][selected]
        owners = _owners(
            data["cells"], data["parameters"][:, 10].astype(int), source_faces, len(reference)
        )
    if source_snapshot_sha256 is not None and (
        len(source_snapshot_sha256) != 64
        or any(c not in "0123456789abcdef" for c in source_snapshot_sha256)
    ):
        raise ValueError("Source snapshot identity must be a complete SHA256")
    source_ids, inverse = np.unique(source_faces, return_inverse=True)
    triangles = inverse.reshape(-1, 3)
    chambers = np.where(surface_ids == 131, 0, 1).astype(np.int64)
    groups = np.zeros(len(triangles), dtype=np.int64)
    if set(owners[chambers == 0]) != {31, 35, 37} or set(owners[chambers == 1]) != {33, 37, 38}:
        raise ValueError("Source cavity cap owners differ from the inspected Karlsruhe left heart")
    definitions = [(0, 37), (0, 35), (1, 37)]
    for group, (chamber, material) in enumerate(definitions, 1):
        mask = (chambers == chamber) & (owners == material)
        if len(_components(triangles[mask])) != 1:
            raise ValueError("Source valve cap is not one connected disk")
        groups[mask] = group
    inlet_indices = np.flatnonzero((chambers == 1) & (owners == 38))
    components = _components(triangles[inlet_indices])
    components.sort(key=lambda component: int(selected[inlet_indices[component]].min()))
    if len(components) != 4:
        raise ValueError("Expected four distinct source LA closure-cap inlet disks")
    for group, component in enumerate(components, 4):
        groups[inlet_indices[component]] = group
    ports = []
    for group, name in enumerate(PORT_NAMES, 1):
        indices = np.flatnonzero(groups == group)
        tri = reference[source_ids[triangles[indices]]]
        area = (
            np.linalg.norm(np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]), axis=1).sum() / 2
        )
        ports.append(
            FlowPort(
                group,
                name,
                int(chambers[indices[0]]),
                int(owners[indices[0]]),
                indices,
                _rim(triangles[indices]),
                float(area),
                "LA_MV" if name == "LV_MV" else "LV_MV" if name == "LA_MV" else None,
            )
        )
    metadata = {
        "format": "exact-left-heart-potential-boundaries-v1",
        "units": "m",
        "source_case_sha256": hashlib.sha256(case_path.read_bytes()).hexdigest(),
        "source_snapshot_sha256": source_snapshot_sha256,
        "reference_source_nodes_sha256": _hash(reference),
        "source_surface_ids": {"LV": 131, "LA": 133},
        "boundary_origin": "Unmodified source cavity triangles and source-node bindings",
        "source_cap_origin": (
            "Mechanical valve-block faces for MV/AV; material38 closure disks for four LA inlets"
        ),
        "flux_sign": (
            "Positive outward from each fluid chamber; LA_MV outflow and "
            "LV_MV inflow have equal/opposite integrated flux"
        ),
        "mitral_junction": (
            "Generated conservative hydraulic junction between DISTINCT "
            "source cap surfaces; no shared physical face or resolved leaflet passage"
        ),
        "inlet_identities": (
            "Four source closure disks ordered by minimum original triangle "
            "index; no inferred anatomical pulmonary-vein names"
        ),
        "port_area_meaning": (
            "Exact faceted source-cap integration area, not effective leaflet aperture or loss area"
        ),
        "representation": (
            "Boundary-only harmonic-polynomial potential-flow preparation; "
            "no interior volume mesh, star fan, solved flow, vorticity or Navier-Stokes claim"
        ),
        "moving_geometry": (
            "Every boundary vertex follows its exact source node; "
            "volume is the closed oriented source surface integral"
        ),
        "non_star_shape": (
            "Actual accepted LV ES has empty star kernel; "
            "no invalid single-anchor fluid tetrahedra generated"
        ),
    }
    return CoarseFlowGeometry(
        source_ids, triangles, selected, chambers, groups, owners, reference, tuple(ports), metadata
    )


def _vein_cap_masks(keys, all_triangles, all_ids, cap_surfaces, node_count):
    """One mask over the cavity faces ``keys`` per vein cap; [] when the case has none.

    Open vein mouths have cell-less caps, each listed under its own surface id and in the
    cavity surface, so they are found by surface id: no tetrahedron owns them. A partial set,
    or a cap missing from the cavity surface, refuses.
    """
    present = [sid for sid in cap_surfaces if (all_ids == sid).any()]
    if not present:
        return []
    if len(present) != len(cap_surfaces):
        raise ValueError(f"Vein cap surfaces {cap_surfaces} are incomplete: {present}")
    masks = []
    for sid in cap_surfaces:
        cap = _keys(all_triangles[all_ids == sid], node_count)
        mask = np.isin(keys, cap)
        if not np.isin(cap, keys).all():
            raise ValueError(f"Vein cap surface {sid} is not part of the cavity surface")
        masks.append(mask)
    return masks


def prepare_left_heart_boundaries_orifice_disks(
    case_path, *, reference_source_nodes_m=None, source_snapshot_sha256=None
):
    """Left-heart boundaries of a hollowed-annulus case.

    The valve blocks are rings and the cavities are closed by orifice interface disks
    (surfaces 171 mitral, 173 aortic, also listed in the cavity surfaces). The ports keep
    their identities: LV_MV and LA_MV are the mitral disk on either side (owner 37 by
    convention), LV_AV the aortic disk (owner 35); LA inlets are the material-38
    closure disks as before. Every other cavity face is wall with its owner recorded.
    """
    case_path = Path(case_path)
    case_path = case_path / "case.npz" if case_path.is_dir() else case_path
    case_metadata_path = case_path.with_name("case.json")
    case_metadata = (
        json.loads(case_metadata_path.read_text()) if case_metadata_path.is_file() else {}
    )
    declared = PULMONARY_VENOUS_CAPS in case_metadata
    cap_surfaces = pulmonary_venous_cap_surfaces(case_metadata)
    with np.load(case_path, allow_pickle=False) as data:
        reference = (
            data["initial_position"].copy()
            if reference_source_nodes_m is None
            else np.asarray(reference_source_nodes_m, dtype=np.float64)
        )
        if reference.shape != data["initial_position"].shape:
            raise ValueError("Flow reference must preserve the complete source node identity")
        all_triangles, all_ids = data["triangles"], data["surface_ids"]
        selected = np.flatnonzero(np.isin(all_ids, SOURCE_SURFACE_IDS))
        source_faces = all_triangles[selected].copy()
        surface_ids = all_ids[selected]
        cells = data["cells"]
        materials = data["parameters"][:, 10].astype(int)
    n = len(reference)
    disk_keys = {
        name: set(_keys(all_triangles[all_ids == sid], n).tolist())
        for name, sid in ORIFICE_SURFACES.items()
    }
    keys = _keys(source_faces, n)
    is_disk = {name: np.isin(keys, list(k)) for name, k in disk_keys.items()}
    if declared:
        present = set(all_ids[np.isin(all_ids, LA_VEIN_CAP_SURFACES)].tolist())
        if present != set(cap_surfaces):
            raise ValueError(
                f"Declared pulmonary venous caps {cap_surfaces} differ from the native mesh "
                f"{sorted(present)}"
            )
    cap_masks = _vein_cap_masks(keys, all_triangles, all_ids, cap_surfaces, n)
    in_cap = np.any(cap_masks, axis=0) if cap_masks else np.zeros(len(keys), bool)
    tissue = ~(is_disk["mitral"] | is_disk["aortic"] | in_cap)
    owners = np.zeros(len(source_faces), dtype=np.int64)
    owners[tissue] = _owners(cells, materials, source_faces[tissue], n)
    owners[is_disk["mitral"]] = 37
    owners[is_disk["aortic"]] = 35
    owners[in_cap] = 38
    source_ids, inverse = np.unique(source_faces, return_inverse=True)
    triangles = inverse.reshape(-1, 3)
    chambers = np.where(surface_ids == 131, 0, 1).astype(np.int64)
    groups = np.zeros(len(triangles), dtype=np.int64)
    definitions = [(0, "mitral"), (0, "aortic"), (1, "mitral")]
    for group, (chamber, valve) in enumerate(definitions, 1):
        mask = (chambers == chamber) & is_disk[valve]
        if not mask.any() or len(_components(triangles[mask])) != 1:
            raise ValueError(f"Orifice disk {valve} is not one connected disk in chamber {chamber}")
        groups[mask] = group
    if cap_masks:
        for group, mask in enumerate(cap_masks, 4):
            if np.any(chambers[mask] != 1) or len(_components(triangles[mask])) != 1:
                raise ValueError("A vein cap is not one connected disk of the LA surface")
            groups[mask] = group
    else:
        inlet_indices = np.flatnonzero((chambers == 1) & (owners == 38))
        components = _components(triangles[inlet_indices])
        components.sort(key=lambda component: int(selected[inlet_indices[component]].min()))
        if len(components) != 4:
            raise ValueError("Expected four distinct source LA closure-cap inlet disks")
        for group, component in enumerate(components, 4):
            groups[inlet_indices[component]] = group
    ports = []
    for group, name in enumerate(PORT_NAMES[: 3 + len(cap_surfaces)], 1):
        indices = np.flatnonzero(groups == group)
        tri = reference[source_ids[triangles[indices]]]
        area = (
            np.linalg.norm(np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]), axis=1).sum() / 2
        )
        ports.append(
            FlowPort(
                group,
                name,
                int(chambers[indices[0]]),
                int(owners[indices[0]]),
                indices,
                _rim(triangles[indices]),
                float(area),
                "LA_MV" if name == "LV_MV" else "LV_MV" if name == "LA_MV" else None,
            )
        )
    metadata = {
        "format": ORIFICE_DISK_FORMAT,
        "units": "m",
        "source_case_sha256": hashlib.sha256(case_path.read_bytes()).hexdigest(),
        "source_snapshot_sha256": source_snapshot_sha256,
        "reference_source_nodes_sha256": _hash(reference),
        "source_surface_ids": {"LV": 131, "LA": 133},
        "boundary_origin": "Source cavity triangles (hollowed annuli) and source-node bindings",
        "source_cap_origin": (
            "Orifice interface disks (171 mitral, 173 aortic) for MV/AV, owner = ring "
            "material by convention; "
            + (
                "cell-less vein caps (183-186, owner 38 by convention) for four LA inlets"
                if cap_masks
                else "material38 closure disks for four LA inlets"
            )
        ),
        "wall_owner_materials": {
            "LV": sorted(int(m) for m in set(owners[(groups == 0) & (chambers == 0)])),
            "LA": sorted(int(m) for m in set(owners[(groups == 0) & (chambers == 1)])),
        },
        "flux_sign": (
            "Positive outward from each fluid chamber; LA_MV outflow and "
            "LV_MV inflow have equal/opposite integrated flux"
        ),
        "mitral_junction": (
            "The two mitral ports are the same orifice disk seen from either chamber "
            "(opposite orientation); conservative hydraulic junction as before"
        ),
        "inlet_identities": (
            (
                "Four vein caps ordered by surface id (183-186); "
                if cap_masks
                else "Four source closure disks ordered by minimum original triangle index; "
            )
            + "no inferred anatomical pulmonary-vein names"
        ),
        "port_area_meaning": "Exact orifice-disk integration area, not effective leaflet aperture",
        "representation": (
            "Boundary-only harmonic-polynomial potential-flow preparation; "
            "no interior volume mesh, star fan, solved flow, vorticity or Navier-Stokes claim"
        ),
        "moving_geometry": (
            "Every boundary vertex follows its exact source node; "
            "volume is the closed oriented source surface integral"
        ),
    }
    if declared:
        metadata[PULMONARY_VENOUS_CAPS] = case_metadata[PULMONARY_VENOUS_CAPS]
        metadata["source_cap_origin"] = (
            "Orifice interface disks (171 mitral, 173 aortic), and "
            f"cell-less LA inlet caps {cap_surfaces} (owner 38 by convention)"
        )
        metadata["inlet_identities"] = "LA caps ordered by the case vessel table"
    return CoarseFlowGeometry(
        source_ids, triangles, selected, chambers, groups, owners, reference, tuple(ports), metadata
    )


def validate_boundary_pose(geometry, source_nodes_m):
    """CPU snapshot check of exact chamber/port areas and closed-source volumes."""
    source = np.asarray(source_nodes_m, dtype=np.float64)
    if source.shape != geometry.reference_source_nodes_m.shape or not np.isfinite(source).all():
        raise ValueError("Boundary pose must preserve finite source-node identity")
    points = source[geometry.source_node_ids]
    result = {}
    for chamber, name in enumerate(CHAMBER_NAMES):
        measured = surface_geometry(points, geometry.triangles[geometry.chamber_ids == chamber])
        result[name] = {
            "volume_m3": measured["volume_m3"],
            "centroid_m": measured["centroid_m"].tolist(),
            "minimum_triangle_area_m2": float(measured["areas_m2"].min()),
            "ports": {},
        }
    for port in geometry.ports:
        tri = points[geometry.triangles[port.triangle_indices]]
        cross = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
        result[CHAMBER_NAMES[port.chamber_id]]["ports"][port.name] = {
            "area_m2": float(np.linalg.norm(cross, axis=1).sum() / 2),
            "outward_area_vector_m2": (cross.sum(0) / 2).tolist(),
        }
    return result


def _serialize(geometry):
    arrays = {
        key: np.asarray(getattr(geometry, key))
        for key in (
            "source_node_ids",
            "triangles",
            "source_triangle_ids",
            "chamber_ids",
            "boundary_group_ids",
            "owner_material_ids",
            "reference_source_nodes_m",
        )
    }
    ports = [
        {
            "group_id": port.group_id,
            "name": port.name,
            "chamber_id": port.chamber_id,
            "owner_material_id": port.owner_material_id,
            "triangle_indices": port.triangle_indices.tolist(),
            "rim_vertex_ids": port.rim_vertex_ids.tolist(),
            "reference_area_m2": port.reference_area_m2,
            "mate_name": port.mate_name,
        }
        for port in geometry.ports
    ]
    return arrays, {
        "format": "coarse-flow-source-boundary-v1",
        "units": "m",
        "ports": ports,
        "provenance": dict(geometry.provenance),
    }


def save_coarse_flow_geometry(path, geometry):
    """No-pickle prepared artifact; caller uses a new filename for each identity."""
    path = Path(path)
    if path.exists():
        raise ValueError("Prepared geometry artifacts are immutable; use a new path")
    path.parent.mkdir(parents=True, exist_ok=True)
    arrays, metadata = _serialize(geometry)
    with path.open("xb") as stream:
        np.savez_compressed(
            stream, **arrays, metadata=json.dumps(metadata, sort_keys=True, allow_nan=False)
        )


def load_coarse_flow_geometry(path):
    with np.load(path, allow_pickle=False) as data:
        metadata = json.loads(str(data["metadata"]))
        if (
            metadata.get("format") != "coarse-flow-source-boundary-v1"
            or metadata.get("units") != "m"
        ):
            raise ValueError("Unknown boundary artifact or missing metre units")
        arrays = {
            key: data[key].copy()
            for key in (
                "source_node_ids",
                "triangles",
                "source_triangle_ids",
                "chamber_ids",
                "boundary_group_ids",
                "owner_material_ids",
                "reference_source_nodes_m",
            )
        }
    ports = tuple(FlowPort(**port) for port in metadata["ports"])
    return CoarseFlowGeometry(**arrays, ports=ports, provenance=metadata["provenance"])
