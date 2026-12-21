"""Valve-free LA--MV--LV--aortic-root connected prescribed-wall geometry.

Both virtual MV disks are removed and replaced by the *existing* lateral
boundary of source material 37. No vertices, zipper faces or lumen are inferred.
Reclassifying this mechanical block as fluid is a new modeling assumption;
its volume/storage is reported separately. The original mechanics is unchanged.
By default the native AV block and its attached truncated-vessel block also
become assumed fluid; the original AV cap is internal and the distal source
truncation is the outlet. LV ledger entries include this root storage.
Generated leaflet sealing and global geometric self-intersection are unvalidated.
All operations here are CPU preparation; fluid stepping belongs to the solver.
"""

import copy
import hashlib
import json
from dataclasses import dataclass, replace
from itertools import pairwise
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from cardioforger.core.beat_record import open_source_run, source_digests
from cardioforger.core.hashing import file_sha256
from cardioforger.flow.coarse_flow_geometry import (
    ORIFICE_DISK_FORMAT,
    PULMONARY_VENOUS_CAPS,
    _array,
    _closed_oriented,
    _edges,
    _rim,
    load_coarse_flow_geometry,
)
from cardioforger.flow.replay_flux import validate_flux_policy
from cardioforger.flow.vortical_geometry import VorticalReplay, _triangles

EXTERNAL_GROUP_IDS = (2, 4, 5, 6, 7)
# Record lumen volume against the replay's closed root volume at every frame: measured 0.0019 ml
# over 1,201 frames of the whole-model run (170-198 ml; the record stores positions as int16).
LUMEN_VOLUME_TOLERANCE_M3 = 1e-8  # 0.01 ml
_ARRAY_FIELDS = (
    "source_node_ids",
    "reference_nodes_m",
    "boundary_triangles",
    "boundary_group_ids",
    "boundary_region_ids",
    "boundary_source_triangle_ids",
    "boundary_source_tetrahedron_ids",
    "connector_boundary_triangles",
    "times_s",
    "source_positions_m",
    "source_velocities_m_s",
    "hydraulic_flows_m3_s",
)


def _hash(array):
    return hashlib.sha256(np.ascontiguousarray(array).tobytes()).hexdigest()


def _face_keys(faces):
    return [tuple(map(int, row)) for row in np.sort(faces, axis=1)]


def validate_closed_genus_zero(triangles):
    """Check connected oriented edge/vertex manifold topology, including links."""
    faces = np.asarray(triangles)
    if faces.ndim != 2 or faces.shape[1] != 3 or not len(faces):
        raise ValueError("Nonempty integer triangles required")
    if not np.issubdtype(faces.dtype, np.integer) or np.any(faces < 0):
        raise ValueError("Nonnegative integer triangle indices required")
    if np.any(np.diff(np.sort(faces, axis=1), axis=1) == 0):
        raise ValueError("Repeated vertex in triangle")
    if len(set(_face_keys(faces))) != len(faces):
        raise ValueError("Duplicate boundary triangle")
    _closed_oriented(faces)
    vertices = np.unique(faces)
    edges = np.unique(np.sort(_edges(faces), axis=1), axis=0)
    chi = len(vertices) - len(edges) + len(faces)
    if chi != 2:
        raise ValueError("Connected boundary must have genus zero")
    # An edge manifold may still have a pinched, disconnected vertex link.
    links = {int(v): [] for v in vertices}
    for face in faces:
        for k in range(3):
            links[int(face[k])].append((int(face[(k + 1) % 3]), int(face[(k + 2) % 3])))
    for link in links.values():
        adjacency = {}
        for a, b in link:
            adjacency.setdefault(a, []).append(b)
            adjacency.setdefault(b, []).append(a)
        if any(len(neighbours) != 2 for neighbours in adjacency.values()):
            raise ValueError("Boundary vertex link must be a simple cycle")
        visited, pending = set(), [next(iter(adjacency))]
        while pending:
            node = pending.pop()
            if node not in visited:
                visited.add(node)
                pending.extend(adjacency[node])
        if len(visited) != len(adjacency):
            raise ValueError("Pinched boundary vertex has disconnected link")
    return {
        "vertex_count": len(vertices),
        "edge_count": len(edges),
        "triangle_count": len(faces),
        "Euler_characteristic": chi,
        "component_count": 1,
        "genus": 0,
        "closed_oriented_vertex_manifold": True,
    }


def material_block_boundary(reference_nodes_m, cells, cell_ids):
    """Return outward exact tetrahedral block faces and their global cell IDs."""
    nodes = np.asarray(reference_nodes_m)
    block = np.asarray(cells)[cell_ids]
    local_faces = ((0, 1, 2), (0, 1, 3), (0, 2, 3), (1, 2, 3))
    faces = np.concatenate([block[:, ids] for ids in local_faces])
    opposite = np.concatenate([block[:, i] for i in (3, 2, 1, 0)])
    owner = np.tile(np.asarray(cell_ids), 4)
    points = nodes[faces]
    determinant = np.einsum(
        "fc,fc->f",
        np.cross(points[:, 1] - points[:, 0], points[:, 2] - points[:, 0]),
        nodes[opposite] - points[:, 0],
    )
    if not np.isfinite(determinant).all() or np.any(np.abs(determinant) <= 1e-20):
        raise ValueError("Degenerate material block tetrahedron")
    inward = determinant > 0
    faces[inward] = faces[inward][:, [0, 2, 1]]
    _, inverse, counts = np.unique(
        np.sort(faces, axis=1), axis=0, return_inverse=True, return_counts=True
    )
    if counts.max() > 2:
        raise ValueError("Nonmanifold material block tetrahedra")
    exterior = counts[inverse] == 1
    result, owners = faces[exterior], owner[exterior]
    validate_closed_genus_zero(result)
    return result, owners


@dataclass(frozen=True)
class ConnectedReplay:
    """Exact source bindings with one physical exterior and two virtual MV sections.

    Region IDs are 0 LV (including the aortic root when enabled), 1 LA, 2 connector. Group 2 and the
    native venous groups are external ports; all group-0 triangles are prescribed moving walls. LV
    reference control surface includes the root when enabled; MV sections retain their original
    cavity outward orientation. All arrays are immutable copies. ``fingerprint`` identifies static
    geometry; ``content_fingerprint`` also covers the exact trajectory and metadata.
    """

    source_node_ids: np.ndarray
    reference_nodes_m: np.ndarray
    boundary_triangles: np.ndarray
    boundary_group_ids: np.ndarray
    boundary_region_ids: np.ndarray
    boundary_source_triangle_ids: np.ndarray
    boundary_source_tetrahedron_ids: np.ndarray
    original_mv_triangles: tuple[np.ndarray, np.ndarray]
    original_chamber_triangles: tuple[np.ndarray, np.ndarray]
    connector_boundary_triangles: np.ndarray
    times_s: np.ndarray
    source_positions_m: np.ndarray
    source_velocities_m_s: np.ndarray
    hydraulic_flows_m3_s: np.ndarray
    provenance: dict
    motion_mode: str = "hermite"
    flow_mode: str = "interpolated"

    @property
    def external_group_ids(self):
        """Port group IDs from the replay's native boundary, with the older left-heart default."""
        return tuple(
            int(g) for g in self.provenance.get("external_port_group_ids", EXTERNAL_GROUP_IDS)
        )

    def __post_init__(self):
        integer = {
            "source_node_ids",
            "boundary_triangles",
            "boundary_group_ids",
            "boundary_region_ids",
            "boundary_source_triangle_ids",
            "boundary_source_tetrahedron_ids",
            "connector_boundary_triangles",
        }
        for name in _ARRAY_FIELDS:
            value = getattr(self, name)
            ndim = (
                3
                if name in ("source_positions_m", "source_velocities_m_s")
                else 2
                if name
                in (
                    "reference_nodes_m",
                    "boundary_triangles",
                    "connector_boundary_triangles",
                    "hydraulic_flows_m3_s",
                )
                else 1
            )
            columns = 3 if ndim >= 2 else None
            object.__setattr__(
                self,
                name,
                _array(value, np.int64 if name in integer else np.float64, ndim, columns),
            )
        for name in ("original_mv_triangles", "original_chamber_triangles"):
            value = tuple(_array(v, np.int64, 2, 3) for v in getattr(self, name))
            if len(value) != 2:
                raise ValueError("Exactly two original LV/LA section arrays required")
            object.__setattr__(self, name, value)
        object.__setattr__(
            self,
            "provenance",
            json.loads(json.dumps(dict(self.provenance), sort_keys=True, allow_nan=False)),
        )
        count, frames, faces = (
            len(self.source_node_ids),
            len(self.times_s),
            len(self.boundary_triangles),
        )
        if (
            not count
            or len(np.unique(self.source_node_ids)) != count
            or self.source_node_ids.min() < 0
            or self.reference_nodes_m.shape != (count, 3)
            or frames < 2
            or np.any(np.diff(self.times_s) <= 0)
            or self.source_positions_m.shape != (frames, count, 3)
            or self.source_velocities_m_s.shape != (frames, count, 3)
            or self.hydraulic_flows_m3_s.shape != (frames, 3)
            or any(
                len(getattr(self, key)) != faces
                for key in (
                    "boundary_group_ids",
                    "boundary_region_ids",
                    "boundary_source_triangle_ids",
                    "boundary_source_tetrahedron_ids",
                )
            )
            or set(self.boundary_group_ids) != {0, *self.external_group_ids}
            or not np.isin(self.boundary_region_ids, (0, 1, 2)).all()
            or self.motion_mode not in ("hermite", "linear")
        ):
            raise ValueError("Inconsistent connected source replay arrays")
        validate_flux_policy(self)
        for array in (
            self.boundary_triangles,
            self.connector_boundary_triangles,
            *self.original_mv_triangles,
            *self.original_chamber_triangles,
        ):
            if not len(array) or array.min() < 0 or array.max() >= count:
                raise ValueError("Source triangle index outside local connected node bindings")
        validate_closed_genus_zero(self.boundary_triangles)
        for array in (*self.original_chamber_triangles, self.connector_boundary_triangles):
            validate_closed_genus_zero(array)
        block_keys = set(_face_keys(self.connector_boundary_triangles))
        physical_keys = set(_face_keys(self.boundary_triangles))
        for array, chamber in zip(
            self.original_mv_triangles, self.original_chamber_triangles, strict=True
        ):
            _rim(array)
            keys = set(_face_keys(array))
            if keys != block_keys.intersection(_face_keys(chamber)) or keys.intersection(
                physical_keys
            ):
                raise ValueError("MV measurements must be exactly the removed common source caps")
            chamber_lookup = {
                key: face for key, face in zip(_face_keys(chamber), chamber, strict=True)
            }
            for key, face in zip(_face_keys(array), array, strict=True):
                original = chamber_lookup[key]
                if not any(np.array_equal(face, np.roll(original, shift)) for shift in range(3)):
                    raise ValueError(
                        "MV measurement orientation must retain its original chamber outward normal"
                    )
        for group in self.external_group_ids:
            _rim(self.boundary_triangles[self.boundary_group_ids == group])
        if np.any(self.boundary_group_ids[self.boundary_region_ids == 2] != 0):
            raise ValueError("Connector lateral annulus must be a wall, never an external port")
        # Require oriented-chain identity, not merely numerical volume equality.
        chains = {}
        for sign, arrays in (
            (1, (self.boundary_triangles,)),
            (-1, (*self.original_chamber_triangles, self.connector_boundary_triangles)),
        ):
            for array in arrays:
                for a, b, c in array:
                    key = tuple(sorted((int(a), int(b), int(c))))
                    parity = 1 if ((a - b) * (b - c) * (a - c)) < 0 else -1
                    chains[key] = chains.get(key, 0) + sign * parity
        if any(chains.values()):
            raise ValueError("Connected surface must equal LV + LA + connector oriented chains")

    def fingerprint(self):
        names = _ARRAY_FIELDS[:9]
        parts = [_hash(getattr(self, name)) for name in names]
        parts.extend(
            _hash(v) for v in (*self.original_mv_triangles, *self.original_chamber_triangles)
        )
        return hashlib.sha256("".join(parts).encode()).hexdigest()

    def content_fingerprint(self):
        parts = [self.fingerprint(), self.motion_mode]
        if self.flow_mode != "interpolated":
            parts.append(self.flow_mode)
        parts.extend(_hash(getattr(self, name)) for name in _ARRAY_FIELDS[9:])
        parts.append(json.dumps(self.provenance, sort_keys=True, allow_nan=False))
        return hashlib.sha256("".join(parts).encode()).hexdigest()

    def interpolate_source_motion(self, time_s):
        return VorticalReplay.interpolate_source_motion(self, time_s)

    def hydraulic_flow_at(self, time_s):
        """Reference interpolation or verified held implicit endpoint, never extrapolated."""
        if not np.isfinite(time_s) or not self.times_s[0] <= time_s <= self.times_s[-1]:
            raise ValueError("Flow time lies outside the saved accepted trajectory")
        index = min(np.searchsorted(self.times_s, time_s, side="right") - 1, len(self.times_s) - 2)
        if self.flow_mode == "interval-endpoint":
            return self.hydraulic_flows_m3_s[index + 1].copy()
        fraction = (time_s - self.times_s[index]) / (self.times_s[index + 1] - self.times_s[index])
        return (1 - fraction) * self.hydraulic_flows_m3_s[
            index
        ] + fraction * self.hydraulic_flows_m3_s[index + 1]

    def volume_ledger(self, time_s):
        nodes, speed = self.interpolate_source_motion(time_s)
        result = {"time_s": float(time_s)}
        for label, faces in zip(
            ("connected", "LV", "LA", "connector"),
            (
                self.boundary_triangles,
                *self.original_chamber_triangles,
                self.connector_boundary_triangles,
            ),
            strict=True,
        ):
            center, vector, _ = _triangles(nodes, faces)
            result[f"{label}_volume_m3"] = float(np.einsum("ij,ij->", center, vector) / 3)
            result[f"{label}_volume_rate_m3_s"] = float(
                np.einsum("ij,ij->", speed[faces].mean(1), vector)
            )
        result["volume_identity_error_m3"] = result["connected_volume_m3"] - sum(
            result[f"{label}_volume_m3"] for label in ("LV", "LA", "connector")
        )
        result["volume_rate_identity_error_m3_s"] = result["connected_volume_rate_m3_s"] - sum(
            result[f"{label}_volume_rate_m3_s"] for label in ("LV", "LA", "connector")
        )
        return result

    def validation_report(self):
        """Audit all native frames and Hermite interval midpoints, not all times."""
        times = np.sort(np.r_[self.times_s, (self.times_s[1:] + self.times_s[:-1]) / 2])
        samples, minimum_area = [], np.inf
        for time in times:
            ledger = self.volume_ledger(float(time))
            nodes, _ = self.interpolate_source_motion(float(time))
            for faces in (
                self.boundary_triangles,
                self.connector_boundary_triangles,
                *self.original_chamber_triangles,
            ):
                _, _, area = _triangles(nodes, faces)
                minimum_area = min(minimum_area, float(area.min()))
            if any(
                ledger[f"{label}_volume_m3"] <= 0
                for label in ("connected", "LV", "LA", "connector")
            ):
                raise ValueError("Nonpositive source cavity or added connector volume")
            if (
                abs(ledger["volume_identity_error_m3"]) > 1e-13
                or abs(ledger["volume_rate_identity_error_m3_s"]) > 1e-12
            ):
                raise ValueError("Source volume/storage identity failed")
            samples.append(ledger)
        volumes = [sample["connector_volume_m3"] for sample in samples]
        rates = [sample["connector_volume_rate_m3_s"] for sample in samples]
        return {
            "LV_control_volume_scope": (
                "LV plus aortic valve/root storage"
                if self.provenance.get("aortic_root", {}).get("included", False)
                else "LV only"
            ),
            "scope": (
                "Exact topology; geometry checked at all native times and Hermite midpoints only"
            ),
            "topology": validate_closed_genus_zero(self.boundary_triangles),
            "sample_count": len(samples),
            "minimum_triangle_area_m2": minimum_area,
            "connector_volume_range_m3": [min(volumes), max(volumes)],
            "connector_volume_rate_range_m3_s": [min(rates), max(rates)],
            "maximum_absolute_volume_identity_error_m3": max(
                abs(s["volume_identity_error_m3"]) for s in samples
            ),
            "maximum_absolute_volume_rate_identity_error_m3_s": max(
                abs(s["volume_rate_identity_error_m3_s"]) for s in samples
            ),
            "global_self_intersection_validated": False,
            "leaflet_sealing_validated": False,
            "samples": samples,
        }


def aortic_root_extension(reference, cells, tags, native_surface, surface_ids, av_cap):
    """Exact AV block plus its unique face-connected material39 vessel component.

    Source surface159 identifies the distal truncation. Reusing solid block space
    as fluid is explicit, as for the existing mitral connector; no lumen is inferred.
    """
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components

    valve_ids = np.flatnonzero(tags == 35)
    if not len(valve_ids):
        raise ValueError("Aortic-root default requires native material35 valve geometry")
    valve, _ = material_block_boundary(reference, cells, valve_ids)
    cap_keys = set(_face_keys(av_cap))
    if not cap_keys or not cap_keys.issubset(_face_keys(valve)):
        raise ValueError("Original AV port must exactly match the native valve block")
    vessel_ids = np.flatnonzero(tags == 39)
    if not len(vessel_ids):
        raise ValueError("Aortic-root default requires a source material39 vessel segment")
    tetrahedra = cells[vessel_ids]
    faces = np.concatenate(
        [tetrahedra[:, ids] for ids in ((0, 1, 2), (0, 1, 3), (0, 2, 3), (1, 2, 3))]
    )
    keys, inverse, counts = np.unique(
        np.sort(faces, axis=1), axis=0, return_inverse=True, return_counts=True
    )
    if np.any(counts > 2):
        raise ValueError("Nonmanifold source vessel tetrahedra")
    order = np.argsort(inverse, kind="stable")
    offsets = np.r_[0, np.cumsum(counts)]
    owners = np.tile(np.arange(len(tetrahedra)), 4)
    pairs = offsets[:-1][counts == 2]
    left, right = owners[order[pairs]], owners[order[pairs + 1]]
    graph = coo_matrix(
        (np.ones(2 * len(left)), (np.r_[left, right], np.r_[right, left])),
        shape=(len(tetrahedra),) * 2,
    )
    _, labels = connected_components(graph)
    valve_keys = set(_face_keys(valve))
    touching = [index for index, key in enumerate(keys) if tuple(key) in valve_keys]
    components = {int(labels[owners[order[offsets[index]]]]) for index in touching}
    if len(components) != 1:
        raise ValueError("Exactly one face-connected aortic vessel must meet the valve block")
    vessel = vessel_ids[labels == components.pop()]
    block_ids = np.r_[valve_ids, vessel]
    block, owner = material_block_boundary(reference, cells, block_ids)
    block_keys = _face_keys(block)
    if not cap_keys.issubset(block_keys):
        raise ValueError("Aortic extension lost its exact proximal AV section")
    distal_keys = set(_face_keys(native_surface[surface_ids == 159]))
    distal = np.array([key in distal_keys for key in block_keys])
    if not distal.any():
        raise ValueError("Aortic root requires an explicit source distal truncation surface159")
    _rim(block[distal])
    added = np.array([key not in cap_keys for key in block_keys])
    return block, owner, added, distal, block_ids


def _frame_mapping(frame):
    """A BeatFrame (or any mapping) as a dict of its arrays."""
    if isinstance(frame, dict):
        return frame
    return {
        "position": frame.position,
        "velocity": frame.velocity,
        "circulation": frame.circulation,
    }


def lumen_outlet_flows(flows, times_s, lumen_volume_ml):
    """Left outlet flow of a heart stage with the aortic lumen coupling: valve flow minus storage.

    ``lumen_volume_ml`` is the record's geometric lumen volume per frame (``None`` entries when the
    record has no such field: the flows are returned unchanged, with ``None`` as the storage).
    A stage with the coupling stores the lumen volume, whose rate is part of the valve flow (valve
    flow = storage + distal flux); the outlet 176 target is therefore the valve flow minus the rate
    of the record's volume, differentiated on the record's own clock (``np.gradient``: central
    differences, one-sided at the two ends; the replay's walls are piecewise linear on the same
    clock). The closure would otherwise spread the storage over every external port by cap area.
    Returns ``(flows, storage_rate_m3_s)``.
    """
    present = [v is not None for v in lumen_volume_ml]
    if not any(present):
        return flows, None
    if not all(present):
        raise ValueError("The record's aortic_lumen_volume_ml is missing at some frames")
    storage = np.gradient(np.asarray(lumen_volume_ml, float) * 1e-6, np.asarray(times_s, float))
    return [
        np.r_[flow[0] - rate, flow[1:]] for flow, rate in zip(flows, storage, strict=True)
    ], storage


def lumped_left_flows(frame, la_faces):
    """(AV, MV, pulmonary-venous inflow) in m3/s for a frame without coarse-flow fields.

    Heart-only runs exported with ``simulate --export-circulation`` carry the lumped
    circulation: AV flow ``circulation[8]`` and MV flow ``circulation[11]`` (ml/s).
    Venous inflow is the exact LA volume rate (closed LA surface, nodal velocity) plus
    the MV flow, so the LA mass balance holds by construction, as on the right side.
    """
    frame = _frame_mapping(frame)
    if frame.get("circulation") is None:
        raise KeyError("Frame has neither coarse-flow port flows nor an exported circulation")
    state = frame["circulation"]
    _, vector, _ = _triangles(frame["position"], la_faces)
    la_rate = float(np.einsum("ij,ij->", frame["velocity"][la_faces].mean(1), vector))
    mitral = float(state[11]) * 1e-6
    return np.array((float(state[8]) * 1e-6, mitral, la_rate + mitral))


def prepare_connected_replay(
    source_directory,
    *,
    case_path=None,
    include_aortic_root=True,
    boundary_path=None,
    fluid_domain=None,
    record=None,
    validate=True,
):
    """Prepare exact MV and, by default, AV/root blocks; preserve source mechanics.

    ``validate=False`` leaves the source geometry audit to the caller, which must apply
    ``with_validation`` to the result before relying on it.

    ``fluid_domain`` (opt-in): a ``valve_domain`` map file (``prepare-fluid-domain``) that
    moves the fluid surface around the valves (sinuses, valve lumens); tissue, coarse-flow
    boundary and leaflets are unchanged. None keeps the exact source surface.
    """
    source = Path(source_directory).resolve()
    boundary_path = (
        source / "inputs/left-heart-boundaries-v1.npz"
        if boundary_path is None
        else Path(boundary_path).resolve()
    )
    geometry = load_coarse_flow_geometry(boundary_path)
    if case_path is None:
        case_path = source.parent / "passive-valves-v6/source-case/case.npz"
    case_path = Path(case_path).resolve()
    case_digest = file_sha256(case_path)
    if case_digest != geometry.provenance["source_case_sha256"]:
        raise ValueError(
            "Native mechanics case hash does not match exact source boundary provenance"
        )
    with np.load(case_path, allow_pickle=False) as case:
        cells, tags = case["cells"], case["parameters"][:, 10].astype(int)
        reference = case["initial_position"]
        native_surface = case["triangles"]
        surface_ids = case["surface_ids"]
    if reference.shape != geometry.reference_source_nodes_m.shape:
        raise ValueError("Native mechanics and source boundary node identities disagree")
    orifice = geometry.provenance.get("format") == ORIFICE_DISK_FORMAT
    fluid = geometry.source_node_ids[geometry.triangles]
    record = record if record is not None else open_source_run(source)
    if len(record) < 2:
        raise ValueError("Connected replay requires at least two accepted heart frames")
    if orifice:
        coupled_lumen = False
        if include_aortic_root:
            first = next(record.iter_arrays(("aortic_lumen_volume_ml",), stop=1))
            coupled_lumen = first["aortic_lumen_volume_ml"] is not None
        (
            faces_global,
            groups,
            regions,
            source_triangles,
            source_owners,
            lv_faces,
            caps,
            block,
            side,
            root,
            root_metadata,
        ) = _orifice_left_parts(
            geometry,
            reference,
            cells,
            tags,
            native_surface,
            surface_ids,
            include_aortic_root,
            coupled_lumen=coupled_lumen,
        )
    else:
        block, owner = material_block_boundary(reference, cells, np.flatnonzero(tags == 37))
        fluid = geometry.source_node_ids[geometry.triangles]
        caps = tuple(fluid[geometry.boundary_group_ids == group] for group in (1, 3))
        cap_keys = set(_face_keys(np.concatenate(caps)))
        if not cap_keys.issubset(set(_face_keys(block))):
            raise ValueError(
                "Original paired MV caps must be exact native material37 boundary faces"
            )
        side_mask = np.array([key not in cap_keys for key in _face_keys(block)])
        side, side_owner = block[side_mask], owner[side_mask]
        keep = ~np.isin(geometry.boundary_group_ids, (1, 3))
        faces_global = np.concatenate((fluid[keep], side))
        groups = np.r_[geometry.boundary_group_ids[keep], np.zeros(len(side), dtype=int)]
        regions = np.r_[geometry.chamber_ids[keep], np.full(len(side), 2)]
        source_triangles = np.r_[geometry.source_triangle_ids[keep], np.full(len(side), -1)]
        source_owners = np.r_[np.full(keep.sum(), -1), side_owner]
        lv_faces = fluid[geometry.chamber_ids == 0]
        root_metadata = {"included": False}
        if include_aortic_root:
            av_cap = fluid[geometry.boundary_group_ids == 2]
            root, root_owner, added, distal, root_cells = aortic_root_extension(
                reference, cells, tags, native_surface, surface_ids, av_cap
            )
            retain = groups != 2
            faces_global = np.concatenate((faces_global[retain], root[added]))
            groups = np.r_[groups[retain], np.where(distal[added], 2, 0)]
            regions = np.r_[regions[retain], np.zeros(added.sum(), dtype=int)]
            source_triangles = np.r_[source_triangles[retain], np.full(added.sum(), -1)]
            source_owners = np.r_[source_owners[retain], root_owner[added]]
            lv_faces = np.concatenate(
                (lv_faces[geometry.boundary_group_ids[geometry.chamber_ids == 0] != 2], root[added])
            )
            validate_closed_genus_zero(lv_faces)
            root_metadata = {
                "included": True,
                "geometry": "Exact source material35 plus unique face-connected material39 segment",
                "source_tetrahedron_ids": root_cells.tolist(),
                "distal_port": "Group2 moved to exact source surface159 at the end of the root",
                "proximal_AV_section": (
                    "Removed from external boundary; unconstrained internal passage"
                ),
                "LV_control_volume": "LV plus assumed-fluid AV/root block, including its storage",
                "leaflet_obstacles": False,
                "lumen_assumption": "Mechanical block space assumed fluid; lumen not measured",
            }
    # Preserve all original local node indices, including virtual-section interiors.
    extra = np.setdiff1d(np.unique(faces_global), geometry.source_node_ids)
    node_ids = np.r_[geometry.source_node_ids, extra]
    to_local = np.full(len(reference), -1, dtype=np.int64)
    to_local[node_ids] = np.arange(len(node_ids))
    native_lookup = {key: index for index, key in enumerate(_face_keys(native_surface))}
    times, positions, velocities, flows = [], [], [], []
    la_faces = fluid[geometry.chamber_ids == 1]
    wanted = (
        "position",
        "velocity",
        "fluid_flow_m3_s_av_mv_pv",
        "circulation",
        "aortic_lumen_volume_ml",
    )
    lumen_ml = []
    for frame in record.iter_arrays(wanted):
        times.append(frame["time_s"])
        positions.append(frame["position"][node_ids])
        velocities.append(frame["velocity"][node_ids])
        lumen_ml.append(frame["aortic_lumen_volume_ml"])
        if frame["fluid_flow_m3_s_av_mv_pv"] is not None:
            flows.append(frame["fluid_flow_m3_s_av_mv_pv"])
        else:
            flows.append(lumped_left_flows(frame, la_faces))
    lumen_storage = None
    if include_aortic_root and orifice:
        flows, lumen_storage = lumen_outlet_flows(flows, times, lumen_ml)
    digests = source_digests(record, source)
    replay = ConnectedReplay(
        source_node_ids=node_ids,
        reference_nodes_m=geometry.reference_source_nodes_m[node_ids],
        boundary_triangles=to_local[faces_global],
        boundary_group_ids=groups,
        boundary_region_ids=regions,
        boundary_source_triangle_ids=np.array(
            [
                native_lookup.get(key, int(fallback))
                for key, fallback in zip(_face_keys(faces_global), source_triangles, strict=True)
            ]
        ),
        boundary_source_tetrahedron_ids=source_owners,
        original_mv_triangles=tuple(to_local[cap] for cap in caps),
        original_chamber_triangles=(to_local[lv_faces], to_local[fluid[geometry.chamber_ids == 1]]),
        connector_boundary_triangles=to_local[block],
        times_s=np.asarray(times),
        source_positions_m=np.asarray(positions),
        source_velocities_m_s=np.asarray(velocities),
        hydraulic_flows_m3_s=np.asarray(flows),
        provenance={
            "identity": "exact-native-connected-prescribed-wall-with-aortic-root-v2"
            if include_aortic_root
            else "exact-native-annulus-connected-prescribed-wall-replay-v1",
            "aortic_root": root_metadata,
            "units": "m, s; outward relative external port Q in m3/s",
            "source_directory": str(source),
            "source_case_path": str(case_path),
            "source_case_sha256": case_digest,
            "source_boundary_sha256": file_sha256(boundary_path),
            "source_geometry_fingerprint": geometry.fingerprint(),
            **(
                {PULMONARY_VENOUS_CAPS: geometry.provenance[PULMONARY_VENOUS_CAPS]}
                if PULMONARY_VENOUS_CAPS in geometry.provenance
                else {}
            ),
            "reference_positions": (
                "Exact source-boundary reference snapshot, "
                "not undeformed mechanics initial positions"
            ),
            "source_frame_sha256": digests,
            "original_source_node_count": len(geometry.source_node_ids),
            "added_global_source_node_ids": extra.tolist(),
            "connector_material_id": 37,
            "connector_tetrahedron_count": int(np.sum(tags == 37)),
            "connector_lateral_triangle_count": len(side),
            **(
                {
                    "root_continuity": (
                        "Hollow annuli: the connector is the mitral ring lumen (its tunnel "
                        "faces, the orifice disk and a virtual LV-side section on the tunnel's "
                        "ventricular rim); the aortic root is the root-wall lumen (175) with "
                        "the outlet port (176) as the distal port"
                    )
                }
                if orifice
                else {}
            ),
            "external_port_group_ids": [
                port.group_id for port in geometry.ports if port.group_id not in (1, 3)
            ],
            "region_names": [
                "LV_plus_assumed_aortic_root" if include_aortic_root else "LV",
                "LA",
                "assumed_fluid_connector",
            ],
            "motion": (
                "C1 cubic Hermite exact accepted source positions and velocities; "
                "analytic derivative"
            ),
            "connection": (
                "Remove both original MV caps; "
                "add exact existing outward material37 lateral annulus; "
                "no invented faces or node resampling"
            ),
            "model_assumption": (
                "Original solid mechanical valve-block space is NEW assumed FLUID connector; "
                "original prescribed mechanics unchanged; added volume/storage separately counted"
            ),
            "mitral_sections": (
                "Original outward-oriented LV/LA MV caps are virtual measurements ONLY; "
                "no internal prescribed Q, pressure jump or velocity boundary"
            ),
            "hydraulic_flows": (
                "Saved AV/MV/PV reference only; MV is not a boundary condition; "
                "external AV/PV require explicit global source-volume closure"
            ),
            "leaflets": (
                "VALVE-FREE connected passage initially; "
                "actual generated leaflet sealing/contact/coaptation UNVALIDATED"
            ),
            "limitations": (
                "One-way prescribed-wall model, not full FSI or a measured lumen. "
                "Oriented manifold and positive volumes do not certify global absence "
                "of self-intersection."
            ),
        },
    )
    lumen_rule = {}
    if include_aortic_root:
        root_faces = to_local[root]
        root_volumes, root_rates = [], []
        for stamp in np.sort(np.r_[replay.times_s, (replay.times_s[:-1] + replay.times_s[1:]) / 2]):
            positions, velocities = replay.interpolate_source_motion(float(stamp))
            center, vector, _ = _triangles(positions, root_faces)
            root_volumes.append(float(np.einsum("ij,ij->", center, vector) / 3))
            root_rates.append(float(np.einsum("ij,ij->", velocities[root_faces].mean(1), vector)))
        if min(root_volumes) <= 0:
            raise ValueError("Nonpositive assumed-fluid aortic-root volume")
        if lumen_storage is not None:
            # the record's lumen volume and the replay's own closed root volume at every frame
            mismatch = np.abs(np.asarray(root_volumes)[::2] - np.asarray(lumen_ml, float) * 1e-6)
            if mismatch.max() > LUMEN_VOLUME_TOLERANCE_M3:
                raise ValueError(
                    f"The record's aortic lumen volume and the replay's closed root volume differ "
                    f"by {mismatch.max() * 1e6:.4f} ml (limit {LUMEN_VOLUME_TOLERANCE_M3 * 1e6} ml)"
                )
            lumen_rule = {
                "outlet_flux_rule": (
                    "outlet 176 target = aortic valve flow minus the storage rate of the "
                    "record's aortic_lumen_volume_ml (np.gradient on the record's clock: central "
                    "differences, one-sided at the ends); the replay's closed root volume is "
                    "checked against it"
                ),
                "lumen_volume_mismatch_max_ml": float(mismatch.max() * 1e6),
                "lumen_volume_tolerance_ml": LUMEN_VOLUME_TOLERANCE_M3 * 1e6,
                "lumen_storage_rate_range_ml_s": [
                    float(lumen_storage.min() * 1e6),
                    float(lumen_storage.max() * 1e6),
                ],
            }
        replay = with_metadata(
            replay,
            provenance={
                **replay.provenance,
                "aortic_root": {
                    **root_metadata,
                    "volume_range_m3": [min(root_volumes), max(root_volumes)],
                    "volume_rate_range_m3_s": [min(root_rates), max(root_rates)],
                    "checked_native_and_Hermite_midpoint_count": len(root_volumes),
                    **lumen_rule,
                },
            },
        )
    if fluid_domain is not None:
        from cardioforger.flow.parametric_root import (
            apply_root_file,
            is_root_file,
            valves_directory,
        )
        from cardioforger.flow.valve_domain import apply_fluid_domain, load_for_replay
    if fluid_domain is not None and is_root_file(fluid_domain):
        from cardioforger.flow.valve_domain import (
            _full_positions,
            annulus_frame,
            source_frames,
            valve_definitions,
        )

        definitions = valve_definitions(valves_directory(fluid_domain))
        frames = source_frames(definitions, _full_positions(record))
        reference_frame = {
            n: annulus_frame(d, geometry.reference_source_nodes_m)
            for n, (d, _) in definitions.items()
        }
        replay = apply_root_file(replay, fluid_domain, frames, reference_frame, case_path)
    elif fluid_domain is not None:
        maps, record, frames, reference_frame = load_for_replay(
            fluid_domain, record, geometry.reference_source_nodes_m
        )
        replay = apply_fluid_domain(
            replay,
            maps,
            frames,
            reference_frame,
            **record["provenance"].get("refinement", {}),
            provenance={
                "file": str(Path(fluid_domain).resolve()),
                "file_sha256": file_sha256(fluid_domain),
                "fitted": record["provenance"],
            },
        )
    if orifice:
        replay = refine_rim_only_ports(replay)
    return with_validation(replay) if validate else replay


def with_metadata(replay, *, provenance, motion_mode=None):
    """The same validated arrays under new provenance or motion law, without copying them."""
    if motion_mode not in (None, "hermite", "linear"):
        raise ValueError("motion_mode must be 'hermite' or 'linear'")
    result = copy.copy(replay)
    object.__setattr__(
        result,
        "provenance",
        json.loads(json.dumps(dict(provenance), sort_keys=True, allow_nan=False)),
    )
    if motion_mode is not None:
        object.__setattr__(result, "motion_mode", motion_mode)
    return result


def with_validation(replay):
    """Run the source geometry audit and record it in the provenance; refuses a failed audit."""
    report = replay.validation_report()
    return with_metadata(
        replay,
        provenance={
            **replay.provenance,
            "validation": {key: value for key, value in report.items() if key != "samples"},
        },
    )


# lattice spacing of rim-only ports: the median rim edge clipped to 2.0-2.5 mm (denser ports
# overconstrain the boundary solve at 1.5 mm voxels)
PORT_SPACING_M = (2.0e-3, 2.5e-3)
# A measured outlet (native coupled aortic root, native pulmonary trunk) keeps the volume its
# native cap encloses: a lattice cap may change it by at most a tenth of the lumen tolerance.
OUTLET_CAP_VOLUME_BUDGET_M3 = LUMEN_VOLUME_TOLERANCE_M3 / 10


def _polygon_mean_value_weights(polygon, points):
    """2D mean-value coordinates (Floater 2003) of ``points`` w.r.t. a simple polygon."""
    d = polygon[None, :, :] - points[:, None, :]  # (P, M, 2)
    r = np.linalg.norm(d, axis=2)
    nxt = np.roll(d, -1, axis=1)
    cross = d[..., 0] * nxt[..., 1] - d[..., 1] * nxt[..., 0]
    dot = (d * nxt).sum(2)
    alpha = np.arctan2(cross, dot)  # signed angle from v_i to v_{i+1}
    half = np.tan(alpha / 2)
    w = (np.roll(half, 1, axis=1) + half) / r
    return w / w.sum(1, keepdims=True)


def _inside_polygon(polygon, points):
    x, y = points[:, 0][:, None], points[:, 1][:, None]
    x0, y0 = polygon[:, 0][None], polygon[:, 1][None]
    x1, y1 = np.roll(polygon[:, 0], -1)[None], np.roll(polygon[:, 1], -1)[None]
    crosses = ((y0 > y) != (y1 > y)) & (x < (x1 - x0) * (y - y0) / (y1 - y0 + 1e-300) + x0)
    return crosses.sum(1) % 2 == 1


def _segment_distance(polygon, points):
    a, b = polygon[None], np.roll(polygon, -1, axis=0)[None]
    ab = b - a
    t = (((points[:, None] - a) * ab).sum(2) / (ab * ab).sum(2)).clip(0, 1)
    return np.linalg.norm(points[:, None] - (a + t[..., None] * ab), axis=2).min(1)


def _delaunay_with_rim(polygon, interior):
    """Delaunay triangulation of the rim polygon and the interior points, with the interior
    points near a rim edge (its diametral circle, grown for an edge that is still missing)
    removed until every rim edge is present. ``(points, simplices inside)`` or ``None``."""
    from scipy.spatial import Delaunay, QhullError

    m = len(polygon)
    a, b = polygon, np.roll(polygon, -1, axis=0)
    mid, half = (a + b) / 2, np.linalg.norm(b - a, axis=1) / 2
    grow = np.full(m, 1.05)
    for _ in range(24):
        near = np.linalg.norm(interior[:, None] - mid[None], axis=2) < (grow * half)[None]
        interior = interior[~near.any(1)]
        if not len(interior):
            return None
        points = np.concatenate((polygon, interior))
        try:
            simplices = Delaunay(points).simplices
        except QhullError:
            return None
        simplices = simplices[_inside_polygon(polygon, points[simplices].mean(1))]
        present = {
            (min(u, v), max(u, v))
            for s in simplices
            for u, v in ((s[0], s[1]), (s[1], s[2]), (s[2], s[0]))
        }
        missing = [i for i in range(m) if (min(i, (i + 1) % m), max(i, (i + 1) % m)) not in present]
        if not missing:
            return points, simplices
        grow[missing] *= 1.25
    return None


def _crosses(points, first, second):
    """Whether the segments ``first`` and ``second`` (vertex pairs) cross properly."""

    def side(p, q, r):
        return np.sign((q[0] - p[0]) * (r[1] - p[1]) - (q[1] - p[1]) * (r[0] - p[0]))

    (a, b), (c, d) = first, second
    if len({a, b, c, d}) < 4:
        return False
    pa, pb, pc, pd = points[a], points[b], points[c], points[d]
    return side(pa, pb, pc) * side(pa, pb, pd) < 0 and side(pc, pd, pa) * side(pc, pd, pb) < 0


def _delaunay_with_recovered_rim(polygon, interior):
    """Delaunay triangulation of the rim polygon and all lattice points in which each rim
    edge that a vertex of the rim itself breaks (a sharp turn of the rim puts a vertex inside
    the diametral circle of its neighbor edge) is restored by flipping the edges that cross
    it. ``(points, simplices inside)`` or ``None``."""
    from scipy.spatial import Delaunay, QhullError

    m = len(polygon)
    if not len(interior):
        return None
    points = np.concatenate((polygon, interior))
    try:
        triangles = [tuple(int(v) for v in s) for s in Delaunay(points).simplices]
    except QhullError:
        return None

    def edge_triangles():
        found = {}
        for t, triangle in enumerate(triangles):
            for u, v in ((0, 1), (1, 2), (2, 0)):
                found.setdefault(tuple(sorted((triangle[u], triangle[v]))), []).append(t)
        return found

    for i in range(m):
        constraint = (i, (i + 1) % m)
        for _ in range(8 * len(triangles)):
            edges = edge_triangles()
            if tuple(sorted(constraint)) in edges:
                break
            for edge, owners in edges.items():
                if not _crosses(points, constraint, edge):
                    continue
                if len(owners) != 2:
                    return None
                opposite = [next(v for v in triangles[t] if v not in edge) for t in owners]
                if not _crosses(points, edge, tuple(opposite)):
                    continue  # the quadrilateral is not convex: flip another edge first
                for t in sorted(owners, reverse=True):
                    triangles.pop(t)
                triangles.extend(((*opposite, edge[0]), (*opposite, edge[1])))
                break
            else:
                return None
        else:
            return None
    simplices = np.array(triangles)
    inside = _inside_polygon(polygon, points[simplices].mean(1))
    return points, simplices[inside]


def _flip_chords(points, simplices, avoid):
    """Replace each edge of ``avoid`` (vertex pairs) by the other diagonal of its two
    triangles; ``None`` when an edge lies on the boundary, its quadrilateral is not convex or
    the other diagonal is itself avoided or already present."""
    triangles = [tuple(int(v) for v in s) for s in simplices]
    for pair in sorted(tuple(sorted(edge)) for edge in avoid):
        owners = [t for t, tri in enumerate(triangles) if set(pair) <= set(tri)]
        if not owners:
            continue
        if len(owners) != 2:
            return None
        opposite = tuple(next(v for v in triangles[t] if v not in pair) for t in owners)
        other = tuple(sorted(opposite))
        present = {
            tuple(sorted((tri[u], tri[v])))
            for tri in triangles
            for u, v in ((0, 1), (1, 2), (2, 0))
        }
        if other in avoid or other in present or not _crosses(points, pair, opposite):
            return None
        for t in sorted(owners, reverse=True):
            triangles.pop(t)
        triangles.extend(((*opposite, pair[0]), (*opposite, pair[1])))
    return np.array(triangles)


def _lattice_layout(reference, cap, rim, avoid=frozenset()):
    """Triangular lattice inside the rim projected on its plane: the Delaunay disk
    triangulation (rim vertices first, then the interior points) with the cap's rim and
    orientation, the projected rim polygon, the interior points in the plane and the spacing,
    or ``None`` when it fails. ``avoid`` is a set of pairs of rim nodes (global ids) that no
    diagonal of the triangulation may join; each such diagonal is flipped."""
    x = reference[rim]
    centre = x.mean(0)
    corner = reference[cap]
    normal = np.cross(corner[:, 1] - corner[:, 0], corner[:, 2] - corner[:, 0]).sum(0)
    normal /= np.linalg.norm(normal)
    e1 = np.linalg.svd(x - centre, full_matrices=False)[2][0]
    e1 = e1 - (e1 @ normal) * normal
    e1 /= np.linalg.norm(e1)
    e2 = np.cross(normal, e1)
    polygon = np.stack(((x - centre) @ e1, (x - centre) @ e2), 1)
    edges = np.linalg.norm(np.roll(polygon, -1, axis=0) - polygon, axis=1)
    spacing = float(np.clip(np.median(edges), *PORT_SPACING_M))
    lo, hi = polygon.min(0) - spacing, polygon.max(0) + spacing
    rows = np.arange(lo[1], hi[1], spacing * np.sqrt(3) / 2)
    columns = np.arange(lo[0], hi[0], spacing)
    lattice = np.concatenate(
        [
            np.stack((columns + (k % 2) * spacing / 2, np.full(len(columns), y)), 1)
            for k, y in enumerate(rows)
        ]
    )
    keep = _inside_polygon(polygon, lattice) & (_segment_distance(polygon, lattice) > 0.6 * spacing)
    interior = lattice[keep]
    lattice_candidates = interior
    if not len(interior):
        # A cap narrower than the lattice spacing (a 6-8 gon of about 1 mm radius): one virtual
        # node at the vertex mean, the same Delaunay and mean-value construction as any lattice
        # (a rim that is not star-shaped about it fails the checks below, as before).
        interior = polygon.mean(0)[None]
    m = len(rim)
    built = _delaunay_with_rim(polygon, interior)
    if built is None:
        built = _delaunay_with_recovered_rim(polygon, lattice_candidates)
    if built is None:
        return None
    points, simplices = built
    interior = points[m:]
    if avoid:
        position = {int(node): i for i, node in enumerate(rim)}
        local = {tuple(sorted((position[int(u)], position[int(v)]))) for u, v in avoid}
        simplices = _flip_chords(points, simplices, local)
        if simplices is None:
            return None
    ab = points[simplices[:, 1]] - points[simplices[:, 0]]
    ac = points[simplices[:, 2]] - points[simplices[:, 0]]
    area = ab[:, 0] * ac[:, 1] - ab[:, 1] * ac[:, 0]
    simplices = np.where((area < 0)[:, None], simplices[:, [1, 0, 2]], simplices)
    try:
        boundary = _rim(simplices)
    except ValueError:
        return None
    if len(boundary) != m or set(boundary.tolist()) != set(range(m)):
        return None
    # The cap rim runs as the cap is oriented; keep that orientation.
    position = {int(v): i for i, v in enumerate(boundary)}
    if position[1] != (position[0] + 1) % m:
        simplices = simplices[:, [1, 0, 2]]
    return simplices, polygon, interior, spacing


def _lattice_cap(reference, cap, rim, avoid=frozenset()):
    """Interior lattice points (as mean-value weights of the rim) and a Delaunay disk
    triangulation with the cap's rim and orientation, or ``None`` when it fails. ``avoid``:
    see :func:`_lattice_layout`."""
    layout = _lattice_layout(reference, cap, rim, avoid)
    if layout is None:
        return None
    simplices, polygon, interior, spacing = layout
    weights = _polygon_mean_value_weights(polygon, interior)
    if np.abs(weights @ polygon - interior).max() > 1e-9:
        return None
    return simplices, weights, spacing


def _subdivide_native_cap(cap, rim):
    """Add a connected interior without changing any native facet or rim segment."""
    rim_index = {int(node): i for i, node in enumerate(rim)}
    local = np.array([[rim_index[int(node)] for node in face] for face in cap])
    directed = {(int(a), int(b)) for face in local for a, b in pairwise([*face, face[0]])}
    if len(directed) != 3 * len(cap):
        raise ValueError("Native port facets are not coherently oriented")

    weights, triangles = [], []

    def add_node(parents):
        weight = np.zeros(len(rim))
        weight[list(parents)] = 1 / len(parents)
        node = len(rim) + len(weights)
        weights.append(weight)
        return node

    midpoints = {
        (a, b): add_node((a, b)) for a, b in sorted(directed) if a < b and (b, a) in directed
    }
    for face in local:
        center = add_node(tuple(face))
        perimeter = []
        for a, b in pairwise([*face, face[0]]):
            perimeter.append(a)
            midpoint = midpoints.get((min(a, b), max(a, b)))
            if midpoint is not None:
                perimeter.append(midpoint)
        triangles.extend((a, b, center) for a, b in pairwise([*perimeter, perimeter[0]]))
    return np.asarray(triangles), np.asarray(weights)


def _virtual_motion(replay, rim, weights, offsets=None):
    """Positions and velocities per source frame of the virtual nodes of a cap: the fixed rim
    combination, plus the per-frame offsets of a volume-matched cap and their derivative."""
    positions = np.matmul(weights, replay.source_positions_m[:, rim])
    velocities = np.matmul(weights, replay.source_velocities_m_s[:, rim])
    if offsets is not None:
        positions = positions + offsets
        velocities = velocities + np.gradient(offsets, replay.times_s, axis=0)
    return positions, velocities


def _signed_volume(points, triangles):
    center, vector, _ = _triangles(points, triangles)
    return float(np.einsum("ij,ij->", center, vector) / 3)


def _cap_volume_change_m3(replay, rim, cap, triangles, positions, velocities):
    """Largest change of the volume a cap encloses when the cap ``triangles`` (rim nodes
    first, then virtual nodes moving as ``positions``/``velocities``) replaces the native
    facets ``cap``, over every source frame and Hermite midpoint."""
    index = {int(node): i for i, node in enumerate(rim)}
    native = np.array([[index[int(node)] for node in face] for face in cap])
    both = SimpleNamespace(
        times_s=replay.times_s,
        motion_mode=replay.motion_mode,
        source_positions_m=np.concatenate((replay.source_positions_m[:, rim], positions), axis=1),
        source_velocities_m_s=np.concatenate(
            (replay.source_velocities_m_s[:, rim], velocities), axis=1
        ),
    )
    times = replay.times_s
    worst = 0.0
    for stamp in np.sort(np.r_[times, (times[:-1] + times[1:]) / 2]):
        nodes, _ = VorticalReplay.interpolate_source_motion(both, float(stamp))
        worst = max(
            worst,
            abs(_signed_volume(nodes, triangles) - _signed_volume(nodes[: len(rim)], native)),
        )
    return worst


def _matched_offsets(corners, native, triangles, weights, profile):
    """Offset of the virtual nodes along the cap normal that makes the cap enclose the volume
    of the native facets at these rim ``corners``: the nodes move by ``delta * profile``.
    Shifting nodes along one direction changes the enclosed volume linearly, so one probe
    gives ``delta``. ``None`` when the cap cannot change its volume."""
    points = np.concatenate((corners, weights @ corners))
    _, vector, _ = _triangles(points, triangles)
    normal = vector.sum(axis=0)
    normal /= np.linalg.norm(normal)
    probe = 1e-3
    shift = np.zeros_like(points)
    shift[len(corners) :] = probe * profile[:, None] * normal
    base = _signed_volume(points, triangles)
    slope = (_signed_volume(points + shift, triangles) - base) / probe
    if abs(slope) <= 1e-9 * np.linalg.norm(vector, axis=1).sum():
        return None
    delta = (_signed_volume(corners, native) - base) / slope
    return delta * profile[:, None] * normal


def _volume_matched_cap(replay, rim, cap, built):
    """The planar lattice ``built`` with per-frame normal offsets that keep the cap volume
    equal to that of the native facets (plain lattice triangle quality, native enclosed
    volume). The offset profile is the distance of a node to the nearest rim vertex at the
    reference, scaled to one: it vanishes at the rim and is smooth inside. Returns the
    per-frame and reference offsets, or ``None``."""
    triangles, weights, _ = built
    index = {int(node): i for i, node in enumerate(rim)}
    native = np.array([[index[int(node)] for node in face] for face in cap])
    reference = replay.reference_nodes_m[rim]
    inner = weights @ reference
    depth = np.linalg.norm(inner[:, None] - reference[None], axis=2).min(axis=1)
    profile = depth / depth.max()
    frames = [
        _matched_offsets(corners, native, triangles, weights, profile)
        for corners in replay.source_positions_m[:, rim]
    ]
    at_reference = _matched_offsets(reference, native, triangles, weights, profile)
    if at_reference is None or any(frame is None for frame in frames):
        return None
    return np.stack(frames), at_reference


def refine_rim_only_ports(replay):
    """Give external ports without interior vertices virtual interior nodes.

    A rim-only cap (orifice disk or tube outlet triangulated from its rim) has no zero-rim
    Poisson profile. Every port uses the planar lattice where constructible (nodes of
    near-equilateral triangles; a cap made of the native facets alone has slivers and
    10-30 mm edges, and its port flux error was 5-30 times larger). Fixed rim weights move
    the virtual nodes with the rim. The cap keeps its rim, group, region and orientation.

    A measured outlet (native coupled aortic root, native pulmonary trunk) must also keep the
    volume its native cap encloses, to ``OUTLET_CAP_VOLUME_BUDGET_M3`` over every source
    frame and Hermite midpoint. The order is: the plain lattice where that holds; else the
    same lattice with per-frame normal offsets that match the native volume
    (:func:`_volume_matched_cap`; the nodes then move by more than the rim combination); else
    a conforming subdivision of the native facets, which keeps the surface exactly. The
    subdivision is also the fallback for a lattice that cannot be built or reuses an edge of
    the wall or of another port. The summary records the method and the refusal.
    """
    faces = replay.boundary_triangles
    groups = replay.boundary_group_ids
    blocks, weights, summaries = [], [], {}
    extras = []  # (positions, velocities, reference) offsets of volume-matched caps, or None
    first = len(replay.source_node_ids)
    keep = np.ones(len(faces), bool)
    new_faces, new_groups, new_regions = [], [], []
    chambers = list(replay.original_chamber_triangles)
    provenance = replay.provenance
    disks = provenance.get("port_disk_faces", {})
    native_outlet = provenance.get("aortic_root", {}).get(
        "native_coupled_surface", False
    ) or provenance.get("pulmonary_trunk", {}).get("native_source_surface", False)
    used_cap_edges = set()
    for group in replay.external_group_ids:
        patch = groups == group
        cap = faces[patch]
        rim = _rim(cap)
        if len(np.setdiff1d(np.unique(cap), rim)):
            if str(group) not in disks:
                continue
            # A port made of an orifice disk and the ring around it: refine the disk only.
            disk_keys = set(_face_keys(np.asarray(disks[str(group)], dtype=np.int64)))
            patch &= np.array([key in disk_keys for key in _face_keys(faces)], bool)
            cap = faces[patch]
            rim = _rim(cap)
            if len(np.setdiff1d(np.unique(cap), rim)):
                raise ValueError(f"Port {group} disk patch is not rim-only")
        m = len(rim)
        region = np.unique(replay.boundary_region_ids[patch])
        if len(region) != 1:
            raise ValueError("A port cap must belong to one region")
        built = _lattice_cap(replay.reference_nodes_m, cap, rim)
        refinement = {}
        extra = None
        if built is None:
            refinement["refused"] = "lattice not constructible"
        else:
            edges = _edges(built[0])
            old_node_edges = rim[edges[(edges < m).all(axis=1)]]
            rim_edges = {tuple(sorted(edge)) for edge in pairwise([*rim, rim[0]])}
            interior_edges = {tuple(edge) for edge in np.sort(old_node_edges, axis=1)} - rim_edges
            retained_edges = {tuple(edge) for edge in np.sort(_edges(faces[~patch]), axis=1)}
            reused = interior_edges & (retained_edges | used_cap_edges)
            if reused:
                # A planar diagonal cannot reuse a retained wall or another port edge: build
                # the lattice again with that diagonal flipped.
                avoid = frozenset(reused)
                built = _lattice_cap(replay.reference_nodes_m, cap, rim, avoid)
                if built is None:
                    refinement["refused"] = "lattice reuses a wall or port edge"
                else:
                    edges = _edges(built[0])
                    old_node_edges = rim[edges[(edges < m).all(axis=1)]]
                    interior_edges = {tuple(e) for e in np.sort(old_node_edges, axis=1)} - rim_edges
                    refinement["flipped_reused_edges"] = len(reused)
                    if interior_edges & (retained_edges | used_cap_edges):
                        built = None
                        refinement["refused"] = "lattice reuses a wall or port edge"
        measured = group == 2 and native_outlet
        if built is not None and measured:
            positions, velocities = _virtual_motion(replay, rim, built[1])
            change = _cap_volume_change_m3(replay, rim, cap, built[0], positions, velocities)
            refinement["lattice_cap_volume_change_ml"] = change * 1e6
            if change > OUTLET_CAP_VOLUME_BUDGET_M3:
                matched = _volume_matched_cap(replay, rim, cap, built)
                if matched is not None:
                    positions, velocities = _virtual_motion(replay, rim, built[1], matched[0])
                    change = _cap_volume_change_m3(
                        replay, rim, cap, built[0], positions, velocities
                    )
                    refinement["matched_cap_volume_change_ml"] = change * 1e6
                if matched is None or change > OUTLET_CAP_VOLUME_BUDGET_M3:
                    refinement["refused"] = "lattice changes the measured outlet volume"
                    built = None
                else:
                    extra = (
                        matched[0],
                        np.gradient(matched[0], replay.times_s, axis=0),
                        matched[1],
                    )
                    refinement["offset_max_mm"] = float(np.abs(matched[0]).max() * 1e3)
        if built is None:
            local, w = _subdivide_native_cap(cap, rim)
            refinement["method"] = "native-facet-subdivision"
        else:
            used_cap_edges.update(interior_edges)
            local, w, spacing = built
            refinement["method"] = "volume-matched-lattice" if extra else "projected-lattice"
            refinement["lattice_spacing_mm"] = spacing * 1e3
        positions, velocities = _virtual_motion(replay, rim, w, None if extra is None else extra[0])
        refinement["cap_volume_change_ml"] = (
            _cap_volume_change_m3(replay, rim, cap, local, positions, velocities) * 1e6
        )
        if measured:
            refinement["cap_volume_budget_ml"] = OUTLET_CAP_VOLUME_BUDGET_M3 * 1e6
        offset = first + sum(len(b) for b in weights)
        index = np.r_[rim, offset + np.arange(len(w))]
        triangles = index[local]
        weights.append(w)
        blocks.append(rim)
        extras.append(extra)
        keep &= ~patch
        new_faces.append(triangles)
        new_groups.append(np.full(len(triangles), group))
        new_regions.append(np.full(len(triangles), int(region[0])))
        cap_keys = set(_face_keys(cap))
        for index, chamber in enumerate(chambers):
            inside = np.array([key in cap_keys for key in _face_keys(chamber)], bool)
            if inside.any():
                if inside.sum() != len(cap):
                    raise ValueError("A port cap is split between chamber sections")
                chambers[index] = np.concatenate((chamber[~inside], triangles))
        summaries[str(group)] = {
            "rim_vertices": m,
            "virtual_nodes": len(w),
            "triangles": len(triangles),
            **refinement,
        }
    if not summaries:
        return replay
    local_weights = []
    for rim, w in zip(blocks, weights, strict=True):
        dense = np.zeros((len(w), len(replay.source_node_ids)))
        dense[:, rim] = w
        local_weights.append(dense)
    w = np.concatenate(local_weights)
    count = len(w)
    frames = len(replay.times_s)
    offsets = np.zeros((frames, count, 3))
    offset_rates = np.zeros((frames, count, 3))
    offset_reference = np.zeros((count, 3))
    start = 0
    for dense, extra in zip(local_weights, extras, strict=True):
        if extra is not None:
            stop = start + len(dense)
            offsets[:, start:stop], offset_rates[:, start:stop] = extra[0], extra[1]
            offset_reference[start:stop] = extra[2]
        start += len(dense)
    added = sum(len(f) for f in new_faces)
    refined = replace(
        replay,
        source_node_ids=np.r_[
            replay.source_node_ids, int(replay.source_node_ids.max()) + 1 + np.arange(count)
        ],
        reference_nodes_m=np.concatenate(
            (replay.reference_nodes_m, w @ replay.reference_nodes_m + offset_reference)
        ),
        boundary_triangles=np.concatenate((faces[keep], *new_faces)),
        boundary_group_ids=np.concatenate((groups[keep], *new_groups)),
        boundary_region_ids=np.concatenate((replay.boundary_region_ids[keep], *new_regions)),
        boundary_source_triangle_ids=np.r_[
            replay.boundary_source_triangle_ids[keep], np.full(added, -1)
        ],
        boundary_source_tetrahedron_ids=np.r_[
            replay.boundary_source_tetrahedron_ids[keep], np.full(added, -1)
        ],
        original_chamber_triangles=tuple(chambers),
        source_positions_m=np.concatenate(
            (replay.source_positions_m, _rim_combination(w, replay.source_positions_m) + offsets),
            axis=1,
        ),
        source_velocities_m_s=np.concatenate(
            (
                replay.source_velocities_m_s,
                _rim_combination(w, replay.source_velocities_m_s) + offset_rates,
            ),
            axis=1,
        ),
        provenance={
            **replay.provenance,
            "rim_only_ports_refined": {
                "rule": (
                    "fixed rim weights: projected lattice (a measured outlet with per-frame "
                    "normal offsets that keep its native volume), native-facet subdivision "
                    "where the lattice is refused"
                ),
                "ports": summaries,
            },
        },
    )
    return refined


def _rim_combination(weights, frames):
    """``weights @ frames`` per frame, over the few nodes with a nonzero weight."""
    rim = np.flatnonzero(np.any(weights != 0, axis=0))
    return np.matmul(weights[:, rim], frames[:, rim])


def prepare_connected_cap_profile(replay):
    """Reference P1 zero-rim Poisson profiles on the external ports only."""
    from cardioforger.flow.vortical_boundary import RimCapProfile, _poisson_cap

    values = np.zeros(len(replay.source_node_ids))
    solution = np.zeros_like(values)
    summaries = {}
    for group in replay.external_group_ids:
        faces = replay.boundary_triangles[replay.boundary_group_ids == group]
        if not len(faces):
            raise ValueError("All exact external caps are required for profile preparation")
        ids, raw, normalized, summary = _poisson_cap(replay.reference_nodes_m, faces, _rim(faces))
        if np.any(values[ids] > 0):
            raise ValueError("External port profiles share positive interior nodes")
        solution[ids], values[ids] = raw, normalized
        summaries[str(group)] = summary
    return RimCapProfile(
        values,
        solution,
        replay.fingerprint(),
        {
            "identity": "connected-external-P1-surface-Poisson-zero-rim-profile-v1",
            "assumption": (
                "Poiseuille-like full external cap profile; not a resolved or validated valve jet"
            ),
            "equation": (
                "-Delta_surface w=1; exact rim w=0; normalize each reference nodal maximum to 1"
            ),
            "transport": "Reference nodal profile carried with exact C1 source motion",
            "external_port_group_ids": list(replay.external_group_ids),
            "ports": summaries,
            "internal_MV_profile": "None; paired MV caps are measurement sections only",
        },
    )


def save_connected_replay(path, replay):
    """Write a new pickle-free artifact; refuse to overwrite existing data."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    metadata = {
        "provenance": replay.provenance,
        "motion_mode": replay.motion_mode,
        "fingerprint": replay.fingerprint(),
        "content_fingerprint": replay.content_fingerprint(),
    }
    if replay.flow_mode != "interpolated":
        metadata["flow_mode"] = replay.flow_mode
    arrays = {name: getattr(replay, name) for name in _ARRAY_FIELDS}
    for name in ("original_mv_triangles", "original_chamber_triangles"):
        arrays.update({f"{name}_{i}": value for i, value in enumerate(getattr(replay, name))})
    with path.open("xb") as stream:
        np.savez_compressed(
            stream,
            **arrays,
            metadata=np.asarray(json.dumps(metadata, sort_keys=True, allow_nan=False)),
        )


def load_connected_replay(path):
    with np.load(path, allow_pickle=False) as data:
        metadata = json.loads(str(data["metadata"]))
        arrays = {name: data[name] for name in _ARRAY_FIELDS}
        for name in ("original_mv_triangles", "original_chamber_triangles"):
            arrays[name] = tuple(data[f"{name}_{i}"] for i in range(2))
        replay = ConnectedReplay(
            **arrays,
            provenance=metadata["provenance"],
            motion_mode=metadata["motion_mode"],
            flow_mode=metadata.get("flow_mode", "interpolated"),
        )
    if (
        replay.fingerprint() != metadata["fingerprint"]
        or replay.content_fingerprint() != metadata["content_fingerprint"]
    ):
        raise ValueError("Connected replay content does not match recorded fingerprints")
    return replay


CONNECTOR_ROUNDS = 24


def orifice_ring_connector(far_faces, far_owners, disk_mask, ring_material, reference):
    """Connector through a hollow AV ring: its tunnel, its orifice disk and a virtual section.

    ``far_faces`` are the ventricle's cavity faces (outward from the ventricle), the disk
    among them (``disk_mask``) closes the atrial end of the ring's tunnel; the tunnel is the
    ring-owned faces reached from the disk rim. Islands of other faces enclosed by the tunnel
    join it, and where its ventricular rim touches itself at a vertex the ventricle faces at
    that vertex join it too, until the rim is one simple loop. That rim is closed by a virtual
    section (no new nodes). Returns (tunnel mask, section outward from the reduced ventricle,
    connector faces outward from the connector).
    """
    from cardioforger.core.root_continuity import triangulate_loop
    from cardioforger.flow.coarse_flow_geometry import _components

    disk = far_faces[disk_mask]
    rim = set(np.unique(_rim(disk)).tolist())
    candidate = (far_owners == ring_material) & ~disk_mask
    tunnel = np.zeros(len(far_faces), bool)
    frontier = rim
    while True:
        grow = candidate & ~tunnel & np.isin(far_faces, list(frontier)).any(1)
        if not grow.any():
            break
        tunnel |= grow
        frontier = set(np.unique(far_faces[grow]).tolist())
    if not tunnel.any():
        raise ValueError("Ring tunnel has no faces at the orifice disk")
    for _ in range(CONNECTOR_ROUNDS):
        rest = np.flatnonzero(~tunnel & ~disk_mask)
        parts = _components(far_faces[rest]) if len(rest) else []
        for part in sorted(parts, key=len)[:-1]:
            tunnel[rest[part]] = True
        region = np.concatenate([far_faces[tunnel], disk])
        edges = _edges(region)
        keys = np.sort(edges, axis=1)
        _, inverse, counts = np.unique(keys, axis=0, return_inverse=True, return_counts=True)
        open_edges = edges[counts[inverse] == 1]
        starts, multiplicity = np.unique(open_edges[:, 0], return_counts=True)
        pinched = starts[multiplicity > 1]
        # notches: ventricle faces with two edges on the rim (the section would repeat them)
        rim_edges = {tuple(sorted(map(int, e))) for e in open_edges}
        rest = np.flatnonzero(~tunnel & ~disk_mask)
        on_rim = np.zeros(len(rest), int)
        for a, b in ((0, 1), (1, 2), (2, 0)):
            pairs = np.sort(far_faces[rest][:, [a, b]], axis=1)
            on_rim += np.array([tuple(map(int, e)) in rim_edges for e in pairs], dtype=bool)
        notches = rest[on_rim >= 2]
        if len(pinched) or len(notches):
            tunnel |= ~disk_mask & np.isin(far_faces, pinched).any(1)
            tunnel[notches] = True
            continue
        following = {int(a): int(b) for a, b in open_edges}
        loop, current = [], int(open_edges[0, 0])
        while current not in loop:
            loop.append(current)
            current = following[current]
        if len(loop) != len(open_edges):
            raise ValueError("Ring tunnel has more than one ventricular rim")
        # the rim must stay off the disk: where it runs over disk rim nodes, widen there
        touching = np.intersect1d(loop, list(rim))
        if len(touching):
            tunnel |= ~disk_mask & np.isin(far_faces, touching).any(1)
            continue
        # the region (outward from the connector) ends at its open edges; the section that
        # closes it runs the loop the other way and points out of the connector into the
        # rest of the ventricle; the reduced ventricle takes it reversed
        closing, _, _ = triangulate_loop(reference, np.asarray(loop[::-1]))
        break
    else:
        raise ValueError("Ring tunnel rim is pinched")
    # a section triangle that repeats a tunnel face (an ear of the rim) cancels it: that
    # face returns to the ventricle and the section omits it
    tunnel_ids = np.flatnonzero(tunnel)
    lookup = dict(zip(_face_keys(far_faces[tunnel_ids]), tunnel_ids.tolist(), strict=True))
    repeated = np.array([key in lookup for key in _face_keys(closing)], bool)
    for key in _face_keys(closing[repeated]):
        tunnel[lookup[key]] = False
    closing = closing[~repeated]
    region = np.concatenate([far_faces[tunnel], disk])
    return tunnel, closing[:, ::-1], np.concatenate([region, closing])


def _fill_lumen_holes(root, closing, reference, max_edges=8):
    """Triangles closing the small holes of a lumen between its closing surfaces.

    The lumen of a rim variant has slit mouths where split wall nodes meet it; blood stays out of a
    tissue slit. Each loop of open edges of ``root`` plus ``closing`` is triangulated with the
    largest smallest triangle, wound against its neighbors. Without holes: no triangles.
    """
    faces = np.concatenate((root, closing))
    edges = np.concatenate((faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]))
    _, inverse, counts = np.unique(
        np.sort(edges, 1), axis=0, return_inverse=True, return_counts=True
    )
    following = {}
    for a, b in edges[counts[inverse] == 1].tolist():
        following.setdefault(b, []).append(a)
    loops, path = [], []  # holes may touch at a node: a revisited node closes one simple loop
    while following or path:
        if not path:
            path = [next(iter(following))]
        nxt = following[path[-1]].pop()
        if not following[path[-1]]:
            del following[path[-1]]
        if nxt in path:
            at = path.index(nxt)
            loops.append(path[at:])
            path = path[: at + 1]
            if len(path) == 1 and path[0] not in following:
                path = []
        else:
            path.append(nxt)
    filled = []
    for loop in loops:
        if len(loop) > max_edges:
            raise ValueError(f"Lumen hole of {len(loop)} edges is too large to close")
        points = reference[loop]

        def area(i, j, k, points=points):
            return np.linalg.norm(np.cross(points[j] - points[i], points[k] - points[i])) / 2

        best = {}
        for gap in range(2, len(loop)):
            for i in range(len(loop) - gap):
                j = i + gap
                best[i, j] = max(
                    (
                        min(
                            best[i, k][0] if k - i > 1 else np.inf,
                            best[k, j][0] if j - k > 1 else np.inf,
                            area(i, k, j),
                        ),
                        k,
                    )
                    for k in range(i + 1, j)
                )
        stack = [(0, len(loop) - 1)]
        while stack:
            i, j = stack.pop()
            if j - i > 1:
                k = best[i, j][1]
                filled.append([loop[i], loop[k], loop[j]])
                stack += [(i, k), (k, j)]
    return np.asarray(filled, np.int64).reshape(-1, 3)


def _main_lumen(root, closing, reference):
    """The root lumen's main component for the fluid boundary.

    Surface 175 may carry a few tiny closed pockets: tetrahedra standing on the aortic disk
    that touch the main lumen only at an edge or a vertex. The replay's blood boundary is
    the main component of lumen, port and aortic disk (edge-connected); a pocket's lumen
    faces are dropped and its disk face stays a wall of the LV, so the pocket tetrahedron
    stays outside the blood. Returns (main lumen faces, main mask over ``closing``, report).
    """
    faces = np.concatenate([root, closing])
    edges = np.sort(_edges(faces), axis=1)
    face_ids = np.tile(np.arange(len(faces)), 3)
    _, inverse, counts = np.unique(edges, axis=0, return_inverse=True, return_counts=True)
    order = np.argsort(inverse, kind="stable")
    offsets = np.r_[0, np.cumsum(counts)]
    left, right = [], []
    for start, end in pairwise(offsets):
        ids = face_ids[order[start:end]]
        if len(ids) == 2:
            left.extend((int(ids[0]), int(ids[1])))
            right.extend((int(ids[1]), int(ids[0])))
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components

    graph = coo_matrix((np.ones(len(left)), (left, right)), shape=(len(faces),) * 2)
    _, labels = connected_components(graph, directed=False)
    main = labels == np.bincount(labels[len(root) :]).argmax()
    dropped = faces[~main]
    corners = reference[dropped]
    volume = np.einsum("ni,ni->n", corners[:, 0], np.cross(corners[:, 1], corners[:, 2])).sum()
    report = {
        "pocket_faces_excluded": int((~main).sum()),
        "pocket_components_excluded": len(np.unique(labels[~main])),
        "pocket_signed_volume_ml": float(volume / 6 * 1e6),
    }
    return root[main[: len(root)]], main[len(root) :], report


ROOT_LUMEN_TARGET_AREA_M2 = 3.0e-6  # the median facet of the LV/LA walls (2.9 mm2)


def coarsen_root_lumen(
    root, reference, target_area_m2=ROOT_LUMEN_TARGET_AREA_M2, free_rim=(), rim_edge_m=None
):
    """Fluid-boundary copy of the root lumen with fewer, larger facets on existing nodes.

    The meshed root wall (surface 175) has facets of about 0.7 mm2 against about 3 mm2 on the LV/LA
    walls, i.e. up to 11 facets (33 wall markers) per 1.5 mm voxel; the boundary solve then needs
    2-3x the iterations of a coarser root wall. Greedy half-edge collapses (shortest edge first)
    remove interior vertices onto a neighboring vertex, so the result is a subset of the mesh nodes
    and every retained vertex moves exactly with the mechanics. A collapse is refused when it
    touches the rim (port, aortic disk), breaks the link condition, turns a facet by more than 30
    deg or leaves an angle below 15 deg. Rim vertices in ``free_rim`` (the outlet port ring, whose
    cap is rebuilt from its rim) may collapse along the rim onto a rim neighbor while the rim edge
    stays below ``rim_edge_m``. The mechanics mesh is untouched; only the replay's fluid surface is
    coarser.
    """
    faces = [tuple(int(v) for v in f) for f in np.asarray(root)]
    x = reference
    area0 = 0.5 * np.linalg.norm(
        np.cross(x[root[:, 1]] - x[root[:, 0]], x[root[:, 2]] - x[root[:, 0]]), axis=1
    )
    report = {"facets_before": len(root), "median_area_mm2_before": float(np.median(area0) * 1e6)}
    target = round(area0.sum() / target_area_m2)
    if target >= 0.9 * len(root):
        return root, {**report, "applied": False}
    free = set(int(v) for v in free_rim)
    rim = set(np.unique(_boundary_edges(np.asarray(root))).tolist()) - free
    rim_edges = {tuple(e) for e in _boundary_edges(np.asarray(root)).tolist()}
    alive = dict(enumerate(faces))
    star = {}
    for i, f in alive.items():
        for v in f:
            star.setdefault(v, set()).add(i)

    def normal(f):
        n = np.cross(x[f[1]] - x[f[0]], x[f[2]] - x[f[0]])
        return n, np.linalg.norm(n)

    def min_angle(f):
        a, b, c = x[f[0]], x[f[1]], x[f[2]]
        out = []
        for p, q, r in ((a, b, c), (b, c, a), (c, a, b)):
            u, w = q - p, r - p
            out.append(np.arccos(np.clip(u @ w / np.linalg.norm(u) / np.linalg.norm(w), -1, 1)))
        return np.degrees(min(out))

    def neighbours(v):
        return {w for i in star[v] for w in alive[i] if w != v}

    count = len(alive)
    for _ in range(40):
        if count <= target:
            break
        edges = {tuple(sorted((f[k], f[(k + 1) % 3]))) for f in alive.values() for k in range(3)}
        order = sorted(edges, key=lambda e: np.linalg.norm(x[e[0]] - x[e[1]]))
        changed = False
        for a, b in order:
            if count <= target:
                break
            for u, v in ((a, b), (b, a)):
                if u in rim or u not in star or v not in star or v not in neighbours(u):
                    continue
                shared = neighbours(u) & neighbours(v)
                if u in free:
                    # along the free rim only, keeping the rim a short-edged loop
                    if (min(u, v), max(u, v)) not in rim_edges or len(shared) != 1:
                        continue
                    others = [w for w in neighbours(u) if (min(u, w), max(u, w)) in rim_edges]
                    far = [w for w in others if w != v]
                    if len(far) != 1 or np.linalg.norm(x[far[0]] - x[v]) > rim_edge_m:
                        continue
                elif len(shared) != 2:
                    continue  # link condition for an interior edge
                gone = [i for i in star[u] if v in alive[i]]
                moved = [i for i in star[u] if v not in alive[i]]
                ok = True
                for i in moved:
                    old = alive[i]
                    new = tuple(v if w == u else w for w in old)
                    n0, l0 = normal(old)
                    n1, l1 = normal(new)
                    if l1 <= 0 or n0 @ n1 / (l0 * l1) < np.cos(np.radians(30)):
                        ok = False
                        break
                    if min_angle(new) < 15:
                        ok = False
                        break
                if not ok:
                    continue
                for i in gone:
                    for w in alive[i]:
                        star[w].discard(i)
                    del alive[i]
                for i in moved:
                    new = tuple(v if w == u else w for w in alive[i])
                    alive[i] = new
                    star[v].add(i)
                del star[u]
                if u in free:
                    w = far[0]
                    rim_edges.discard((min(u, v), max(u, v)))
                    rim_edges.discard((min(u, w), max(u, w)))
                    rim_edges.add((min(v, w), max(v, w)))
                count -= len(gone)
                changed = True
                break
        if not changed:
            break
    out = np.asarray(list(alive.values()), dtype=np.int64)
    rim_after = set(map(tuple, _boundary_edges(out).tolist()))
    fixed = {e for e in map(tuple, _boundary_edges(np.asarray(root)).tolist()) if set(e) <= rim}
    if not fixed <= rim_after or rim_after != rim_edges:
        raise ValueError("Root-lumen coarsening changed its fixed rim")
    a = 0.5 * np.linalg.norm(
        np.cross(x[out[:, 1]] - x[out[:, 0]], x[out[:, 2]] - x[out[:, 0]]), axis=1
    )
    return out, {
        **report,
        "applied": True,
        "rule": "greedy half-edge collapse onto mesh nodes; rim fixed; link condition; "
        "facet turn <= 30 deg; angles >= 15 deg",
        "target_area_mm2": target_area_m2 * 1e6,
        "facets_after": len(out),
        "median_area_mm2_after": float(np.median(a) * 1e6),
        "minimum_area_mm2_after": float(a.min() * 1e6),
    }


def _rim_fan(surface, ring_nodes):
    """Fan cap closing ``surface`` along its boundary loop through ``ring_nodes``."""
    ring = set(int(v) for v in ring_nodes)
    edges = np.concatenate((surface[:, [0, 1]], surface[:, [1, 2]], surface[:, [2, 0]]))
    key, counts = np.unique(np.sort(edges, axis=1), axis=0, return_counts=True)
    boundary = {tuple(e) for e in key[counts == 1].tolist()}
    nxt = {  # the cap runs against the surface
        b: a
        for a, b in edges.tolist()
        if (min(a, b), max(a, b)) in boundary and a in ring and b in ring
    }
    start = min(nxt)
    loop = [start]
    while nxt[loop[-1]] != start:
        loop.append(nxt[loop[-1]])
    loop = np.asarray(loop)
    return np.stack((np.full(len(loop) - 2, loop[0]), loop[1:-1], loop[2:]), 1)


def _boundary_edges(faces):
    edges = np.concatenate((faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]))
    key, counts = np.unique(np.sort(edges, axis=1), axis=0, return_counts=True)
    return key[counts == 1]


def _native_coupled_root(wall, outlet, inlet, disk, ostia):
    """Retain the recorded compliant lumen's wall, outlet and any explicit ostial disks."""
    if sorted(_face_keys(disk)) != sorted(_face_keys(inlet)):
        raise ValueError("Native aortic inlet and replay orifice disk do not match")
    wall = np.concatenate((wall, ostia))
    validate_closed_genus_zero(np.concatenate((wall, outlet, disk[:, ::-1])))
    return wall, outlet


def _orifice_left_parts(
    geometry,
    reference,
    cells,
    tags,
    native_surface,
    surface_ids,
    include_root,
    *,
    coupled_lumen=False,
):
    """Connected left-heart parts for hollow annuli with orifice disks."""
    fluid = geometry.source_node_ids[geometry.triangles]
    groups0, chambers, owners = (
        geometry.boundary_group_ids,
        geometry.chamber_ids,
        geometry.owner_material_ids,
    )
    lv = chambers == 0
    tunnel_lv, section, block = orifice_ring_connector(
        fluid[lv], owners[lv], groups0[lv] == 1, 37, reference
    )
    tunnel = np.zeros(len(fluid), bool)
    tunnel[np.flatnonzero(lv)[tunnel_lv]] = True
    caps = (section, fluid[groups0 == 3])
    keep = ~np.isin(groups0, (1, 3))
    faces_global = fluid[keep]
    groups = groups0[keep]
    regions = np.where(tunnel[keep], 2, chambers[keep])
    source_triangles = geometry.source_triangle_ids[keep]
    source_owners = np.full(keep.sum(), -1)
    lv_faces = np.concatenate([fluid[lv & ~tunnel & (groups0 != 1)], section])
    root, root_metadata = np.zeros((0, 3), np.int64), {"included": False}
    side = fluid[tunnel]
    if include_root:
        root = native_surface[surface_ids == 175]
        port = native_surface[surface_ids == 176]
        if not len(root) or not len(port):
            raise ValueError("Root continuity replay requires the root lumen (175) and port (176)")
        disk = fluid[groups0 == 2]
        if coupled_lumen:
            root, port = _native_coupled_root(
                root,
                port,
                native_surface[surface_ids == 173],
                disk,
                native_surface[surface_ids == 188],
            )
            disk_main = disk
            root_details = {
                "native_coupled_surface": True,
                "lumen_hole_triangles_filled": 0,
                "lumen_coarsening": {"applied": False, "facets_before": len(root)},
            }
        else:
            holes = _fill_lumen_holes(root, np.concatenate((port, disk[:, ::-1])), reference)
            root = np.concatenate((root, holes))
            root, closing_main, pockets = _main_lumen(
                root, np.concatenate((port, disk[:, ::-1])), reference
            )
            port_ring, n_port = np.unique(port), len(port)
            ring_edges = np.linalg.norm(reference[port[:, 0]] - reference[port[:, 1]], axis=1)
            root, coarsening = coarsen_root_lumen(
                root,
                reference,
                free_rim=np.intersect1d(np.unique(root), port_ring),
                rim_edge_m=max(float(np.median(ring_edges)), 2.0e-3),
            )
            port = _rim_fan(root, port_ring)
            coarsening["port_rim_vertices"] = len(np.unique(port))
            if not closing_main[:n_port].all():
                raise ValueError("The outlet port is not on the main root lumen")
            disk_main = disk[closing_main[n_port:]]
            pocket_keys = set(_face_keys(disk[~closing_main[n_port:]]))
            pocket = np.array([key in pocket_keys for key in _face_keys(faces_global)], bool)
            groups = np.where(pocket, 0, groups)
            root_details = {
                "lumen_hole_triangles_filled": len(holes),
                "lumen_pockets_excluded": pockets,
                "lumen_coarsening": coarsening,
            }
        retain = groups != 2
        faces_global = np.concatenate((faces_global[retain], root, port))
        groups = np.r_[groups[retain], np.zeros(len(root), int), np.full(len(port), 2)]
        regions = np.r_[regions[retain], np.zeros(len(root) + len(port), int)]
        source_triangles = np.r_[source_triangles[retain], np.full(len(root) + len(port), -1)]
        source_owners = np.r_[source_owners[retain], np.full(len(root) + len(port), -1)]
        aortic_keys = set(_face_keys(disk_main))
        not_aortic = np.array([key not in aortic_keys for key in _face_keys(lv_faces)])
        lv_faces = np.concatenate((lv_faces[not_aortic], root, port))
        validate_closed_genus_zero(lv_faces)
        # closed root volume for the storage audit: lumen, port and the aortic disk
        root = np.concatenate((root, port, disk_main[:, ::-1]))
        root_metadata = {
            "included": True,
            "geometry": "Root-wall lumen (surface 175) and ascending outlet port (176)",
            "distal_port": "Group2 is the ascending outlet port (surface 176)",
            "proximal_AV_section": "Aortic orifice disk removed from the external boundary",
            "LV_control_volume": "LV plus the aortic root and ascending lumen",
            "leaflet_obstacles": False,
            "lumen_assumption": "Blood lumen of the root wall (material 40), measured by the mesh",
            **root_details,
        }
    return (
        faces_global,
        groups,
        regions,
        source_triangles,
        source_owners,
        lv_faces,
        caps,
        block,
        side,
        root,
        root_metadata,
    )
