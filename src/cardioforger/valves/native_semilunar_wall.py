"""Shared exact native semilunar geometry/P1 checks; side policies stay explicit."""

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from cardioforger.flow.connected_flow_geometry import validate_closed_genus_zero

_BARY_ATOL = 1e-10
_POSITION_ATOL_M = 1e-10


@dataclass(frozen=True)
class NativeSemilunarContract:
    name: str
    hinge_policy: str
    wall_policy: str
    provenance_key: str
    chamber_surface: int
    lateral_surface: int
    external_valve_surface: int
    external_valve_name: str
    distal_surface: int
    cap_labels: tuple[tuple[str, str], ...]
    runtime_scope: str = "case-reference-held-component-only"


def face_keys(faces):
    return [tuple(row) for row in np.sort(faces, axis=1)]


def signed_volume(x, tri):
    p = x[tri] - x.mean(axis=0)
    return float(np.einsum("ij,ij->i", p[:, 0], np.cross(p[:, 1], p[:, 2])).sum() / 6)


def frame_arrays(arrays, contract):
    centre, basis = np.asarray(arrays["frame_centre_m"]), np.asarray(arrays["frame_basis"])
    if (
        centre.shape != (3,)
        or basis.shape != (3, 3)
        or not np.isfinite(centre).all()
        or not np.isfinite(basis).all()
        or not np.allclose(basis.T @ basis, np.eye(3), rtol=0, atol=1e-12)
        or not np.isclose(np.linalg.det(basis), 1, rtol=0, atol=1e-12)
    ):
        raise ValueError(f"Native {contract.name} frame must be finite and proper orthonormal")
    return centre, basis


def source_surface_arrays(case, contract):
    x, tri, ids = (np.asarray(case[k]) for k in ("initial_position", "triangles", "surface_ids"))
    if x.ndim != 2 or x.shape[1] != 3 or not len(x) or not np.isfinite(x).all():
        raise ValueError(f"Native {contract.name} case needs finite source positions")
    if (
        tri.ndim != 2
        or tri.shape[1] != 3
        or not len(tri)
        or tri.dtype.kind not in "iu"
        or tri.min() < 0
        or tri.max() >= len(x)
        or ids.shape != (len(tri),)
        or ids.dtype.kind not in "iu"
    ):
        raise ValueError(f"Native {contract.name} source surface identities are invalid")
    return x, tri, ids


def native_semilunar_wall_arrays(case, shell_arrays, *, case_identity, contract, boundary_builder):
    """Prepare a static inward native wall without changing any source geometry."""
    if not isinstance(case_identity, str) or not case_identity:
        raise ValueError(f"Native {contract.name} wall requires an explicit source case identity")
    x, _, _ = source_surface_arrays(case, contract)
    faces, groups, source_faces, support = boundary_builder(case)
    centre, basis = frame_arrays(shell_arrays, contract)
    nodes = np.unique(faces)
    lookup = np.full(len(x), -1, np.int64)
    lookup[nodes] = np.arange(len(nodes))
    tri = lookup[faces][:, ::-1].copy()
    world = x[nodes].copy()
    arrays = {
        "local_vertices_m": (world - centre) @ basis,
        "world_vertices_m": world,
        "case_reference_world_vertices_m": world.copy(),
        "boundary_triangles": tri,
        "physical_face_mask": groups == 0,
        "boundary_group_ids": groups,
        "boundary_source_triangle_ids": source_faces,
        "source_node_ids": nodes,
        "frame_centre_m": centre.copy(),
        "frame_basis": basis.copy(),
        "provenance_json": np.asarray(
            json.dumps(
                {
                    "policy": contract.wall_policy,
                    "case_identity": case_identity,
                    "source_node_count": len(x),
                    "source_triangle_count": len(case["triangles"]),
                    "source_pose": {"kind": "case_reference", "field": "initial_position"},
                    "runtime_scope": contract.runtime_scope,
                    "units": "metres; local shell frame; inward closed query boundary",
                    "physical_group": 0,
                    "nonphysical_cap_groups": dict(contract.cap_labels),
                    "support": support,
                    "root_cage_role": "registration scaffold only; not physical contact wall",
                    "closed_volume_ml": -signed_volume(world, tri) * 1e6,
                    "native_sealing_qualified": False,
                    "moving_supports_qualified": False,
                },
                sort_keys=True,
            )
        ),
    }
    validate_native_semilunar_wall(arrays, contract=contract, shell_arrays=shell_arrays)
    return arrays


def validate_native_semilunar_wall(arrays, *, contract, shell_arrays=None):
    """Validate portable source IDs, frame, inward topology and cap ownership."""
    centre, basis = frame_arrays(arrays, contract)
    x = np.asarray(arrays["local_vertices_m"])
    world = np.asarray(arrays["world_vertices_m"])
    reference = np.asarray(arrays["case_reference_world_vertices_m"])
    tri, nodes = np.asarray(arrays["boundary_triangles"]), np.asarray(arrays["source_node_ids"])
    groups = np.asarray(arrays["boundary_group_ids"])
    mask = np.asarray(arrays["physical_face_mask"])
    source_faces = np.asarray(arrays["boundary_source_triangle_ids"])
    metadata = json.loads(str(arrays["provenance_json"]))
    if (
        metadata.get("policy") != contract.wall_policy
        or not isinstance(metadata.get("case_identity"), str)
        or not metadata["case_identity"]
        or metadata.get("runtime_scope") != contract.runtime_scope
        or metadata.get("source_pose", {}).get("kind") != "case_reference"
        or metadata["source_pose"].get("field") != "initial_position"
    ):
        raise ValueError(
            f"Native {contract.name} wall needs an explicit case-reference static policy"
        )
    if (
        x.ndim != 2
        or x.shape[1] != 3
        or not len(x)
        or world.shape != x.shape
        or reference.shape != x.shape
        or not all(np.isfinite(v).all() for v in (x, world, reference))
        or not np.array_equal(world, reference)
        or not np.allclose(x, (world - centre) @ basis, rtol=0, atol=1e-14)
    ):
        raise ValueError(f"Native {contract.name} local/reference world coordinates differ")
    if (
        nodes.shape != (len(x),)
        or nodes.dtype.kind not in "iu"
        or nodes.min() < 0
        or len(np.unique(nodes)) != len(nodes)
        or type(metadata.get("source_node_count")) is not int
        or nodes.max() >= metadata["source_node_count"]
    ):
        raise ValueError(f"Native {contract.name} source node identities are invalid")
    if (
        tri.ndim != 2
        or tri.shape[1] != 3
        or not len(tri)
        or tri.dtype.kind not in "iu"
        or tri.min() < 0
        or tri.max() >= len(x)
        or groups.shape != (len(tri),)
        or groups.dtype.kind not in "iu"
        or set(groups.tolist()) != {0, 1, 2}
        or mask.shape != groups.shape
        or mask.dtype != bool
        or not np.array_equal(mask, groups == 0)
    ):
        raise ValueError(f"Native {contract.name} physical wall/cap ownership is invalid")
    if (
        source_faces.shape != (len(tri),)
        or source_faces.dtype.kind not in "iu"
        or source_faces.min() < 0
        or len(np.unique(source_faces)) != len(source_faces)
        or type(metadata.get("source_triangle_count")) is not int
        or source_faces.max() >= metadata["source_triangle_count"]
    ):
        raise ValueError(f"Native {contract.name} source triangle identities are invalid")
    validate_closed_genus_zero(tri)
    p = x[tri]
    if (
        np.any(np.linalg.norm(np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0]), axis=1) <= 0)
        or signed_volume(x, tri) >= 0
    ):
        raise ValueError(f"Native {contract.name} wall must be nondegenerate and inward")
    if shell_arrays is not None and any(
        not np.array_equal(arrays[k], shell_arrays[k]) for k in ("frame_centre_m", "frame_basis")
    ):
        raise ValueError(f"Native {contract.name} wall and shell frame identities differ")
    return metadata


def _barycentric(nodes, weights, shape, source_count, contract):
    if (
        nodes.shape != shape
        or nodes.dtype.kind not in "iu"
        or nodes.min(initial=0) < 0
        or nodes.max(initial=0) >= source_count
        or weights.shape[-1] != 3
        or not np.isfinite(weights).all()
        or np.any(weights < -_BARY_ATOL)
        or np.any(weights > 1 + _BARY_ATOL)
        or not np.allclose(weights.sum(-1), 1, rtol=0, atol=_BARY_ATOL)
    ):
        raise ValueError(
            f"Native {contract.name} P1 source nodes/normalized barycentric weights are invalid"
        )


def validate_native_semilunar_hinge(
    case, shell_arrays, *, case_identity, contract, boundary_builder, wall_arrays=None
):
    """Validate complete native hinge support; never infer older cage correspondence.

    All fixed vertices and fixed boundary edges must have positive P1 face
    support on the authoritative physical wall. Junctions compare GLOBAL source
    coefficients, so coincident reference positions cannot hide nonaffine gaps.
    """
    a = shell_arrays
    required = (
        contract.provenance_key,
        "frame_centre_m",
        "frame_basis",
        "reference_vertices_m",
        "start_vertices_m",
        "open_vertices_m",
        "triangles",
        "fixed_mask",
        "native_hinge_vertex_ids",
        "native_hinge_source_nodes",
        "native_hinge_barycentric",
        "native_hinge_reference_world_m",
        "native_hinge_segment_vertex_ids",
        "native_hinge_segment_source_nodes",
        "native_hinge_segment_barycentric_endpoints",
    )
    if missing := [name for name in required if name not in a]:
        raise ValueError(
            f"Native {contract.name} policy requires explicit source support fields: {missing}"
        )
    metadata = json.loads(str(a[contract.provenance_key]))
    centre, basis = frame_arrays(a, contract)
    if (
        not isinstance(case_identity, str)
        or not case_identity
        or metadata.get("case_identity") != case_identity
        or metadata.get("policy") != contract.hinge_policy
        or metadata.get("runtime_scope") != contract.runtime_scope
        or metadata.get("source_pose", {}).get("kind") != "case_reference"
        or metadata["source_pose"].get("field") != "initial_position"
        or not np.array_equal(metadata.get("frame_centre_m"), centre)
        or not np.array_equal(metadata.get("frame_basis"), basis)
    ):
        raise ValueError(f"Native {contract.name} hinge policy/source/frame identity differs")
    x, _, _ = source_surface_arrays(case, contract)
    faces, groups, source_faces, _ = boundary_builder(case)
    physical_keys = set(face_keys(faces[groups == 0]))
    if wall_arrays is None:
        raise ValueError(
            f"Native {contract.name} hinge policy requires its matching physical wall input"
        )
    wall_meta = validate_native_semilunar_wall(wall_arrays, contract=contract, shell_arrays=a)
    w = wall_arrays
    if (
        wall_meta["case_identity"] != case_identity
        or wall_meta["source_node_count"] != len(x)
        or not np.array_equal(w["world_vertices_m"], x[w["source_node_ids"]])
        or not np.array_equal(w["boundary_source_triangle_ids"], source_faces)
        or not np.array_equal(w["boundary_group_ids"], groups)
        or not np.array_equal(w["source_node_ids"][w["boundary_triangles"]], faces[:, ::-1])
    ):
        raise ValueError(f"Native {contract.name} wall does not match the exact source domain")
    reference, fixed, tri = (
        np.asarray(a[k]) for k in ("reference_vertices_m", "fixed_mask", "triangles")
    )
    ids = np.asarray(a["native_hinge_vertex_ids"])
    nodes, bary = (
        np.asarray(a["native_hinge_source_nodes"]),
        np.asarray(a["native_hinge_barycentric"]),
    )
    target = np.asarray(a["native_hinge_reference_world_m"])
    if (
        reference.ndim != 2
        or reference.shape[1] != 3
        or not np.isfinite(reference).all()
        or fixed.shape != (len(reference),)
        or fixed.dtype != bool
        or ids.ndim != 1
        or ids.dtype.kind not in "iu"
        or not len(ids)
        or len(np.unique(ids)) != len(ids)
        or not np.array_equal(np.sort(ids), np.flatnonzero(fixed))
        or bary.shape != (len(ids), 3)
        or tri.ndim != 2
        or tri.shape[1] != 3
        or not len(tri)
        or tri.dtype.kind not in "iu"
        or tri.min() < 0
        or tri.max() >= len(reference)
    ):
        raise ValueError(
            f"Native {contract.name} hinge IDs must cover every actual fixed shell vertex"
        )
    _barycentric(nodes, bary, (len(ids), 3), len(x), contract)
    if any(k not in physical_keys for k in face_keys(nodes)):
        raise ValueError(
            f"Native {contract.name} hinge support is outside the authoritative physical wall"
        )
    expected = np.einsum("hk,hkc->hc", bary, x[nodes])
    if target.shape != expected.shape or not np.allclose(
        target, expected, rtol=0, atol=_POSITION_ATOL_M
    ):
        raise ValueError(
            f"Native {contract.name} stored hinge targets differ from source P1 support"
        )
    for key in ("reference_vertices_m", "start_vertices_m", "open_vertices_m"):
        pose = np.asarray(a[key])
        if (
            pose.shape != reference.shape
            or not np.isfinite(pose).all()
            or not np.allclose(
                pose[ids] @ basis.T + centre, expected, rtol=0, atol=_POSITION_ATOL_M
            )
        ):
            raise ValueError(f"Native {contract.name} reference/start/open hinge support differs")
        corners = pose[tri]
        if np.any(
            np.linalg.norm(
                np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0]), axis=1
            )
            <= 0
        ):
            raise ValueError(f"Native {contract.name} shell has a degenerate pose triangle")
    if len(set(face_keys(tri))) != len(tri):
        raise ValueError(f"Native {contract.name} shell has duplicate triangles")
    directions = {}
    for left, right in np.concatenate([tri[:, q] for q in ((0, 1), (1, 2), (2, 0))]):
        directions.setdefault(tuple(sorted((left, right))), []).append((left, right))
    if any(len(row) > 2 or (len(row) == 2 and row[0] == row[1]) for row in directions.values()):
        raise ValueError(
            f"Native {contract.name} shell has reversed or nonmanifold triangle adjacency"
        )
    edges = np.sort(np.concatenate([tri[:, q] for q in ((0, 1), (1, 2), (2, 0))]), axis=1)
    edges, counts = np.unique(edges, axis=0, return_counts=True)
    boundary = edges[(counts == 1) & fixed[edges].all(1)]
    segments = np.asarray(a["native_hinge_segment_vertex_ids"])
    segment_nodes = np.asarray(a["native_hinge_segment_source_nodes"])
    endpoints = np.asarray(a["native_hinge_segment_barycentric_endpoints"])
    if (
        segments.ndim != 2
        or segments.shape[1] != 2
        or segments.dtype.kind not in "iu"
        or not len(segments)
        or len(set(face_keys(segments))) != len(segments)
        or set(face_keys(segments)) != set(face_keys(boundary))
        or endpoints.shape != (len(segments), 2, 3)
    ):
        raise ValueError(
            f"Native {contract.name} hinge segments must cover every fixed boundary edge"
        )
    _barycentric(segment_nodes, endpoints, (len(segments), 3), len(x), contract)
    if any(k not in physical_keys for k in face_keys(segment_nodes)):
        raise ValueError(f"Native {contract.name} hinge segment lacks one physical source face")
    coefficients = {
        int(i): dict(zip(n.tolist(), b.tolist(), strict=True))
        for i, n, b in zip(ids, nodes, bary, strict=True)
    }
    coefficient_error = 0.0
    for segment, source, endpoint in zip(segments, segment_nodes, endpoints, strict=True):
        for i, weights in zip(segment, endpoint, strict=True):
            given = dict(zip(source.tolist(), weights.tolist(), strict=True))
            old = coefficients[int(i)]
            error = max(abs(old.get(n, 0) - given.get(n, 0)) for n in old.keys() | given.keys())
            coefficient_error = max(coefficient_error, error)
            if error > _BARY_ATOL:
                raise ValueError(
                    f"Native {contract.name} P1 junction has incompatible global coefficients"
                )
    return {
        "policy": contract.hinge_policy,
        "case_identity": case_identity,
        "fixed_vertices": len(ids),
        "fixed_boundary_segments": len(segments),
        "complete_source_P1_support": True,
        "maximum_global_coefficient_residual": coefficient_error,
        "barycentric_numerical_atol": _BARY_ATOL,
        "body_quality_qualified": False,
        "scope": "Case-reference static geometry/support only; cage is registration scaffold",
        "native_sealing_qualified": False,
        "moving_supports_qualified": False,
    }


def save_native_semilunar_wall(path, arrays, *, contract):
    validate_native_semilunar_wall(arrays, contract=contract)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("xb") as stream:
        np.savez_compressed(stream, **arrays)


def load_native_semilunar_wall(path, *, contract):
    with np.load(path, allow_pickle=False) as saved:
        arrays = dict(saved)
    validate_native_semilunar_wall(arrays, contract=contract)
    return arrays


def native_semilunar_boundary(case, *, contract, cuff_support):
    """Exact chamber/main-root faces with native chamber and distal cap winding."""
    x, surface, labels = source_surface_arrays(case, contract)
    physical, support = cuff_support(case)
    cap_keys = set(face_keys(surface[labels == contract.external_valve_surface]))
    chamber_ids = np.flatnonzero(labels == contract.chamber_surface)
    caps = chamber_ids[[key in cap_keys for key in face_keys(surface[chamber_ids])]]
    distal = np.flatnonzero(labels == contract.distal_surface)
    if not len(caps) or not len(distal) or set(face_keys(surface[caps])) != cap_keys:
        raise ValueError(
            f"Native {contract.name} boundary needs complete {contract.external_valve_name} "
            f"and distal{contract.distal_surface} caps"
        )
    lookup = {
        key: int(i)
        for i, key in enumerate(face_keys(surface))
        if labels[i] == contract.lateral_surface
    }
    # Source chamber rows win when an excluded pocket retains its proximal floor.
    lookup.update(
        {
            key: int(i)
            for i, key in enumerate(face_keys(surface))
            if labels[i] == contract.chamber_surface
        }
    )
    try:
        physical_ids = np.asarray([lookup[key] for key in face_keys(physical)], dtype=np.int64)
    except KeyError as exc:
        raise ValueError(
            f"Native {contract.name} physical wall lacks an exact native source face"
        ) from exc
    if not np.array_equal(np.sort(physical, axis=1), np.sort(surface[physical_ids], axis=1)):
        raise ValueError(f"Native {contract.name} physical wall must retain source face identities")
    faces = np.concatenate((physical, surface[caps], surface[distal]))
    if len(set(face_keys(faces))) != len(faces):
        raise ValueError(f"Native {contract.name} boundary contains duplicate source faces")
    groups = np.r_[
        np.zeros(len(physical), np.int64),
        np.ones(len(caps), np.int64),
        np.full(len(distal), 2, np.int64),
    ]
    source_ids = np.r_[physical_ids, caps, distal]
    topology = validate_closed_genus_zero(faces)
    if signed_volume(x, faces) <= 0:
        raise ValueError(
            f"Native {contract.name} source boundary must have outward positive volume"
        )
    return faces, groups, source_ids, {**support, "closed_topology": topology}
