"""Exact static AV wall ownership and complete, source-authenticated P1 support."""

import copy
import json

import numpy as np
import pytest

from cardioforger.valves.aortic_connected_lumen import native_aortic_cuff_support
from cardioforger.valves.native_aortic_wall import (
    POLICY,
    RUNTIME_SCOPE,
    load_native_aortic_wall,
    native_aortic_wall_arrays,
    save_native_aortic_wall,
    validate_native_aortic_hinge,
    validate_native_aortic_wall,
)


def case_fixture():
    from test_aortic_connected_lumen import tube_fixture

    case, _ = tube_fixture()
    n = 8
    lower = case["initial_position"][:n].copy()
    lower[:, 2] = -0.01
    case["initial_position"] = np.vstack((case["initial_position"], lower, [[0, 0, -0.01]]))
    side = []
    for i in range(n):
        a, b = 30 + i, 30 + (i + 1) % n
        c, d = i, (i + 1) % n
        side.extend([[a, b, d], [a, d, c]])
    cap = np.array([[38, 30 + (i + 1) % n, 30 + i] for i in range(n)])
    av = case["triangles"][case["surface_ids"] == 173]
    lv = np.vstack((side, cap, av))
    case["triangles"] = np.vstack((case["triangles"], lv, cap[:, ::-1]))
    case["surface_ids"] = np.r_[case["surface_ids"], np.full(len(lv), 131), np.full(n, 171)]
    return case


def shell_fixture(case, face=None):
    if face is None:
        face = native_aortic_cuff_support(case)[0][0]
    bary = np.array([[0.6, 0.2, 0.2], [0.2, 0.6, 0.2], [0.2, 0.2, 0.6]])
    fixed_world = bary @ case["initial_position"][face]
    normal = np.cross(fixed_world[1] - fixed_world[0], fixed_world[2] - fixed_world[0])
    normal /= np.linalg.norm(normal)
    reference = np.vstack((fixed_world, fixed_world.mean(0) - normal * 0.0001))
    opened = reference.copy()
    opened[3] -= normal * 0.00002
    edges = np.array([[0, 1], [1, 2], [2, 0]])
    metadata = {
        "policy": POLICY,
        "case_identity": "synthetic-case",
        "source_pose": {"kind": "case_reference", "field": "initial_position"},
        "runtime_scope": RUNTIME_SCOPE,
        "frame_centre_m": [0, 0, 0],
        "frame_basis": np.eye(3).tolist(),
    }
    return {
        "frame_centre_m": np.zeros(3),
        "frame_basis": np.eye(3),
        "reference_vertices_m": reference,
        "start_vertices_m": reference.copy(),
        "open_vertices_m": opened,
        "triangles": np.array([[0, 1, 3], [1, 2, 3], [2, 0, 3]]),
        "fixed_mask": np.array([True, True, True, False]),
        "native_hinge_vertex_ids": np.arange(3),
        "native_hinge_source_nodes": np.tile(face, (3, 1)),
        "native_hinge_barycentric": bary,
        "native_hinge_reference_world_m": fixed_world,
        "native_hinge_segment_vertex_ids": edges,
        "native_hinge_segment_source_nodes": np.tile(face, (3, 1)),
        "native_hinge_segment_barycentric_endpoints": bary[edges],
        "aortic_connected_lumen_provenance_json": np.asarray(json.dumps(metadata)),
        # Deliberately unrelated old cage correspondence: the new native hinge
        # validator must never reinterpret this scaffold as physical support.
        "root_vertices_m": np.zeros((1, 3)),
        "attachment_leaflet_vertex_ids": np.array([3]),
        "attachment_root_vertex_ids": np.array([0]),
    }


@pytest.fixture
def prepared():
    case = case_fixture()
    shell = shell_fixture(case)
    wall = native_aortic_wall_arrays(case, shell, case_identity="synthetic-case")
    return case, shell, wall


def test_exact_wall_caps_source_gather_and_portable_identity(prepared, tmp_path):
    case, shell, wall = prepared
    meta = validate_native_aortic_wall(wall, shell_arrays=shell)
    assert not meta["native_sealing_qualified"] and not meta["moving_supports_qualified"]
    assert set(wall["boundary_group_ids"]) == {0, 1, 2}
    np.testing.assert_array_equal(wall["physical_face_mask"], wall["boundary_group_ids"] == 0)
    np.testing.assert_array_equal(
        wall["world_vertices_m"], case["initial_position"][wall["source_node_ids"]]
    )
    np.testing.assert_array_equal(
        np.sort(wall["source_node_ids"][wall["boundary_triangles"]], axis=1),
        np.sort(case["triangles"][wall["boundary_source_triangle_ids"]], axis=1),
    )
    assert not np.isin(wall["source_node_ids"], np.arange(26, 30)).any()
    path = tmp_path / "wall-without-npz-suffix"
    save_native_aortic_wall(path, wall)
    with pytest.raises(FileExistsError):
        save_native_aortic_wall(path, wall)
    loaded = load_native_aortic_wall(path)
    for key in wall:
        np.testing.assert_array_equal(loaded[key], wall[key])


def test_all_fixed_vertices_and_edges_supported_without_legacy_cage_correspondence(prepared):
    case, shell, wall = prepared
    before = copy.deepcopy(shell)
    result = validate_native_aortic_hinge(
        case, shell, case_identity="synthetic-case", wall_arrays=wall
    )
    assert result["complete_source_P1_support"] and result["fixed_vertices"] == 3
    assert result["fixed_boundary_segments"] == 3
    assert not result["native_sealing_qualified"] and not result["body_quality_qualified"]
    for key in shell:
        np.testing.assert_array_equal(shell[key], before[key])
    # Common global P1 coefficients carry every point of a segment coherently
    # under arbitrary nonaffine source motion, not just its reference endpoints.
    moved = case["initial_position"].copy()
    moved[:, 2] += np.sin(np.arange(len(moved))) * 0.001
    hinge = np.einsum(
        "hk,hkc->hc", shell["native_hinge_barycentric"], moved[shell["native_hinge_source_nodes"]]
    )
    ends = np.einsum(
        "sek,skc->sec",
        shell["native_hinge_segment_barycentric_endpoints"],
        moved[shell["native_hinge_segment_source_nodes"]],
    )
    np.testing.assert_allclose(ends, hinge[shell["native_hinge_segment_vertex_ids"]], atol=1e-14)


@pytest.mark.parametrize(
    "bad",
    ["cap", "unknown_group", "frame", "negative_node", "noninteger_node", "source_count", "phase"],
)
def test_wall_rejects_wrong_ownership_identity_and_nonreference_runtime(prepared, bad):
    _, shell, wall = prepared
    wall = copy.deepcopy(wall)
    if bad == "cap":
        wall["physical_face_mask"][wall["boundary_group_ids"] == 1] = True
    elif bad == "unknown_group":
        wall["boundary_group_ids"][0] = 9
    elif bad == "frame":
        shell = {**shell, "frame_centre_m": np.ones(3)}
    elif bad == "negative_node":
        wall["source_node_ids"][0] = -1
    elif bad == "noninteger_node":
        wall["source_node_ids"] = wall["source_node_ids"].astype(float)
    else:
        meta = json.loads(str(wall["provenance_json"]))
        if bad == "source_count":
            meta["source_node_count"] = 1
        else:
            meta["source_pose"]["kind"] = "phase_audit_only"
        wall["provenance_json"] = np.asarray(json.dumps(meta))
    with pytest.raises(ValueError):
        validate_native_aortic_wall(wall, shell_arrays=shell)


@pytest.mark.parametrize(
    "bad",
    [
        "case",
        "legacy_policy",
        "missing_wall",
        "subset_vertices",
        "missing_segment",
        "duplicate_segment",
        "negative_bary",
        "unnormalized_bary",
        "changed_open",
        "cap_support",
        "pocket_support",
        "junction",
        "reversed_triangle",
    ],
)
def test_hinge_rejects_incomplete_or_false_source_support(prepared, bad):
    case, shell, wall = prepared
    shell = copy.deepcopy(shell)
    if bad in {"case", "legacy_policy"}:
        meta = json.loads(str(shell["aortic_connected_lumen_provenance_json"]))
        meta["case_identity" if bad == "case" else "policy"] = (
            "wrong-case" if bad == "case" else "legacy"
        )
        shell["aortic_connected_lumen_provenance_json"] = np.asarray(json.dumps(meta))
    elif bad == "missing_wall":
        wall = None
    elif bad == "subset_vertices":
        shell["native_hinge_vertex_ids"] = np.array([0, 1])
    elif bad == "missing_segment":
        shell["native_hinge_segment_vertex_ids"] = shell["native_hinge_segment_vertex_ids"][:2]
    elif bad == "duplicate_segment":
        shell["native_hinge_segment_vertex_ids"][1] = shell["native_hinge_segment_vertex_ids"][0]
    elif bad == "negative_bary":
        shell["native_hinge_barycentric"][0] = [-0.1, 0.6, 0.5]
    elif bad == "unnormalized_bary":
        shell["native_hinge_barycentric"][0] *= 0.9
    elif bad == "changed_open":
        shell["open_vertices_m"][0, 2] += 0.0001
    elif bad in {"cap_support", "pocket_support"}:
        tag = 176 if bad == "cap_support" else 175
        faces = case["triangles"][case["surface_ids"] == tag]
        face = faces[0] if bad == "cap_support" else faces[-1]
        shell["native_hinge_source_nodes"][0] = face
    elif bad == "junction":
        shell["native_hinge_segment_barycentric_endpoints"][0, 0] = [0.5, 0.3, 0.2]
    else:
        shell["triangles"][0] = shell["triangles"][0, ::-1]
    with pytest.raises((ValueError, KeyError)):
        validate_native_aortic_hinge(case, shell, case_identity="synthetic-case", wall_arrays=wall)


def test_coincident_reference_positions_cannot_replace_global_P1_coefficients():
    case = case_fixture()
    # Fold two distant root facets onto the same coordinates. This is a toy
    # source ambiguity, not an accepted physical wall or self-intersection test.
    for level in range(3):
        case["initial_position"][8 * level + 4] = case["initial_position"][8 * level]
        case["initial_position"][8 * level + 5] = case["initial_position"][8 * level + 1]
    shell = shell_fixture(case, case["triangles"][0])
    wall = native_aortic_wall_arrays(case, shell, case_identity="synthetic-case")
    source = case["triangles"][8]
    shell["native_hinge_segment_source_nodes"][0] = source
    points = (
        shell["native_hinge_segment_barycentric_endpoints"][0] @ case["initial_position"][source]
    )
    np.testing.assert_allclose(points, shell["native_hinge_reference_world_m"][[0, 1]], atol=1e-14)
    with pytest.raises(ValueError, match="global coefficients"):
        validate_native_aortic_hinge(case, shell, case_identity="synthetic-case", wall_arrays=wall)


def test_native_policy_does_not_fall_back_to_old_cage_correspondence(prepared):
    case, shell, wall = prepared
    shell = dict(shell)
    shell.pop("native_hinge_segment_source_nodes")
    with pytest.raises(ValueError, match="requires explicit source support"):
        validate_native_aortic_hinge(case, shell, case_identity="synthetic-case", wall_arrays=wall)
