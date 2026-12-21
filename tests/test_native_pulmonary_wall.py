"""PV source-domain identity, nonphysical caps and complete native P1 support."""

import copy
import json
import os
from pathlib import Path

import numpy as np
import pytest

from cardioforger.valves.native_aortic_wall import validate_native_aortic_wall
from cardioforger.valves.native_pulmonary_wall import (
    POLICY,
    RUNTIME_SCOPE,
    load_native_pulmonary_wall,
    native_pulmonary_wall_arrays,
    save_native_pulmonary_wall,
    validate_native_pulmonary_hinge,
    validate_native_pulmonary_wall,
)


def fixture():
    from test_native_aortic_wall import case_fixture, shell_fixture

    # A manufactured tube/chamber is relabeled for this synthetic PV fixture;
    # production never remaps an AV domain into pulmonary ownership.
    case = case_fixture()
    shell = shell_fixture(case)
    labels = case["surface_ids"].copy()
    for old, new in ((131, 130), (175, 178), (176, 177), (173, 174), (171, 172)):
        labels[case["surface_ids"] == old] = new
    case["surface_ids"] = labels
    meta = json.loads(str(shell.pop("aortic_connected_lumen_provenance_json")))
    meta["policy"] = POLICY
    meta["runtime_scope"] = RUNTIME_SCOPE
    shell["pulmonary_connected_lumen_provenance_json"] = np.asarray(json.dumps(meta))
    wall = native_pulmonary_wall_arrays(case, shell, case_identity="synthetic-case")
    return case, shell, wall


def test_portable_exact_PV_wall_has_distinct_domain_caps_and_policy(tmp_path):
    case, shell, wall = fixture()
    meta = validate_native_pulmonary_wall(wall, shell_arrays=shell)
    assert meta["support"]["surface_ids"] == {"lateral": 178, "distal": 177, "proximal": 174}
    assert meta["nonphysical_cap_groups"] == {"1": "external TV172", "2": "distal177"}
    assert not meta["native_sealing_qualified"] and not meta["moving_supports_qualified"]
    global_faces = wall["source_node_ids"][wall["boundary_triangles"]]
    np.testing.assert_array_equal(
        np.sort(global_faces, axis=1),
        np.sort(case["triangles"][wall["boundary_source_triangle_ids"]], axis=1),
    )
    np.testing.assert_array_equal(wall["physical_face_mask"], wall["boundary_group_ids"] == 0)
    path = tmp_path / "pulmonary-wall"
    save_native_pulmonary_wall(path, wall)
    with pytest.raises(FileExistsError):
        save_native_pulmonary_wall(path, wall)
    loaded = load_native_pulmonary_wall(path)
    for key in wall:
        np.testing.assert_array_equal(loaded[key], wall[key])
    with pytest.raises(ValueError, match="policy"):
        validate_native_aortic_wall(wall)


def test_every_fixed_vertex_and_segment_has_native_common_global_P1_coefficients():
    case, shell, wall = fixture()
    before = copy.deepcopy(shell)
    result = validate_native_pulmonary_hinge(
        case, shell, case_identity="synthetic-case", wall_arrays=wall
    )
    assert result["policy"] == POLICY
    assert result["fixed_vertices"] == result["fixed_boundary_segments"] == 3
    assert result["complete_source_P1_support"]
    assert not result["body_quality_qualified"] and not result["native_sealing_qualified"]
    for key in shell:
        np.testing.assert_array_equal(before[key], shell[key])
    moved = case["initial_position"].copy()
    moved[:, 2] += np.cos(np.arange(len(moved))) * 1e-3
    targets = np.einsum(
        "hk,hkc->hc", shell["native_hinge_barycentric"], moved[shell["native_hinge_source_nodes"]]
    )
    endpoints = np.einsum(
        "sek,skc->sec",
        shell["native_hinge_segment_barycentric_endpoints"],
        moved[shell["native_hinge_segment_source_nodes"]],
    )
    np.testing.assert_allclose(
        endpoints, targets[shell["native_hinge_segment_vertex_ids"]], rtol=0, atol=1e-14
    )


@pytest.mark.parametrize(
    "bad", ["cap_force", "negative_node", "wrong_frame", "phase_wall", "source_face"]
)
def test_wall_refuses_port_force_and_false_source_identity(bad):
    case, shell, wall = fixture()
    wall = copy.deepcopy(wall)
    if bad == "cap_force":
        wall["physical_face_mask"][wall["boundary_group_ids"] == 1] = True
    elif bad == "negative_node":
        wall["source_node_ids"][0] = -1
    elif bad == "wrong_frame":
        shell = {**shell, "frame_centre_m": np.ones(3)}
    elif bad == "source_face":
        wall["boundary_source_triangle_ids"][0] = len(case["triangles"])
    else:
        meta = json.loads(str(wall["provenance_json"]))
        meta["source_pose"]["kind"] = "phase_audit_only"
        wall["provenance_json"] = np.asarray(json.dumps(meta))
    with pytest.raises(ValueError):
        validate_native_pulmonary_wall(wall, shell_arrays=shell)


@pytest.mark.parametrize(
    "bad",
    [
        "wrong_case",
        "AV_policy",
        "subset_vertices",
        "missing_segment",
        "junction",
        "cap_support",
        "false_domain",
        "legacy_cage",
    ],
)
def test_hinge_never_accepts_vertex_only_or_cross_domain_support(bad):
    case, shell, wall = fixture()
    shell = copy.deepcopy(shell)
    if bad in {"wrong_case", "AV_policy"}:
        meta = json.loads(str(shell["pulmonary_connected_lumen_provenance_json"]))
        meta["case_identity" if bad == "wrong_case" else "policy"] = (
            "another-case" if bad == "wrong_case" else "aortic-connected-native-face-hinge-v3"
        )
        shell["pulmonary_connected_lumen_provenance_json"] = np.asarray(json.dumps(meta))
    elif bad == "subset_vertices":
        shell["native_hinge_vertex_ids"] = np.array([0, 1])
    elif bad == "missing_segment":
        shell["native_hinge_segment_vertex_ids"] = shell["native_hinge_segment_vertex_ids"][:-1]
    elif bad == "junction":
        shell["native_hinge_segment_barycentric_endpoints"][0, 0] = [0.5, 0.3, 0.2]
    elif bad == "cap_support":
        shell["native_hinge_source_nodes"][0] = case["triangles"][case["surface_ids"] == 177][0]
    elif bad == "false_domain":
        # The same coordinates/case string do not authenticate a wrong source domain.
        wall = copy.deepcopy(wall)
        wall["boundary_source_triangle_ids"] = np.roll(wall["boundary_source_triangle_ids"], 1)
    else:
        shell.pop("native_hinge_segment_source_nodes")
        # Existing rounded root correspondence is deliberately present in fixture().
    with pytest.raises(ValueError):
        validate_native_pulmonary_hinge(
            case, shell, case_identity="synthetic-case", wall_arrays=wall
        )


@pytest.fixture(scope="module")
def actual_case():
    root = Path(os.environ.get("CARDIOFORGER_TEST_DATA_ROOT", Path(__file__).parents[1] / "data"))
    path = root / "main-root8/prepared/mechanics/case.npz"
    if not path.exists():
        pytest.skip("Optional exact root8 mechanics source is not installed")
    with np.load(path, allow_pickle=False) as z:
        return {k: z[k] for k in ("initial_position", "triangles", "surface_ids")}
