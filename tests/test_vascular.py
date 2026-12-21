import json
from dataclasses import replace

import numpy as np
import pytest

from cardioforger.anatomy.vascular import Junction, Segment, VascularNetwork


@pytest.fixture
def coronary_graph():
    positions = {
        "root": (0, 0, 0),
        "bif": (0.01, 0, 0),
        "d1": (0.02, 0, 0),
        "lad_end": (0.03, 0, 0),
        "diag_end": (0.02, 0.01, 0),
        "lcx_end": (0.01, 0, 0.02),
    }
    nodes = {k: Junction(k, np.asarray(p), k) for k, p in positions.items()}
    edges = {}
    for key, vessel, a, b, start in (
        ("lm", "lm", "root", "bif", 0),
        ("lad.1", "lad", "bif", "d1", 0),
        ("lad.2", "lad", "d1", "lad_end", 0.01),
        ("d1", "diagonal", "d1", "diag_end", 0),
        ("lcx", "lcx", "bif", "lcx_end", 0),
    ):
        edges[key] = Segment(
            key,
            vessel,
            key,
            "coronary_artery",
            a,
            b,
            np.asarray([positions[a], positions[b]]),
            np.array([0.001, 0.0008]),
            0.0002,
            "analytic test",
            (key + " region",),
            start,
        )
    return VascularNetwork(nodes, edges).validate()


def test_a_proximal_lesion_reaches_side_branches_but_a_distal_one_does_not(coronary_graph):
    proximal = coronary_graph.affected("lad", 0.005)
    distal = coronary_graph.affected("lad", 0.015)
    assert proximal["segments"] == ["d1", "lad.1", "lad.2"]
    assert distal["segments"] == ["lad.2"]
    assert "lcx" not in proximal["segments"]
    assert "not perfusion" in proximal["scope"]


def test_exact_branch_junction_is_included(coronary_graph):
    assert coronary_graph.affected("lad", 0.01)["segments"] == ["d1", "lad.1", "lad.2"]
    assert coronary_graph.downstream("lm", include_self=False) == ("d1", "lad.1", "lad.2", "lcx")


def test_removing_a_blocked_segment_preserves_the_other_root_branch(coronary_graph):
    assert coronary_graph.downstream("lm", blocked=("lad.1",)) == ("lcx", "lm")
    assert coronary_graph.downstream("lad.1", blocked=("lad.1",)) == ()
    with pytest.raises(KeyError):
        coronary_graph.downstream("lm", blocked=("missing",))


@pytest.mark.parametrize("distance", [-0.1, np.nan, np.inf, 0.031])
def test_invalid_lesion_locations_fail(coronary_graph, distance):
    with pytest.raises(ValueError):
        coronary_graph.at("lad", distance)


def test_unknown_vessel_and_segment_fail(coronary_graph):
    with pytest.raises(KeyError):
        coronary_graph.at("not present")
    with pytest.raises(KeyError):
        coronary_graph.downstream("not present")


def test_explicit_loop_terminates_and_is_not_inferred(coronary_graph):
    edge = coronary_graph.segments["lcx"]
    coronary_graph.segments["collateral"] = replace(
        edge,
        id="collateral",
        vessel="collateral",
        upstream="lcx_end",
        downstream="root",
        points_m=np.array([coronary_graph.junctions[k].position_m for k in ("lcx_end", "root")]),
        territories=(),
        start_m=0,
    )
    coronary_graph.validate()
    assert len(coronary_graph.downstream("lm")) == 6
    assert len(coronary_graph.downstream("lm", blocked=("collateral",))) == 5


def test_venous_downstream_follows_convergence_not_the_other_inlet(coronary_graph):
    # Reorient both branches and the shared stem as a small venous confluence.
    selected = ("lm", "lad.1", "lcx")
    edges = {
        key: replace(
            coronary_graph.segments[key],
            upstream=coronary_graph.segments[key].downstream,
            downstream=coronary_graph.segments[key].upstream,
            points_m=coronary_graph.segments[key].points_m[::-1].copy(),
            radius_m=coronary_graph.segments[key].radius_m[::-1].copy(),
            kind="great_vein",
        )
        for key in selected
    }
    nodes = {
        k: v for k, v in coronary_graph.junctions.items() if k in {"root", "bif", "d1", "lcx_end"}
    }
    network = VascularNetwork(nodes, edges).validate()
    assert network.downstream("lad.1") == ("lad.1", "lm")
    assert "lcx" not in network.downstream("lad.1")


@pytest.mark.parametrize(
    "change,match",
    [
        ({"upstream": "missing"}, "Unknown junction"),
        ({"kind": "unknown"}, "Unknown vascular kind"),
        ({"radius_m": np.array([0.0, 0.001])}, "nonpositive radius"),
        ({"radius_m": np.array([np.nan, 0.001])}, "Nonfinite"),
        ({"points_m": np.array([[0.1, 0, 0], [0.01, 0, 0]])}, "Spatially disconnected"),
        ({"points_m": np.zeros((2, 3))}, "Duplicate centreline"),
        ({"wall_m": -0.001}, "Wall thickness"),
    ],
)
def test_invalid_geometry_is_rejected(coronary_graph, change, match):
    coronary_graph.segments["lm"] = replace(coronary_graph.segments["lm"], **change)
    with pytest.raises(ValueError, match=match):
        coronary_graph.validate()


def test_portable_graph_roundtrip_and_no_overwrite(coronary_graph, tmp_path):
    directory = tmp_path / "graph"
    coronary_graph.save(directory)
    loaded = VascularNetwork.load(directory)
    assert loaded.affected("lad", 0.015) == coronary_graph.affected("lad", 0.015)
    assert np.array_equal(
        loaded.segments["lad.1"].points_m, coronary_graph.segments["lad.1"].points_m
    )
    with pytest.raises(FileExistsError):
        coronary_graph.save(directory)


def test_changed_geometry_and_path_traversal_fail(coronary_graph, tmp_path):
    directory = tmp_path / "graph"
    coronary_graph.save(directory)
    manifest = directory / "vascular.json"
    data = json.loads(manifest.read_text())
    data["geometry"] = "../geometry.npz"
    manifest.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="sibling NPZ"):
        VascularNetwork.load(directory)
    data["geometry"] = "geometry.npz"
    manifest.write_text(json.dumps(data))
    (directory / "geometry.npz").write_bytes(b"changed")
    with pytest.raises(ValueError, match="hash mismatch"):
        VascularNetwork.load(directory)
