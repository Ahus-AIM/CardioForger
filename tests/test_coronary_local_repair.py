"""Measured route correction preserves true shared junctions and protected endpoints."""

import numpy as np
import pytest

from cardioforger.anatomy.coronary_local_repair import deform
from cardioforger.anatomy.vascular import Junction, Segment, VascularNetwork


def branched_route():
    nodes = {
        "ostium": np.array((-0.006, 0.0, 0.0)),
        "branch": np.array((0.0, 0.0, 0.0)),
        "distal": np.array((0.006, 0.0, 0.0)),
        "side": np.array((0.0, 0.006, 0.0)),
    }
    edges = {}
    for key, upstream, downstream in (
        ("proximal", "ostium", "branch"),
        ("distal", "branch", "distal"),
        ("side", "branch", "side"),
    ):
        xyz = np.linspace(nodes[upstream], nodes[downstream], 13)
        edges[key] = Segment(
            key,
            key,
            key,
            "coronary_artery",
            upstream,
            downstream,
            xyz,
            np.full(len(xyz), 0.0008),
            0.0002,
            "fixture",
        )
    return VascularNetwork(
        {key: Junction(key, point, key) for key, point in nodes.items()}, edges
    ).validate()


def test_local_clearance_move_preserves_one_shared_junction_and_sample_radii():
    route = branched_route()
    protected = {"ostium"}
    displacement = np.array((0.0, 0.0, 0.0002))
    candidate, report = deform(
        route,
        route,
        route.segments["proximal"],
        np.zeros(3),
        displacement,
        protected,
    )
    assert report["junction"] == "branch"
    assert np.array_equal(candidate.junctions["branch"].position_m, displacement)
    for key, old in route.segments.items():
        moved = candidate.segments[key]
        idx = 0 if moved.upstream == "branch" else -1
        other = -1 if idx == 0 else 0
        assert np.array_equal(moved.points_m[idx], displacement)
        assert np.array_equal(moved.points_m[other], old.points_m[other])
        assert np.array_equal(moved.radius_m, old.radius_m)
    with pytest.raises(ValueError, match="ostium"):
        deform(
            route,
            route,
            route.segments["proximal"],
            route.junctions["ostium"].position_m,
            displacement,
            protected,
        )


def test_reject_local_move_that_exceeds_total_route_budget():
    route = branched_route()
    with pytest.raises(ValueError, match="8 mm"):
        deform(
            route,
            route,
            route.segments["proximal"],
            np.zeros(3),
            np.array((0.0, 0.0, 0.009)),
            {"ostium"},
        )
