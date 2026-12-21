"""The CUDA geometry screen gives the verdict and residuals of the CPU reference screen."""

import numpy as np
import pytest
import torch

from cardioforger.anatomy.vascular import Junction, Segment, VascularNetwork
from cardioforger.anatomy.vascular_audit import (
    SurfaceDistance,
    audit_network,
    inside_closed_surface,
    inside_tetrahedra,
)

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable")


def sphere(radius, rings=14, segments=24):
    vertices = [[0, 0, -radius], [0, 0, radius]]
    for i in range(1, rings):
        theta = np.pi * i / rings
        for j in range(segments):
            phi = 2 * np.pi * j / segments
            vertices.append(
                [
                    radius * np.sin(theta) * np.cos(phi),
                    radius * np.sin(theta) * np.sin(phi),
                    -radius * np.cos(theta),
                ]
            )
    ring = lambda i, j: 2 + (i - 1) * segments + j % segments  # noqa: E731
    triangles = []
    for j in range(segments):
        triangles.append([0, ring(1, j + 1), ring(1, j)])
        triangles.append([1, ring(rings - 1, j), ring(rings - 1, j + 1)])
    for i in range(1, rings - 1):
        for j in range(segments):
            a, b, c, d = ring(i, j), ring(i, j + 1), ring(i + 1, j + 1), ring(i + 1, j)
            triangles += [[a, b, c], [a, c, d]]
    return np.array(vertices), np.array(triangles)


def heart_context():
    outer, outer_tri = sphere(0.03)
    inner, inner_tri = sphere(0.012)
    positions = np.vstack([outer, inner])
    inner_tri = inner_tri + len(outer)
    rng = np.random.default_rng(5)
    # myocardium: tetrahedra filling the shell, vertices on the two spheres
    cells = []
    while len(cells) < 300:
        pick = rng.choice(len(positions), 4, replace=False)
        edges = positions[pick[:3]] - positions[pick[3]]
        if abs(np.linalg.det(edges)) > 1e-9 * 0.03**3 * 1e3:
            cells.append(pick)
    return {
        "positions_m": positions,
        "epicardial_triangles": outer_tri,
        "myocardium_cells": np.array(cells),
        "cavity_LV": inner_tri,
        "cavity_RV": inner_tri,
        "cavity_LA": inner_tri,
        "cavity_RA": inner_tri,
    }


def network(routes):
    junctions, edges = {}, {}
    for k, (name, vessel, points, radius) in enumerate(routes):
        points = np.asarray(points, float)
        junctions[f"a{k}"] = Junction(f"a{k}", points[0], "a")
        junctions[f"b{k}"] = Junction(f"b{k}", points[-1], "b")
        edges[name] = Segment(
            name,
            vessel,
            vessel,
            "coronary_artery",
            f"a{k}",
            f"b{k}",
            points,
            np.full(len(points), radius),
            0.0003,
            "analytic",
        )
    return VascularNetwork(junctions, edges)


def arc(radius, z, a0, a1, n=40):
    t = np.linspace(a0, a1, n)
    return np.c_[radius * np.cos(t), radius * np.sin(t), np.full(n, z)]


def flatten(report, prefix=""):
    out = {}
    for key, value in report.items():
        if isinstance(value, dict):
            out.update(flatten(value, prefix + key + "."))
        elif isinstance(value, list) and value and isinstance(value[0], dict):
            for i, row in enumerate(value):
                out.update(flatten(row, f"{prefix}{key}[{i}]."))
        elif isinstance(value, list):
            out.update({f"{prefix}{key}[{i}]": x for i, x in enumerate(value)})
        else:
            out[prefix + key] = value
    return out


def assert_same_report(net, context):
    from cardioforger.anatomy.vascular_audit_gpu import audit_network_gpu

    cpu, gpu = audit_network(net, context), audit_network_gpu(net, context)
    a, b = flatten(cpu), flatten(gpu)
    assert set(a) == set(b)
    for key, value in a.items():
        if isinstance(value, float):
            assert abs(value - b[key]) < 1e-12, key
        else:
            assert value == b[key], key
    return cpu


def test_surface_query_matches_the_kdtree_search_including_edges_and_vertices():
    from cardioforger.anatomy.vascular_audit_gpu import GpuSurface

    vertices, triangles = sphere(0.03)
    rng = np.random.default_rng(1)
    direction = rng.normal(size=(600, 3))
    direction /= np.linalg.norm(direction, axis=1, keepdims=True)
    points = direction * rng.uniform(0.02, 0.04, (600, 1))
    points = np.vstack(
        [
            points,
            vertices[:20],
            0.5 * (vertices[triangles[:20, 0]] + vertices[triangles[:20, 1]]) * 1.01,
        ]
    )
    cpu = SurfaceDistance(vertices, triangles).query(points, feature_normals=True)
    gpu = GpuSurface(vertices, triangles).query(points, feature_normals=True)
    for x, y in zip(cpu, gpu, strict=True):
        np.testing.assert_allclose(x, y, atol=1e-12)


def test_ray_parity_and_cell_membership_match_the_cpu_searches():
    from cardioforger.anatomy.vascular_audit_gpu import (
        GpuCells,
        inside_closed_surface_gpu,
    )

    vertices, triangles = sphere(0.03)
    rng = np.random.default_rng(2)
    points = rng.uniform(-0.04, 0.04, (500, 3))
    triangles = np.vstack([triangles, triangles[:30]])  # duplicated faces are removed
    assert np.array_equal(
        inside_closed_surface(points, vertices, triangles),
        inside_closed_surface_gpu(points, vertices, triangles),
    )
    cells_vertices = np.array(
        [[0, 0, 0], [0.01, 0, 0], [0, 0.01, 0], [0, 0, 0.01], [0.01, 0.01, 0.01]]
    )
    cells = np.array([[0, 1, 2, 3], [1, 2, 3, 4]])
    q = rng.uniform(-0.002, 0.012, (800, 3))
    assert np.array_equal(
        inside_tetrahedra(q, cells_vertices, cells), GpuCells(cells_vertices, cells).contains(q)
    )


def test_screen_report_is_identical_for_a_clean_route():
    context = heart_context()
    net = network([("lad", "lad", arc(0.0325, 0.0, -0.8, 0.8), 0.0012)])
    report = assert_same_report(net, context)
    assert report["status"] == "verified_limited"


def test_screen_rejects_every_violation_with_the_cpu_residuals():
    context = heart_context()
    clean = arc(0.0325, 0.0, -0.8, 0.8)
    sunk = arc(0.0292, 0.0, -0.8, 0.8)  # under the epicardium: face gap and wall clearance
    through_cavity = np.c_[np.linspace(-0.004, 0.004, 30), np.zeros(30), np.zeros(30)]
    crossing = np.c_[clean[:, 0], clean[:, 1], np.linspace(-0.0005, 0.0005, len(clean))]
    cases = {
        "sunk": [("lad", "lad", sunk, 0.0012)],
        "cavity": [("lad", "lad", through_cavity, 0.0012)],
        "crossing": [
            ("lad", "lad", clean, 0.0012),
            ("lcx", "lcx", crossing, 0.0012),
        ],
    }
    verdicts = {}
    for name, routes in cases.items():
        report = assert_same_report(network(routes), context)
        verdicts[name] = report
        assert report["status"] == "rejected", name
    assert verdicts["cavity"]["inside_chamber_samples"]["LV"] > 0
    assert verdicts["sunk"]["samples_more_than_0_2mm_inside_epicardium"] > 0
    assert verdicts["crossing"]["nonjunction_near_centreline_crossings"]


def test_batched_crossing_distances_equal_the_per_pair_brute_force_exactly():
    """One batched pass gives, for every sample, the nearest sample of each segment with the
    KD-tree arithmetic, whatever the block size (the reference operator is the per-pair numpy
    brute force of the previous loop)."""
    from cardioforger.anatomy import vascular_audit_gpu as G

    rng = np.random.default_rng(7)
    sizes = [37, 5, 61, 1, 28]
    segments = [rng.normal(size=(n, 3)) * 0.01 + 0.002 * k for k, n in enumerate(sizes)]
    points = np.concatenate(segments)
    bounds = np.concatenate([[0], np.cumsum(sizes)])
    expected_distance = np.empty((len(points), len(sizes)))
    expected_index = np.empty((len(points), len(sizes)), dtype=np.int64)
    for k, b in enumerate(segments):
        d = np.sqrt(((points[:, None] - b[None]) ** 2).sum(-1))
        expected_distance[:, k] = d.min(1)
        expected_index[:, k] = d.argmin(1) + bounds[k]
    for block in (7, 100, 1 << 24):
        distance, index = G.nearest_segment_samples(points, bounds, "cuda", block=block)
        assert np.array_equal(distance, expected_distance), block
        assert np.array_equal(index, expected_index), block


def test_a_network_of_many_segments_reports_the_cpu_crossings():
    context = heart_context()
    routes = [(f"s{k}", f"v{k}", arc(0.0325, 0.00025 * k, -0.8, 0.8), 0.0012) for k in range(6)] + [
        ("far", "vf", arc(0.0325, 0.01, -0.8, 0.8), 0.0012)
    ]
    report = assert_same_report(network(routes), context)
    assert report["nonjunction_near_centreline_crossings"]


def test_a_tie_in_the_clearance_picks_the_same_sample_on_both_devices():
    """A route along the equator of the 24-fold symmetric sphere, one chord per 15 degrees: every
    chord has the same clearance profile to rounding (1e-17 m), so the minimum is a tie among the
    chords. Both devices must name the lowest-index sample of the tie (the point that steers the
    local repair), and the same point as each other."""
    from cardioforger.anatomy.vascular_audit import (
        TIE_M,
        lowest_near_minimum,
        sample_segment,
    )

    context = heart_context()
    phi = np.arange(7) * 2 * np.pi / 24
    ring = np.c_[0.0325 * np.cos(phi), 0.0325 * np.sin(phi), np.zeros(7)]
    net = network([("lad", "lad", ring, 0.0012)])
    from cardioforger.anatomy.vascular_audit_gpu import audit_network_gpu

    cpu, gpu = audit_network(net, context), audit_network_gpu(net, context)
    samples = sample_segment(net.segments["lad"])
    _, _, distance = SurfaceDistance(context["positions_m"], context["epicardial_triangles"]).query(
        samples, feature_normals=True
    )
    clearance = distance - 0.0012 - 0.0003
    tied = np.flatnonzero(clearance <= clearance.min() + TIE_M)
    assert len(tied) >= 6  # the chords tie, to rounding
    lowest = samples[lowest_near_minimum(clearance)]
    assert tied[0] == lowest_near_minimum(clearance)
    assert cpu["wall_clearance_minima"]["lad"]["point_m"] == lowest.tolist()
    assert gpu["wall_clearance_minima"]["lad"]["point_m"] == lowest.tolist()


def test_the_tie_rule_helpers_take_the_first_within_the_tolerance():
    from cardioforger.anatomy.coronary_local_repair import better
    from cardioforger.anatomy.vascular_audit import (
        first_near_minimum,
        lowest_near_minimum,
    )

    assert lowest_near_minimum([3.0, 1.0 + 5e-13, 1.0, 1.0 + 2e-12]) == 1
    assert lowest_near_minimum([3.0, 1.0 + 2e-12, 1.0]) == 2
    assert first_near_minimum("abc", {"a": 2.0, "b": 1.0 + 1e-14, "c": 1.0}.get) == "b"
    assert not better((0, 0, 1.0 - 1e-14), (0, 0, 1.0))  # equal to rounding: no improvement
    assert better((0, 0, 1.0 - 1e-9), (0, 0, 1.0))
    assert better((0, 1, 9.0), (1, 0, 0.0))
