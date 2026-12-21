"""Execution-only changes of the coronary stage: each new implementation is compared with the
implementation it replaced (kept here as the reference) and must give bit-identical results."""

import numpy as np
import pytest
from scipy.spatial import cKDTree

from cardioforger.components.ct_mesh import coronary_graph as G


def _contacts_reference(g, adj, margin, factor):
    """``_contacts`` before the array form of the pair query."""
    t = cKDTree(g.points)
    pr = np.array(sorted(t.query_pairs(2 * g.radius.max() + margin)), dtype=np.int64).reshape(-1, 2)
    if not len(pr):
        return pr, np.zeros(0)
    d = np.linalg.norm(g.points[pr[:, 0]] - g.points[pr[:, 1]], axis=1)
    need = g.radius[pr[:, 0]] + g.radius[pr[:, 1]] + margin
    pr, d, need = pr[d < need], d[d < need], need[d < need]
    far = ~_neighbour_pairs_reference(g, adj, pr, factor)
    return pr[far], (need - d)[far]


def _neighbour_pairs_reference(g, adj, pairs, factor):
    """``_neighbour_pairs`` before the vectorized row lookup."""
    from scipy.sparse.csgraph import dijkstra

    if not len(pairs):
        return np.zeros(0, bool)
    limit = factor * (g.radius[pairs[:, 0]] + g.radius[pairs[:, 1]]) + 1.0
    src = np.unique(pairs[:, 0])
    near = np.zeros(len(pairs), bool)
    pos = {s: i for i, s in enumerate(src)}
    chunk = 512
    for k in range(0, len(src), chunk):
        s = src[k : k + chunk]
        d = dijkstra(adj, indices=s, limit=float(limit.max()))
        sel = np.isin(pairs[:, 0], s)
        rows = np.array([pos[a] - k for a in pairs[sel, 0]])
        near[sel] = d[rows, pairs[sel, 1]] <= limit[sel]
    return near


def _folded_tree(seed, n=1500, branches=40):
    """A random branching tree folded back on itself, so that non-neighbor nodes come close."""
    rng = np.random.default_rng(seed)
    pts, radius, edges = [rng.normal(size=3) * 0.1], [1.0], []
    for _ in range(branches):
        start = int(rng.integers(len(pts)))
        cur, prev = pts[start], start
        for _ in range(n // branches):
            cur = cur + rng.normal(size=3) * 0.25
            pts.append(cur)
            radius.append(float(rng.uniform(0.2, 1.0)))
            edges.append((prev, len(pts) - 1))
            prev = len(pts) - 1
    return G.Graph(np.array(pts), np.array(radius), np.array(edges, np.int64))


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_contacts_equal_the_sorted_tuple_form(seed):
    g = _folded_tree(seed)
    adj = g.adjacency()
    for margin, factor in ((0.2, 3.0), (0.0, 3.0), (0.5, 1.0)):
        new_pairs, new_depth = G._contacts(g, G._neighbour_keys(g, factor), margin)
        old_pairs, old_depth = _contacts_reference(g, adj, margin, factor)
        assert len(old_pairs) > 0
        assert new_pairs.dtype == old_pairs.dtype == np.int64
        assert new_pairs.shape == old_pairs.shape
        assert np.array_equal(new_pairs, old_pairs)
        assert new_depth.dtype == old_depth.dtype
        assert np.array_equal(new_depth, old_depth)


def test_contacts_reuse_original_distances_after_motion_and_across_chunks(monkeypatch):
    g = _folded_tree(4, n=1200)
    adj = g.adjacency()
    keys = G._neighbour_keys(g, 3.0)
    assert np.all(np.diff(keys) > 0)

    def unexpected(*args, **kw):
        raise AssertionError("recomputed shortest paths during seating")

    monkeypatch.setattr(G, "dijkstra", unexpected)
    for scale in (1.0, 0.75, 1.6):
        g.points *= scale
        got = G._contacts(g, keys, 0.2)
        expected = _contacts_reference(g, adj, 0.2, 3.0)
        for x, y in zip(got, expected, strict=True):
            np.testing.assert_array_equal(x, y, strict=True)


def test_neighbour_cutoff_is_inclusive_and_empty_contacts_keep_pair_shape():
    g = G.Graph(
        np.array([[0.0, 0, 0], [4.0, 0, 0], [14.0, 0, 0]]),
        np.full(3, 0.5),
        np.array([[0, 1], [1, 2]]),
    )
    near = G._neighbour_keys(g, 3.0)
    np.testing.assert_array_equal(near, [1])
    pairs, depth = G._contacts(g, near, 0.2)
    assert pairs.shape == (0, 2) and depth.shape == (0,)


# --- the heart-only objects of the screens, made once per heart ---------------------------------


def _sphere(centre, radius, rings=9, segments=14):
    """A closed UV-sphere triangulation: (vertices, triangles), outward oriented."""
    centre = np.asarray(centre, float)
    v = [centre + np.array([0.0, 0.0, radius])]
    for i in range(1, rings):
        theta = np.pi * i / rings
        for j in range(segments):
            phi = 2 * np.pi * j / segments
            v.append(
                centre
                + radius
                * np.array(
                    [np.sin(theta) * np.cos(phi), np.sin(theta) * np.sin(phi), np.cos(theta)]
                )
            )
    v.append(centre + np.array([0.0, 0.0, -radius]))
    tri = []
    last = len(v) - 1
    for j in range(segments):
        tri.append([0, 1 + j, 1 + (j + 1) % segments])
        tri.append(
            [last, 1 + (rings - 2) * segments + (j + 1) % segments, 1 + (rings - 2) * segments + j]
        )
    for i in range(rings - 2):
        for j in range(segments):
            a, b = 1 + i * segments + j, 1 + i * segments + (j + 1) % segments
            c, d = a + segments, b + segments
            tri += [[a, c, b], [b, c, d]]
    return np.array(v), np.array(tri)


def _audit_context(seed):
    from scipy.spatial import Delaunay

    rng = np.random.default_rng(seed)
    interior = rng.uniform(-0.02, 0.02, (300, 3))
    cells = Delaunay(interior).simplices
    edges = interior[cells[:, :3]] - interior[cells[:, 3:]]
    cells = cells[np.abs(np.linalg.det(edges)) > 1e-12]
    shell, epicardium = _sphere(np.zeros(3), 0.03)
    context = {"epicardial_triangles": epicardium + len(interior), "myocardium_cells": cells}
    blocks = [interior, shell]
    for k, name in enumerate(("LV", "RV", "LA", "RA")):
        vertices, triangles = _sphere(rng.uniform(-0.01, 0.01, 3), 0.008 + 0.002 * k, 7 + k, 10)
        context[f"cavity_{name}"] = triangles + sum(len(x) for x in blocks)
        blocks.append(vertices)
    context["positions_m"] = np.vstack(blocks)
    return context


def _network(seed, segments=4):
    from cardioforger.anatomy.vascular import Junction, Segment, VascularNetwork

    rng = np.random.default_rng(seed)
    junctions, edges = {}, {}
    for k in range(segments):
        start = rng.uniform(-0.035, 0.035, 3)
        points = start + np.cumsum(rng.normal(size=(30, 3)) * 0.0012, axis=0)
        for tag, point in ((f"a{k}", points[0]), (f"b{k}", points[-1])):
            junctions[tag] = Junction(tag, point, tag)
        edges[f"s{k}"] = Segment(
            f"s{k}", f"v{k}", f"s{k}", "coronary_artery", f"a{k}", f"b{k}", points,
            np.full(30, 0.0008), 0.0002, "analytic",
        )  # fmt: skip
    return VascularNetwork(junctions, edges)


def _audit_reference(network, context):
    """``audit_network`` before the heart-only objects were shared: every object built per call
    from the public functions that the old body called."""
    from cardioforger.anatomy import vascular_audit as A
    from cardioforger.anatomy.vascular_geometry import stations

    positions = np.asarray(context["positions_m"])
    epi = np.asarray(context["epicardial_triangles"])
    selected = [
        e
        for e in network.segments.values()
        if e.kind == "coronary_artery" and "takeoff" not in e.id
    ]
    samples = {e.id: A.sample_segment(e) for e in selected}
    all_points = np.concatenate(list(samples.values()))
    myo = int(A.inside_tetrahedra(all_points, positions, context["myocardium_cells"]).sum())
    cavity = {
        name: int(A.inside_closed_surface(all_points, positions, context[f"cavity_{name}"]).sum())
        for name in ("LV", "RV", "LA", "RA")
    }
    base, normal, distance = A.SurfaceDistance(positions, epi).query(
        all_points, feature_normals=True
    )
    gap = ((all_points - base) * normal).sum(1)
    radii, walls = [], []
    for edge in selected:
        s = stations(edge.points_m)
        target = np.linspace(0, s[-1], len(samples[edge.id]))
        radii.append(np.interp(target, s, edge.radius_m))
        walls.append(np.full(len(target), edge.wall_m))
    clearance = distance - np.concatenate(radii) - np.concatenate(walls)
    return myo, cavity, gap, clearance


def test_audit_network_shares_the_heart_screen_and_keeps_every_number():
    from cardioforger.anatomy import vascular_audit as A

    A._SCREENS.clear()
    context = _audit_context(0)
    seen = set()
    for seed in (1, 2, 3):
        network = _network(seed)
        report = A.audit_network(network, context)
        myo, cavity, gap, clearance = _audit_reference(network, context)
        assert report["inside_native_myocardium_samples"] == myo
        assert report["inside_chamber_samples"] == cavity
        assert report["minimum_signed_epicardial_face_gap_m"] == float(gap.min())
        assert report["minimum_epicardial_wall_clearance_m"] == float(clearance.min())
        assert report["samples_more_than_0_2mm_inside_epicardium"] == int((gap < -0.0002).sum())
        seen.add(id(A.heart_screen(context)))
    assert len(seen) == 1 and sum(cavity.values()) + myo > 0  # one screen, and the audit bites


def test_heart_screen_is_keyed_by_content_and_keeps_the_last_hearts():
    from cardioforger.anatomy import vascular_audit as A

    A._SCREENS.clear()
    first = _audit_context(0)
    screen = A.heart_screen(first)
    copy = {k: np.array(v) for k, v in first.items()}  # equal content, other arrays
    assert A.heart_screen(copy) is screen
    changed = dict(first, positions_m=first["positions_m"] + 1e-9)
    other = A.heart_screen(changed)
    assert other is not screen
    for seed in (5, 6):
        A.heart_screen(_audit_context(seed))
    assert len(A._SCREENS) == A.SCREENS_KEPT
    assert A.heart_screen(first) is not screen  # evicted, made again from the same content


def test_heart_parts_of_equal_hearts_are_made_once(monkeypatch):
    from cardioforger.components.ct_mesh import coronary_qa as Q
    from cardioforger.imaging import parts as P
    from cardioforger.imaging.scene import coronaries

    made = []
    monkeypatch.setattr(
        P.MeshParts, "from_arrays", staticmethod(lambda *a, **k: made.append("parts") or object())
    )
    monkeypatch.setattr(coronaries, "load_coronary_spec", lambda: None)
    monkeypatch.setattr(
        coronaries, "build_coronaries", lambda *a, **k: made.append("scene") or object()
    )
    Q._HEART_PARTS.clear()
    rng = np.random.default_rng(0)
    heart = {
        "triangles": rng.integers(0, 50, (20, 3)),
        "surface_ids": rng.integers(1, 4, 20),
        "cells": rng.integers(0, 50, (30, 4)),
        "labels": rng.integers(30, 34, 30),
    }
    nodes = rng.normal(size=(50, 3))
    first = Q._heart_parts(heart, nodes)
    again = Q._heart_parts({k: np.array(v) for k, v in heart.items()}, nodes.copy())
    assert again[0] is first[0] and again[1] is first[1]
    assert made == ["parts", "scene"]
    Q._heart_parts(heart, nodes + 1e-12)
    assert made == ["parts", "scene"] * 2 and len(Q._HEART_PARTS) == Q.HEART_PARTS_KEPT


@pytest.mark.parametrize("h", [0.3, np.float64(0.123), 1.0])
def test_signed_distance_derivatives_match_numpy_in_shared_file(tmp_path, h):
    sd = np.random.default_rng(517).normal(size=(31, 2, 57)).astype(np.float32)[:, :, ::-1]
    out = np.memmap(tmp_path / "derivatives", mode="w+", dtype=np.float32, shape=(3, *sd.shape))
    assert G._field_gradient(sd, h, out) is out
    expected = np.array(np.gradient(sd, h))
    np.testing.assert_array_equal(expected.view(np.uint32), out.view(np.uint32))
