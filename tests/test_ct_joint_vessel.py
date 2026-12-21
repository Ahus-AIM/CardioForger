"""Structured vessel rebuild helpers (synthetic tubes, no case data)."""

import numpy as np
import pytest

from cardioforger.components.ct_mesh import joint_vessel as V


def _cylinder(radius=5.0, length=20.0, around=24, rows=12):
    th = np.linspace(0, 2 * np.pi, around, endpoint=False)
    z = np.linspace(0, length, rows + 1)
    pts = np.array([[radius * np.cos(a), radius * np.sin(a), zz] for zz in z for a in th])
    tri = []
    for i in range(rows):
        for j in range(around):
            a, b = i * around + j, i * around + (j + 1) % around
            c, d = a + around, b + around
            tri += [(a, b, d), (a, d, c)]
    return pts, np.array(tri)


def _line(length=20.0, step=1.0):
    z = np.arange(0, length + 1e-9, step)
    return np.c_[np.zeros_like(z), np.zeros_like(z), z]


def test_rmf_frames_orthonormal_on_a_bend():
    s = np.linspace(0, np.pi / 2, 60)
    p = np.c_[30 * np.cos(s), 30 * np.sin(s), 5 * s]
    t, e1, e2 = V.rmf_frames(p)
    for a, b in ((t, e1), (t, e2), (e1, e2)):
        assert np.abs(np.einsum("ij,ij->i", a, b)).max() < 1e-9
    assert np.allclose(np.linalg.norm(e1, axis=1), 1)


def test_fourier_radius_and_area():
    c = np.array([[4.0, 0, 0, 0.5, 0.0]])
    theta = np.linspace(0, 2 * np.pi, 2000, endpoint=False)[None]
    r = V.fourier_radius(c, theta)[0]
    numeric = 0.5 * np.sum(r**2) * (2 * np.pi / 2000)
    seg = V.Segment("a", _line(2, 1)[:1], c, np.ones(1))
    assert V.section_area(seg)[0] == pytest.approx(numeric, rel=1e-6)


def test_fit_sections_recovers_a_cylinder():
    pts, tri = _cylinder(radius=6.0, around=96, rows=40)
    cl = _line(20.0) + np.array([0.4, -0.3, 0])  # off-center start: the fit re-centers
    p, sec = V.fit_sections(cl[3:-3], pts, tri, harmonics=2, rays=48)
    assert np.abs(p[:, :2]).max() < 0.15
    assert np.abs(sec[:, 0] - 6.0).max() < 0.05
    assert np.abs(sec[:, 1:]).max() < 0.1


def test_segment_sdf_sign_and_dome():
    seg = V.Segment(
        "b",
        _line(10.0),
        np.c_[np.full(11, 2.0), np.zeros((11, 2))],
        np.ones(11),
        start="inside",
        end="round",
    )
    q = np.array([[0, 0, 5.0], [3, 0, 5.0], [0, 0, 11.5], [0, 0, 12.5]])
    phi = V._segment_sdf(seg, q, 0.0)
    assert phi[0] == pytest.approx(-2.0, abs=0.05)
    assert phi[1] == pytest.approx(1.0, abs=0.05)
    assert phi[2] < 0 < phi[3]  # spherical dome of radius 2 beyond the end point


def test_extrude_wall_positive_tets_and_planar_ring():
    pts, tri = _cylinder()
    # (a, b, d) with a -> b counter-clockwise and d above: normals point out of the lumen
    loop = np.arange(24)
    rings = [dict(nodes=loop, normal=np.array([0, 0, -1.0]))]
    w = V.extrude_wall(pts, tri, np.full(len(pts), 1.0), rings)
    p = w["nodes"][w["cells"]]
    vol = np.einsum("ij,ij->i", np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0]), p[:, 3] - p[:, 0])
    assert (vol > 0).all() and len(w["cells"]) == 3 * len(tri)
    outer_ring = w["nodes"][loop + len(pts)]
    assert np.allclose(outer_ring[:, 2], 0.0)
    assert np.allclose(np.linalg.norm(outer_ring[:, :2], axis=1), 6.0, atol=0.02)
    total = np.abs(vol).sum() / 6
    assert total == pytest.approx(np.pi * (36 - 25) * 20, rel=0.03)


def test_boundary_loops_cap_and_zip():
    _, tri = _cylinder(around=12, rows=3)
    loops = V.boundary_loops(tri)
    assert sorted(len(lp) for lp in loops) == [12, 12]
    cap = V.cap_triangles(loops[0])
    assert len(cap) == 10 and len(np.unique(cap)) == 12
    a = np.arange(12)
    b = np.arange(16) + 100
    xa = np.c_[np.cos(a * np.pi / 6), np.sin(a * np.pi / 6), np.zeros(12)]
    xb = np.c_[
        1.2 * np.cos(np.arange(16) * np.pi / 8),
        1.2 * np.sin(np.arange(16) * np.pi / 8),
        np.zeros(16),
    ]
    strip = V.zip_loops(xa, a, xb, b)
    assert len(strip) == 28
    e = np.concatenate([strip[:, [0, 1]], strip[:, [1, 2]], strip[:, [2, 0]]])
    assert len(np.unique(e, axis=0)) == len(e)  # consistently oriented, no duplicate edge


def test_section_target_moves_radially_only():
    seg = V.Segment("r", _line(10.0), np.c_[np.full(11, 3.0), np.zeros((11, 2))], np.ones(11))
    x = np.array([[2.0, 0, 4.0], [0, 4.5, 6.0]])
    y = V.section_target(seg, x)
    assert np.allclose(np.linalg.norm(y[:, :2], axis=1), 3.0)
    assert np.allclose(y[:, 2], x[:, 2])


def test_flip_improve_removes_a_sliver_by_2_3_flip():
    x = np.array(
        [[0, 0, 0], [1, 0, 0], [0.5, 0.9, 0], [0.5, 0.3, 0.02], [0.5, 0.3, 1.0], [0.5, 0.3, -1.0]],
        float,
    )
    cells = np.array([[0, 1, 2, 4], [0, 2, 1, 5]])
    p = x[cells]
    vol = np.einsum("ij,ij->i", np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0]), p[:, 3] - p[:, 0])
    cells[vol < 0] = cells[vol < 0][:, [1, 0, 2, 3]]
    ok, _ = V._quality_ok(x, cells, 4.0, 0.04)
    assert ok.all()  # good pair: nothing to do
    out, _, flips = V.flip_improve(x, cells, np.ones(len(cells), bool))
    assert flips == 0 and len(out) == 2


def _wall(radius=5.0):
    pts, tri = _cylinder(radius=radius)
    return V.extrude_wall(pts, tri, np.full(len(pts), 1.0), [])


def test_surface_bumps_finds_and_flattens_a_spike_only():
    w = _wall()
    x, c = w["nodes"].copy(), w["cells"]
    n_in = len(x) // 2
    v = n_in + 6 * 24 + 3  # an outer node mid-tube
    assert V.surface_bumps(x, c, np.arange(len(x))) == []  # a smooth curved tube has none
    x[v, :2] *= 1.25
    found = V.surface_bumps(x, c, np.arange(len(x)))
    assert [d["node"] for d in found] == [v]
    x2, moved = V.flatten_bumps(x, c, [v], np.zeros(len(x), bool))
    assert moved and V.surface_bumps(x2, c, np.arange(len(x))) == []


def test_relax_slivers_keeps_surface_nodes_in_their_tangent_plane():
    w = _wall()
    x, c = w["nodes"].copy(), w["cells"]
    v = len(x) // 2 + 6 * 24 + 3
    x0 = x.copy()
    x2, _rep = V.relax_slivers(
        x, c, np.zeros(len(x), bool), np.zeros(len(x), bool), 89.0, 0.99, samples=200, rounds=1
    )
    n = x0[v].copy()
    n[2] = 0
    n /= np.linalg.norm(n)
    edge = np.linalg.norm(x0[v] - x0[v + 1])
    assert abs(np.dot(x2[v] - x0[v], n)) <= 0.05 * edge * 1.5 + 1e-9
    assert np.linalg.norm(x2 - x0, axis=1).max() <= 0.5 + 0.05 * 3 + 1e-9


def test_zip_by_angle_closes_a_strip_between_jagged_and_coarse_loops():
    from cardioforger.components.ct_mesh import joint_stub as JS

    th_a = np.linspace(0, 2 * np.pi, 40, endpoint=False)
    th_b = np.linspace(0, 2 * np.pi, 14, endpoint=False)
    za = 0.4 * (np.arange(40) % 2)  # jagged along the axis
    xa = np.c_[5 * np.cos(th_a), 5 * np.sin(th_a), za]
    xb = np.c_[5 * np.cos(th_b), 5 * np.sin(th_b), np.full(14, 3.0)]
    x = np.vstack([xa, xb])
    strip = JS.zip_by_angle(x, np.arange(40), np.arange(40, 54), np.zeros(3), np.array([0, 0, 1.0]))
    assert len(strip) == 54
    e = np.sort(np.concatenate([strip[:, [0, 1]], strip[:, [1, 2]], strip[:, [2, 0]]]), 1)
    _, cnt = np.unique(e, axis=0, return_counts=True)
    assert set(cnt.tolist()) <= {1, 2} and (cnt == 1).sum() == 54  # two open loops, manifold


def test_widen_limiter_spreads_a_point_restriction_smoothly():
    pts, tri = _cylinder()
    f = np.ones(len(pts))
    f[6 * 24 + 3] = 0.0
    w = V.widen_limiter(f, tri, 2, 4)
    assert w[6 * 24 + 3] == 0.0 and (w <= 1).all()
    assert (w < 0.999).sum() > 10  # a neighborhood, not a single node


def test_repair_bumps_fairs_a_notch_and_its_uneven_ring():
    w = _wall()
    x, c = w["nodes"].copy(), w["cells"]
    v = len(x) // 2 + 6 * 24 + 3
    x[v, :2] *= 1.2
    x[v + 1, :2] *= 1.05  # an uneven ring: flattening the node alone leaves a bump nearby
    frozen = np.zeros(len(x), bool)
    frozen[: len(x) // 2] = True  # the inner surface stays
    x2, c2, rep = V.repair_bumps(x, c, np.arange(len(x)), frozen)
    assert rep["before"] and rep["after"] == []
    assert np.allclose(x2[: len(x) // 2], x[: len(x) // 2])
    ok, _ = V._quality_ok(x2, c2, 4.0, 0.04)
    assert ok.all()


_EMPTY_SURFACES = {"triangles": np.zeros((0, 3), int), "surface_ids": np.zeros(0, int)}


def test_stub_rebuild_attempts_keep_the_historical_sequence_first(monkeypatch):
    from cardioforger.components.ct_mesh import joint_stub as JS

    att = JS.rebuild_attempts()
    historic = [(1.0, m, s) for s in (False, True) for m in (1.0, 2.0, 3.0, 4.5, 6.0)]
    assert att[:10] == historic and att[10][0] > 1.0  # deeper trims only follow all ten

    calls = []
    selected_table = JS.VT.DEFAULT

    def fake(mesh, group, p, log=print, *, table=None):
        assert table is selected_table
        calls.append((p.cut_offset_mm, p.start_margin_mm, p.flatten_surface_nodes))
        if len(calls) < 3:
            raise ValueError(f"{group}: TetGen failed on the stub shell (x)")
        return dict(_EMPTY_SURFACES), {"group": group}

    monkeypatch.setattr(JS, "rebuild_stub", fake)
    _out, rep = JS.rebuild_stub_robust(
        _EMPTY_SURFACES, "PV4", log=lambda *a: None, table=selected_table
    )
    assert calls == att[:3] and rep["start_margin_mm"] == 3.0
    assert "cut_offset_mm" not in rep  # default trim: the record is unchanged

    calls.clear()

    def fail_ten(mesh, group, p, log=print, *, table=None):
        calls.append(p.cut_offset_mm)
        if len(calls) <= 10:
            raise ValueError(f"{group}: TetGen failed on the stub shell (x)")
        return dict(_EMPTY_SURFACES), {}

    monkeypatch.setattr(JS, "rebuild_stub", fail_ten)
    _, rep = JS.rebuild_stub_robust(_EMPTY_SURFACES, "PV4", log=lambda *a: None)
    assert rep["cut_offset_mm"] == 2.0 and rep["start_margin_mm"] == 1.0


def test_a_rebuild_that_repeats_a_surface_triangle_is_a_failed_attempt(monkeypatch):
    from cardioforger.components.ct_mesh import joint_stub as JS

    clean = {"triangles": np.array([[0, 1, 2], [1, 2, 3]]), "surface_ids": np.array([133, 133])}
    dup = {"triangles": np.array([[0, 1, 2], [2, 1, 0]]), "surface_ids": np.array([133, 133])}
    same = {"triangles": np.array([[0, 1, 2], [2, 1, 0]]), "surface_ids": np.array([133, 132])}
    assert JS.repeated_triangles(clean) == 0 and JS.repeated_triangles(dup) == 1
    assert JS.repeated_triangles(same) == 0  # different surfaces may share a triangle
    seen = []

    def fake(mesh, group, p, log=print, *, table=None):
        seen.append(p.start_margin_mm)
        return (dup if len(seen) < 3 else clean), {"group": group}

    monkeypatch.setattr(JS, "rebuild_stub", fake)
    _, rep = JS.rebuild_stub_robust(clean, "PV3", log=lambda *a: None)
    assert seen == [1.0, 2.0, 3.0] and rep["start_margin_mm"] == 3.0


def test_stub_relaxation_never_adds_boundary_crossings(monkeypatch):
    from cardioforger.components.ct_mesh import joint_stub as JS
    from cardioforger.components.ct_mesh import joint_vessel as V

    pytest.importorskip("pymeshlab")
    # two tetrahedra, apex of the upper one 0.1 mm above the lower one's face
    x = np.array(
        [
            [0, 0, 0],
            [4, 0, 0],
            [0, 4, 0],
            [0, 0, 4],
            [1, 1, 0.1],
            [5, 1, 3],
            [1, 5, 3],
            [1, 1, 3.5],
            [50, 0, 0],
            [54, 0, 0],
            [50, 4, 0],
            [50, 0, 4],
        ],
        float,
    )
    cells = np.array([[0, 1, 2, 3], [4, 5, 6, 7], [8, 9, 10, 11]])
    on_surface_frozen = []

    def fake(x, cells, frozen, is_heart, *a, **k):
        on_surface_frozen.append(bool(frozen[4]))
        y = x.copy()
        if not frozen[4]:
            y[4] = [1, 1, -0.5]  # the apex passes through the face of the other tetrahedron
        return y, {"moved_nodes": [4] if not frozen[4] else []}

    monkeypatch.setattr(V, "relax_slivers", fake)
    frozen = np.zeros(12, bool)
    y, rr, mode = JS.relax_keeping_surface_clean(x, cells, frozen, ~frozen)
    assert mode == "crossing-nodes-reverted" and on_surface_frozen == [False]
    assert np.array_equal(y, x) and rr["moved_nodes"] == []

    # a relaxation that moves a crossing node and a harmless one: the crossing node is put back
    # (orientation of the tetrahedra is positive in both), the harmless one stays moved
    def mixed(x, cells, frozen, is_heart, *a, **k):
        y = x.copy()
        y[4] = [1, 1, -0.5]
        y[11] += 0.1
        return y, {"moved_nodes": [4, 11]}

    monkeypatch.setattr(V, "relax_slivers", mixed)
    y, rr, mode = JS.relax_keeping_surface_clean(x, cells, frozen, ~frozen)
    assert mode == "crossing-nodes-reverted" and rr["moved_nodes"] == [11]
    assert np.array_equal(y[4], x[4]) and np.allclose(y[11], x[11] + 0.1)

    def always(x, cells, frozen, is_heart, *a, **k):
        y = x.copy()
        y[4] = [1, 1, -0.5]
        y[11] = [50, 0, -4]  # inverts the far tetrahedron: the relaxation cannot be kept
        return y, {"moved_nodes": [4, 11]}

    monkeypatch.setattr(V, "relax_slivers", always)
    y, rr, mode = JS.relax_keeping_surface_clean(x, cells, frozen, ~frozen)
    assert mode == "none" and np.array_equal(y, x)

    def harmless(x, cells, frozen, is_heart, *a, **k):
        y = x.copy()
        y[7] += 0.1
        return y, {"moved_nodes": [7]}

    monkeypatch.setattr(V, "relax_slivers", harmless)
    y, rr, mode = JS.relax_keeping_surface_clean(x, cells, frozen, ~frozen)
    assert mode == "free" and rr["moved_nodes"] == [7]


def test_bump_flattening_and_bump_repair_never_add_boundary_crossings(monkeypatch):
    from cardioforger.components.ct_mesh import joint_stub as JS
    from cardioforger.components.ct_mesh import joint_vessel as V

    pytest.importorskip("pymeshlab")
    x = np.array(
        [
            [0, 0, 0],
            [4, 0, 0],
            [0, 4, 0],
            [0, 0, 4],
            [1, 1, 0.1],
            [5, 1, 3],
            [1, 5, 3],
            [1, 1, 3.5],
        ],
        float,
    )
    cells = np.array([[0, 1, 2, 3], [4, 5, 6, 7]])
    through = x.copy()
    through[4] = [1, 1, -0.5]
    monkeypatch.setattr(V, "flatten_bumps", lambda x, c, nodes, frozen, **k: (through, [(4, 0.6)]))
    y, moved, kept = JS.flatten_keeping_surface_clean(x, cells, [4], np.zeros(8, bool))
    assert not kept and moved == [] and np.array_equal(y, x)
    harmless = x.copy()
    harmless[7] += 0.1

    # two bumps: one crosses, one is harmless; the harmless one is still flattened
    def two(x, c, nodes, frozen, **k):
        y = x.copy()
        if 4 in nodes:
            y[4] = through[4]
        if 7 in nodes:
            y[7] = harmless[7]
        return y, [(n, 0.1) for n in nodes]

    monkeypatch.setattr(V, "flatten_bumps", two)
    y, moved, kept = JS.flatten_keeping_surface_clean(x, cells, [4, 7], np.zeros(8, bool))
    assert not kept and moved == [(7, 0.1)]
    assert np.array_equal(y[4], x[4]) and np.array_equal(y[7], harmless[7])
    monkeypatch.setattr(V, "flatten_bumps", lambda x, c, nodes, frozen, **k: (harmless, [(7, 0.1)]))
    y, moved, kept = JS.flatten_keeping_surface_clean(x, cells, [7], np.zeros(8, bool))
    assert kept and moved == [(7, 0.1)] and np.array_equal(y, harmless)

    monkeypatch.setattr(V, "repair_bumps", lambda x, c, nodes, frozen: (through, c, {"n": 1}))
    y, _c, rep = JS.repair_bumps_keeping_surface_clean(x, cells, [4], np.zeros(8, bool))
    assert "reverted" in rep and np.array_equal(y, x) and rep["n"] == 1
    monkeypatch.setattr(V, "repair_bumps", lambda x, c, nodes, frozen: (harmless, c, {"n": 1}))
    y, _c, rep = JS.repair_bumps_keeping_surface_clean(x, cells, [7], np.zeros(8, bool))
    assert "reverted" not in rep and np.array_equal(y, harmless)


def test_stub_rebuild_stops_on_interface_error_and_when_nothing_works(monkeypatch):
    from cardioforger.components.ct_mesh import joint_stub as JS

    n = []

    def iface(mesh, group, p, log=print, *, table=None):
        n.append(1)
        raise ValueError(f"{group}: interface has 3 loops, expected 2")

    monkeypatch.setattr(JS, "rebuild_stub", iface)
    with pytest.raises(ValueError, match="interface has"):
        JS.rebuild_stub_robust(_EMPTY_SURFACES, "PA", log=lambda *a: None)
    assert len(n) == 1  # independent of the attempt: no retries

    def never(mesh, group, p, log=print, *, table=None):
        raise ValueError(f"{group}: TetGen failed on the stub shell (x)")

    monkeypatch.setattr(JS, "rebuild_stub", never)
    with pytest.raises(ValueError, match="no stub rebuild attempt worked"):
        JS.rebuild_stub_robust(_EMPTY_SURFACES, "PA", log=lambda *a: None)


def test_funnel_stub_whose_interface_flare_crosses_the_first_strip_is_rebuilt():
    """PV4 of the case 250 v6 remesh: the old stub is a 25 mm funnel and its ragged interface
    reaches 2.5 mm beyond the loop; the first strip crosses it at every margin of the earlier
    sequence, and a 2 mm trim moves the interface past the flare."""
    pytest.importorskip("pymeshlab")
    pytest.importorskip("tetgen")
    from cardioforger.components.ct_mesh import joint_stub as JS
    from cardioforger.core.artifacts import artifact_root

    case = artifact_root() / "cardiac/ct-openings/dev/run-veins/work/aorta.npz"
    if not case.is_file():
        pytest.skip("regression case not available")
    m = dict(np.load(case, allow_pickle=True))
    with pytest.raises(ValueError, match="TetGen failed"):
        JS.rebuild_stub(m, "PV4", JS.StubParameters(), log=lambda *a: None)
    _out, rep = JS.rebuild_stub_robust(m, "PV4", log=lambda *a: None)
    assert rep["cut_offset_mm"] == 2.0 and rep["new_tets"] > 0 and rep["steiner_points"] == 0
    # PV3 of the same heart: margin 2.0 passes TetGen but repeats a triangle of surface 133
    # (contract surface_overlaps); the attempt is refused and margin 3.0 is taken, as on v5
    _out, rep = JS.rebuild_stub_robust(m, "PV3", log=lambda *a: None)
    assert rep["start_margin_mm"] == 3.0 and "cut_offset_mm" not in rep


def test_cs_stub_junction_slivers_are_relaxed_within_the_stub_caps_on_the_v6_site():
    """Case 250 v6 (remesh of the filled input), CS bore at the rule's site: flips leave two
    junction tets below the 4 deg / 0.04 floor (two tets of the bore-rim strip between the
    epicardial patch and the first outer ring). The bounded relaxation of the stubs stage (old
    nodes <= 0.2 mm plus a 5% normal share, own nodes <= 0.6 mm, lumen/cap/end ring exact)
    clears them; a stub that needs no relaxation does not move a node (v5 reproduces byte for
    byte)."""
    pytest.importorskip("tetgen")
    from cardioforger.components.ct_mesh import bores as Bo
    from cardioforger.components.ct_mesh import cs_stub as CS
    from cardioforger.components.ct_mesh import joint_remesh as J
    from cardioforger.core.artifacts import artifact_root

    case = artifact_root() / "cardiac/ct-openings/v6/dev-tail/work/tagged_before_cs_stub.npz"
    if not case.is_file():
        pytest.skip("regression case not available")
    m = dict(np.load(case, allow_pickle=True))
    prm = CS.CSStubParameters(
        max_curvature_x_radius=0.5, length_mm=(10.0, 15.0), min_gap_mm=0.3, gap_exempt_mm=1.0
    )
    out, rep = CS.build_cs_stub(m, prm, Bo.BoreParameters(), log=lambda *a: None)
    assert rep["new_below_floor_before_repair"] == 5 and rep["flips"] == 3
    assert rep["relax_moved"] > 0 and rep["new_below_floor"] == 0
    x0, x1 = m["nodes"] * 1e3, out["nodes"] * 1e3
    moved = np.linalg.norm(x1[: len(x0)] - x0, axis=1)
    # old nodes (epicardium, atrial wall): cap ball plus a normal share of 5% of an edge (< 3 mm)
    assert moved.max() <= prm.relax_old_mm + 0.05 * 3.0 + 1e-9
    fl = J.RemeshParameters()
    assert not J.below_floor(x1, out["cells"], fl.floor_dihedral_deg, fl.floor_ratio).any()
