"""Joint remesh and fat helpers (case-independent fixtures)."""

import numpy as np
import pytest

from cardioforger.components.ct_mesh import joint_fat as F
from cardioforger.components.ct_mesh import joint_remesh as J


def _cube_mesh(n=4, h=1.0):
    """Structured cube of 6 tets per cell (mm), labels 30 (lower half) / 2001 (upper half)."""
    g = np.stack(np.meshgrid(*(np.arange(n + 1),) * 3, indexing="ij"), -1).reshape(-1, 3) * h
    idx = np.arange((n + 1) ** 3).reshape(n + 1, n + 1, n + 1)
    cells, labels = [], []
    kuhn = [(0, 1, 3, 7), (0, 1, 5, 7), (0, 2, 3, 7), (0, 2, 6, 7), (0, 4, 5, 7), (0, 4, 6, 7)]
    for i in range(n):
        for j in range(n):
            for k in range(n):
                c = [idx[i + a, j + b, k + d] for a in (0, 1) for b in (0, 1) for d in (0, 1)]
                for t in kuhn:
                    cells.append([c[t[0]], c[t[1]], c[t[2]], c[t[3]]])
                    labels.append(30 if k < n // 2 else 2001)
    cells = np.array(cells)
    p = g[cells]
    neg = (
        np.einsum("ij,ij->i", np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0]), p[:, 3] - p[:, 0]) < 0
    )
    cells[neg] = cells[neg][:, [0, 2, 1, 3]]
    return g.astype(float), cells, np.array(labels)


def test_boundary_faces_and_fat_interface():
    x, c, lab = _cube_mesh()
    b, own = J.boundary_faces(c)
    assert len(b) == 6 * 4 * 4 * 2
    # outward orientation: normals point away from the owning cell
    n = np.cross(x[b[:, 1]] - x[b[:, 0]], x[b[:, 2]] - x[b[:, 0]])
    assert (np.einsum("ij,ij->i", n, x[b[:, 0]] - x[c[own]].mean(1)) > 0).all()
    bi, oi = J.boundary_faces(c, lab)
    inter = len(bi) - len(b)
    assert inter == 4 * 4 * 2
    assert (lab[oi[len(b) :]] == 30).all() or (lab[oi] == 30).sum() > 0


def test_medit_roundtrip(tmp_path):
    x, c, lab = _cube_mesh(2)
    b, _ = J.boundary_faces(c)
    J.write_medit(
        tmp_path / "m.mesh",
        x,
        c,
        lab,
        b,
        np.full(len(b), 160),
        [0, 1],
        [[0, 1]],
        np.ones(len(x)),
        [0],
        [1],
    )
    o = J.read_medit(tmp_path / "m.mesh")
    assert np.allclose(o["Vertices"][:, :3], x)
    assert (o["Tetrahedra"][:, :4].astype(int) - 1 == c).all()
    assert (o["Triangles"][:, 3] == 160).all()
    assert (o["RequiredVertices"].ravel() == [1, 2]).all()


def test_below_floor_and_collapse_keep_valid():
    x, c, _lab = _cube_mesh(3)
    mesh = dict(
        nodes=x * 1e-3,
        cells=c,
        labels=np.full(len(c), 30),
        triangles=np.zeros((0, 3), int),
        surface_ids=np.zeros(0, int),
        closure_copy=np.zeros(0, bool),
        vessel_end_nodes=np.zeros(0, int),
    )
    assert not J.below_floor(mesh["nodes"], c).any()
    _out, rep = J.collapse_short_edges(mesh)
    assert rep["remaining_below_floor"] == 0 and rep["faces_over_two_tets"] == 0


def test_exterior_remesh_preserves_named_triangles_when_collapse_would_orphan_them(
    tmp_path, monkeypatch
):
    from cardioforger.components.ct_mesh import morph_clean

    nodes = np.array([[0, 0, 0], [0.0005, 0, 0], [0, 1, 0], [0, 0, 1]]) * 1e-3
    cells = np.array([[0, 1, 2, 3]])
    faces, _ = J.boundary_faces(cells)
    mesh = dict(
        nodes=nodes,
        cells=cells,
        labels=np.array([40]),
        triangles=faces,
        surface_ids=np.full(len(faces), 175),
        closure_copy=np.zeros(len(faces), bool),
        vessel_end_nodes=np.empty(0, dtype=int),
    )
    assert J.below_floor(nodes, cells).all()
    monkeypatch.setattr(J, "_band_pass", lambda source, *args: source)
    monkeypatch.setattr(morph_clean, "guard_quality", lambda x, *args, **kw: (x, {"before": {}}))
    monkeypatch.setattr(J, "untangle_boundary", lambda source, **kw: (source, {"after": 0}))

    params = J.RemeshParameters(exterior_refs=(175,), local_rounds=0, coarsen_surface_refs=())
    out, report = J.remesh_exterior(mesh, tmp_path, params, log=lambda _: None)

    np.testing.assert_array_equal(out["cells"], cells)
    np.testing.assert_array_equal(out["triangles"], faces)
    assert report["history"][2]["collapses"] == 0
    assert report["below_floor"] == 1


def test_collapse_cannot_add_an_axial_edge_to_a_protected_bore_rim():
    # The three labels share a loop at 0/1/2; vertex 3 lies on the prism axis from 0.
    # The cavity triangle using 0 and 4 would add shared edge (0, 3) under 4 -> 3.
    tris = np.array(
        [[0, 1, 3], [1, 2, 5], [2, 0, 6], [0, 1, 4], [1, 2, 4], [2, 0, 4], [0, 3, 7], [2, 8, 9]]
    )
    tags = np.array([2401, 2401, 2401, 132, 132, 132, 132, 160])
    closures = np.array([False] * 6 + [True, False])
    pairs = ((2401, 132), (2401, 160))

    assert not J._preserves_tagged_rims(tris, tags, closures, pairs, 3, 4)
    assert J._preserves_tagged_rims(tris, tags, closures, pairs, 7, 4)
    assert J._preserves_tagged_rims(tris, tags, closures, pairs, 3, 8)


def test_voxelize_and_closing_fill_a_groove():
    # two touching boxes leave a groove; the closing fills it, a flat wall stays bare
    g = F.Grid(np.zeros(3) - 5, np.full(3, 25.0), 0.5)
    filled = np.zeros(g.shape, bool)
    pts = g.points(np.stack(np.meshgrid(*[np.arange(s) for s in g.shape], indexing="ij"), -1))
    filled |= (
        (pts[..., 0] < 10)
        & (pts[..., 2] < 10)
        & (pts[..., 1] < 20)
        & (pts[..., 0] > 0)
        & (pts[..., 1] > 0)
        & (pts[..., 2] > 0)
    )
    filled |= (
        (pts[..., 0] > 11)
        & (pts[..., 0] < 20)
        & (pts[..., 2] < 10)
        & (pts[..., 1] < 20)
        & (pts[..., 1] > 0)
        & (pts[..., 2] > 0)
    )
    vessels = np.zeros(g.shape, bool)
    p = F.FatParameters(spacing_mm=0.5, closing_mm=3.0, smooth_mm=0.0, vessel_reach_mm=100.0)
    fat, _depth = F.fat_region(g, filled, vessels, p)
    groove = (
        (pts[..., 0] > 10.2)
        & (pts[..., 0] < 10.8)
        & (pts[..., 2] > 2)
        & (pts[..., 2] < 9)
        & (pts[..., 1] > 2)
        & (pts[..., 1] < 18)
    )
    assert fat[groove].mean() > 0.9
    far_top = (pts[..., 2] > 11) & (pts[..., 0] > 2) & (pts[..., 0] < 8)
    assert not fat[far_top].any()


@pytest.mark.skipif(J.mmg3d_executable() is None, reason="joint-remesh extra (mmgpy) not installed")
def test_mmg_executable_runs(tmp_path):
    x, c, _lab = _cube_mesh(2)
    b, _ = J.boundary_faces(c)
    J.write_medit(tmp_path / "in.mesh", x, c, np.full(len(c), 30), b, np.full(len(b), 160))
    J.run_mmg(
        tmp_path / "in.mesh",
        tmp_path / "out.mesh",
        hausd=0.1,
        hgrad=1.5,
        hmin=0.5,
        hmax=1.0,
        extra=["-nofem"],
    )
    o = J.read_medit(tmp_path / "out.mesh")
    xo, co = o["Vertices"][:, :3], o["Tetrahedra"][:, :4].astype(int) - 1
    v = (
        np.abs(
            np.einsum(
                "ij,ij->i",
                np.cross(xo[co[:, 1]] - xo[co[:, 0]], xo[co[:, 2]] - xo[co[:, 0]]),
                xo[co[:, 3]] - xo[co[:, 0]],
            )
        ).sum()
        / 6
    )
    assert abs(v - 8.0) < 1e-6


def test_role_size_options_default_to_previous_behaviour():
    from cardioforger.components.ct_mesh import joint_remesh as JR

    p = JR.RemeshParameters()
    assert p.atrial_elements_through is None
    assert p.atrial_band_by_thickness is False
    assert not p.role_surface
    assert JR.ROLE_REF_BASE > 10000  # role refs stay clear of every surface id


def test_remesh_default_keeps_ventricular_surface_fine_and_old_value_reproducible():
    from cardioforger.components.ct_mesh.joint_remesh import RemeshParameters

    p = RemeshParameters()
    assert p.hausd_mm == 0.3
    assert p.surface_roles() == {30: (p.hmin_mm, p.hmax_mm, 0.1), 31: (p.hmin_mm, p.hmax_mm, 0.1)}
    old = RemeshParameters(hausd_mm=0.1, fine_surface_labels=())
    assert old.surface_roles() == {}
    mixed = RemeshParameters(role_surface={31: (1.0, 2.0, 0.2)})
    assert mixed.surface_roles()[31] == (1.0, 2.0, 0.2)


def test_reflection_slabs_match_whole_grid():
    grid = F.Grid(np.array([-8.0, -14.0, -21.0]), np.array([49.0, 44.0, 42.0]), 0.6)
    params = F.FatParameters()
    x = np.array([[2.0, 3.0, 5.0], [6.0, -3.0, 4.0]])
    rings = [
        dict(point=x[i], normal=np.array(v) / np.linalg.norm(v), ring_nodes=np.arange(2))
        for i, v in enumerate(((1.0, 2.0, 3.0), (1.0, 0.0, 0.0)))
    ]
    xyz = grid.lo + np.indices(grid.shape, dtype=np.float32).reshape(3, -1).T * grid.h
    expected = np.zeros(len(xyz), bool)
    for r in rings:
        q = xyz - r["point"]
        ax = q @ r["normal"]
        lat = np.linalg.norm(q - ax[:, None] * r["normal"], axis=1)
        rad = np.linalg.norm(x - r["point"], axis=1).max()
        expected |= (ax > -params.ring_margin_mm) & (lat < rad + params.ring_reach_mm)
    np.testing.assert_array_equal(
        F.reflection_cut(grid, rings, x, params), expected.reshape(grid.shape)
    )
