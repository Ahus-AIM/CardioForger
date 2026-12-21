import numpy as np

from cardioforger.components.ct_mesh import aorta_checks as AC


def _tet_mesh(shift):
    nodes = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1.0]])
    x = np.vstack([nodes, nodes + shift]) * 1e-3
    cells = np.array([[0, 1, 2, 3], [4, 5, 6, 7]])
    return dict(nodes=x, cells=cells, labels=np.array([40, 32]), groups=np.array(["AO", "heart"]))


def test_tube_tissue_overlap_gate():
    assert AC.tube_tissue_overlap(_tet_mesh([3.0, 0, 0]))["passed"]
    rep = AC.tube_tissue_overlap(_tet_mesh([0.2, 0.2, 0.2]))
    assert not rep["passed"] and rep["crossing_pairs"] > 0


def test_tube_tissue_overlap_skips_without_tube():
    m = _tet_mesh([3.0, 0, 0])
    m["groups"] = np.array(["PA", "heart"])
    rep = AC.tube_tissue_overlap(m)
    assert rep["passed"] and "skipped" in rep


def _lumen():
    x = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1.0]]) * 1e-3
    # outward winding, with the valve disk 173 stored facing the other way (out of the LV)
    tri = np.array([[0, 1, 2], [0, 1, 3], [0, 3, 2], [1, 2, 3]])
    return dict(nodes=x, triangles=tri, surface_ids=np.array([173, 175, 175, 176]),
                closure_copy=np.zeros(4, bool))  # fmt: skip


def test_lumen_closure_uses_the_coupling_convention():
    r = AC.lumen_closure(_lumen())
    assert r["passed"] and abs(abs(r["volume_ml"]) - 1e-9 / 6 * 1e6) < 1e-12


def test_lumen_closure_fails_open_or_misoriented():
    m = _lumen()
    m["triangles"] = m["triangles"].copy()
    m["triangles"][0] = m["triangles"][0, ::-1]  # 173 now oriented like the wall: wrong
    assert not AC.lumen_closure(m)["passed"]
    m = _lumen()
    for k in ("triangles", "surface_ids", "closure_copy"):
        m[k] = m[k][1:]
    r = AC.lumen_closure(m)
    assert not r["passed"] and "missing" in r["error"]


def test_tube_tissue_overlap_is_unknown_not_passed_without_cell_groups():
    m = _tet_mesh([3.0, 0, 0])
    del m["groups"]
    rep = AC.tube_tissue_overlap(m)
    assert rep["passed"] is False and "unknown" in rep


def test_tube_tissue_overlap_flags_a_wall_through_a_triangle_it_shares_a_vertex_with():
    # tube: one tetrahedron; tissue: a flat tetrahedron whose face 0-1-2 the tube's edge 3-4 pierces
    nodes = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0.3, 0.3, -1], [0.3, 0.3, 1], [0, 0, 0.5],
                      [1.5, 1.5, 0], [-1.5, 1.5, -2.0]]) * 1e-3  # fmt: skip
    cells = np.array([[0, 3, 4, 5], [0, 1, 2, 6]])
    m = dict(nodes=nodes, cells=cells, labels=np.array([40, 32]), groups=np.array(["AO", "heart"]))
    rep = AC.tube_tissue_overlap(m)
    assert rep["crossing_pairs_sharing_a_vertex"] >= 1
    assert rep["flags"] == ["tube_wall_crosses_triangle_sharing_a_vertex"]
    apart = AC.tube_tissue_overlap(_tet_mesh([3.0, 0, 0]))
    assert apart["crossing_pairs_sharing_a_vertex"] == 0 and apart["flags"] == []
