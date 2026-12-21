import json
from pathlib import Path

import numpy as np

from cardioforger.components.ct_mesh import cap_rims as C
from cardioforger.components.ct_mesh.heart_pipeline import build as B
from cardioforger.components.ct_mesh.volume_gate import volume_gate

CONFIGS = Path(B.__file__).parent / "configs"


def _grid(n=4, h=1e-3):
    g = np.stack(np.meshgrid(*[np.arange(n + 1)] * 3, indexing="ij"), -1).reshape(-1, 3) * h
    idx = np.arange((n + 1) ** 3).reshape((n + 1,) * 3)
    cells = []
    for i in range(n):
        for j in range(n):
            for k in range(n):
                v = [idx[i + a, j + b, k + c] for a in (0, 1) for b in (0, 1) for c in (0, 1)]
                for t in (
                    (0, 1, 3, 7),
                    (0, 1, 5, 7),
                    (0, 2, 3, 7),
                    (0, 2, 6, 7),
                    (0, 4, 5, 7),
                    (0, 4, 6, 7),
                ):
                    cells.append([v[q] for q in t])  # noqa: PERF401
    return g.astype(float), np.array(cells)


def test_volume_gate_passes_a_uniform_mesh_and_fails_micro_tets_and_clusters():
    x, c = _grid()
    lab = np.full(len(c), 32)
    rep = volume_gate(dict(nodes=x, cells=c, labels=lab))
    assert rep["passed"] and rep["under_small"] == 0
    # a cluster of flattened tets: squash one corner cube to 1e-4 of its height
    y = x.copy()
    y[:, 2] = np.where(x[:, 2] > 1.5e-3, x[:, 2], x[:, 2] * 1e-4)
    rep = volume_gate(dict(nodes=y, cells=c, labels=lab), max_cluster=5)
    assert not rep["passed"] and rep["under_micro"] > 0
    assert rep["largest_clusters"][0]["tets"] > 5
    assert rep["per_label"][32]["under_micro"] == rep["under_micro"]


def test_ear_clip_and_disk_orientation():
    t = np.linspace(0, 2 * np.pi, 13)[:-1]
    x = np.c_[np.cos(t), np.sin(t) * (1 + 0.3 * np.cos(3 * t)), 0.01 * np.sin(5 * t)]
    tri = C.disk_from_loop(x, list(range(12)), np.array([0, 0, -1.0]))
    assert len(tri) == 10
    n = np.cross(x[tri[:, 1]] - x[tri[:, 0]], x[tri[:, 2]] - x[tri[:, 0]])
    assert (n[:, 2] < 0).all()
    # every polygon edge is used exactly once, interior edges twice
    e, cnt = np.unique(C._edges(tri), axis=0, return_counts=True)
    rim = {tuple(sorted((i, (i + 1) % 12))) for i in range(12)}
    assert {tuple(a) for a, k in zip(e, cnt, strict=True) if k == 1} == rim


def test_loops_and_loop_measures():
    loop = [5, 7, 9, 11]
    edges = np.array([[5, 7], [9, 7], [9, 11], [5, 11]])
    (got,) = C._loops(edges)
    assert sorted(got) == loop
    x = np.zeros((12, 3))
    x[loop] = [[1, 0, 0], [0, 1, 0], [-1, 0, 0], [0, -1, 0]]
    assert np.allclose(C._loop_centre(x, got), 0)
    assert C._polyline_distance(np.array([[0.5, 0.5, 0.0]]), x[got])[0] < 1e-12


def test_v3_config_is_the_v2_config_plus_bores_clearance_and_the_enforced_volume_gate():
    from cardioforger.components.ct_mesh import bores as Bo

    v2 = json.loads((CONFIGS / "case250.json").read_text())
    v3 = json.loads((CONFIGS / "case250-v3.json").read_text())
    assert "bores" not in v2 and "volume_gate" not in v2
    assert "clearance" not in v2 and v3["aorta_env"] == v2["aorta_env"]
    assert v3["volume_gate"]["enforce"] is True
    assert v3["clearance"]["min_clearance_mm"] >= 2.0
    extra = {"bores", "bores_note", "clearance_note", "volume_gate", "reference_output"}
    extra |= {"clearance", "volume_repair", "volume_repair_note", "note"}
    assert {k: v for k, v in v3.items() if k not in extra} == {
        k: v for k, v in v2.items() if k not in extra
    }
    Bo.BoreParameters(**v3["bores"])


def test_annulus_triangulates_the_region_between_two_loops():
    from cardioforger.components.ct_mesh import bores as Bo

    t = np.linspace(0, 2 * np.pi, 21)[:-1]
    s = np.linspace(0, 2 * np.pi, 9)[:-1] + 0.1
    x = np.r_[np.c_[3 * np.cos(t), 3 * np.sin(t), 0 * t], np.c_[np.cos(s), np.sin(s), 0 * s]]
    tri = Bo.annulus(list(range(20)), list(range(20, 28)), x, np.array([0, 0, 1.0]))
    a = 0.5 * np.abs(np.cross(x[tri[:, 1]] - x[tri[:, 0]], x[tri[:, 2]] - x[tri[:, 0]])[:, 2]).sum()
    outer = 0.5 * 20 * 9 * np.sin(2 * np.pi / 20)
    inner = 0.5 * 8 * np.sin(2 * np.pi / 8)
    assert np.isclose(a, outer - inner)
    e, cnt = np.unique(
        np.sort(np.r_[tri[:, :2], tri[:, 1:], tri[:, ::2]], 1), axis=0, return_counts=True
    )
    assert len(e[cnt == 1]) == 28  # the two loops are the only border


def test_vessel_clearance_pushes_the_tube_away_with_fixed_ends():
    from cardioforger.components.ct_mesh import joint_vessel as V
    from cardioforger.components.ct_mesh import vessel_clearance as VC

    z = np.arange(0, 120.0, 1.0)
    pts = np.c_[0 * z, 0 * z, z]
    sec = np.zeros((len(z), 9))
    sec[:, 0] = 5.0
    seg = V.Segment("aorta", pts, sec, np.full(len(z), 2.0))
    # obstacle: a plate at x = 7.5 between z = 50 and 70 (outer wall at 7: 0.5 mm clearance)
    g = np.stack(np.meshgrid(np.arange(-10, 10.1, 0.5), np.arange(50, 70.1, 0.5)), -1).reshape(
        -1, 2
    )
    obs = np.c_[np.full(len(g), 7.5), g[:, 0], g[:, 1]]
    prm = VC.ClearanceParameters(min_clearance_mm=3.0, exempt_mm=10, taper_mm=20)
    p, rep = VC.enforce_clearance(seg, obs, prm)
    assert rep["clearance_before_min_mm"] < 0.6
    assert rep["clearance_after_min_mm"] > 3.0 - 0.05
    assert rep["start_displacement_mm"] == 0 and rep["end_displacement_mm"] == 0
    assert 2.4 < rep["max_displacement_mm"] < 4.0 and p[:, 0].min() < -2.0


def test_stub_interface_pinhole_is_repaired_on_the_regression_case():
    import pytest

    pytest.importorskip("pymeshlab")

    from cardioforger.components.ct_mesh import joint_stub as JS
    from cardioforger.core.artifacts import artifact_root

    case = artifact_root() / "cardiac/ct-heart-v3/run-v3-release-failed-stubs/work/aorta.npz"
    if not case.is_file():
        pytest.skip("regression case not available")
    pytest.importorskip("tetgen")
    m = dict(np.load(case, allow_pickle=True))
    _, rep = JS.rebuild_stub(m, "PA", JS.StubParameters(), log=lambda *a: None)
    assert rep["new_tets"] > 0
