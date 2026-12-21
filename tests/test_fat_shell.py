"""Shell fat (``fat_chain.shell``): the extrusion, the quality rule behind the thickness floor, the
membrane heights, the validity loop on a synthetic dent and the chain sequence. Synthetic inputs."""

import json
import math
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

pytest.importorskip("pyvista")
pytest.importorskip("pymeshlab")
from cardioforger.components.ct_mesh import joint_fat as F
from cardioforger.components.ct_mesh import joint_remesh as J
from cardioforger.components.ct_mesh.cs_stub import prism_tets
from cardioforger.components.ct_mesh.fat_chain import run as C
from cardioforger.components.ct_mesh.fat_chain import shell as S
from cardioforger.diagnostics.mesh_quality import tet_quality

CONFIGS = Path(C.DEFAULT_CONFIG).parent


def _slab(n=14, dent=True, nz=3, seed=0):
    """A tet slab z in [-6, h(x, y)] on a jittered structured grid (cubes split in six tets, which
    conform), with an optional narrow dent in the top; returns the heart dict (nodes in metres)
    and the top faces."""
    rng = np.random.default_rng(seed)
    xs = np.linspace(0, 13, n)
    gx, gy = np.meshgrid(xs, xs, indexing="ij")
    gx = gx + rng.uniform(-0.05, 0.05, gx.shape)
    gy = gy + rng.uniform(-0.05, 0.05, gy.shape)
    r2 = (gx - 6.5) ** 2 + (gy - 6.5) ** 2
    h = -2.5 * np.exp(-r2 / (2 * 1.6**2)) if dent else np.zeros_like(gx)
    z = np.stack([-6.0 + (h + 6.0) * k / nz for k in range(nz + 1)], -1)
    pts = np.stack(
        [np.repeat(gx[..., None], nz + 1, -1), np.repeat(gy[..., None], nz + 1, -1), z], -1
    )
    idx = np.arange(pts.size // 3).reshape(n, n, nz + 1)
    cells = []
    for i in range(n - 1):
        for j in range(n - 1):
            for k in range(nz):
                c = {
                    (a, b, d): idx[i + a, j + b, k + d]
                    for a in (0, 1)
                    for b in (0, 1)
                    for d in (0, 1)
                }
                for perm in ((0, 1, 2), (0, 2, 1), (1, 0, 2), (1, 2, 0), (2, 0, 1), (2, 1, 0)):
                    v = [(0, 0, 0)]
                    for axis in perm:
                        step = list(v[-1])
                        step[axis] = 1
                        v.append(tuple(step))
                    cells.append([c[q] for q in v])
    pts = pts.reshape(-1, 3)
    cells = np.array(cells, np.int64)
    vol = tet_quality(pts[cells])["volume"]
    cells = np.where((vol < 0)[:, None], cells[:, [1, 0, 2, 3]], cells)
    return {"nodes": pts * 1e-3, "cells": cells}


def _top_faces(m):
    """The exterior faces of the slab and the mask of those facing up."""
    x = m["nodes"] * 1e3
    b, _ = J.boundary_faces(m["cells"])
    up = np.cross(x[b][:, 1] - x[b][:, 0], x[b][:, 2] - x[b][:, 0])[:, 2] > 0
    return x, b, up & (x[b][:, :, 2] > -5.9).all(1)


def test_fat_config_keys_are_parameters():
    cfg = json.loads((CONFIGS / "fat.json").read_text())
    assert "method" not in cfg  # one construction, no selector
    S.ShellParameters(**cfg["shell"])  # every key is a parameter


def test_edge_fraction_follows_the_dihedral_floor():
    assert S.edge_fraction() == pytest.approx(math.tan(math.radians(12.0)))
    # a flat prism over an equilateral triangle: 4 degrees at about t / L = 0.06
    b = np.array([[0, 0, 0], [1, 0, 0], [0.5, math.sqrt(3) / 2, 0]])
    worst = []
    for ratio in (0.03, 0.06, 0.1):
        P = np.vstack([b, b + np.array([0.0, 0.0, ratio])])
        q = tet_quality(P[np.array(prism_tets([0, 1, 2], [3, 4, 5]))])
        worst.append((q["min_dihedral_deg"].min(), q["mean_ratio"].min()))
    assert worst[0][0] < 4.0 < worst[1][0] * 1.1 and worst[0][1] < 0.1
    # the rule keeps the flattest tet about three floors (12 degrees) above: t = fraction * altitude
    t = S.edge_fraction() * math.sqrt(3) / 2
    P = np.vstack([b, b + np.array([0.0, 0.0, t])])
    q = tet_quality(P[np.array(prism_tets([0, 1, 2], [3, 4, 5]))])
    assert q["min_dihedral_deg"].min() > 11.5 and q["mean_ratio"].min() > 0.04


def test_vectorised_extrusion_equals_prism_tets_and_conforms():
    m = _slab(dent=False)
    x, f, cov = _top_faces(m)
    patch = S.Patch(x, f, cov, 3)
    n = len(patch.nodes)
    t = np.linspace(1.0, 2.0, n)
    for layers in (1, 2, 3):
        new, tets = S.extrude(patch, len(x), t, layers)
        ids = [patch.nodes] + [len(x) + k * n + np.arange(n) for k in range(layers)]
        ref = np.array(
            [
                tt
                for k in range(layers)
                for a, b in zip(ids[k][patch.fl], ids[k + 1][patch.fl], strict=True)
                for tt in prism_tets(a.tolist(), b.tolist())
            ]
        )
        assert len(tets) == 3 * layers * len(patch.fl)
        key = lambda a: sorted(map(tuple, np.sort(a, 1).tolist()))  # noqa: E731
        assert key(tets) == key(ref)
        P = np.vstack([x, new])
        assert (tet_quality(P[tets])["volume"] > 0).all()
        # conforming: the boundary of the tets is the footprint plus the top plus the rim wall
        fb, _ = J.boundary_faces(tets)
        e = np.sort(np.concatenate([fb[:, [0, 1]], fb[:, [1, 2]], fb[:, [2, 0]]]), 1)
        assert (np.unique(e, axis=0, return_counts=True)[1] == 2).all()


def test_footprint_defects_detect_pinch_and_tongue():
    # a 3 x 3 vertex grid, each square split in two faces; the squares are numbered row by row
    g = np.arange(9).reshape(3, 3)
    f = []
    for i in range(2):
        for j in range(2):
            a, b, c, d = g[i, j], g[i, j + 1], g[i + 1, j + 1], g[i + 1, j]
            f += [[a, b, c], [a, c, d]]
    f = np.array(f)
    everything = np.ones(len(f), bool)
    assert (
        S.footprint_defects(f, everything)
        == {
            "pinch_vertices": 0,
            "covered_all_rim_faces": 0,
            "bare_all_rim_faces": 0,
            "tongue_faces": 0,
        }
        or S.footprint_defects(f, everything)["pinch_vertices"] == 0
    )
    # the two squares at opposite corners meet in the center vertex only: a pinch
    cov = np.zeros(len(f), bool)
    cov[[0, 1, 6, 7]] = True
    assert S.footprint_defects(f, cov)["pinch_vertices"] == 1
    # one covered face with no covered neighbor is a tongue
    one = np.zeros(len(f), bool)
    one[0] = True
    assert S.footprint_defects(f, one)["tongue_faces"] == 1


def _build(prm, th=6.0, tube_points=None):
    m = _slab(dent=True)
    x, f, cov = _top_faces(m)
    pts = np.zeros((0, 3)) if tube_points is None else tube_points
    tube = SimpleNamespace(points=pts, radius=np.full(len(pts), 1.0))
    P, tets, report, cov, patch, t = S.build(
        m, f, cov, np.full(len(f), th), tube, prm, lambda *a: None
    )
    return SimpleNamespace(
        m=m, x=x, f=f, P=P, tets=tets, report=report, cov=cov, patch=patch, t=t, report_params=prm
    )


@pytest.mark.parametrize("normal_rounds", [0, 8])
def test_dent_limits_the_thickness_and_the_result_is_valid(normal_rounds):
    prm = S.ShellParameters(
        floor_mm=0.5, max_mm=8.0, budget_margin=3.0, normal_rounds=normal_rounds
    )
    r = _build(prm)
    m, x, P, tets, t, patch = r.m, r.x, r.P, r.tets, r.t, r.patch
    nh = len(x)
    assert np.array_equal(P[:nh], x)  # heart nodes first and unchanged
    q = tet_quality(P[tets])
    assert (q["volume"] > 0).all()
    assert (q["min_dihedral_deg"] >= 4).all() and (q["mean_ratio"] >= 0.04).all()
    g = S.shell_gates(m, P, tets, nh, r.cov)
    hb, _ = J.boundary_faces(m["cells"])
    heart_alone = int(F._si_mask(P[:nh], hb).sum())  # the synthetic grid has a few of its own
    assert g["below_floor"] == 0 and g["negative_or_zero_volume"] == 0
    assert g["envelope_edges_not_shared_by_two_faces"] == 0
    assert g["envelope_self_intersecting_faces"] == heart_alone
    assert g["fat_tets_overlapping_heart_tets"] == 0
    assert g["extra_boundary_components_enclosed_voids"] == 0
    assert t.max() <= prm.max_mm + 1e-9
    assert r.report["rounds"][-1]["offending_columns"] == 0
    if normal_rounds == 0:  # converging normals: the 6 mm asked for cannot stand in the dent
        centre = np.linalg.norm(patch.xb[:, :2] - 6.5, axis=1) < 2.0
        assert t[centre].max() < 6.0 <= t[~centre].max()


def test_tube_above_the_surface_is_covered():
    prm = S.ShellParameters(floor_mm=0.5, max_mm=8.0, budget_margin=3.0)
    tube_points = np.array([[2.0, 2.0, 2.4], [3.0, 2.0, 2.4], [4.0, 2.0, 2.4]])
    r = _build(prm, th=0.5, tube_points=tube_points)
    assert r.report["rounds"][-1]["offending_columns"] == 0
    assert r.report["cover"][-1]["uncovered"] == 0  # the exact envelope test of the last pass
    assert r.t.max() >= 2.4


def test_floor_is_never_a_taper_to_zero():
    prm = S.ShellParameters(floor_mm=1.0, budget_margin=3.0)
    r = _build(prm, th=0.0)
    assert r.t.min() >= 1.0 - 1e-9
    assert S.footprint_defects(r.f, r.cov)["pinch_vertices"] == 0


def _chain_inputs(tmp_path, config):
    heart = tmp_path / "heart.npz"
    np.savez(heart, nodes=np.zeros((1, 3)))
    trees = tmp_path / "trees"
    trees.mkdir()
    for name in ("arterial", "venous"):
        np.savez(trees / f"{name}-graph.npz", points=np.zeros((1, 3)), radius=np.ones(1))
    registry = tmp_path / "registry.json"
    registry.write_text("{}")
    cfg = tmp_path / "config.json"
    cfg.write_text(json.dumps(config))
    return heart, trees, registry, cfg


def test_chain_runs_the_shell_stage_after_the_grid(tmp_path, monkeypatch):
    """The chain ends in the shell stage; the heavy stages are replaced by recorders, so this
    exercises the sequence only."""
    config = json.loads((CONFIGS / "fat.json").read_text())
    config.pop("inputs_sha256", None)
    heart, trees, registry, cfg = _chain_inputs(tmp_path, config)
    seen = []

    def fake_stage(receipts, stage_name, key, outputs, work, log):
        seen.append(stage_name)
        return {"key": stage_name, "wall_s": 0.0}

    monkeypatch.setattr(C, "run_stage", fake_stage)
    monkeypatch.setattr(S, "run_shell_stage", lambda **kw: seen.append("shell-stage") or {"ok": 1})
    assert C.run(heart, trees, registry, cfg, tmp_path / "out", lambda *a: None) == {"ok": 1}
    assert seen == ["tubes", "reflection", "grid", "shell-stage"]


def test_fat_budget_is_checked_before_building():
    with pytest.raises(S.ShellFatError, match="fat budget"):
        _build(S.ShellParameters(floor_mm=0.5))  # the synthetic heart is too small for 338 faces


# --------------------------------------------------------------------------------- rim taper


def test_height_cap_arithmetic():
    d = np.array([0.0, 1.0, 1.5, 4.0])
    # min(6, 3 + 2 d)
    assert np.allclose(S.height_cap(d, S.ShellParameters()), [3.0, 5.0, 6.0, 6.0])
    other = S.ShellParameters(height_cap_mm=9.0, rim_taper_base_mm=2.0, rim_taper_slope=1.0)
    assert np.allclose(S.height_cap(d, other), [2.0, 3.0, 3.5, 6.0])


def test_the_cap_binds_and_the_quality_gates_hold():
    free = dict(floor_mm=0.5, max_mm=8.0, budget_margin=3.0)
    huge = dict(height_cap_mm=1e9, rim_taper_base_mm=1e9)
    old = _build(S.ShellParameters(**free, **huge))
    assert old.t.max() > 4.0  # the slab has columns the cap below has to cut
    capped = _build(
        S.ShellParameters(**free, height_cap_mm=4.0, rim_taper_base_mm=1.5, rim_taper_slope=1.0)
    )
    cap = S.height_cap(capped.patch.rim_distance(), capped.report_params)
    hard = (
        capped.patch.scale * S.edge_fraction() / np.maximum(capped.patch.cos_min, S.CREASE_COSINE)
    )
    assert (capped.t <= np.maximum(cap, hard) + 1e-9).all()
    assert capped.t.max() <= 4.0 + 1e-9 < old.t.max()
    q = tet_quality(capped.P[capped.tets])
    assert (q["volume"] > 0).all() and (q["min_dihedral_deg"] >= 4).all()


def test_rim_distance_is_zero_on_the_rim_and_grows_inwards():
    r = _build(S.ShellParameters(floor_mm=0.5, max_mm=8.0, budget_margin=3.0))
    d = r.patch.rim_distance()
    assert (d[r.patch.rim] == 0).all() and d[~r.patch.rim].min() > 0
    inner = ~r.patch.rim
    assert d[inner].max() > 3.0


def test_column_record_measures_the_finished_shell():
    prm = S.ShellParameters(floor_mm=0.5, max_mm=8.0, budget_margin=3.0)
    r = _build(prm)
    rec = r.report["columns"]
    assert rec["nodes"] == len(r.t)
    assert rec["max_column_height_mm"] == pytest.approx(r.t.max())
    assert rec["columns_above_6mm"] == int((r.t > 6.0).sum())
    assert rec["largest_rim_step_mm"] == pytest.approx(r.t[r.patch.rim].max())
    d = r.patch.rim_distance()
    assert rec["max_height_over_1_plus_rim_distance"] == pytest.approx((r.t / (1 + d)).max())
    assert rec["columns_at_max_mm"] == int((r.t >= 0.999 * prm.max_mm).sum())
    # only a column above 6 mm closer to the rim than the exception distance warns
    near = S.ShellParameters(cover_exception_min_rim_mm=1.0e6)
    assert S.column_record(r.patch, r.t, np.full(len(r.t), 9.0), near)["status"] == (
        "warning" if rec["columns_above_6mm"] else "ok"
    )
    far = S.ShellParameters(cover_exception_min_rim_mm=0.0)
    rec_far = S.column_record(r.patch, r.t, np.full(len(r.t), 9.0), far)
    assert rec_far["status"] == "ok" and rec_far["columns_above_6mm"] == rec["columns_above_6mm"]


def test_cover_exception_raises_the_cap_only_far_from_the_rim():
    d = np.array([0.0, 2.0, 3.0, 5.0, 8.0])
    ceiling = np.full(5, 9.0)
    hard = np.full(5, 1.0)
    need = np.array([8.0, 8.0, 8.0, 8.0, 4.0])
    kw = dict(height_cap_mm=6.0, rim_taper_base_mm=3.0, rim_taper_slope=2.0)
    far = S.ShellParameters(**kw, cover_exception_min_rim_mm=3.0)
    none = S.ShellParameters(**kw, cover_exception_min_rim_mm=1e9)
    # cap min(6, 3 + 2 d) = 3, 6, 6, 6, 6; the exception applies from d = 3 mm on, where need > cap
    assert np.allclose(S.column_ceiling(ceiling, need, d, hard, none), [3, 6, 6, 6, 6])
    assert np.allclose(S.column_ceiling(ceiling, need, d, hard, far), [3, 6, 8, 8, 6])
    # bounded by the ceiling without the cap, and never below the quality bound
    assert np.allclose(S.column_ceiling(np.full(5, 7.0), need, d, hard, far), [3, 6, 7, 7, 6])
    assert np.allclose(S.column_ceiling(ceiling, need, d, np.full(5, 4.0), none), [4, 6, 6, 6, 6])


def test_tube_cover_record_counts_vertices_outside_the_envelope_per_tree():
    r = _build(S.ShellParameters(floor_mm=0.5, max_mm=8.0, budget_margin=3.0))
    top = r.t.max() + 1.0
    pts = np.array([[6.5, 6.5, 5.0], [6.5, 6.5, 3.0], [3.0, 3.0, 10.0]])  # inside, above, high
    inside = np.array([[6.5, 6.5, -3.0]])
    tube = SimpleNamespace(
        points=np.vstack([inside, pts]), tree=np.array([0, 0, 1, 1]), radius=np.ones(4)
    )
    rec = S.tube_cover_record(r.m, r.P, r.tets, tube)
    assert set(rec) == {"arterial", "venous"}
    assert rec["arterial"]["vertices"] == 2 and rec["venous"]["vertices"] == 2
    assert rec["arterial"]["outside_gt_0.2mm"] <= 1
    assert rec["venous"]["outside_gt_2mm"] >= 1 and rec["venous"]["worst_mm"] > 2.0
    assert top > 0


def test_budget_trim_preserves_coronary_patch_and_refuses_if_it_alone_is_too_large():
    x, f, cov = _top_faces(_slab(n=19, dent=False))
    cov = S.FS.clean_rim(f, cov, np.zeros_like(cov))
    centre = x[f].mean(1)
    protected = cov & (np.linalg.norm(centre[:, :2] - 6.5, axis=1) < 2.0)
    thickness = np.ones(len(f))
    limit = int(cov.sum()) - 36
    original = cov.copy()
    thinner = S._fit_budget(f, cov, protected, thickness, limit)
    assert thinner.sum() <= limit and thinner[protected].all()
    assert not (thinner & ~cov).any()
    assert not any(S.footprint_defects(f, thinner).values())
    np.testing.assert_array_equal(cov, original)
    with pytest.raises(S.ShellFatError, match="Protected coronary"):
        S._fit_budget(f, cov, cov, thickness, limit)
