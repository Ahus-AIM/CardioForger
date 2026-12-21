"""Vessel adaptation of the morph: mouth plan, stub conditioning, carve (no external data)."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

pytest.importorskip("torch")

from cardioforger.components.ct_mesh import morph_vessels as V
from cardioforger.components.ct_mesh import walls as W
from cardioforger.components.ct_mesh.morph_target import Target
from cardioforger.components.ct_mesh.morph_template import Stub


def test_extent_ellipse_of_two_discs_reaches_both_ends():
    n = np.array([0.0, 0.0, 1.0])
    c0 = np.array([5.0, 7.0, 3.0])
    pts = np.vstack(
        [
            V.disc_points(c0 + np.array([-9.5, 0, 0]), n, 7.0, 48),
            V.disc_points(c0 + np.array([9.5, 0, 0]), n, 7.0, 48),
        ]
    )
    c, a, b, u, _v = V.extent_ellipse(pts, n)
    assert a == pytest.approx(16.5, abs=0.2)
    assert b == pytest.approx(7.0, abs=0.2)
    assert np.allclose(c, c0, atol=0.2)  # the plane keeps its offset along the normal
    assert abs(u @ [1.0, 0.0, 0.0]) > 0.99


def test_partitions_are_contiguous_and_complete():
    parts = list(V._partitions(4, 2))
    assert len(parts) == 3
    for p in parts:
        assert sum(len(g) for g in p) == 4 and p[0][-1] + 1 == p[1][0]


def _synthetic_stub():
    """A straight tube along +z: lumen radius 5 mm up to the cap at z = 0, 14 mm long."""
    th = np.linspace(0, 2 * np.pi, 16, endpoint=False)
    rings = [
        np.stack([rad * np.cos(th), rad * np.sin(th), np.full_like(th, z)], 1)
        for z in np.linspace(-14.0, 0.0, 8)
        for rad in (5.0, 8.5)
    ]
    nodes = np.vstack(rings)
    cap = np.flatnonzero(
        (nodes[:, 2] == 0.0) & (np.abs(np.linalg.norm(nodes[:, :2], axis=1) - 5.0) < 1e-9)
    )
    st = Stub("PV1", 183, "LA", np.zeros(3), np.array([0.0, 0, 1]), 5.0)
    st.nodes = np.arange(len(nodes))
    st.cap_nodes = cap
    return SimpleNamespace(
        nodes=nodes.copy(), stubs={"PV1": st}, cells=np.zeros((0, 4), int)
    ), nodes


def test_condition_stubs_scales_the_cap_and_keeps_the_junction():
    tpl, nodes0 = _synthetic_stub()
    plan = {"slots": {"PV1": {"u": [1.0, 0, 0], "normal": [0, 0, 1.0], "a_mm": 8.0, "b_mm": 3.5}}}
    cfg = V.PlanConfig(isotropic=False, scale_clip=(0.4, 2.0))
    f = V.condition_stubs(tpl, nodes0.copy(), plan, cfg)
    cap = tpl.stubs["PV1"].cap_nodes
    assert np.abs(tpl.nodes[cap, 0]).max() == pytest.approx(8.0, abs=0.05)
    assert np.abs(tpl.nodes[cap, 1]).max() == pytest.approx(3.5, abs=0.05)
    assert f["PV1"]["factor_u"] == pytest.approx(1.6, abs=0.01)
    base = nodes0[:, 2] <= -12.0
    assert np.allclose(tpl.nodes[base], nodes0[base], atol=1e-9)  # nothing moves at the junction
    # wall nodes keep their thickness to the lumen nodes of the same ring position
    wall = np.flatnonzero((nodes0[:, 2] == 0.0) & (np.linalg.norm(nodes0[:, :2], axis=1) > 6.0))
    assert np.abs(tpl.nodes[wall, 0]).max() == pytest.approx(8.5 + 3.0, abs=0.05)


def _synthetic_target(h=1.0):
    shape = (80, 80, 90)
    blood = np.zeros(shape, np.uint8)
    blood[10:70, 10:70, 5:85] = W.CH_LA
    canon = np.zeros(shape, np.int16)
    meta = {
        "case": "syn",
        "cuts": [],
        "missing_classes": [],
        "canonical_ml": {"LAA": 0.0},
        "orifices": {},
        "walls_report": {},
    }
    return Target(
        "syn", meta, canon, blood, np.zeros(shape, np.uint8), np.zeros(1, np.int16), np.zeros(3), h
    )


def _cut(centre_grid, radius, name="pulmonary_vein", stopped="cut_vein_length"):
    return {
        "name": name,
        "centre_mm": list(centre_grid),
        "normal": [0.0, 0.0, 1.0],
        "lumen_radius_mm": radius,
        "equivalent_radius_mm": radius,
        "stopped_by": stopped,
    }


def _plan_fixture(cuts):
    tgt = _synthetic_target()
    tgt.meta["cuts"] = cuts
    # grid x = 40 is the middle of the pool; mesh x = -grid x (LPS): grid x < 40 is mesh x > -40
    # (patient left), grid x > 40 the right; the slots differ in height (z)
    slot_centres = {
        "PV1": (-20, 40, 25),
        "PV2": (-20, 40, 55),
        "PV3": (20, 40, 25),
        "PV4": (20, 40, 55),
    }
    pos = np.array([slot_centres[k] for k in slot_centres] + [(0.0, 40.0, 40.0)], float)
    stubs = {}
    for k, name in enumerate(slot_centres):
        st = Stub(name, 183 + k, "LA", pos[k], np.array([1.0, 0, 0]), 6.0)
        st.cap_nodes = np.array([k])
        stubs[name] = st
    tpl = SimpleNamespace(node_sets={"wall_LA": np.array([4])}, stubs=stubs)
    return tpl, tgt, pos


def test_plan_merges_close_mouths():
    cuts = [
        _cut((60.0, 40.0, 25.0), 6.0),  # right side (grid x 60): two mouths for two slots
        _cut((60.0, 40.0, 55.0), 6.0),
        _cut((20.0, 40.0, 60.0), 6.0),  # left side: three mouths for two slots
        _cut((20.0, 40.0, 49.0), 5.0),  # touching the previous one: merged into one slot
        _cut((20.0, 40.0, 15.0), 4.0),  # 24 mm clear of the pair: keeps the other slot
    ]
    tpl, tgt, pos = _plan_fixture(cuts)
    plan = V.plan_veins(tpl, tgt, pos)
    kinds = [s["kind"] for s in plan["slots"].values()]
    assert kinds.count("merged") == 1 and len(plan["slots"]) == 4 and not plan["unrepresented"]
    merged = next(s for s in plan["slots"].values() if s["kind"] == "merged")
    assert sorted(merged["members"]) == [2, 3] and merged["ellipse_cover_of_lumen"] > 0.9
    assert merged["a_mm"] > 0.5 * 11.0  # reaches both mouths
    assert plan["unmatched_slots"] == []


def test_plan_drops_a_mouth_that_only_a_gap_could_merge():
    cuts = [
        _cut((60.0, 40.0, 25.0), 6.0),
        _cut((60.0, 40.0, 55.0), 6.0),
        _cut((20.0, 40.0, 65.0), 6.0),  # three mouths 14-17 mm apart on the left, two slots
        _cut((20.0, 40.0, 40.0), 5.0),
        _cut((20.0, 40.0, 14.0), 4.0),
    ]
    tpl, tgt, pos = _plan_fixture(cuts)
    plan = V.plan_veins(tpl, tgt, pos)
    assert len(plan["unrepresented"]) == 1 and plan["unrepresented"][0]["radius_mm"] < 6.0
    assert all(s["kind"] != "merged" for s in plan["slots"].values())


def test_plan_splits_a_wide_common_trunk_between_two_slots():
    cuts = [
        _cut((60.0, 40.0, 25.0), 6.0),
        _cut((60.0, 40.0, 55.0), 6.0),
        _cut((20.0, 40.0, 40.0), 13.0, stopped="bifurcation"),  # one wide mouth on the left
    ]
    tpl, tgt, pos = _plan_fixture(cuts)
    plan = V.plan_veins(tpl, tgt, pos)
    left = {n: s for n, s in plan["slots"].items() if s["kind"] == "split"}
    assert len(left) == 2 and all(s["members"] == [2] for s in left.values())
    c = [np.asarray(s["centre_mm"]) for s in left.values()]
    assert np.linalg.norm(c[0] - c[1]) > 5.0  # two distinct halves
    assert plan["unmatched_slots"] == []


def test_backtrack_undoes_the_displacement_that_inverts_a_cell():
    x0 = np.array([[0.0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]])
    tpl = SimpleNamespace(nodes=x0.copy(), cells=np.array([[0, 1, 2, 3]]))
    tpl.nodes[3, 2] = -0.5  # the apex goes through the base: inverted
    reduced = V._backtrack(tpl, x0, 0.5)
    v = V._tet_volumes(tpl.nodes, tpl.cells)[0]
    assert reduced >= 1 and v >= 0.5 * V._tet_volumes(x0, tpl.cells)[0]


def test_prepare_lite_records_calibres_and_compliant_stubs_without_moving_nodes(monkeypatch):
    plan = {
        "slots": {"PV1": {"kind": "single", "members": [3], "equivalent_radius_mm": 6.5}},
        "unmatched_slots": ["PV2"],
        "unrepresented": [],
    }
    monkeypatch.setattr(V, "plan_veins", lambda *a, **k: plan)
    monkeypatch.setattr(V, "apply_plan", lambda topo, *a, **k: dict(topo))
    tpl = SimpleNamespace(stubs={"PV1": object(), "PV2": object()}, nodes=np.zeros((4, 3)))
    before = tpl.nodes.copy()
    topo, rec = V.prepare_lite(tpl, None, None, {"matches": {}}, collapse=0.4)
    assert topo["stub_calibre_mm"] == {"PV1": 6.5}
    assert topo["compliant_unmatched"] == ["PV2"] and topo["collapse_factor"] == 0.4
    assert rec["mode"] == "lite" and rec["unmatched_slots"] == ["PV2"]
    assert (tpl.nodes == before).all()
