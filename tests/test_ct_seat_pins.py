"""Seating alignment rule: a vessel's in-bore stretch is pinned on the bore axis (radius
unchanged) and the displacement fades into the graph outside the wall."""

import numpy as np
import pytest

from cardioforger.components.ct_mesh import coronary_graph as G


def _line(offset):
    z = np.arange(0, 20.01, 0.5)
    p = np.c_[np.full_like(z, offset), np.zeros_like(z), z]
    e = np.c_[np.arange(len(z) - 1), np.arange(1, len(z))]
    return G.Graph(p, np.full(len(z), 1.0), e)


def test_in_bore_stretch_is_pinned_on_the_axis_and_fades_outside():
    g = _line(0.8)  # vein 0.8 mm off the bore axis, end at z = 0 inside the bore z = 0..2
    bore = dict(c_in=[0, 0, 0], c_out=[0, 0, 2], radius_mm=1.5)
    idx, tgt = G.bore_pins(g, [bore])
    assert sorted(idx.tolist()) == [0, 1, 2, 3, 4]
    assert np.allclose(tgt[:, :2], 0)
    x = G.apply_pins(g, idx, tgt, blend_mm=6.0)
    assert np.allclose(x[idx, 0], 0)
    assert x[6, 0] == pytest.approx(0.8 - 0.8 * (1 - 1 / 6) ** 2 * (3 - 2 * (1 - 1 / 6)))
    assert np.allclose(x[17:, 0], 0.8)  # beyond the blend: raw course
    assert np.allclose(x[:, 2], g.points[:, 2])
    x0 = G.apply_pins(g, idx, tgt, blend_mm=0.0)  # no fade
    assert np.allclose(x0[idx, 0], 0) and np.allclose(x0[5:, 0], 0.8)
    with pytest.raises(ValueError, match="no graph end"):
        G.bore_pins(g, [dict(c_in=[50, 0, 0], c_out=[50, 0, 2], radius_mm=1.5)])


def _flat_scene(rule, **extra):
    """An arterial and a venous tube (radius 1 mm) 3 mm above a flat solid slab, seated."""
    h = 0.3
    solid = np.zeros((60, 60, 80), bool)
    solid[:, :20] = True  # the slab: y < 6 mm in grid coordinates
    field = G.SolidField([0.0, 0.0, 0.0], h, solid)
    z = np.arange(2.0, 20.01, 0.5)
    trees = {}
    for name, x in (("arterial", 4.0), ("venous", 14.0)):
        p = np.c_[np.full_like(z, x), np.full_like(z, 6.0 + 3.0), z]
        e = np.c_[np.arange(len(z) - 1), np.arange(1, len(z))]
        trees[name] = G.Graph(p, np.full(len(z), 1.0), e)
    params = G.SeatParameters(
        rule=rule, iterations=120, final_iterations=30, ring_samples=0, **extra
    )
    seated, _ = G.seat_trees(trees, field, {}, params, log=lambda *_: None)
    return {k: float(np.median(field(g.points)) - 1.0) for k, g in seated.items()}


def test_the_envelope_rule_seats_the_centreline_015_mm_above_the_radius_and_is_the_default():
    assert G.SeatParameters().rule == G.ENVELOPE_RULE == G.DEFAULT_SEAT_RULE
    gap = _flat_scene(G.ENVELOPE_RULE)
    assert gap["arterial"] == pytest.approx(0.15, abs=0.06)
    assert gap["venous"] == pytest.approx(0.15, abs=0.06)


def test_the_wall_aware_rule_seats_the_arterial_wall_on_the_surface_and_leaves_the_veins():
    gap = _flat_scene(G.WALL_AWARE_RULE)
    assert gap["arterial"] == pytest.approx(0.3 + 0.05, abs=0.06)  # wall 0.3 + lift margin 0.05
    assert gap["venous"] == pytest.approx(0.15, abs=0.06)
    assert _flat_scene(G.WALL_AWARE_RULE, lift_margin_mm=0.15)["arterial"] == pytest.approx(
        0.45, abs=0.06
    )


def test_an_unknown_seat_rule_is_refused_and_the_offset_names_the_tree():
    with pytest.raises(ValueError, match="seat rule"):
        G.SeatParameters(rule="wall-aware-v3")
    p = G.SeatParameters(rule=G.WALL_AWARE_RULE)
    assert p.offset_mm("arterial") == pytest.approx(0.35) and p.offset_mm("venous") == 0.15
    assert G.SeatParameters().offset_mm("arterial") == 0.15


def test_the_passage_the_seat_leaves_is_the_overlapping_stretch_from_a_root():
    h = 0.3
    solid = np.zeros((60, 60, 80), bool)
    solid[:, :20] = True  # slab, top at y = 6 mm
    field = G.SolidField([0.0, 0.0, 0.0], h, solid)
    # the root starts at the slab's skin (a trimmed root) and climbs out: the first stretch
    # overlaps the solid (height < radius), the rest is clear
    z = np.arange(2.0, 20.01, 0.5)
    y = np.clip(6.0 + (z - 2.0) * 0.2, 6.0, 12.0)
    tree = G.Graph(
        np.c_[np.full_like(z, 4.0), y, z],
        np.r_[np.full(len(z) - 3, 1.5), [0.4, 0.4, 0.4]],
        np.c_[np.arange(len(z) - 1), np.arange(1, len(z))],
    )
    height = field(tree.points)
    held = G.passage_nodes(tree, height)
    assert held.tolist() == list(range(held.max() + 1)) and 0 in held
    assert (height[held] < tree.radius[held]).all() and height[held.max() + 1] >= 1.5
    # the thin distal tip is the other end of the graph but not a root: nothing held from it
    assert len(G.passage_nodes(tree, height)) == len(held)
    moved = {}
    for rule in (G.ENVELOPE_RULE, G.WALL_AWARE_RULE):
        params = G.SeatParameters(rule=rule, iterations=60, final_iterations=20, ring_samples=0)
        seated, rep = G.seat_trees({"arterial": tree, "venous": tree}, field, {}, params, log=print)
        moved[rule] = np.linalg.norm(seated["arterial"].points - tree.points, axis=1)
        assert ("passage_held_nodes" in rep["arterial"]) == (rule == G.WALL_AWARE_RULE)
        assert "passage_held_nodes" not in rep["venous"]
    assert moved[G.ENVELOPE_RULE][held].max() > 0.5  # the envelope rule pushes the stretch out
    assert moved[G.WALL_AWARE_RULE][held].max() == 0.0  # wall-aware-v2 leaves it where it was
    assert G.SeatParameters(hold_passage=True).holds_passage("arterial")
    assert not G.SeatParameters(rule=G.WALL_AWARE_RULE, hold_passage=False).holds_passage(
        "arterial"
    )
    assert not G.SeatParameters(rule=G.WALL_AWARE_RULE).holds_passage("venous")
