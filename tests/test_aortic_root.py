"""The sinus-region frame of a long native aortic lumen and the ostia of the coronary template."""

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from cardioforger.anatomy import aortic_root as ar

RUN_ROOT = Path("/nonexistent/external-fixture")
DEFAULT_HEART = RUN_ROOT / "anatomy-v2-default/scaled-heart-root12-s090-sim20261120"
CT_HEART = RUN_ROOT / "ct-whole-model/one-command-wave"
CT_CASE = CT_HEART / "stiffened/250/launch-prepared/mechanics"
needs_default = pytest.mark.skipif(
    not (DEFAULT_HEART / "mechanics/case.npz").exists(), reason="the 0.90 default heart is absent"
)
needs_ct = pytest.mark.skipif(
    not (CT_CASE / "case.npz").exists() or not (CT_HEART / "full-beat").exists(),
    reason="the case 250 whole-model run is absent",
)

# template ostia of the default heart before the rule existed (native metres, 0.90 copy)
DEFAULT_TEMPLATE_OSTIA = {
    "left_ostium": [0.005343118819387333, -0.03229178515213111, 0.027871376125982138],
    "right_ostium": [-0.010243480381650998, -0.04061124133752584, 0.021034527707393877],
}


def tube(centreline, radius, rings):
    """Closed triangulated tube (lateral surface plus the two end discs) along a centerline."""
    centreline = np.asarray(centreline, float)
    tangent = np.gradient(centreline, axis=0)
    tangent /= np.linalg.norm(tangent, axis=1, keepdims=True)
    nodes, m = [], 12
    for c, t in zip(centreline, tangent, strict=True):
        u = np.cross(t, [0.0, 1.0, 0.0] if abs(t[1]) < 0.9 else [1.0, 0.0, 0.0])
        u /= np.linalg.norm(u)
        v = np.cross(t, u)
        a = 2 * np.pi * np.arange(m) / m
        nodes.append(c + radius * (np.cos(a)[:, None] * u + np.sin(a)[:, None] * v))
    nodes.append(centreline[:1])
    nodes.append(centreline[-1:])
    x = np.concatenate(nodes)
    k = len(centreline)
    lateral = []
    for i in range(k - 1):
        for j in range(m):
            a, b = i * m + j, i * m + (j + 1) % m
            c, d = (i + 1) * m + j, (i + 1) * m + (j + 1) % m
            lateral += [[a, b, c], [b, d, c]]
    first, last = k * m, k * m + 1
    proximal = [[first, (j + 1) % m, j] for j in range(m)]
    distal = [[last, (k - 1) * m + j, (k - 1) * m + (j + 1) % m] for j in range(m)]
    lumen = SimpleNamespace(
        lateral_triangles=np.array(lateral),
        proximal_triangles=np.array(proximal),
        distal_triangles=np.array(distal),
    )
    return x, lumen


def straight(length_m):
    z = np.linspace(0, length_m, 60)
    return np.stack([np.zeros_like(z), np.zeros_like(z), z], 1)


def arch(length_m, radius_m=0.04):
    """Straight ascent of 0.02 m then a half circle: a root that runs on into an arch."""
    ascent = straight(0.02)
    s = np.linspace(0, np.pi, 200)
    turn = np.stack([radius_m * (1 - np.cos(s)), np.zeros_like(s), 0.02 + radius_m * np.sin(s)], 1)
    line = np.concatenate([ascent, turn[1:]])
    along = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(line, axis=0), axis=1))])
    return line[along <= length_m]


def test_a_stub_has_no_frame():
    x, lumen = tube(straight(0.052), 0.0108, 60)
    assert ar.long_root_frame(x, lumen) is None


def test_a_long_lumen_gets_the_frame_of_its_first_root_lengths():
    r = 0.0125
    x, lumen = tube(arch(0.25), r, 60)
    frame = ar.long_root_frame(x, lumen)
    assert frame is not None
    record = frame["record"]
    assert record["root_length_m"] == pytest.approx(4.8 * record["annulus_radius_m"], rel=1e-12)
    assert record["annulus_radius_m"] == pytest.approx(r, rel=0.05)
    # the ascent is straight along +z for 0.02 m, then the arch turns away: the root frame is
    # the first 0.06 m along the lumen, its axis between the ascent and the arch chord
    assert frame["axis"][2] > 0.5
    assert r < frame["radius_m"] < 1.5 * r  # the slab is oblique where the lumen bends
    # nothing beyond the root length plus the slab belongs to the frame
    assert len(frame["stub_points"]) < len(x)


def test_level_frame_of_a_straight_stub_and_a_long_lumen():
    z = np.linspace(0.0, 0.04, 21)
    x, lumen = tube(np.column_stack([np.zeros(21), np.zeros(21), z]), 0.012, 21)
    frame = ar.level_frame(x, lumen, [0.02, 0.0, 0.015])  # 20 mm off the axis, 15 mm up
    np.testing.assert_allclose(frame["axis"], [0, 0, 1], atol=1e-9)
    assert frame["height_m"] == pytest.approx(0.015)
    np.testing.assert_allclose(frame["section_centre"][:2], [0.0, 0.0], atol=1e-9)
    assert frame["section_radius_m"] == pytest.approx(0.012, rel=1e-6)
    assert frame["annulus_radius_m"] == pytest.approx(0.012, rel=0.03)
    # a lumen that runs on far beyond the root: the same axis rule as the root frame
    z = np.linspace(0.0, 0.4, 201)
    x, lumen = tube(np.column_stack([np.zeros(201), np.zeros(201), z]), 0.012, 201)
    long = ar.level_frame(x, lumen, [0.0, 0.02, 0.018])
    np.testing.assert_allclose(long["axis"], ar.long_root_frame(x, lumen)["axis"], atol=1e-9)
    assert long["height_m"] == pytest.approx(0.018)
