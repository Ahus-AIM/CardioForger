"""Mouth zones of vessel openings: the rule and the contact master filter that reads it."""

from types import SimpleNamespace

import numpy as np
import pytest
import torch

from cardioforger.components.ct_mesh.opening_contact import MouthRule, mouth_exclusion
from cardioforger.mechanics.boundary import contact_master_surface


def _plate_with_bore(radius_mm=1.0, sides=8, rings=6, ring_step_mm=1.0):
    """Planar epicardium (160) around an N-gon hole whose rim meets a short tube wall (2401)."""
    angles = np.linspace(0, 2 * np.pi, sides, endpoint=False)
    nodes, tris, ids = [], [], []
    for k in range(rings + 1):  # ring 0 is the rim
        r = radius_mm + k * ring_step_mm
        nodes += [(r * np.cos(a), r * np.sin(a), 0.0) for a in angles]
    for k in range(rings):
        for i in range(sides):
            a, b = k * sides + i, k * sides + (i + 1) % sides
            c, d = a + sides, b + sides
            tris += [(a, b, d), (a, d, c)]
            ids += [160, 160]
    base = len(nodes)
    nodes += [(radius_mm * np.cos(a), radius_mm * np.sin(a), -2.0) for a in angles]
    for i in range(sides):
        a, b = i, (i + 1) % sides
        tris += [(a, base + i, b), (b, base + i, base + (i + 1) % sides)]
        ids += [2401, 2401]
    return np.array(nodes) * 1e-3, np.array(tris), np.array(ids)


def test_zone_follows_the_rim_and_margin():
    nodes, tris, ids = _plate_with_bore()
    ex = mouth_exclusion(nodes, tris, ids)
    assert len(ex["openings"]) == 1
    op = ex["openings"][0]
    assert op["rim_radius_mm"] == pytest.approx(1.0, rel=1e-9)
    assert op["margin_mm"] == 2.0  # the stated minimum wins over 1 x radius
    # faces with a vertex on rings 0..2 (within 2 mm of the rim): the first two face rings, plus
    # the third ring whose inner vertices lie exactly 2 mm out
    assert ex["excluded_faces"] == 3 * 2 * 8
    assert ex["master_faces"] == 6 * 2 * 8
    wide = mouth_exclusion(nodes, tris, ids, MouthRule(margin_factor=4.0))
    assert wide["openings"][0]["margin_mm"] == pytest.approx(4.0)
    assert wide["excluded_faces"] == 5 * 2 * 8


def test_no_opening_no_exclusion():
    nodes, tris, ids = _plate_with_bore()
    keep = ids == 160
    ex = mouth_exclusion(nodes, tris[keep], ids[keep])
    assert ex["openings"] == [] and ex["excluded_faces"] == 0 and ex["triangles"] == []


def _case(tris, ids, exclusion):
    return SimpleNamespace(
        surfaces={160: torch.as_tensor(tris[ids == 160])},
        metadata={} if exclusion is None else {"contact_master_exclusion": exclusion},
    )


def test_master_filter_removes_exactly_the_named_faces():
    nodes, tris, ids = _plate_with_bore()
    ex = mouth_exclusion(nodes, tris, ids)
    master = contact_master_surface(_case(tris, ids, ex))
    assert len(master) == ex["master_faces"] - ex["excluded_faces"]
    named = {tuple(t) for t in ex["triangles"]}
    assert not any(tuple(sorted(t)) in named for t in master.tolist())
    unchanged = contact_master_surface(_case(tris, ids, None))
    assert torch.equal(unchanged, torch.as_tensor(tris[ids == 160]))


def test_stale_exclusion_raises():
    nodes, tris, ids = _plate_with_bore()
    ex = mouth_exclusion(nodes, tris, ids)
    ex["triangles"] = ex["triangles"] + [[900, 901, 902]]
    with pytest.raises(ValueError, match="contact_master_exclusion"):
        contact_master_surface(_case(tris, ids, ex))


def test_zone_cut_from_another_face_set_uses_the_same_rims():
    """``faces`` replaces the master set: a patch inside 160 gets exactly the named faces in it,
    and faces far from the bore get none."""
    nodes, tris, ids = _plate_with_bore()
    full = mouth_exclusion(nodes, tris, ids)
    master = tris[ids == 160]
    patch = master[::2]  # every second face
    sub = mouth_exclusion(nodes, tris, ids, faces=patch)
    named = {tuple(t) for t in full["triangles"]}
    expected = sum(tuple(sorted(t)) in named for t in patch.tolist())
    assert sub["excluded_faces"] == expected > 0
    assert sub["master_faces"] == len(patch)
    assert [o["rim_nodes"] for o in sub["openings"]] == [o["rim_nodes"] for o in full["openings"]]
    far = master[(nodes[master].mean(1) ** 2).sum(1) ** 0.5 > 5.5e-3]
    assert mouth_exclusion(nodes, tris, ids, faces=far)["excluded_faces"] == 0
