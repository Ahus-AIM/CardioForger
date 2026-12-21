"""Packed CT chest mesh (anatomy/chest_mesh.py): synthetic round trip and the Git package."""

import json
from pathlib import Path

import numpy as np
import pytest

from cardioforger.anatomy import chest_mesh as cm
from cardioforger.core import main_model

ROOT = Path(__file__).resolve().parents[1]
PACKAGE = ROOT / "bootstrap/chest-s0011"
CASE = ROOT / "data" / cm.FITTED_DATA_VERSION / "prepared/mechanics/case.npz"
SPEC = json.loads((ROOT / "src/cardioforger/components/chest_fit/inputs.json").read_text())
S0011 = SPEC["subjects"]["s0011"]
PLACEMENT = {"scene_from_ct": S0011["scene_from_ct"], "scene_from_heart": SPEC["scene_from_heart"]}


def _box(lo, hi, offset):
    """Closed box surface: 8 vertices, 12 outward-oriented triangles (ids from offset)."""
    v = np.array([[x, y, z] for x in (lo, hi) for y in (lo, hi) for z in (lo, hi)], float)
    q = [(0, 1, 3, 2), (4, 6, 7, 5), (0, 4, 5, 1), (2, 3, 7, 6), (0, 2, 6, 4), (1, 5, 7, 3)]
    t = []
    for a, b, c, d in q:
        t += [(a, b, c), (a, c, d)]
    return v, np.array(t) + offset


def _synthetic(tmp_path):
    place = cm.Placement.from_json(PLACEMENT)
    hv, ht = _box(-0.01, 0.01, 0)  # heart: a 2 cm box (m)
    case = {
        "initial_position": hv,
        "cells": np.array([[0, 1, 2, 7]]),
        "triangles": ht,
        "surface_ids": np.full(len(ht), 131),
        "parameters": np.zeros((1, 12)),
    }
    np.savez(tmp_path / "case.npz", **case)
    heart_ct = place.heart_to_ct(hv)
    # chest: nested boxes around the heart (label 2 in 1 in air 0), plus an unused vertex
    c = heart_ct.mean(0)
    v1, t1 = _box(-40.0, 40.0, 0)
    v2, t2 = _box(-20.0, 20.0, 8)
    v = np.vstack([v1, v2, [[999.0, 999.0, 999.0]]]) + c
    v32 = v.astype(np.float32)
    tri = np.vstack([t1, t2])
    front = np.r_[np.zeros(12, int), np.ones(12, int)]
    back = np.r_[np.ones(12, int), np.full(12, 2)]
    np.savez(tmp_path / "final.npz", v_ct=v32)
    np.savez(
        tmp_path / "chest.html.mesh.npz",
        v_scene=place.ct_to_scene(v32),
        tri=tri,
        front=front,
        back=back,
        names=np.array(["Air", "Lung", "Heart (fitted)"]),
        cls=np.array(["air", "lung", "heart"]),
    )
    # vessels: a lumen box on extra vertices; a pool = heart + lumen triangles (one flipped)
    lv, lt = _box(5.0, 9.0, len(hv))
    vall = np.vstack([heart_ct, lv + heart_ct.mean(0)])
    pool = np.vstack([ht[:6], lt[:5], lt[5:6][:, [0, 2, 1]]])
    np.savez(
        tmp_path / "vessel_mesh.npz",
        v_ct=vall,
        v_scene=place.ct_to_scene(vall),
        n_root9=len(hv),
        layers=np.array(["Aorta lumen (exact)", "Blood pool: LV + aorta"]),
        **{"tri_Aorta lumen (exact)": lt, "tri_Blood pool: LV + aorta": pool},
    )
    grid = {"affine": np.eye(4).tolist(), "shape": [4, 4, 4]}
    return place, case, v32, tri, front, back, vall, lt, pool, grid


def test_round_trip_is_exact_in_topology_and_within_half_a_quantum(tmp_path):
    place, case, v32, tri, front, back, vall, lt, pool, grid = _synthetic(tmp_path)
    man = cm.pack(
        tmp_path / "chest.html.mesh.npz",
        tmp_path / "final.npz",
        tmp_path / "vessel_mesh.npz",
        PLACEMENT,
        tmp_path / "case.npz",
        grid,
        tmp_path / "pkg",
        {"test": True},
    )
    assert man["counts"]["chest_vertices_unused_dropped"] == 1
    out = cm.unpack(tmp_path / "pkg", tmp_path / "case.npz", tmp_path / "out")

    # same oriented triangles with the same label pair, as coordinates (vertex ids are renumbered)
    def labelled(v, t, f, b):
        p = np.round(np.asarray(v, float)[t] * 64).astype(np.int64) + 2**20
        key = (p[..., 0] << 42) + (p[..., 1] << 21) + p[..., 2]
        k = np.argmin(key, 1)
        rot = np.take_along_axis(p, ((np.arange(3)[None] + k[:, None]) % 3)[..., None], 1)
        return sorted(map(tuple, np.c_[rot.reshape(len(t), 9), f, b].tolist()))

    assert labelled(out.chest_v_ct, out.tri, out.front, out.back) == labelled(v32, tri, front, back)
    assert np.abs(np.sort(out.chest_v_ct, 0) - np.sort(v32[:-1], 0)).max() <= cm.QUANTUM_MM / 2
    assert np.array_equal(out.vessel_v_ct[:8], place.heart_to_ct(case["initial_position"]))
    assert np.abs(out.vessel_v_ct[8:] - vall[8:]).max() <= cm.QUANTUM_MM / 2
    for name, src in [("Aorta lumen (exact)", lt), ("Blood pool: LV + aorta", pool)]:
        a = cm._sorted_canonical(out.vessel_layers[name])
        assert np.array_equal(a, cm._sorted_canonical(src)), name
    # written files reload to the same content, and the label surface is oriented outward
    again = cm.load(tmp_path / "out", tmp_path / "case.npz")
    assert again.sha256() == out.sha256() == man["decoded_sha256"]
    s = again.label_surface("Heart (fitted)")
    p = again.chest_v_ct[s]
    volume = np.einsum("ij,ij->i", p[:, 0], np.cross(p[:, 1], p[:, 2])).sum() / 6
    assert volume == pytest.approx(40.0**3, rel=1e-6)
    # a deformed heart moves the heart part of the vessel vertex space only
    moved = again.vessel_vertices_ct(case["initial_position"] * 1.1)
    assert np.array_equal(moved[8:], again.vessel_v_ct[8:])
    assert not np.allclose(moved[:8], again.vessel_v_ct[:8])


def test_decode_refuses_another_heart(tmp_path):
    _synthetic(tmp_path)
    cm.pack(
        tmp_path / "chest.html.mesh.npz",
        tmp_path / "final.npz",
        tmp_path / "vessel_mesh.npz",
        PLACEMENT,
        tmp_path / "case.npz",
        {},
        tmp_path / "pkg",
        {},
    )
    z = dict(np.load(tmp_path / "case.npz"))
    z["initial_position"] = z["initial_position"] + 1e-6
    np.savez(tmp_path / "other.npz", **z)
    with pytest.raises(ValueError, match="not the heart"):
        cm.decode(tmp_path / "pkg", tmp_path / "other.npz")


def test_placement_round_trip():
    place = cm.Placement.from_json(PLACEMENT)
    p = np.random.default_rng(0).normal(size=(50, 3)) * 100
    assert np.allclose(place.scene_to_ct(place.ct_to_scene(p)), p, atol=1e-10)


def test_chest_package_stays_tied_to_its_heart_until_a_refit():
    # A new default heart does not move the chest: the name changes only together with a refit.
    assert cm.FITTED_DATA_VERSION in main_model.DATA_IDENTITIES


def test_git_package_decodes_against_the_fitted_heart():
    if not CASE.exists():
        pytest.skip(f"{CASE} not installed (scripts/data_package.py unpack)")
    man = json.loads((PACKAGE / cm.MANIFEST).read_text())
    chest = cm.decode(PACKAGE, CASE)
    assert chest.sha256() == man["decoded_sha256"]
    assert len(chest.tri) == man["counts"]["chest_triangles"]
    assert {k: len(t) for k, t in chest.vessel_layers.items()} == man["counts"]["vessel_triangles"]


def test_surface_copy_rebind_preserves_fit_and_keeps_strict_fingerprint_gate(tmp_path):
    place, case, *_ = _synthetic(tmp_path)
    # Reserve a coincident heart node before packing; only target surface owners
    # later select that copy. Volume cells and all positions stay byte-identical.
    z = dict(np.load(tmp_path / "vessel_mesh.npz"))
    n = len(case["initial_position"])
    case["initial_position"] = np.vstack([case["initial_position"], case["initial_position"][0]])
    np.savez(tmp_path / "case.npz", **case)
    z["v_ct"] = np.vstack([z["v_ct"][:n], z["v_ct"][:1], z["v_ct"][n:]])
    z["v_scene"] = place.ct_to_scene(z["v_ct"])
    z["n_root9"] = n + 1
    for key in list(z):
        if key.startswith("tri_"):
            z[key] = np.where(z[key] >= n, z[key] + 1, z[key])
    np.savez(tmp_path / "vessel_mesh.npz", **z)
    cm.pack(
        tmp_path / "chest.html.mesh.npz",
        tmp_path / "final.npz",
        tmp_path / "vessel_mesh.npz",
        PLACEMENT,
        tmp_path / "case.npz",
        {},
        tmp_path / "pkg",
        {},
    )
    parent = cm.decode(tmp_path / "pkg", tmp_path / "case.npz")
    target = {k: np.array(v, copy=True) for k, v in case.items()}
    target["triangles"][target["triangles"] == 0] = n
    np.savez(tmp_path / "target.npz", **target)
    with pytest.raises(ValueError, match="not the heart"):
        cm.decode(tmp_path / "pkg", tmp_path / "target.npz")
    derived = cm.rebind_surface_copies(
        tmp_path / "pkg", tmp_path / "case.npz", tmp_path / "target.npz", tmp_path / "derived"
    )
    assert np.array_equal(derived.chest_v_ct, parent.chest_v_ct)
    assert np.array_equal(derived.vessel_v_ct, parent.vessel_v_ct)
    assert np.array_equal(derived.tri, parent.tri)
    assert (
        derived.manifest["surface_copy_binding"]["updated_layer_faces"]["Blood pool: LV + aorta"]
        > 0
    )
    loaded = cm.load(tmp_path / "derived", tmp_path / "target.npz")
    assert loaded.sha256() == derived.sha256()
    # Source package is still tied to the original case and unchanged identity.
    assert cm.decode(tmp_path / "pkg", tmp_path / "case.npz").sha256() == parent.sha256()
    target["initial_position"][0, 0] += 1e-8
    np.savez(tmp_path / "moved.npz", **target)
    with pytest.raises(ValueError, match="identical initial_position"):
        cm.rebind_surface_copies(
            tmp_path / "pkg", tmp_path / "case.npz", tmp_path / "moved.npz", tmp_path / "bad"
        )
