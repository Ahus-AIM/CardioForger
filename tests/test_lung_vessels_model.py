"""The lung vessel tree and chest manifest of a layered (v2) model, bound by MR defaults."""

import json
from pathlib import Path

import numpy as np
import pytest

from cardioforger.anatomy import lung_vessels as lv
from cardioforger.anatomy import lung_vessels_model as lm
from cardioforger.anatomy.chest_mesh import case_fingerprint
from cardioforger.anatomy.model import AnatomicalModel, Position, _digest
from cardioforger.anatomy.model_v2 import CONTEXT_FORMAT, FORMAT, context_identity
from cardioforger.anatomy.us_position import RigidPose
from cardioforger.anatomy.vessel_graph import Vessel, VesselGraph
from cardioforger.core.hashing import file_sha256
from cardioforger.imaging.mr.defaults import bind_sources

SHAPE = (70, 70, 70)
LOBE = 63


def graph():
    """Two pulmonary chains inside the lobe box and an aorta that must not enter the tree."""
    names = (
        Vessel("pa", "pulmonary_artery"),
        Vessel("pv", "pulmonary_vein"),
        Vessel("aorta", "aorta"),
    )
    pa = np.array([[x, 0.0, 0.0] for x in range(-8, 9, 2)], float)
    pv = np.array([[x, 6.0, 0.0] for x in range(-8, 9, 2)], float)
    ao = np.array([[x, -30.0, 0.0] for x in range(-8, 9, 2)], float)
    position = np.concatenate([pa, pv, ao])
    n = [len(pa), len(pv), len(ao)]
    parent = np.concatenate(
        [
            np.r_[-1, np.arange(n[0] - 1)],
            np.r_[-1, np.arange(n[1] - 1)] + n[0],
            np.r_[-1, np.arange(n[2] - 1)] + sum(n[:2]),
        ]
    )
    parent[[n[0], sum(n[:2])]] = -1
    vessel = np.repeat([0, 1, 2], n)
    radius = np.full(len(position), 1.5)
    return VesselGraph(
        position,
        radius,
        np.full(len(position), 0.3),
        parent,
        vessel,
        np.zeros(len(position), np.uint8),
        names,
    )


def model(tmp_path):
    folder = Path(tmp_path) / "v2"
    folder.mkdir()
    placement = {"matrix": (np.eye(3) * 1000.0).tolist(), "offset_mm": [0.0, 0.0, 0.0]}
    grid = {"origin_mm": [-35.0] * 3, "spacing_mm": 1.0, "shape": list(SHAPE)}
    spec = {
        "format": CONTEXT_FORMAT,
        "name": "synthetic",
        "case": str(folder / "case.npz"),
        "grid": grid,
        "placement": placement,
        "chest_names": ["Air"],
        "label_parts": {"0": "Air"},
        "label_names": {"0": "Air"},
        "provenance": "synthetic test model",
        "identities": {"fixture": "lung"},
    }
    spec["identity"] = context_identity(spec)
    (folder / "context.json").write_text(json.dumps(spec))
    rng = np.random.default_rng(0)
    case = {
        "initial_position": rng.normal(size=(6, 3)),
        "cells": np.array([[0, 1, 2, 3], [2, 3, 4, 5]]),
        "triangles": np.array([[0, 1, 2]]),
        "surface_ids": np.array([0]),
        "parameters": np.full((2, 11), 30.0),
    }
    np.savez(folder / "case.npz", **case)
    volume = np.zeros(SHAPE, np.uint16)
    volume[3:67, 10:60, 10:60] = LOBE
    np.save(folder / "ct_mr.npy", volume)
    np.save(folder / "us.npy", volume)
    graph().save(folder / "graph")
    zero = RigidPose(np.zeros(3), np.zeros(3), np.zeros(3)).metadata()
    files = [folder / n for n in ("context.json", "case.npz", "ct_mr.npy", "us.npy")]
    doc = {
        "format": FORMAT,
        "context": str(folder / "context.json"),
        "context_identity": spec["identity"],
        "grid": grid,
        "classes": {"0": {"name": "Air", "category": "air"}},
        "positions": {
            "ct_mr": {"volume": str(folder / "ct_mr.npy"), "heart_pose": zero},
            "us": {"volume": str(folder / "us.npy"), "heart_pose": zero},
        },
        "native": {"placement": placement},
        "vessels": {"graph": str(folder / "graph"), "graph_sha256": "g1", "bodies": None},
        "files": {str(p): file_sha256(p) for p in files},
        "limits": ["synthetic"],
    }
    doc["identity"] = _digest(doc)
    path = folder / "model.json"
    path.write_text(json.dumps(doc))
    return path, case


def test_tree_holds_only_the_pulmonary_systems_by_class(tmp_path):
    path, _ = model(tmp_path)
    tree = lm.tree_from_model(AnatomicalModel.load(path))
    assert len(tree) == 18  # nine nodes of the artery and nine of the vein; the aorta stays out
    assert np.bincount(tree.cls).tolist() == [9, 9]
    assert (tree.parent < np.arange(len(tree))).all()
    assert (tree.parent < 0).sum() == 2
    assert tree.points[:, 1].min() == 0.0  # aorta at y = -30 absent


def test_lung_mask_is_the_lobes_plus_vessels_inside_them(tmp_path):
    path, _ = model(tmp_path)
    tree = lm.tree_from_model(AnatomicalModel.load(path))
    volume = np.load(path.parent / "ct_mr.npy")
    assert tree.lung_mask[volume == LOBE].all()
    outside = tree.lung_mask & (volume != LOBE)
    # vessel capsules reach at most the lobe reach beyond a lobe voxel
    assert outside.sum() < (volume == LOBE).sum()
    index = tree.grid_index(tree.points)
    assert tree.lung_mask[tuple(index.T)].all()


def test_manifest_binds_the_heart_of_the_model(tmp_path):
    path, case = model(tmp_path)
    loaded = AnatomicalModel.load(path)
    expected = case_fingerprint({**case, "parameters": case["parameters"]})
    assert loaded.context.chest.manifest["heart_case_fingerprint"] == expected
    tree = lm.tree_from_model(loaded)
    assert tree.manifest["heart_case_fingerprint"] == expected
    assert tree.manifest["heart_nodes"] == len(case["initial_position"])
    lv.require_heart(tree, fingerprint=expected)
    with pytest.raises(ValueError):
        lv.require_heart(
            lv.LungVessels(
                tree.points,
                tree.radius,
                tree.parent,
                tree.cls,
                tree.origin,
                tree.lung_mask,
                tree.affine,
                {
                    **tree.manifest,
                    "tubes": [{"anchor_ref_ct": [0, 0, 0]}],
                    "heart_case_fingerprint": "0" * 64,
                },
            ),
            fingerprint=expected,
        )


def test_package_is_cached_by_model_identity_and_loads(tmp_path, monkeypatch):
    path, _ = model(tmp_path)
    loaded = AnatomicalModel.load(path)
    root = tmp_path / "packages"
    first = lm.bind_package(loaded, root=root)
    assert first.parent == root and (first / lv.MANIFEST).exists()
    monkeypatch.setattr(
        lm, "tree_from_model", lambda *a, **k: pytest.fail("rebuilt a cached package")
    )
    assert lm.bind_package(loaded, root=root) == first
    tree = lv.load(first)
    assert len(tree) == 18
    assert (
        tree.manifest["heart_case_fingerprint"]
        == loaded.context.chest.manifest["heart_case_fingerprint"]
    )
    grown = lv.grow(tree)  # the deterministic thin branches use the model's own lobes
    assert len(grown) > len(tree)
    assert grown.lung_mask[tuple(grown.grid_index(grown.points[len(tree) :]).T)].all()


def test_mr_defaults_bind_the_derived_tree_for_a_v2_model(tmp_path, monkeypatch):
    path, _ = model(tmp_path)
    (tmp_path / "artifacts").mkdir()  # an artifact root that exists and can be written
    monkeypatch.setenv("CARDIOFORGER_ARTIFACTS", str(tmp_path / "artifacts"))
    values = {"pulmonary": {"tree_directory": "@prepared", "waveforms": str(tmp_path / "w.json")}}
    bound = bind_sources(values, run=tmp_path, anatomy=str(path))
    directory = Path(bound["pulmonary"]["tree_directory"])
    assert directory.parent == tmp_path / "artifacts" / "cardiac" / "lung-vessels-model"
    assert len(lv.load(directory)) == 18


def test_a_v1_model_without_a_tree_still_fails_explicitly(tmp_path, monkeypatch):
    from anatomy_model_support import model_fixture

    path, _, _ = model_fixture(tmp_path, monkeypatch)
    values = {"pulmonary": {"tree_directory": "@prepared", "waveforms": "x"}}
    with pytest.raises(ValueError, match="no source-bound vessel tree"):
        bind_sources(values, run=tmp_path, anatomy=str(path))


def test_position_enum_is_the_prepared_position():
    assert tuple(Position) == ("ct_mr", "us")
