"""Small immutable fitted anatomy with two explicit positions (no external CT data)."""

import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from cardioforger.anatomy.context import AnatomyContext
from cardioforger.anatomy.model import FORMAT
from cardioforger.anatomy.us_position import RigidPose
from cardioforger.core.hashing import file_sha256


def model_fixture(tmp_path, monkeypatch, *, nodes=None, cells=None, labels=None, spacing_mm=1.0):
    folder = Path(tmp_path) / "anatomy"
    folder.mkdir(exist_ok=True)
    if nodes is None:
        nodes = np.array(list(np.ndindex(2, 2, 2)), float) * 0.001
    if cells is None:
        cells = np.array([[0, 1, 2, 4]])
    if labels is None:
        labels = np.full(len(cells), 30)
    parameters = np.zeros((len(cells), 11))
    parameters[:, 10] = labels
    case = {"nodes": nodes, "cells": cells, "parameters": parameters}
    context_file = folder / "context.json"
    context_spec = {
        "format": "fitted-anatomy-context-v1",
        "name": "fixture",
        "provenance": "synthetic",
        "chest": str(folder / "chest"),
        "labels": str(folder / "labels"),
        "case": str(folder / "case.npz"),
        "identities": {"fixture": "prepared"},
    }
    context_file.write_text(json.dumps(context_spec))
    for directory, names in [
        ("chest", ("manifest.json", "chest-mesh.npz", "vessel_mesh.npz", "placement.json")),
        ("labels", ("manifest.json", "labels.nii.gz", "labels.json")),
    ]:
        (folder / directory).mkdir(exist_ok=True)
        for name in names:
            (folder / directory / name).write_text("fixture")
    np.savez(folder / "case.npz", **case)
    context = SimpleNamespace(
        identity=AnatomyContext.declared_identity(context_spec),
        case=case,
        chest=SimpleNamespace(
            names=["Air", "Heart (fitted)", "HOLE", "Rib 1", "Soft tissue (body)"]
        ),
        labels=SimpleNamespace(parts={0: "Air", 27: "Rib 1", 103: "Soft tissue (body)"}),
        to_ct_mm=lambda p: np.asarray(p) * 1000,
        to_native_m=lambda p: np.asarray(p) / 1000,
        input_path=lambda k: folder / ("case.npz" if k == "case" else k),
    )
    monkeypatch.setattr(AnatomyContext, "load", lambda path: context)
    volume = np.zeros((24, 24, 24), np.uint16)
    volume[2:22, 2:22, 2:22] = 103
    volume[10:14, 10:14, 10:14] = 1031
    volume[17, 8:16, 8:16] = 27
    us = np.roll(volume, 2, axis=0)
    zero = RigidPose(np.zeros(3), np.zeros(3), np.zeros(3)).metadata()
    pose = RigidPose(np.zeros(3), np.array([2 * spacing_mm, 0.0, 0.0]), np.zeros(3)).metadata()
    np.save(folder / "reference.npy", volume)
    np.save(folder / "us.npy", us)
    classes = {
        "0": {"name": "Air", "category": "air"},
        "27": {"name": "Rib 1", "category": "bone"},
        "103": {"name": "Soft tissue (body)", "category": "soft"},
        "1031": {"name": "Native myocardium", "category": "cardiac_muscle"},
    }
    files = [context_file, folder / "reference.npy", folder / "us.npy"]
    doc = {
        "format": FORMAT,
        "context": str(context_file),
        "context_identity": context.identity,
        "grid": {"origin_mm": [-12 * spacing_mm] * 3, "spacing_mm": spacing_mm, "shape": [24] * 3},
        "positions": {
            "ct_mr": {"volume": str(folder / "reference.npy"), "heart_pose": zero},
            "us": {"volume": str(folder / "us.npy"), "heart_pose": pose},
        },
        "classes": classes,
        "files": {str(p): file_sha256(p) for p in files},
        "limits": ["Synthetic fixture"],
    }
    doc["identity"] = hashlib.sha256(
        json.dumps(doc, sort_keys=True, allow_nan=False).encode()
    ).hexdigest()
    path = folder / "model.json"
    path.write_text(json.dumps(doc))
    parts = SimpleNamespace(
        cells=torch.tensor(cells),
        labels=torch.tensor(labels),
        node_count=len(nodes),
        mesh_identity="fixture",
    )
    return path, context, parts


def scene_spec(tmp_path, model, position="ct_mr", **options):
    path = Path(tmp_path) / f"{position}-spec.json"
    path.write_text(json.dumps({"schema": 1, "model": str(model), "position": position, **options}))
    return path
