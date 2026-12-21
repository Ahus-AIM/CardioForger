"""The lung vessel tree of a layered (v2) model, from the model's own vessel graph and lungs.

A v1 prepared model owns a ``lung-vessels`` package (``vessel_tree``) built on its chest mesh. A v2
model has no such package: its pulmonary arteries and veins are the nodes of its reference vessel
graph (center lines in the model's CT frame, thick CT branches down to the thin lung branches) and
its lungs are the lobes of its baked label volume. The tree built here is that forest, class by
system (artery / vein), with the lung mask of the model's own lobes; the thin branches that
``lung_vessels.grow`` adds are regenerated deterministically from it, as for a v1 package.

The package is derived, never edited: ``bind_package`` caches it under the artifact root keyed by
the model identity, the graph and body checksums and ``VERSION``, so a request that names the model
reproduces the same tree. Heart binding: the manifest records the case fingerprint of the model's
heart (``heart_case_fingerprint``) and its node count, like the package of a chest mesh. The tree
owns no heart-attached tubes, so ``require_heart`` has no node numbers to check; the fingerprint is
compared by ``PulmonaryRaster`` against the model's own.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
from scipy import ndimage as ndi

from cardioforger.anatomy import lung_vessels as lv
from cardioforger.anatomy.labels import LOBE_CODES

VERSION = "model-lung-vessels-v1"
SYSTEM_CLASS = {"pulmonary_artery": lv.ARTERY, "pulmonary_vein": lv.VEIN}
CT_ORIGINS = (0, 1)  # vessel_graph.ORIGINS: ct_label, ct_intensity
WALL_MARGIN_MM = 1.0  # lumen voxels the lobe mask keeps around a thin vessel
LOBE_REACH_MM = 4.0  # vessel capsules join the mask only this close to a lobe


def heart_fingerprint(model):
    """Case fingerprint of the model's heart (the arrays the chest fit reads)."""
    from cardioforger.anatomy.chest_mesh import case_fingerprint

    return case_fingerprint(model.context.case)


def tree_from_model(model, position="ct_mr"):
    """``LungVessels`` of the pulmonary systems of the model graph and the position's lobes."""
    graph = model.vessel_graph()
    system = np.array([graph.vessels[v].system for v in graph.vessel])
    keep = np.flatnonzero(np.isin(system, list(SYSTEM_CLASS)))
    if not len(keep):
        raise ValueError("The model's vessel graph has no pulmonary artery or vein")
    remap = -np.ones(len(graph.parent), np.int64)
    remap[keep] = np.arange(len(keep))
    parent = graph.parent[keep].astype(np.int64)
    parent = np.where(
        parent >= 0, remap[np.maximum(parent, 0)], -1
    )  # a branch off another system roots here
    cls = np.array([SYSTEM_CLASS[s] for s in system[keep]], np.uint8)
    origin = np.where(np.isin(graph.origin[keep], CT_ORIGINS), lv.EXTRACTED, lv.MESH_TUBE).astype(
        np.uint8
    )
    grid = model.document["grid"]
    h = float(grid["spacing_mm"])
    low = np.asarray(grid["origin_mm"], float)
    affine = np.eye(4)
    affine[:3, :3] *= h
    affine[:3, 3] = low
    tree = lv.LungVessels(
        graph.position_mm[keep].astype(np.float64),
        graph.radius_mm[keep].astype(np.float64),
        parent,
        cls,
        origin,
        np.zeros(tuple(grid["shape"]), bool),
        affine,
        {},
    )
    tree.lung_mask = lung_mask(model, position, tree)
    heart = model.context.case["initial_position"]
    tree.manifest = {
        "format": lv.FORMAT,
        "source": "model vessel graph and lobes",
        "version": VERSION,
        "model_identity": model.identity,
        "position": str(getattr(position, "value", position)),
        "graph_sha256": model.document["vessels"]["graph_sha256"],
        "heart_case_fingerprint": heart_fingerprint(model),
        "heart_nodes": len(heart),
        "tubes": [],
    }
    return tree


def lung_mask(model, position, tree):
    """Lobe voxels of the position's volume plus the vessel lumens that run through them."""
    volume = model.volume(position)
    lobes = np.isin(volume, np.asarray(LOBE_CODES, dtype=volume.dtype))
    if not lobes.any():
        raise ValueError("The model volume has no lung lobe voxels")
    h = float(tree.affine[0, 0])
    reach = max(round(LOBE_REACH_MM / h), 1)
    box = tuple(
        slice(
            max(int(ix[0]) - reach, 0),
            min(int(ix[-1]) + reach + 1, lobes.shape[d]),
        )
        for d, ix in enumerate(
            np.flatnonzero(lobes.any(axis=tuple(j for j in range(3) if j != d))) for d in range(3)
        )
    )
    inside = lobes[box]
    near = ndi.binary_dilation(inside, iterations=reach)
    origin = tree.affine[:3, 3] + h * np.array([s.start for s in box])
    capsules = lv.capsule_mask(
        tree, np.ones(len(tree), bool), inside.shape, origin, h, WALL_MARGIN_MM
    )
    mask = np.zeros(lobes.shape, bool)
    mask[box] = inside | (capsules & near)
    return mask


def package_directory(model, position="ct_mr", root=None):
    from cardioforger.core.artifacts import cache_directory

    key = hashlib.sha256(
        json.dumps(
            [
                VERSION,
                model.identity,
                str(getattr(position, "value", position)),
                model.document["vessels"]["graph_sha256"],
            ]
        ).encode()
    ).hexdigest()[:24]
    return Path(root or cache_directory("cardiac/lung-vessels-model")) / key


def bind_package(model, position="ct_mr", root=None):
    """Directory of the model's derived lung vessel package (built once, then reused)."""
    directory = package_directory(model, position, root)
    if (directory / lv.MANIFEST).exists():
        return directory
    tree = tree_from_model(model, position)
    extra = {k: v for k, v in tree.manifest.items() if k not in ("format",)}
    staging = directory.with_name(
        directory.name + f".tmp{hashlib.sha256(str(id(tree)).encode()).hexdigest()[:6]}"
    )
    lv.pack(tree, staging, extra)
    staging.rename(directory)
    return directory
