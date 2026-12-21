"""The pulmonary trunk patch: a material entry of the template, applied at case preparation.

The template (``joint-vessels-v5-cs``) has a pulmonary trunk stub wall that is a single layer of
tetrahedra, 1.1 to 1.2 mm thick and 3.9 times softer than the aortic wall. At the valve-closing
step the wall jolts by about 1 mm and the nonlinear solve at that step stalls or starts from an
inverted predictor. The patch multiplies the neo-Hookean ``a`` and ``k`` of the 75 tetrahedra
around two template nodes by ``configs/template-materials.json``'s factor.

Uncut hearts use the original seed numbering. On an excised mesh, the distal patch
may have been removed in full. Verify retained pulmonary cells against the pinned
parent and record that outcome explicitly. Never reinterpret an old index in
compact numbering or transfer the material to another wall.
``apply`` runs on the prepared case of every mesh that has the
seed signature (``prepare_exported``), records the patch in ``case.json`` (which is part of the
checkpoint configuration identity) and refuses by name a mesh whose neighborhood of the seeds is
not the template's.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

CONFIG = Path(__file__).parent / "configs" / "template-materials.json"
NAME = "pulmonary_trunk_patch"


class TemplatePatchError(RuntimeError):
    """The mesh has the pulmonary trunk seed nodes but not the template's wall around them, or a
    template-route heart has no patch."""


def specification():
    document = json.loads(CONFIG.read_text())
    if document.get("schema") != "ct-template-materials-v1" or NAME not in document:
        raise TemplatePatchError(f"{CONFIG} is not a ct-template-materials-v1 file with {NAME}")
    return document[NAME]


def patch_cells(cells, labels, spec=None):
    """``(touching, patch)``: indices of the tetrahedra that touch a seed node and of the patch
    (those that share a node with one of them). ``None`` when no tetrahedron touches a seed node
    (a mesh that is not the template's); ``TemplatePatchError`` when the neighborhood is not the
    template's (count or tissue label differ)."""
    spec = specification() if spec is None else spec
    cells, labels = np.asarray(cells), np.asarray(labels)
    touching = np.flatnonzero(np.isin(cells, spec["seed_nodes"]).any(axis=1))
    if not len(touching):
        return None
    expected = spec["template"]
    label = spec["tissue_label"]
    if len(touching) != expected["cells_touching_seeds"] or (labels[touching] != label).any():
        raise TemplatePatchError(
            f"{NAME}: {len(touching)} tetrahedra touch the seed nodes {spec['seed_nodes']} "
            f"(labels {sorted(set(labels[touching].tolist()))}); the template has "
            f"{expected['cells_touching_seeds']} of label {label}"
        )
    ring = np.unique(cells[touching])
    patch = np.flatnonzero(np.isin(cells, ring).any(axis=1))
    if len(patch) != expected["cells"] or (labels[patch] != label).any():
        raise TemplatePatchError(
            f"{NAME}: the patch has {len(patch)} tetrahedra "
            f"(labels {sorted(set(labels[patch].tolist()))}); the template has "
            f"{expected['cells']} of label {label}"
        )
    return touching, patch


def pulmonary_ancestry(mesh):
    """Bind parent indices to the retained PA connectivity before TetGen export."""
    rows = np.flatnonzero(mesh["groups"] == "PA")
    parent = mesh["pa_parent_cells"]
    if not len(rows) or len(rows) != len(parent):
        raise TemplatePatchError("Incomplete pulmonary wall ancestry")
    return dict(
        parent=parent.tolist(), rows=rows.tolist(), signature=_signature(mesh["cells"][rows])
    )


def _signature(cells):
    return hashlib.sha256(np.asarray(cells, dtype="<i8").tobytes()).hexdigest()


def _excised_patch(cells, labels, ancestry, parent, spec):
    """Require a one-to-one retained wall and proof that the entire patch is absent."""

    def checked(key, size):
        ids = np.asarray(ancestry[key])
        if (
            ids.ndim != 1
            or not len(ids)
            or ids.dtype.kind not in "iu"
            or ids[0] < 0
            or ids[-1] >= size
            or (ids[1:] <= ids[:-1]).any()
        ):
            raise TemplatePatchError(f"Invalid pulmonary {key} indices")
        return ids

    original = parent["cells"]
    src = checked("parent", len(original))
    rows = checked("rows", len(cells))

    def compact(c):
        return np.unique(c, return_inverse=True)[1]

    if (
        not (parent["groups"][src] == "PA").all()
        or not np.array_equal(parent["labels"][src], labels[rows])
        or not np.array_equal(compact(original[src]), compact(cells[rows]))
        or _signature(cells[rows]) != ancestry["signature"]
    ):
        raise TemplatePatchError("Pulmonary cell ancestry or connectivity mismatch")
    _, patch = patch_cells(original, parent["labels"], spec)
    if not (parent["groups"][patch] == "PA").all() or np.intersect1d(src, patch).size:
        raise TemplatePatchError("Cut includes pulmonary patch cells and requires a mapped patch")
    return dict(
        name=NAME,
        version=spec["version"],
        status="excised",
        cells=0,
        parent_cells=len(patch),
        parent_patch_sha256=_signature(patch),
        ancestry=ancestry,
    )


def _verify_excision(cells, labels, ancestry, spec):
    from cardioforger.core.artifacts import data_root
    from cardioforger.core.hashing import file_sha256

    from . import template_defaults as defaults

    template = json.loads(defaults.package_path(defaults.GENERIC_REBUILD).read_text())["template"]
    path = data_root() / ("ct" + str(template["case"]) + "-mesh") / template["file"]
    if file_sha256(path) != template["sha256"]:
        raise TemplatePatchError("Pulmonary patch parent template changed")
    with np.load(path, allow_pickle=False) as parent:
        record = _excised_patch(cells, labels, ancestry, parent, spec)
    return record | {"template_sha256": template["sha256"]}


def apply(case_dir, spec=None, *, ancestry=None):
    """Scale ``a`` and ``k`` of the patch in the prepared case ``case_dir`` and record the patch in
    ``case.json``. Returns the record, or ``None`` for a mesh without the seed nodes (not a
    template-route mesh). A case that already carries the patch is refused (it would be scaled
    twice)."""
    case_dir = Path(case_dir)
    spec = specification() if spec is None else spec
    with np.load(case_dir / "case.npz", allow_pickle=False) as store:
        arrays = {key: store[key] for key in store.files}
    metadata_path = case_dir / "case.json"
    metadata = json.loads(metadata_path.read_text())
    if NAME in metadata:
        raise TemplatePatchError(f"{case_dir} already carries {NAME}")
    labels = arrays["parameters"][:, 10].round().astype(np.int64)
    if ancestry is not None:
        record = _verify_excision(arrays["cells"], labels, ancestry, spec)
        metadata[NAME] = record
        metadata_path.write_text(json.dumps(metadata, indent=2) + "\n")
        return record
    found = patch_cells(arrays["cells"], labels, spec)
    if found is None:
        return None
    touching, patch = found
    parameters = arrays["parameters"].copy()
    parameters[patch, 1] *= spec["scale"]["a"]
    parameters[patch, 2] *= spec["scale"]["k"]
    arrays["parameters"] = parameters
    np.savez(case_dir / "case.npz", **arrays)
    record = {
        "name": NAME,
        "version": spec["version"],
        "tissue_label": spec["tissue_label"],
        "seed_nodes": list(spec["seed_nodes"]),
        "scale": dict(spec["scale"]),
        "cells_touching_seeds": len(touching),
        "cells": len(patch),
        "volume_mm3": float(arrays["volume"][patch].sum() * 1e9),
        "cell_set_sha256": hashlib.sha256(patch.astype("<i8").tobytes()).hexdigest(),
    }
    metadata[NAME] = record
    metadata_path.write_text(json.dumps(metadata, indent=2) + "\n")
    return record


def require(case_dir):
    """The record of ``case_dir``'s patch; ``TemplatePatchError`` when a template-route heart has
    none."""
    metadata = json.loads((Path(case_dir) / "case.json").read_text())
    if NAME not in metadata:
        raise TemplatePatchError(
            f"{NAME}: the prepared case has no tetrahedron touching the seed nodes "
            f"{specification()['seed_nodes']}; a heart of the template route must carry the patch"
        )
    return metadata[NAME]
