"""Reuse of the pad (fibers, candidate contract, pad mesh) of an earlier run of the same mesh.

The build's pad stage and the preparation stage of ``whole_model run`` are the same function on the
same mesh: ``pipeline.run_case`` loads the assembled mesh, makes the fiber frames, the candidate
contract and the pad (``pad.build_pad``) and writes ``fibres.npz``, ``contract_candidate.json`` and
``pad_mesh.npz``; the build stops there (``--stop-after pad``), the preparation goes on to the
unloading. About 270 s of the 580 s preparation of a heart (430 of 850 on case 532) repeat an
earlier result bit for bit.

The key (``pad_key``) holds what the three files are functions of and nothing else: the arrays of
the input mesh, the vessel table, the fiber and pad parameters, the contract mode, the set of
material labels of the settings (the candidate contract checks the labels have a material) and the
implementation of the pad (``piece_reuse.implementation``: ``pad``, ``fibres`` and ``contract``
with the ``ct_mesh`` modules they import and the two ``pipeline`` functions that load the mesh and
record the fibers). It does not hold the settings file, the commit or the hash of the source tree:
a change of a solver setting or of unrelated code does not recompute the pad. ``run_case`` records
the key and the sha256 of the three files under ``pieces["pad"]``; a later run given
``--reuse-from`` takes the files of the first earlier run whose key and files match; anything
else, and any record that is missing, recomputes (unknown is not a match) and says why in
``record["pad_reuse"]``. The downstream gates are untouched: the contract and pad checks of the
padded mesh run in the preparation as before.
"""

from __future__ import annotations

import shutil
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np

from cardioforger.core.hashing import file_sha256

from . import contract as contract_module
from . import pad as pad_module
from . import piece_reuse

FILES = ("pad_mesh.npz", "fibres.npz", "contract_candidate.json")
IMPLEMENTATION = {
    "roots": ("pad", "fibres", "contract"),
    "functions": (("pipeline", "load_built_mesh"), ("pipeline", "fibre_record")),
}


def sha256_file(path):
    return file_sha256(path)


def pad_key(mesh_path, settings, vessels, fibre_parameters, pad_parameters, legacy):
    """The key of the pad piece (see the module text). A value that cannot be determined raises."""
    from .export import material_labels

    implementation = piece_reuse.implementation(
        piece_reuse.running_source_root(),
        IMPLEMENTATION["roots"],
        functions=IMPLEMENTATION["functions"],
    )
    return piece_reuse.make_key(
        "pad",
        {
            "mesh_arrays_sha256": piece_reuse.npz_digest(mesh_path),
            "vessel_table_sha256": "none" if vessels is None else vessels.sha256(),
            "material_labels": sorted(material_labels(settings)),
            "fibre_parameters": asdict(fibre_parameters),
            "pad_parameters": asdict(pad_parameters or pad_module.PadParameters()),
            "legacy": bool(legacy),
            "implementation_sha256": implementation["sha256"],
        },
    )


def pad_outputs(folder):
    """sha256 of the three files of a finished pad stage in ``folder``."""
    return {name: sha256_file(Path(folder) / name) for name in FILES}


def reusable(folders, key):
    """``(folder, prior record, None)`` of the first of ``folders`` that holds a finished pad stage
    with this key and the recorded files, else ``(None, None, why)`` naming what differs or what
    is unknown, folder by folder."""
    for folder in folders:
        found = piece_reuse.find([folder], "pad", key)
        if found is None:
            continue
        folder, prior, entry = found
        stages = prior.get("stages", {})
        if any(
            stages.get(k, {}).get("status") != "ok" for k in ("fibres", "contract_candidate", "pad")
        ):
            continue
        broken = piece_reuse.verified(folder, entry)
        if broken is None:
            return folder, prior, None
    return (
        None,
        None,
        {
            "reason": "no earlier run holds this pad",
            "folders": piece_reuse.why_not(folders, "pad", key),
        },
    )


def padded_basis(basis, labels, padded_labels):
    """Basis of the padded mesh from the heart's own: the cells of ``pad.build_pad`` are the heart's
    cells without fat in their order, the pad's cells (identity frames), then the fat cells."""
    fat = np.asarray(labels) == contract_module.FAT
    pad_cells = int(np.isin(padded_labels, pad_module.PAD_LABELS).sum())
    return np.vstack(
        [
            np.asarray(basis)[~fat],
            np.tile(np.eye(3), (pad_cells, 1, 1)),
            np.asarray(basis)[fat],
        ]
    )


def copy_files(folder, output):
    """The earlier stage's three files, byte for byte, into the new preparation folder."""
    for name in FILES:
        shutil.copy2(Path(folder) / name, Path(output) / name)


def load_basis(output):
    """The heart's fiber basis (``fibres.npz``) of the copied files."""
    with np.load(Path(output) / "fibres.npz", allow_pickle=False) as data:
        return data["basis"]


def rebuild_padded(mesh, output):
    """The padded ``CandidateMesh`` of ``pad.build_pad`` from the copied ``pad_mesh.npz`` and the
    heart ``mesh`` (whose ``basis`` is the fiber basis)."""
    with np.load(Path(output) / "pad_mesh.npz", allow_pickle=False) as data:
        arrays = {key: data[key] for key in data.files}
    return replace(
        mesh,
        nodes=arrays["nodes"],
        cells=arrays["cells"],
        labels=arrays["labels"],
        triangles=arrays["triangles"],
        surface_ids=arrays["surface_ids"],
        basis=padded_basis(mesh.basis, mesh.labels, arrays["labels"]),
        markers=arrays["markers"],
        unloaded=None,
        inflated=None,
    )


def reused_stage(prior, name, folder):
    """The stage entry of a reused stage: ``ok`` with no time spent and the time it took."""
    earlier = prior["stages"][name]
    return {
        "status": "ok",
        "seconds": 0.0,
        "reused_from": str(folder),
        "seconds_when_computed": earlier.get("seconds_when_computed", earlier["seconds"]),
    }
