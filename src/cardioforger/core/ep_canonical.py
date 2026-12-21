"""Canonical EP mesh and frame-assembled EP operators.

* **Canonical cell order.** Each EP tetrahedron lists its vertices in ascending order, the last
  two swapped when that orientation is negative (the geometry decides, so no bit is stored),
  and the cells are sorted by their ascending vertex tuple. ``encode_cells`` stores the tuples
  as four small-gap streams (21.7 MB zstd for the 7.24 M cells against 29.4 MB for the
  previous order); ``decode_cells`` inverts it with cumulative sums.
* **Frames from the 32-bit code.** ``EP.vtu`` carries ``fibre_code.decode`` of the reordered
  ``fibre-q32-v1`` codes as ``Fiber``/``Sheet``/``Sheetnormal``; the upstream generator angles
  ``Phi``/``Theta`` are dropped (they describe the BidomainMatrixGenerator tensor, whose
  horizontal sheet axes disagree with the frames).
* **Operators from the frames.** ``heart.mat``/``heart.mass.mat`` are
  ``coarse_prepare.assemble_operators`` of the canonical mesh and frames (the identity-
  deformation form of ``coupling/feedback.cu``), so runs without ``--feedback`` use the same
  tensor as the FULL feedback; a coupled run rebuilds both before every step anyway.

The EP nodes, their coordinates and every node-indexed file (stimulus, conduction system,
sensors, kept-node map) are unchanged; the mechanics, valves and coarse flow are copied.
"""

import json
import shutil
from pathlib import Path
from uuid import uuid4

import numpy as np

from cardioforger.core.hashing import file_sha256

VERSION = "ep-canonical-v1"
SUFFIX = "+" + VERSION
REPORT = "ep-canonical.json"
REGENERATED_PREPARED = (
    "electrical",
    "electrical-conduction",
    "electrical-av",
    "electrical-main",
    "feedback",
    "mapping",
    "ecg-main",
    "ring-valves",
)


def _sorted_orientation(points, tuples):
    """True where the ascending vertex tuple is positively oriented."""
    x = np.asarray(points, dtype=np.float64)
    a, b, c, d = (x[tuples[:, k]] for k in range(4))
    e1, e2, e3 = b - a, c - a, d - a
    cross = np.stack(
        [
            e2[:, 1] * e3[:, 2] - e2[:, 2] * e3[:, 1],
            e2[:, 2] * e3[:, 0] - e2[:, 0] * e3[:, 2],
            e2[:, 0] * e3[:, 1] - e2[:, 1] * e3[:, 0],
        ],
        axis=1,
    )
    det = e1[:, 0] * cross[:, 0] + e1[:, 1] * cross[:, 1] + e1[:, 2] * cross[:, 2]
    if (det == 0).any() or not np.isfinite(det).all():
        raise ValueError("EP tetrahedra must be non-degenerate")
    return det > 0


def _oriented(points, tuples):
    cells = tuples.copy()
    negative = ~_sorted_orientation(points, tuples)
    cells[negative, 2], cells[negative, 3] = tuples[negative, 3], tuples[negative, 2]
    return cells


def canonical_cells(points, cells):
    """``(canonical cells, order)``: ``canonical[i]`` is cell ``order[i]`` in canonical form."""
    tuples = np.sort(np.asarray(cells, dtype=np.int64), axis=1)
    order = np.lexsort((tuples[:, 3], tuples[:, 2], tuples[:, 1], tuples[:, 0]))
    tuples = tuples[order]
    if (np.diff(tuples, axis=1) <= 0).any():
        raise ValueError("EP tetrahedra must have four distinct vertices")
    return _oriented(points, tuples), order


def encode_cells(points, cells):
    """Gap streams of canonical cells (raises unless ``cells`` is canonical)."""
    tuples = np.sort(np.asarray(cells, dtype=np.int64), axis=1)
    if not np.array_equal(_oriented(points, tuples), cells):
        raise ValueError("cells are not in canonical form")
    keys = np.lexsort((tuples[:, 3], tuples[:, 2], tuples[:, 1], tuples[:, 0]))
    if not np.array_equal(keys, np.arange(len(tuples))):
        raise ValueError("cells are not in canonical order")
    first = np.diff(tuples[:, 0], prepend=0)
    gaps = np.diff(tuples, axis=1)
    if first.min() < 0 or first.max() > 255 or gaps.max() >= 2**32:
        raise ValueError("cell gaps exceed the stream types")
    return {
        "first": first.astype(np.uint8),
        "gap1": gaps[:, 0].astype(np.uint32),
        "gap2": gaps[:, 1].astype(np.uint32),
        "gap3": gaps[:, 2].astype(np.uint32),
    }


def decode_cells(points, streams):
    """Canonical int64 cells from ``encode_cells`` streams and the EP node coordinates."""
    a = np.cumsum(streams["first"].astype(np.int64))
    b = a + streams["gap1"].astype(np.int64)
    c = b + streams["gap2"].astype(np.int64)
    d = c + streams["gap3"].astype(np.int64)
    return _oriented(points, np.stack([a, b, c, d], axis=1))


def write_ep_mesh(path, points, cells, material, frames):
    """``EP.vtu`` (meshio binary) of the canonical mesh: points float32 mm, cells int64,
    Material float64 and the three frame columns float64."""
    import meshio

    frames = np.asarray(frames, dtype=np.float64)
    meshio.write(
        path,
        meshio.Mesh(
            np.asarray(points, dtype=np.float32),
            [("tetra", np.asarray(cells, dtype=np.int64))],
            cell_data={
                "Material": [np.asarray(material, dtype=np.float64)],
                "Fiber": [np.ascontiguousarray(frames[:, :, 0])],
                "Sheet": [np.ascontiguousarray(frames[:, :, 1])],
                "Sheetnormal": [np.ascontiguousarray(frames[:, :, 2])],
            },
        ),
        binary=True,
    )


def write_operators(geo_files, points, cells, frames, material, material_file):
    """``heart.mat``/``heart.mass.mat`` assembled from the canonical mesh and frames."""
    from cardioforger.core.septum import write_petsc_matrix
    from cardioforger.coupling.feedback import read_conductivity
    from cardioforger.electrical.coarse_prepare import assemble_operators

    conductivity = read_conductivity(material_file)
    mass, stiffness = assemble_operators(
        points, cells, frames, np.asarray(material).astype(np.int64), conductivity
    )
    write_petsc_matrix(Path(geo_files) / "heart.mat", stiffness)
    write_petsc_matrix(Path(geo_files) / "heart.mass.mat", mass)
    return {"nnz": int(stiffness.nnz), "nodes": int(stiffness.shape[0])}


def add_fibre_code(feedback, codes):
    """Store the frame code beside ``prepare_feedback`` output and mark the encoding."""
    from cardioforger.core import fibre_code

    feedback = Path(feedback)
    np.save(feedback / fibre_code.CODE_FILE, codes)
    metadata = json.loads((feedback / "feedback.json").read_text())
    metadata["basis_encoding"] = {
        "version": fibre_code.VERSION,
        "code": fibre_code.CODE_FILE,
        "basis": "basis.npy = fibre_code.decode(code); proper rotations (sign-invariant use)",
        "cell_order": VERSION,
    }
    (feedback / "feedback.json").write_text(json.dumps(metadata, indent=2) + "\n")


MAPPING_OPTIONS = {
    "reverse": True,
    "reverse_policy": "minimum-extrapolation",
    "forward_policy": "containing-tissue",
}


def _with_suffix(text):
    return text if text.endswith(SUFFIX) else text + SUFFIX


def _carry_mapping(source, ep_vtu, case, output):
    """The EP-mechanics mapping of ``source`` on a moved mesh with the same parents: EP nodes are
    affine images of their mechanical parents, so every parent and weight stays valid, while a new
    search could give a node to a neighboring tissue. Only the content hashes change."""

    output.mkdir(parents=True)
    for path in Path(source).iterdir():
        shutil.copy2(path, output / path.name)
    metadata = json.loads((output / "mapping.json").read_text())
    metadata.update(
        ep_sha256=file_sha256(ep_vtu),
        case_sha256=file_sha256(Path(case) / "case.npz"),
        carried_from=str(source),
        mapping_sha256=file_sha256(output / "mapping.npz"),
    )
    (output / "mapping.json").write_text(json.dumps(metadata, indent=2))
    return {"carried": True}


def regenerate_ep(
    stage, points, cells, material, codes, tolerance, *, fill, workers, log=print, mapping=None
):
    """Canonical ``EP.vtu`` and operators in ``stage``, and every product that depends on them.

    ``stage`` holds a ``prepared/mechanics`` already; ``codes`` are the 32-bit frames of ``cells``.
    ``mapping``: an existing mapping directory valid for this mesh, instead of a new search.
    """
    from cardioforger.core import fibre_code
    from cardioforger.core.main_preparation import CONFIG_NAMES, CONFIGS
    from cardioforger.coupling.feedback import prepare_feedback
    from cardioforger.coupling.mapping import prepare_ep_mapping
    from cardioforger.ecg.prepare import prepare_real
    from cardioforger.electrical.av_node_prepare import prepare_av_node
    from cardioforger.electrical.conduction import prepare_conduction
    from cardioforger.electrical.conduction_parameters import (
        prepare_conduction_parameters,
    )
    from cardioforger.electrical.ep_prepare import prepare_electrophysiology

    stage = Path(stage)
    source, prepared = stage / "source/JPhys", stage / "prepared"
    cells, order = canonical_cells(points, cells)
    material = np.asarray(material)[order]
    codes = np.asarray(codes)[order]
    frames = fibre_code.decode(codes)
    log("EP.vtu and frame-assembled operators")
    write_ep_mesh(source / "geoFiles/EP.vtu", points, cells, material, frames)
    operators = write_operators(
        source / "geoFiles",
        points,
        cells,
        frames,
        material,
        source / "materialFiles/materialIntra.def",
    )
    del frames
    log("Electrophysiology, feedback and mapping")
    prepare_electrophysiology(source, stage / "source/cell-fixtures", prepared / "electrical")
    prepare_feedback(
        source / "geoFiles/EP.vtu",
        source / "materialFiles/materialIntra.def",
        prepared / "feedback",
    )
    add_fibre_code(prepared / "feedback", codes)
    if mapping is not None:
        _carry_mapping(
            mapping, source / "geoFiles/EP.vtu", prepared / "mechanics", prepared / "mapping"
        )
    else:
        prepare_ep_mapping(
            source / "geoFiles/EP.vtu",
            prepared / "mechanics",
            prepared / "mapping",
            workers=workers,
            reverse_tolerance=tolerance,
            forward_fill_nearest=fill,
            **MAPPING_OPTIONS,
        )
    log("Conduction, AV node, conduction parameters and ECG")
    case_path = prepared / "mechanics/case.npz"
    conduction, av, electrical = (
        prepared / n for n in ("electrical-conduction", "electrical-av", "electrical-main")
    )
    prepare_conduction(prepared / "electrical", case_path, CONFIGS / CONFIG_NAMES[0], conduction)
    prepare_av_node(conduction, case_path, CONFIGS / CONFIG_NAMES[1], av)
    prepare_conduction_parameters(
        av, CONFIGS / CONFIG_NAMES[0], CONFIGS / CONFIG_NAMES[2], electrical
    )
    prepare_real(electrical, prepared / "feedback", prepared / "ecg-main")
    return {
        "cells": len(cells),
        "operators": operators,
        "mapping": {
            **MAPPING_OPTIONS,
            "reverse_tolerance": tolerance,
            "workers": workers,
            **({"forward_fill_nearest": True} if fill else {}),
        },
    }


def prepare_ep_canonical(data, output, *, workers=8, log=print):
    """Write ``output``: ``data`` with the canonical EP mesh and operators."""
    import meshio

    from cardioforger.core import fibre_code
    from cardioforger.core.main_preparation import (
        MANIFEST,
        _files_sha256,
        _preparation_hashes,
        portable_path,
        read_main_manifest,
    )

    data, output = Path(data).resolve(), Path(output).resolve()
    if output.exists():
        raise FileExistsError(f"Use a fresh output directory: {output}")
    record = read_main_manifest(data)
    if str(record.get("anatomy", "")).endswith(SUFFIX):
        raise ValueError("The data version already carries the canonical EP mesh")
    if not str(record.get("anatomy", "")).endswith(fibre_code.SUFFIX):
        raise ValueError("prepare-ep-canonical needs a data version with coded fibre frames")
    tolerance = (
        record.get("root_continuity", {}).get("ep_reverse_mapping_tolerance", {}).get("value")
    )
    if tolerance is None:
        raise ValueError("The source manifest lacks its EP reverse mapping tolerance")
    # A hand-edited mesh (core.hand_mesh) leaves myocardium without an EP cell: recorded fill.
    fill = bool(record.get("hand_mesh") or record.get("rim_candidate"))
    stage = output.with_name(f".{output.name}.preparing-{uuid4().hex}")
    skip = {f"prepared/{name}" for name in REGENERATED_PREPARED}

    def ignore(folder, names):
        relative = Path(folder).relative_to(data)
        return [
            name
            for name in names
            if (relative / name).as_posix() in skip
            or ((Path(folder) / name).is_symlink() and relative == Path("."))
        ]

    log("Copying the data version")
    shutil.copytree(data, stage, ignore=ignore, symlinks=True)
    log("Canonical EP cells and coded frames")
    mesh = meshio.read(data / "source/JPhys/geoFiles/EP.vtu")
    regenerated = regenerate_ep(
        stage,
        np.asarray(mesh.points),
        mesh.get_cells_type("tetra"),
        np.asarray(mesh.cell_data["Material"][0]),
        np.load(data / "prepared/feedback" / fibre_code.CODE_FILE),
        tolerance,
        fill=fill,
        workers=workers,
        log=log,
    )
    del mesh
    report = {
        "version": VERSION,
        "cells": regenerated["cells"],
        "operators": regenerated["operators"],
        "dropped_cell_fields": ["Phi", "Theta"],
        "mapping": regenerated["mapping"],
        "source": str(data),
        "source_manifest_sha256": file_sha256(data / MANIFEST),
    }
    (stage / REPORT).write_text(json.dumps(report, indent=1) + "\n")
    shutil.copy2(data / MANIFEST, stage / f"source-{MANIFEST}")
    files = _files_sha256(stage)
    manifest = dict(record)
    manifest.update(
        model=_with_suffix(record["model"]),
        anatomy=_with_suffix(record["anatomy"]),
        source_data=portable_path(data),
        source_model=record["model"],
        source_manifest_sha256=report["source_manifest_sha256"],
        preparation_staging_directory=portable_path(stage),
        workers=workers,
        preparation_sha256=_preparation_hashes(),
        files_sha256=files,
        ep_canonical={
            "version": VERSION,
            "report": REPORT,
            "mapping": report["mapping"],
            "dropped_cell_fields": report["dropped_cell_fields"],
        },
    )
    (stage / MANIFEST).write_text(json.dumps(manifest, indent=2) + "\n")
    stage.rename(output)
    return report
