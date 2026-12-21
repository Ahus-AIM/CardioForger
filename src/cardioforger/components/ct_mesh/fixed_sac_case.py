"""Replace the pad of a prepared CT case by the fixed hull sac (experimental).

``python -m cardioforger.components.ct_mesh.fixed_sac_case SOURCE_CASE_DIR OUTPUT_DIR``

``SOURCE_CASE_DIR`` is a pipeline case directory (``case/``, ``ep/prepared/``, ``export/settings/``)
that carries the pad. The pad cells (60, 61) form one contiguous block of cells (the cells after it,
the simulated fat 2001 of the whole-model mesh, move up) and the pad nodes are the trailing rows of
every node array and share no node with any other cell; the pad is cut (verified), surface 161 goes,
and the sac of ``fixed_sac`` is appended as fixed nodes without cells: tag 194 (sac, slave) and tag 195
(outer faces that the sac faces, master). Without fat tag 195 is the faces of surface 160 that the sac
faces. With fat (2001) it is the exposed outer surface of heart plus fat: the boundary faces of all
non-pad cells owned by the myocardium or the fat, minus the faces of the cavity, orifice and lumen
surfaces, because the holding force of the sac acts on that surface (surface 160 stays the myocardial
epicardium under the fat). The sac is built at the loaded start state (``initial_position``), the
configuration the run begins in, from the mesh's own cavity surfaces (``fixed_sac``) and written with
its signed distance field ``case/sac_field.npz``. The forward mapping loses its pad rows. Everything
else is linked to the source.
"""

from __future__ import annotations

import argparse
import dataclasses
import hashlib
import json
import os
import shutil
import time
from pathlib import Path

import numpy as np
from scipy import ndimage

from cardioforger.components.ct_mesh import (
    contract,
    fixed_sac,
    opening_contact,
    stage_reuse,
)
from cardioforger.components.ct_mesh import piece_reuse as reuse
from cardioforger.components.ct_mesh.sac_defaults import (
    DEFAULT_BACKSTOP,
    DEFAULT_CROSSED_AREA_LIMIT,
    DEFAULT_FILM_DAMPING_PA_S_PER_M,
    DEFAULT_FILM_OFFSET_M,
    DEFAULT_FILM_OUTWARD_BLEND_WIDTH_M,
    DEFAULT_FILM_OUTWARD_STIFFNESS_RATIO,
    DEFAULT_FILM_OUTWARD_STIFFNESS_RATIO_FAT,
    DEFAULT_FILM_PATCH,
    DEFAULT_FILM_STIFFNESS_BY_LABEL,
    DEFAULT_FILM_STIFFNESS_FAT_PA_PER_M,
    DEFAULT_FILM_STIFFNESS_PA_PER_M,
    film_stiffness_by_label_record,
    normalise_film_stiffness_by_label,
)
from cardioforger.components.ct_mesh.tetmesh import face_keys
from cardioforger.core.hashing import file_sha256
from cardioforger.coupling.fixed_sac import under_fat_faces

PAD_LABELS = (60, 61)
CASE_ARRAYS_CELLS = (
    "original_basis",
    "original_gradient",
    "original_volume",
    "cells",
    "gradient",
    "volume",
    "basis",
    "parameters",
)
CASE_ARRAYS_NODES = ("nodes", "original_nodes", "initial_position", "fixed")
MAPPING_ROWS = (
    "points",
    "weights",
    "ep_cells",
    "coupled",
    "forward_mapped",
    "forward_ambiguous",
    "forward_unknown_material",
    "forward_containing_count",
    "forward_compatible_count",
)


PIECE = "sac"
# the files of a sac that are content (arrays and checks); case.json, the wave and mapping files and
# the links are written again from the run's own source (see ``prepare``)
CONTENT_FILES = ("case/case.npz", "case/sac_field.npz", "sac_surface.npz", "checks.json")
REWRITTEN_BLOCKS = ("wave_lumen_files", "fibres_check", "pad_removal_reindexes")
# the arrays of a sac case that ``carry_wave_files`` reads after the sac is made or taken
TAKEN_CASE_ARRAYS = ("cells", "parameters", "triangles", "surface_ids")


def sac_key(source, source_exclusion, parameters, options, arrays=None):
    """The content key of a sac: the arrays of the source case, its contact exclusion, the builder
    parameters (not ``workers``, the processes the contour uses), every option of ``prepare`` and the
    implementation. ``case.json`` is not hashed beyond the exclusion: the rest of it is copied
    through into this run's own ``case.json``, never read. ``arrays``: the arrays of the source
    case when the caller has them loaded (the same digest as reading the file again)."""
    return reuse.make_key(
        PIECE,
        {
            "case_npz_arrays_sha256": (
                reuse.npz_digest(Path(source) / "case/case.npz")
                if arrays is None
                else reuse.digest_arrays((name, arrays[name]) for name in sorted(arrays))
            ),
            "contact_master_exclusion": source_exclusion,
            "parameters": {
                k: v for k, v in dataclasses.asdict(parameters).items() if k != "workers"
            },
            "options": options,
            "implementation_sha256": stage_reuse.sac_implementation()["sha256"],
        },
    )


def block_digest(block):
    """sha256 of the ``fixed_sac`` record of ``case.json`` without the parts written again from
    the run's own folders."""
    return reuse.sha256_text(
        reuse.json_canonical({k: v for k, v in block.items() if k not in REWRITTEN_BLOCKS})
    )


def _block_unchanged(folder, record):
    """The recorded digest of the earlier ``fixed_sac`` record against the file on disk."""
    try:
        block = json.loads((Path(folder) / "case/case.json").read_text())["fixed_sac"]
    except (OSError, ValueError, KeyError):
        return "case/case.json has no fixed_sac record"
    if block_digest(block) != record.get("block_sha256"):
        return "fixed_sac record of case.json changed"
    if block["field"]["sha256"] != (record.get("outputs") or {}).get("case/sac_field.npz"):
        return "field sha256 of the record is not the field file's"
    return None


def take_sac(earlier, output, log=print):
    """The content files of an earlier sac linked or copied into ``output`` and its ``fixed_sac``
    record (without the parts written again), or ``None`` when the record names a path of the
    earlier run: such a record is bound to that run and cannot be taken."""
    earlier, output = Path(earlier), Path(output)
    block = json.loads((earlier / "case/case.json").read_text())["fixed_sac"]
    root = str(earlier.parent.parent)  # <run>/sac/<case>
    if root in json.dumps({k: v for k, v in block.items() if k not in REWRITTEN_BLOCKS}):
        log(f"sac of {earlier} is bound to its run ({root}): not taken")
        return None
    for relative in CONTENT_FILES:
        stage_reuse.link_or_copy(earlier / relative, output / relative)
    return {k: v for k, v in block.items() if k not in REWRITTEN_BLOCKS}


def strip_pad(data):
    """Case arrays without the pad; verifies that the pad cells are one contiguous block, that the
    pad nodes are the trailing block of nodes and that no other cell shares a node with them."""
    labels = data["parameters"][:, 10].astype(int)
    pad = np.isin(labels, PAD_LABELS)
    where = np.flatnonzero(pad)
    if not pad.any() or where[-1] - where[0] + 1 != len(where):
        raise ValueError("the pad cells are not one contiguous block of cells")
    keep = ~pad
    n_cells = int(keep.sum())
    pad_nodes = np.unique(data["cells"][pad])
    heart_nodes = np.unique(data["cells"][keep])
    n_nodes = int(heart_nodes.max()) + 1
    if (
        len(heart_nodes) != n_nodes
        or pad_nodes.min() != n_nodes
        or pad_nodes.max() + 1 != len(data["nodes"])
    ):
        raise ValueError("the pad nodes are not the trailing block of nodes, or share nodes")
    surface_ids, triangles = data["surface_ids"], data["triangles"]
    other = surface_ids != 161
    if (triangles[other] >= n_nodes).any():
        raise ValueError("a surface other than 161 uses a pad node")
    out = {k: data[k][:n_nodes] for k in CASE_ARRAYS_NODES}
    out.update({k: data[k][keep] for k in CASE_ARRAYS_CELLS})
    out["triangles"], out["surface_ids"] = triangles[other], surface_ids[other]
    return out, n_cells, n_nodes


def exposed_outer_faces(nodes_m, cells, labels, triangles, surface_ids, fat_label=2001):
    """Outward-oriented boundary faces of the heart and fat tetrahedra that border no other cell and
    lie on none of the cavity, orifice, lumen or bore surfaces, with the label of the owning cell."""
    keep_labels = (*fixed_sac.VENTRICLES, *fixed_sac.RINGS, *fixed_sac.ATRIA, fat_label)
    faces = np.vstack(
        [cells[:, [1, 2, 3]], cells[:, [0, 2, 3]], cells[:, [0, 1, 3]], cells[:, [0, 1, 2]]]
    )
    owner = np.tile(np.arange(len(cells)), 4)
    base = int(cells.max()) + 1

    def key(f):
        f = np.sort(f, 1).astype(np.int64)
        return (f[:, 0] * base + f[:, 1]) * base + f[:, 2]

    keys = key(faces)
    _, inverse, count = np.unique(keys, return_inverse=True, return_counts=True)
    single = count[inverse] == 1
    faces, owner = faces[single], owner[single]
    tagged = key(triangles[np.isin(surface_ids, fixed_sac.NOT_OUTER_SURFACES)])
    keep = ~np.isin(key(faces), tagged) & np.isin(labels[owner], keep_labels)
    faces, owner = faces[keep], owner[keep]
    normal = np.cross(
        nodes_m[faces[:, 1]] - nodes_m[faces[:, 0]], nodes_m[faces[:, 2]] - nodes_m[faces[:, 0]]
    )
    outward = ((nodes_m[faces].mean(1) - nodes_m[cells[owner]].mean(1)) * normal).sum(1) > 0
    faces[~outward] = faces[~outward][:, [0, 2, 1]]
    return faces, labels[owner]


def heart_patch(nodes_m, triangles, surface_ids, sac, cells, labels):
    """Faces of the outer surface that the sac faces (nearest sac point not on a rim), up to the cut.

    Without fat the outer surface is surface 160. With fat it is the exposed outer surface of heart
    plus fat (``exposed_outer_faces``)."""
    mm = 1e3
    if (labels == fixed_sac.FAT[0]).any():
        faces, _ = exposed_outer_faces(nodes_m, cells, labels, triangles, surface_ids)
    else:
        faces = triangles[surface_ids == 160]
    centre = nodes_m[faces].mean(1)
    _, faced = fixed_sac.faced_gaps(sac.nodes_m * mm, sac.triangles, centre * mm)
    height = (centre - np.asarray(sac.frame["centre_m"])) @ np.asarray(sac.frame["normal"])
    return faces[faced & (height <= sac.frame["z_cut_m"])]


PATCH_TAGS = (fixed_sac.HEART_PATCH, fixed_sac.UNDER_FAT_PATCH)
WAVE_FILES = ("aortic-wave.npz", "aortic-wave.json", "aortic-wall.json")
MASK_FILE = "aortic-wall-mask.npy"
# surfaces of the wave lumen in the order of ``aortic_wave.lumen_faces``: wall, valve disk (reversed),
# outlet disk, ostia
LUMEN_SURFACES = (175, 173, 176, 188)


def find_wave_source(source):
    """Directory with the wave lumen files of the stiffened case that ``source`` shares its case
    with: ``source`` itself, else ``stiffened/<name>`` beside its ``preparation`` directory."""
    source = Path(source)
    for candidate in (source, source.parent.parent / "stiffened" / source.name):
        if (candidate / MASK_FILE).is_file() and (candidate / "aortic-wave.npz").is_file():
            return candidate
    return None


def _lumen_faces_sha(triangles, surface_ids):
    by_id = {k: triangles[surface_ids == k] for k in LUMEN_SURFACES}
    parts = [by_id[175], by_id[173][:, ::-1], by_id[176]]
    if len(by_id[188]):
        parts.append(by_id[188])
    faces = np.concatenate(parts)
    return hashlib.sha256(np.ascontiguousarray(faces, dtype=np.int64).tobytes()).hexdigest()


def _stiffened_parameters_equal(wave_source, keep, stripped):
    path = Path(wave_source) / "case/case.npz"
    if not path.is_file():
        return False
    with np.load(path) as f:
        stiffened = f["parameters"]
    return bool(
        len(stiffened) == len(keep) and np.array_equal(stiffened[keep], stripped["parameters"])
    )


def carry_wave_files(wave_source, output, data, stripped, log):
    """Carry the wave lumen files of the stiffened case beside the new case and verify them.

    The per-cell wall mask loses the pad rows exactly as the case arrays do (the cells after the
    pad move up); the lumen segment geometry is defined on the lumen surface faces, whose node
    numbers do not change (the pad nodes trail), and is copied: its recorded face hash must equal
    the hash of the lumen faces of the new case."""
    mask = np.load(wave_source / MASK_FILE)
    source_labels = data["parameters"][:, 10].astype(int)
    source_triangles, source_ids = data["triangles"], data["surface_ids"]
    keep = ~np.isin(source_labels, PAD_LABELS)
    if len(mask) != len(source_labels):
        raise ValueError(
            f"the wall mask has {len(mask)} rows, the source case {len(source_labels)} cells"
        )
    if mask[~keep].any():
        raise ValueError("the aortic wall mask selects pad cells")
    new_mask = mask[keep]
    np.save(output / MASK_FILE, new_mask)
    for name in WAVE_FILES:
        if (wave_source / name).is_file():
            shutil.copy2(wave_source / name, output / name)
    wave = np.load(output / "aortic-wave.npz")
    recorded = str(wave["faces_sha256"])
    new_ids, new_triangles = stripped["surface_ids"], stripped["triangles"]
    record = {
        "wave_source": str(wave_source),
        "mask_rows_before": len(mask),
        "mask_rows_after": len(new_mask),
        "wall_cells_before": int(mask.sum()),
        "wall_cells_after": int(new_mask.sum()),
        "wall_cells_on_pad": int(mask[~keep].sum()),
        "mask_sha256_after": hashlib.sha256(np.ascontiguousarray(new_mask).tobytes()).hexdigest(),
        "lumen_faces_sha256_recorded": recorded,
        "lumen_faces_sha256_source_case": _lumen_faces_sha(source_triangles, source_ids),
        "lumen_faces_sha256_new_case": _lumen_faces_sha(new_triangles, new_ids),
        "wall_faces": int((new_ids == LUMEN_SURFACES[0]).sum()),
        "wave_n_wall": int(wave["n_wall"]),
        # the new case must carry the parameters of the STIFFENED case (not only its wall mask)
        "stiffened_parameters_equal": _stiffened_parameters_equal(wave_source, keep, stripped),
    }
    ok = (
        record["wall_cells_after"] == record["wall_cells_before"]
        and record["lumen_faces_sha256_new_case"]
        == recorded
        == record["lumen_faces_sha256_source_case"]
        and record["wave_n_wall"] == record["wall_faces"]
        and len(new_mask) == len(stripped["cells"])
        and record["stiffened_parameters_equal"]
    )
    record["verified"] = bool(ok)
    log(f"wave lumen files carried: {record}")
    if not ok:
        raise ValueError(f"the wave lumen files do not match the pad-free case: {record}")
    return record


def verify_fibres(source, stripped):
    """Fiber frames of ``fibres.npz`` beside the source (written for the pad-free cells) against the
    case's ``original_basis`` (the fiber frame of the unloaded state; ``basis`` is the loaded-state
    frame) after the pad removal: same rows, same values."""
    path = Path(source) / "fibres.npz"
    if not path.is_file():
        return None
    with np.load(path) as f:
        basis = f["basis"]
    same_rows = basis.shape == stripped["original_basis"].shape
    return {
        "file": str(path),
        "rows": len(basis),
        "compared_with": "original_basis",
        "rows_equal_case_cells": bool(same_rows),
        "max_abs_difference": float(np.abs(basis - stripped["original_basis"]).max())
        if same_rows
        else None,
    }


def drop_mouth_faces(nodes_m, triangles, surface_ids, patch):
    """``patch`` without the faces in the mouth zones of the declared vessel openings.

    The zones are those of ``opening_contact`` (the same rule that excludes them from the pad
    master surface 160), applied to the faces of the sac's outer patch (tag 195), which with fat
    can be the fat surface over a bore. Returns (patch, record of the zones on the patch)."""
    zone = opening_contact.mouth_exclusion(nodes_m, triangles, surface_ids, faces=patch)
    named = np.asarray(zone["triangles"], np.int64).reshape(-1, 3)
    base = int(max(patch.max(initial=0), named.max(initial=0))) + 1
    keys = np.isin(face_keys(patch, base), face_keys(named, base))
    record = {k: v for k, v in zone.items() if k != "triangles"}
    record["patch_faces_removed"] = int(keys.sum())
    return patch[~keys], record


def mouth_exclusion_check(nodes_m, triangles, surface_ids, patch, source_record, applied):
    """Check: no face of the final patch lies in a mouth zone, and the openings found equal the
    source case's recorded exclusion (``contact_master_exclusion``), which names them for 160."""
    again = opening_contact.mouth_exclusion(nodes_m, triangles, surface_ids, faces=patch)
    remaining = int(again["excluded_faces"])
    recorded = [
        (o["wall_id"], tuple(o["rim_nodes"])) for o in (source_record or {}).get("openings", [])
    ]
    found = [(o["wall_id"], tuple(o["rim_nodes"])) for o in applied["openings"]]
    ok = remaining == 0 and found == recorded
    return contract.Check(
        "fixed_sac_mouth_exclusion",
        contract.PASS if ok else contract.FAIL,
        f"{remaining} patch faces remain in a mouth zone; {len(found)} openings found, "
        f"{len(recorded)} recorded for surface 160; {applied['patch_faces_removed']} patch faces "
        f"({applied['excluded_area_mm2']:.0f} mm2) removed",
        {
            "remaining_faces": remaining,
            "openings": len(found),
            "recorded_openings": len(recorded),
            "removed_faces": applied["patch_faces_removed"],
        },
    )


def _faces_area_cm2(nodes_m, faces):
    if not len(faces):
        return 0.0
    cross = np.cross(
        nodes_m[faces[:, 1]] - nodes_m[faces[:, 0]], nodes_m[faces[:, 2]] - nodes_m[faces[:, 0]]
    )
    return float(0.5 * np.linalg.norm(cross, axis=1).sum() * 1e4)


def covered_under_fat_faces(nodes_m, cells, labels, triangles, surface_ids, sac):
    """Faces of the myocardium under the fat that the sac covers, and what the rule left out.

    The rule of the outer patch (``heart_patch``, ``drop_mouth_faces``) applied to the face
    centroids: the nearest sac point is not on a rim (so not in a vessel clearance or atrial-reach
    hole), the face is below the cut plane, and it is not in a vessel-mouth zone. A face the sac does
    not cover would hold the wall to a surface that is not there. Returns (faces, record)."""
    mm = 1e3
    faces = under_fat_faces(cells, labels)
    centre = nodes_m[faces].mean(1)
    _, faced = fixed_sac.faced_gaps(sac.nodes_m * mm, sac.triangles, centre * mm)
    height = (centre - np.asarray(sac.frame["centre_m"])) @ np.asarray(sac.frame["normal"])
    below = height <= sac.frame["z_cut_m"]
    kept, mouth = drop_mouth_faces(nodes_m, triangles, surface_ids, faces[faced & below])
    record = {
        "faces_shared_by_heart_and_fat": len(faces),
        "area_cm2": _faces_area_cm2(nodes_m, faces),
        # the rules in order: above the cut plane, then below it but not faced by the sac, then the
        # vessel-mouth zones: every excluded face is counted once
        "above_the_cut_plane": {
            "faces": int((~below).sum()),
            "area_cm2": _faces_area_cm2(nodes_m, faces[~below]),
        },
        "below_the_cut_plane_not_faced_by_the_sac": {
            "faces": int((below & ~faced).sum()),
            "area_cm2": _faces_area_cm2(nodes_m, faces[below & ~faced]),
        },
        "in_vessel_mouth_zones": {
            "faces": mouth["patch_faces_removed"],
            "area_cm2": _faces_area_cm2(nodes_m, faces[faced & below])
            - _faces_area_cm2(nodes_m, kept),
        },
        "covered_faces": len(kept),
        "covered_area_cm2": _faces_area_cm2(nodes_m, kept),
    }
    return kept, record


def patch_statistics(nodes_m, cells, labels, triangles, surface_ids, patch, sac, under, excluded):
    """Numbers of the finished surface: the film's rest gap at the patch nodes (from the field, mm)
    and the patch area split by the owner of each face (simulated fat 2001 or bare heart wall).
    ``under`` are the covered faces of the myocardium under the fat, ``excluded`` the record of
    those that the coverage rule left out (``covered_under_fat_faces``)."""
    faces, owner = exposed_outer_faces(nodes_m, cells, labels, triangles, surface_ids)
    base = int(max(patch.max(), faces.max())) + 1
    fat = dict(
        zip(face_keys(faces, base).tolist(), (owner == fixed_sac.FAT[0]).tolist(), strict=True)
    )
    on_fat = np.array([fat.get(k, False) for k in face_keys(patch, base).tolist()], bool)
    area = (
        0.5
        * np.linalg.norm(
            np.cross(
                nodes_m[patch[:, 1]] - nodes_m[patch[:, 0]],
                nodes_m[patch[:, 2]] - nodes_m[patch[:, 0]],
            ),
            axis=1,
        )
        * 1e4
    )
    used = np.unique(patch)
    index = (nodes_m[used] - np.asarray(sac.field["origin_m"])) / sac.field["spacing_m"]
    gap_mm = -1e3 * ndimage.map_coordinates(
        np.asarray(sac.field["phi"], np.float64), index.T, order=1, mode="nearest"
    )
    # the myocardium under the fat: covered faces shared by a heart cell and a fat cell, each with
    # its own rest gap through the fat (the film acts there with film_patch "epicardium")
    under_area = (
        0.5
        * np.linalg.norm(
            np.cross(
                nodes_m[under[:, 1]] - nodes_m[under[:, 0]],
                nodes_m[under[:, 2]] - nodes_m[under[:, 0]],
            ),
            axis=1,
        )
        * 1e4
    )
    centre = nodes_m[under].mean(1)
    under_gap_mm = -1e3 * ndimage.map_coordinates(
        np.asarray(sac.field["phi"], np.float64),
        ((centre - np.asarray(sac.field["origin_m"])) / sac.field["spacing_m"]).T,
        order=1,
        mode="nearest",
    )
    return {
        "film_faces": {
            "outer_bare_wall": {
                "faces": int((~on_fat).sum()),
                "area_cm2": float(area[~on_fat].sum()),
            },
            "outer_fat": {"faces": int(on_fat.sum()), "area_cm2": float(area[on_fat].sum())},
            "wall_under_fat": {
                "faces": len(under),
                "area_cm2": float(under_area.sum()),
                "rest_gap_centroid_mm": {
                    "min": float(under_gap_mm.min()),
                    "median": float(np.median(under_gap_mm)),
                    "p95": float(np.percentile(under_gap_mm, 95)),
                    "max": float(under_gap_mm.max()),
                }
                if len(under_gap_mm)
                else None,
                "excluded_by_the_coverage_rule": excluded,
            },
        },
        "patch_faces": len(patch),
        "patch_area_cm2": float(area.sum()),
        "patch_area_on_fat_cm2": float(area[on_fat].sum()),
        "patch_area_on_bare_wall_cm2": float(area[~on_fat].sum()),
        "rest_gap_patch_nodes_mm": {
            "min": float(gap_mm.min()),
            "median": float(np.median(gap_mm)),
            "p95": float(np.percentile(gap_mm, 95)),
            "max": float(gap_mm.max()),
        },
    }


def prepare(
    source,
    output,
    parameters=None,
    penalty_pa_per_m=1e9,
    search_m=8e-3,
    log=print,
    wave_source=None,
    film_stiffness_pa_per_m=DEFAULT_FILM_STIFFNESS_PA_PER_M,
    film_damping_pa_s_per_m=DEFAULT_FILM_DAMPING_PA_S_PER_M,
    film_patch=DEFAULT_FILM_PATCH,
    film_stiffness_fat_pa_per_m=DEFAULT_FILM_STIFFNESS_FAT_PA_PER_M,
    film_outward_stiffness_ratio=DEFAULT_FILM_OUTWARD_STIFFNESS_RATIO,
    film_outward_stiffness_ratio_fat=DEFAULT_FILM_OUTWARD_STIFFNESS_RATIO_FAT,
    film_outward_blend_width_m=DEFAULT_FILM_OUTWARD_BLEND_WIDTH_M,
    film_stiffness_by_label=DEFAULT_FILM_STIFFNESS_BY_LABEL,
    added_fluid_ml=0.0,
    capacity_reduction_ml=0.0,
    load_ramp_s=None,
    backstop=DEFAULT_BACKSTOP,
    crossed_area_limit=DEFAULT_CROSSED_AREA_LIMIT,
    reuse_from=(),
):
    """Case with the fixed sac of ``fixed_sac`` instead of the pad of ``source``.

    ``film_stiffness_pa_per_m`` is the stiffness of the local sliding film; ``added_fluid_ml``
    (effusion), ``capacity_reduction_ml`` (constriction) and ``load_ramp_s`` (time over which
    they are applied; None = from the start) parametrize the global sac pressure (all zero in the
    normal heart). ``backstop`` "contact" keeps the penalty contact with its penetration gate,
    "none" leaves the film as the only wall-to-sac force and gates the crossed area fraction at
    ``crossed_area_limit`` (``SacCrossedAreaExceeded``). Invalid values are named errors.

    ``reuse_from``: folders of earlier sac cases (``<folder>/<case name>``). The sac and its checks
    (the heavy part: the closed solid, the contour, the patch, the statistics) are taken from the
    first whose ``stage-piece.json`` records the key of this run's inputs (``sac_key``: the arrays
    of the source case, its contact exclusion, every option and the implementation) with its
    outputs unchanged; everything that is bound to this run's own folders (the wave files, the
    fiber check, the mapping, ``case.json`` beside the source's metadata) is written again by the
    code below, so that a taken sac and a computed one have the same files. The record
    ``stage-piece.json`` is written either way."""
    if not (np.isfinite(film_damping_pa_s_per_m) and film_damping_pa_s_per_m >= 0):
        raise fixed_sac.FixedSacError(f"FilmDampingInvalid: {film_damping_pa_s_per_m} Pa s/m")
    if film_patch not in ("all", "epicardium"):
        raise fixed_sac.FixedSacError(f"FilmPatchUnknown: {film_patch!r}, 'all' or 'epicardium'")
    if film_patch == "epicardium" and not (
        np.isfinite(film_stiffness_fat_pa_per_m)
        and 0.0 <= film_stiffness_fat_pa_per_m <= film_stiffness_pa_per_m
    ):
        raise fixed_sac.FixedSacError(
            f"FilmStiffnessFatInvalid: {film_stiffness_fat_pa_per_m} Pa/m is not in "
            f"[0, {film_stiffness_pa_per_m}]"
        )
    if not (
        np.isfinite(film_outward_stiffness_ratio)
        and film_outward_stiffness_ratio >= 1
        and np.isfinite(film_outward_stiffness_ratio_fat)
        and film_outward_stiffness_ratio_fat >= 1
        and np.isfinite(film_outward_blend_width_m)
        and film_outward_blend_width_m > 0
    ):
        raise fixed_sac.FixedSacError(
            f"FilmOutwardInvalid: ratio {film_outward_stiffness_ratio}, fat "
            f"{film_outward_stiffness_ratio_fat}, "
            f"blend width {film_outward_blend_width_m} m"
        )
    try:
        by_label = normalise_film_stiffness_by_label(film_stiffness_by_label)
    except ValueError as error:
        raise fixed_sac.FixedSacError(str(error)) from None
    if backstop not in ("contact", "none"):
        raise fixed_sac.FixedSacError(f"SacBackstopUnknown: {backstop!r}, 'contact' or 'none'")
    if not (np.isfinite(crossed_area_limit) and 0 < crossed_area_limit < 1):
        raise fixed_sac.FixedSacError(f"SacCrossedAreaLimitInvalid: {crossed_area_limit}")
    if not (np.isfinite(film_stiffness_pa_per_m) and film_stiffness_pa_per_m > 0):
        raise fixed_sac.FixedSacError(
            f"FilmStiffnessInvalid: {film_stiffness_pa_per_m} Pa/m is not positive and finite"
        )
    for name, value in (
        ("added_fluid_ml", added_fluid_ml),
        ("capacity_reduction_ml", capacity_reduction_ml),
    ):
        if not (np.isfinite(value) and value >= 0):
            raise fixed_sac.FixedSacError(f"{name} must be finite and not negative: {value}")
    if load_ramp_s is not None and not (np.isfinite(load_ramp_s) and load_ramp_s >= 0):
        raise fixed_sac.FixedSacError(f"load_ramp_s must be finite and not negative: {load_ramp_s}")
    source, output = Path(source).resolve(), Path(output).resolve()
    parameters = parameters or fixed_sac.FixedSacParameters()
    with np.load(source / "case/case.npz") as f:
        data = {k: f[k] for k in f.files}
    stripped, n_cells, n_nodes = strip_pad(data)
    fibres = verify_fibres(source, stripped)
    labels = stripped["parameters"][:, 10].astype(int)
    metadata = json.loads((source / "case/case.json").read_text())
    source_exclusion = metadata.get("contact_master_exclusion")
    piece_key = sac_key(
        source,
        source_exclusion,
        parameters,
        {
            "penalty_pa_per_m": penalty_pa_per_m,
            "search_m": search_m,
            "film_stiffness_pa_per_m": film_stiffness_pa_per_m,
            "film_damping_pa_s_per_m": film_damping_pa_s_per_m,
            "film_patch": film_patch,
            "film_stiffness_fat_pa_per_m": film_stiffness_fat_pa_per_m,
            "film_outward_stiffness_ratio": film_outward_stiffness_ratio,
            "film_outward_stiffness_ratio_fat": film_outward_stiffness_ratio_fat,
            "film_outward_blend_width_m": film_outward_blend_width_m,
            "film_stiffness_by_label": film_stiffness_by_label_record(by_label),
            "added_fluid_ml": added_fluid_ml,
            "capacity_reduction_ml": capacity_reduction_ml,
            "load_ramp_s": load_ramp_s,
            "backstop": backstop,
            "crossed_area_limit": crossed_area_limit,
        },
        arrays=data,
    )
    earlier, earlier_record, reasons = stage_reuse.find(
        [Path(folder) / output.name for folder in reuse_from],
        PIECE,
        piece_key,
        check=_block_unchanged,
    )
    started = time.perf_counter()
    sac = patch = None
    block = take_sac(earlier, output, log) if earlier is not None else None
    if block is not None:
        metadata["fixed_sac"] = block
        with np.load(output / "case/case.npz") as f:  # what the wave files are checked against
            stripped = {k: f[k] for k in TAKEN_CASE_ARRAYS}
        case_dir = output / "case"
        log(f"sac taken from {earlier}: key {piece_key['key'][:12]}")
    else:
        if earlier is not None:  # a take-over that was refused after the key matched
            reasons = [{"folder": str(earlier), "reason": "refused: a path of the earlier run"}]
            earlier = None
        if reuse_from:
            log(f"sac computed: {reasons}")
        sac = fixed_sac.build_fixed_sac(
            stripped["initial_position"],
            stripped["cells"],
            labels,
            parameters,
            log=log,
            surfaces=(stripped["triangles"], stripped["surface_ids"]),
        )
        patch = heart_patch(
            stripped["initial_position"],
            stripped["triangles"],
            stripped["surface_ids"],
            sac,
            stripped["cells"],
            labels,
        )
        patch, mouth = drop_mouth_faces(
            stripped["initial_position"], stripped["triangles"], stripped["surface_ids"], patch
        )
        log(
            f"mouth zones: {mouth['patch_faces_removed']} patch faces removed "
            f"({mouth['excluded_area_mm2']:.0f} mm2, {len(mouth['openings'])} openings)"
        )
        under, under_record = covered_under_fat_faces(
            stripped["initial_position"],
            stripped["cells"],
            labels,
            stripped["triangles"],
            stripped["surface_ids"],
            sac,
        )
        log(
            f"myocardium under the fat: {len(under)} covered faces ({under_record['covered_area_cm2']:.1f} "
            f"cm2) of {under_record['faces_shared_by_heart_and_fat']} ({under_record['area_cm2']:.1f} cm2)"
        )
        k = len(sac.nodes_m)
        for key in ("nodes", "original_nodes", "initial_position"):
            stripped[key] = np.vstack([stripped[key], sac.nodes_m])
        stripped["fixed"] = np.vstack([stripped["fixed"], np.ones((k, 3), bool)])
        stripped["triangles"] = np.vstack([stripped["triangles"], sac.triangles + n_nodes, patch])
        stripped["surface_ids"] = np.concatenate(
            [
                stripped["surface_ids"],
                np.full(len(sac.triangles), fixed_sac.SAC_FACE),
                np.full(len(patch), fixed_sac.HEART_PATCH),
            ]
        )
        checks = fixed_sac.check_fixed_sac(
            sac,
            stripped["initial_position"][:n_nodes],
            stripped["cells"],
            labels,
            patch_triangles=patch,
            fixed_nodes=stripped["fixed"][n_nodes:].all(1),
        )
        checks.append(
            mouth_exclusion_check(
                stripped["initial_position"][:n_nodes],
                stripped["triangles"][stripped["surface_ids"] != fixed_sac.HEART_PATCH],
                stripped["surface_ids"][stripped["surface_ids"] != fixed_sac.HEART_PATCH],
                patch,
                source_exclusion,
                mouth,
            )
        )
        failed = [c for c in checks if c.status != contract.PASS]
        if failed:
            raise fixed_sac.FixedSacError("; ".join(f"{c.name}: {c.message}" for c in failed))
        case_dir = output / "case"
        case_dir.mkdir(parents=True)
        if film_patch == "epicardium":
            # the covered myocardium under the fat carries the film too: surface 196, interior faces
            stripped["triangles"] = np.vstack([stripped["triangles"], under])
            stripped["surface_ids"] = np.concatenate(
                [stripped["surface_ids"], np.full(len(under), fixed_sac.UNDER_FAT_PATCH)]
            )
        np.savez(case_dir / "case.npz", **stripped)
        np.savez(output / "sac_surface.npz", nodes_m=sac.nodes_m, triangles=sac.triangles)
        (output / "checks.json").write_text(
            json.dumps([c.to_dict() for c in checks], indent=1, default=str)
        )
        field_file = case_dir / "sac_field.npz"
        np.savez(
            field_file,
            phi=sac.field["phi"],
            origin_m=sac.field["origin_m"],
            spacing_m=np.float64(sac.field["spacing_m"]),
        )
        metadata["fixed_sac"] = {
            "format": fixed_sac.FORMAT,
            "contact_penalty_pa_per_m": penalty_pa_per_m,
            "contact_search_m": search_m,
            # the backstop check and the film's rest-gap requirement follow the offset by rule
            # (a quarter and a half of it), there is no second constant
            "maximum_contact_penetration_m": 0.25 * parameters.film_offset_m,
            "film_stiffness_pa_per_m": float(film_stiffness_pa_per_m),
            "film_damping_pa_s_per_m": float(film_damping_pa_s_per_m),
            # the record names the film faces only when they are not the whole outer surface, so the
            # case.json of an "all" case is what it was
            **(
                {
                    "film_patch": "epicardium",
                    "film_stiffness_fat_pa_per_m": float(film_stiffness_fat_pa_per_m),
                }
                if film_patch == "epicardium"
                else {}
            ),
            # the bilinear film is named only when it is on (a ratio above 1, also of a labeled wall)
            **(
                {
                    "film_outward_stiffness_ratio": float(film_outward_stiffness_ratio),
                    "film_outward_blend_width_m": float(film_outward_blend_width_m),
                    **(
                        {
                            "film_outward_stiffness_ratio_fat": float(
                                film_outward_stiffness_ratio_fat
                            )
                        }
                        if film_outward_stiffness_ratio_fat != 1
                        else {}
                    ),
                }
                if film_outward_stiffness_ratio != 1
                or film_outward_stiffness_ratio_fat != 1
                or any(ratio != 1 for _, ratio in by_label.values())
                else {}
            ),
            # the record names a per-label film only when there is one
            **(
                {"film_stiffness_by_label": film_stiffness_by_label_record(by_label)}
                if by_label
                else {}
            ),
            # the record names the backstop only when it is not the contact, so the case.json of
            # a contact case is what it was
            **(
                {"backstop": "none", "crossed_area_limit": float(crossed_area_limit)}
                if backstop == "none"
                else {}
            ),
            "film_form": "field",
            "film_direction": "rest-normal",
            "film_area": "reference",
            "added_fluid_ml": float(added_fluid_ml),
            "capacity_reduction_ml": float(capacity_reduction_ml),
            **({"load_ramp_s": float(load_ramp_s)} if load_ramp_s is not None else {}),
            "surface_statistics": patch_statistics(
                stripped["initial_position"][:n_nodes],
                stripped["cells"],
                labels,
                stripped["triangles"][~np.isin(stripped["surface_ids"], PATCH_TAGS)],
                stripped["surface_ids"][~np.isin(stripped["surface_ids"], PATCH_TAGS)],
                patch,
                sac,
                under,
                under_record,
            ),
            "surfaces": {"sac_slave": fixed_sac.SAC_FACE, "heart_master": fixed_sac.HEART_PATCH},
            "built_at": "initial_position (loaded start state)",
            "heart_nodes": n_nodes,
            "pad_cells_removed": int(len(data["parameters"]) - n_cells),
            "pad_nodes_removed": int(len(data["nodes"]) - n_nodes),
            "heart_patch_faces": len(patch),
            "mouth_exclusion": mouth,
            "heart_patch_surface": (
                "exposed outer faces of heart plus fat"
                if (labels == fixed_sac.FAT[0]).any()
                else "surface 160 faces that the sac faces"
            ),
            "field": {
                "file": "sac_field.npz",
                "sha256": file_sha256(field_file),
                "arrays": "phi (nx,ny,nz) float32 metres, origin_m, spacing_m; phi[i,j,k] at origin+spacing*(i,j,k)",
            },
            "build": sac.record,
            "checks": [c.to_dict() for c in checks],
        }
        (case_dir / "case.json").write_text(json.dumps(metadata, indent=2, default=str))

    wave = None
    wave_source = Path(wave_source) if wave_source else find_wave_source(source)
    if wave_source is not None:
        wave = carry_wave_files(wave_source, output, data, stripped, log)
    metadata["fixed_sac"]["wave_lumen_files"] = wave
    metadata["fixed_sac"]["fibres_check"] = fibres
    metadata["fixed_sac"]["pad_removal_reindexes"] = {
        "per_cell_rows": list(CASE_ARRAYS_CELLS)
        + ["mapping:" + k for k in MAPPING_ROWS]
        + ([MASK_FILE] if wave else [])
        + (["fibres.npz (written pad-free; compared)"] if fibres else []),
        "per_node_rows_cut": list(CASE_ARRAYS_NODES),
        "triangles": "surface 161 dropped; other surfaces unchanged (node numbers of the heart kept)",
    }
    (case_dir / "case.json").write_text(json.dumps(metadata, indent=2, default=str))
    stage_reuse.write_record(
        output,
        PIECE,
        piece_key,
        stage_reuse.outputs_of(output, CONTENT_FILES),
        seconds=(
            earlier_record["seconds_when_computed"]
            if earlier is not None
            else round(time.perf_counter() - started, 2)
        ),
        reused_from=earlier,
        reuse_record={"folders": reasons} if reuse_from and earlier is None else None,
        extra={"block_sha256": block_digest(metadata["fixed_sac"])},
    )
    # mapping: the forward arrays lose the pad rows
    mapping_dir = output / "ep/prepared/mapping"
    mapping_dir.mkdir(parents=True)
    with np.load(source / "ep/prepared/mapping/mapping.npz") as f:
        mapping = {k: f[k] for k in f.files}
    keep = ~np.isin(data["parameters"][:, 10].astype(int), PAD_LABELS)
    for key in MAPPING_ROWS:
        mapping[key] = mapping[key][keep]
    np.savez(mapping_dir / "mapping.npz", **mapping)
    info = json.loads((source / "ep/prepared/mapping/mapping.json").read_text())
    info["mechanical_tetrahedra"] = n_cells
    info["mapping_sha256"] = file_sha256(mapping_dir / "mapping.npz")
    info["case_sha256"] = file_sha256(case_dir / "case.npz")
    info["fixed_sac_source"] = str(source)
    (mapping_dir / "mapping.json").write_text(json.dumps(info, indent=2))
    for name in ("electrical-main", "feedback"):
        link = output / "ep/prepared" / name
        os.symlink(source / "ep/prepared" / name, link)
    (output / "export").mkdir()
    os.symlink(source / "export/settings", output / "export/settings")
    for name in ("pipeline.json", "contract.json"):
        if (source / name).exists():
            shutil.copy2(source / name, output / name)
    return sac, patch


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--atrial-fraction", type=float, default=0.5)
    parser.add_argument(
        "--film-offset-mm",
        type=float,
        default=None,
        help=f"offset of the sac from the closed solid in mm (default {DEFAULT_FILM_OFFSET_M * 1e3:g})",
    )
    parser.add_argument("--vessel-clearance-mm", type=float, default=5.0)
    parser.add_argument("--penalty-pa-per-m", type=float, default=1e9)
    parser.add_argument(
        "--film-stiffness-pa-per-m", type=float, default=DEFAULT_FILM_STIFFNESS_PA_PER_M
    )
    parser.add_argument(
        "--film-damping-pa-s-per-m", type=float, default=DEFAULT_FILM_DAMPING_PA_S_PER_M
    )
    parser.add_argument("--film-patch", choices=("all", "epicardium"), default=DEFAULT_FILM_PATCH)
    parser.add_argument(
        "--film-stiffness-fat-pa-per-m", type=float, default=DEFAULT_FILM_STIFFNESS_FAT_PA_PER_M
    )
    parser.add_argument(
        "--film-outward-stiffness-ratio", type=float, default=DEFAULT_FILM_OUTWARD_STIFFNESS_RATIO
    )
    parser.add_argument(
        "--film-outward-stiffness-ratio-fat",
        type=float,
        default=DEFAULT_FILM_OUTWARD_STIFFNESS_RATIO_FAT,
    )
    parser.add_argument(
        "--film-outward-blend-width-mm",
        type=float,
        default=DEFAULT_FILM_OUTWARD_BLEND_WIDTH_M * 1e3,
    )
    parser.add_argument(
        "--film-stiffness-by-label",
        default="",
        help="LABEL=STIFFNESS_PA_PER_M:OUTWARD_RATIO[,...] per wall label (30-33), e.g. 30=1e7:1",
    )
    parser.add_argument("--added-fluid-ml", type=float, default=0.0, help="effusion")
    parser.add_argument("--capacity-reduction-ml", type=float, default=0.0, help="constriction")
    parser.add_argument("--load-ramp-s", type=float, default=None)
    parser.add_argument("--backstop", choices=("contact", "none"), default=DEFAULT_BACKSTOP)
    parser.add_argument("--crossed-area-limit", type=float, default=DEFAULT_CROSSED_AREA_LIMIT)
    parser.add_argument(
        "--smoothing-sigma-mm",
        type=float,
        default=None,
        help="Gaussian smoothing of the distance field in mm (default: the sac_defaults rule; 0 = off)",
    )
    parser.add_argument(
        "--closing-radius-mm",
        type=float,
        default=None,
        help="closing radius R of the heart solid (default: the builder default; 0 or negative: convex hull)",
    )
    parser.add_argument(
        "--reuse-from",
        type=Path,
        action="append",
        default=[],
        help="a folder of earlier sac cases (<folder>/<case>/stage-piece.json), repeatable: the sac "
        "is taken from the first whose recorded key equals this run's",
    )
    parser.add_argument(
        "--wave-source",
        type=Path,
        default=None,
        help="stiffened case directory with the wave lumen files",
    )
    args = parser.parse_args()
    parameters = fixed_sac.FixedSacParameters(
        atrial_fraction=args.atrial_fraction,
        vessel_clearance_m=args.vessel_clearance_mm * 1e-3,
    )
    if args.film_offset_mm is not None:
        parameters = dataclasses.replace(parameters, film_offset_m=args.film_offset_mm * 1e-3)
    if args.smoothing_sigma_mm is not None:
        parameters = dataclasses.replace(
            parameters,
            smoothing_sigma_m=args.smoothing_sigma_mm * 1e-3
            if args.smoothing_sigma_mm > 0
            else None,
        )
    if args.closing_radius_mm is not None:
        parameters = dataclasses.replace(
            parameters,
            closing_radius_m=args.closing_radius_mm * 1e-3 if args.closing_radius_mm > 0 else None,
        )
    prepare(
        args.source,
        args.output,
        parameters,
        args.penalty_pa_per_m,
        wave_source=args.wave_source,
        film_stiffness_pa_per_m=args.film_stiffness_pa_per_m,
        film_damping_pa_s_per_m=args.film_damping_pa_s_per_m,
        film_patch=args.film_patch,
        film_stiffness_fat_pa_per_m=args.film_stiffness_fat_pa_per_m,
        film_outward_stiffness_ratio=args.film_outward_stiffness_ratio,
        film_outward_stiffness_ratio_fat=args.film_outward_stiffness_ratio_fat,
        film_outward_blend_width_m=args.film_outward_blend_width_mm * 1e-3,
        film_stiffness_by_label=args.film_stiffness_by_label,
        added_fluid_ml=args.added_fluid_ml,
        capacity_reduction_ml=args.capacity_reduction_ml,
        load_ramp_s=args.load_ramp_s,
        backstop=args.backstop,
        crossed_area_limit=args.crossed_area_limit,
        reuse_from=args.reuse_from,
    )
    build = json.loads((args.output / "case/case.json").read_text())["fixed_sac"]["build"]
    print(
        json.dumps({k: build[k] for k in ("triangles", "boundary_loops", "minimum_faced_gap_mm")})
    )


if __name__ == "__main__":
    main()
