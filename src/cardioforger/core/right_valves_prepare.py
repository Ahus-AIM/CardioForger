"""Prepare the tricuspid and pulmonary shell inputs of a root-continuity data version."""

import json
from pathlib import Path

import numpy as np

from cardioforger.core.hashing import file_sha256

SCHEMA = "right-valve-shells-v1"
DIRECTORY = "prepared/right-valves"
RING_DIRECTORY = "prepared/ring-valves"
TRUNK_LUMEN_SURFACE = 178
FILES = ("tricuspid.npz", "pulmonary.npz")
LEFT_FILES = ("mitral.npz", "aortic.npz")


def _jsonable(value):
    if isinstance(value, dict):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(v) for v in value]
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    return value


def prepare_right_valves(
    data,
    output=None,
    *,
    tricuspid_design=None,
    left=False,
    aortic_roll_deg=None,
):
    """Build the TV/PV shells on ``data`` (prepared/mechanics/case.npz) and write them.

    ``left=True`` also refits the MV (ch4 template mapped onto ring 37) and the AV (rounded
    construction on ring 35) and writes all four to ``prepared/ring-valves``. Ring materials and rim
    node sets come from the data version's root-continuity manifest when it records them (root7
    ``geometry.anatomical_rings``).
    """
    from cardioforger.valves.right_valve_binding import (
        clear_of_native_wall,
        fit_root_to_lumen,
        pulmonary_binding_arrays,
        tricuspid_binding_arrays,
    )
    from cardioforger.valves.right_valve_templates import (
        DISK_SURFACES,
        build_mitral_shell,
        build_pulmonary_shell,
        build_rounded_shell,
        build_tricuspid_shell,
        hinge_shape,
        ring_sets,
    )

    data = Path(data)
    case_path = data / "prepared/mechanics/case.npz"
    with np.load(case_path, allow_pickle=False) as saved:
        case = {
            key: saved[key]
            for key in ("initial_position", "cells", "parameters", "triangles", "surface_ids")
        }
    case["ring_sets"] = ring_sets(data)
    names = ("mitral", "tricuspid", "aortic", "pulmonary") if left else ("tricuspid", "pulmonary")
    missing = [
        DISK_SURFACES[n] for n in names if DISK_SURFACES[n] not in set(case["surface_ids"].tolist())
    ]
    if missing:
        raise ValueError(
            f"Ring-fitted shells need the hollow rings and orifice disks (main-root6 or later); "
            f"surfaces {missing} are absent from {case_path}"
        )
    output = Path(output) if output is not None else data / (RING_DIRECTORY if left else DIRECTORY)
    output.mkdir(parents=True, exist_ok=False)

    _, tv_report, tv, tv_hinge = build_tricuspid_shell(case, design=tricuspid_design)
    tv_frame = tv_hinge["frame"]
    tv.update(tricuspid_binding_arrays(case, tv_frame, tv))
    tv.update(
        frame_centre_m=tv_frame[0],
        frame_basis=tv_frame[1],
        disk_rim_node_ids=tv_hinge["rim_node_ids"],
        disk_area_m2=np.float64(tv_report["hinge"]["disk_planar_area_mm2"] * 1e-6),
    )
    np.savez(output / "tricuspid.npz", **tv)

    pv, pv_report, pv_hinge = build_pulmonary_shell(case)
    pv_frame = pv_hinge["frame"]
    trunk = TRUNK_LUMEN_SURFACE in set(case["surface_ids"].tolist())
    if trunk:
        pv, pv_report["wall_fit"] = fit_root_to_lumen(
            case, pv_frame, pv, lumen_surface=TRUNK_LUMEN_SURFACE
        )
        pv, pv_report["wall_clearance"] = clear_of_native_wall(case, pv_frame, pv, "pulmonary")
    pv.update(pulmonary_binding_arrays(case, pv_frame, pv))
    pv.update(
        frame_centre_m=pv_frame[0],
        frame_basis=pv_frame[1],
        disk_rim_node_ids=pv_hinge["rim_node_ids"],
        disk_area_m2=np.float64(pv_hinge["report"]["disk_planar_area_mm2"] * 1e-6),
    )
    np.savez(output / "pulmonary.npz", **pv)

    files = FILES
    left_reports = {}
    hinge_shapes = {"tricuspid": tv_report["hinge_shape"], "pulmonary": hinge_shape(pv_hinge)}
    if left:
        mv, mv_report, mv_hinge = build_mitral_shell(case)
        mv_frame = mv_hinge["frame"]
        mv.update(tricuspid_binding_arrays(case, mv_frame, mv, "mitral"))
        mv.update(
            frame_centre_m=mv_frame[0],
            frame_basis=mv_frame[1],
            disk_rim_node_ids=mv_hinge["rim_node_ids"],
            disk_area_m2=np.float64(mv_hinge["report"]["disk_planar_area_mm2"] * 1e-6),
        )
        np.savez(output / "mitral.npz", **mv)
        av, av_report, av_hinge = build_rounded_shell(case, "aortic", roll_deg=aortic_roll_deg)
        av_frame = av_hinge["frame"]
        # Sinus and STJ from the meshed wall (lumen 175), hinge row at ring 35.
        av, av_report["wall_fit"] = fit_root_to_lumen(case, av_frame, av)
        av, av_report["wall_clearance"] = clear_of_native_wall(case, av_frame, av, "aortic")
        av.update(pulmonary_binding_arrays(case, av_frame, av, "aortic"))
        av.update(
            frame_centre_m=av_frame[0],
            frame_basis=av_frame[1],
            disk_rim_node_ids=av_hinge["rim_node_ids"],
            disk_area_m2=np.float64(av_hinge["report"]["disk_planar_area_mm2"] * 1e-6),
        )
        np.savez(output / "aortic.npz", **av)
        files = FILES + LEFT_FILES
        left_reports = {"mitral": _jsonable(mv_report), "aortic": _jsonable(av_report)}
        hinge_shapes.update(mitral=hinge_shape(mv_hinge), aortic=hinge_shape(av_hinge))
    manifest = {
        "schema": SCHEMA,
        "data": str(data.resolve()),
        "case_npz_sha256": file_sha256(case_path),
        "files_sha256": {name: file_sha256(output / name) for name in files},
        "units": "metres; local valve frames, +z downstream",
        "tricuspid": _jsonable(tv_report),
        "pulmonary": _jsonable(pv_report),
        **left_reports,
        # report only: the plan radius of each hinge and the named warnings of the valves
        "hinge_shape": _jsonable(hinge_shapes),
        "warnings": list(tv_report["warnings"]),
        "ring_source": "manifest anatomical_rings" if case["ring_sets"] else "data defaults",
        "orifice_disks": {n: DISK_SURFACES[n] for n in names},
        "limits": (
            "Generated model priors on the hollow rings, not measured leaflet anatomy. The "
            "semilunar roots occupy the solid closures beyond their disks (the pulmonary "
            + (
                "root bound to the trunk lumen 178 beyond disk 174). "
                if trunk
                else "trunk material 39 beyond disk 174). "
            )
            + "Chordae are straight tension-only bundles "
            "to fixed local anchors; no papillary bodies."
        ),
    }
    (output / "right-valves.json").write_text(json.dumps(manifest, indent=1) + "\n")
    return manifest


def load_right_valves(directory, *, case_path=None):
    """Arrays of both shells after manifest/hash checks: ``{valve: dict}`` and the manifest."""
    directory = Path(directory)
    manifest = json.loads((directory / "right-valves.json").read_text())
    if manifest.get("schema") != SCHEMA:
        raise ValueError("Unsupported right-valve shell preparation")
    for name in manifest["files_sha256"]:
        if file_sha256(directory / name) != manifest["files_sha256"][name]:
            raise ValueError(f"Prepared right-valve file changed: {directory / name}")
    if case_path is not None and file_sha256(case_path) != manifest["case_npz_sha256"]:
        raise ValueError("Right-valve shells were prepared on another mechanics case")
    arrays = {}
    for name in manifest["files_sha256"]:
        with np.load(directory / name, allow_pickle=False) as saved:
            arrays[name.split(".")[0]] = {key: saved[key].copy() for key in saved.files}
    return arrays, manifest


def identity(directory):
    """Physical identity of a prepared right-valve directory (hashes, schema)."""
    manifest = json.loads((Path(directory) / "right-valves.json").read_text())
    return {
        "schema": manifest["schema"],
        "case_npz_sha256": manifest["case_npz_sha256"],
        "files_sha256": manifest["files_sha256"],
    }
