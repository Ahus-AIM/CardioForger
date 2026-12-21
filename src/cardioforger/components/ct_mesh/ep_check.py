"""Checks of a prepared candidate EP directory on the GPU: coupled construction, EP-only activation.

``construct_coupled`` builds ``CoupledHeart`` from the pipeline's mechanics case and the prepared EP
files (no step). ``ep_only_activation`` steps the native EP alone (no mechanics) for a few hundred
ms and reports first-crossing times (threshold -20 mV, the ``IV.aclt`` ``ActivationThreshold``) at
landmarks. Both read prepared files only.
"""

from __future__ import annotations

import json
import time
import traceback
from pathlib import Path

import numpy as np

THRESHOLD_V = -0.02
RIGHT_ATRIUM_ID, LEFT_ATRIUM_ID = 32, 33
VENTRICULAR_IDS = (1, 2, 3)


def construct_coupled(run_dir, ep_dir, device="cuda:0", contact=True):
    """Construct ``CoupledHeart``; returns ``(heart or None, record)``. The first failure is
    recorded with its location."""
    import torch

    record = {"device": device, "contact": contact}
    started = time.perf_counter()
    try:
        from cardioforger.core.case import load_case
        from cardioforger.coupling.coupled import CoupledHeart
        from cardioforger.coupling.mapping import load_ep_mapping
        from cardioforger.electrical.electrophysiology import Electrophysiology

        torch.cuda.set_device(device)
        run_dir, ep_dir = Path(run_dir), Path(ep_dir)
        case = load_case(run_dir / "case", device)
        electrical = Electrophysiology.from_prepared(
            ep_dir / "prepared/electrical-main", device, cg_iterations=32
        )
        mapping = load_ep_mapping(ep_dir / "prepared/mapping", device)
        record["ep_nodes"] = int(electrical.count)
        heart = CoupledHeart(
            case,
            electrical,
            mapping,
            run_dir / "export/settings/ultrasound_IV.xml",
            contact=contact,
        )
        record["status"] = "constructed"
    except Exception as error:
        heart = None
        record["status"] = "failed"
        frames = traceback.extract_tb(error.__traceback__)
        record["failure"] = {
            "error": f"{type(error).__name__}: {error}",
            "where": [f"{f.filename.split('src/')[-1]}:{f.lineno} {f.name}" for f in frames[-4:]],
            "traceback": traceback.format_exc(),
        }
    record["seconds"] = round(time.perf_counter() - started, 2)
    return heart, record


def _tetrahedron_volumes(points, cells, chunk=500_000):
    """Signed volumes of tetrahedra (float64, determinant / 6, the feedback kernel's rule)."""
    out = np.empty(len(cells))
    for start in range(0, len(cells), chunk):
        part = cells[start : start + chunk]
        out[start : start + chunk] = np.linalg.det(points[part[:, 1:]] - points[part[:, :1]]) / 6.0
    return out


def _volume_summary(volume_m3, reference_m3=None):
    """Counts of non-positive and non-finite volumes and the smallest volume (mm3)."""
    finite = np.isfinite(volume_m3)
    summary = {
        "non_finite": int((~finite).sum()),
        "non_positive": int((~(volume_m3 > 0)).sum()),
        "min_mm3": float(volume_m3[finite].min() * 1e9) if finite.any() else None,
    }
    if reference_m3 is not None:
        ratio = volume_m3 / reference_m3
        ok = np.isfinite(ratio) & (volume_m3 > 0) & (reference_m3 > 0)
        summary["ratio_to_original_min"] = float(ratio[ok].min()) if ok.any() else None
        summary["ratio_to_original_max"] = float(ratio[ok].max()) if ok.any() else None
    return summary


def _dihedral_extremes(points, cells, chunk=400_000):
    """Smallest and largest dihedral angle (degrees) of every tetrahedron."""
    low, high = np.empty(len(cells)), np.empty(len(cells))
    faces = ((1, 2, 3), (0, 3, 2), (0, 1, 3), (0, 2, 1))
    for start in range(0, len(cells), chunk):
        corners = points[cells[start : start + chunk]]
        normals = []
        for a, b, c in faces:
            n = np.cross(corners[:, b] - corners[:, a], corners[:, c] - corners[:, a])
            normals.append(n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-300))
        sign = np.sign(np.linalg.det(corners[:, 1:] - corners[:, :1]))
        angles = np.stack(
            [
                np.degrees(
                    np.arccos(np.clip(-(normals[i] * normals[j]).sum(1) * sign * sign, -1, 1))
                )
                for i in range(4)
                for j in range(i + 1, 4)
            ]
        )
        low[start : start + chunk], high[start : start + chunk] = angles.min(0), angles.max(0)
    return low, high


def operator_audit(ep_dir, ratio_floor=1.0, worst=8):
    """Informational audit of the prepared EP operator and mesh (not a gate; files only, CPU).

    The stiffness operator of ``electrical-main`` (identity deformation) is read row by row: the
    ratio of the positive off-diagonal sum to the diagonal is 0 where the discrete maximum
    principle holds and large where flat cells make a row non-monotone (at 2-3 the voltage of that
    node oscillates at a wavefront once mechano-electric feedback reassembles the operator from
    deformed positions). Reported with the node valence (cells per node), the cell volume and the
    dihedral-angle extremes of the worst rows; ``ratio_floor`` is the weak-tip rule's floor
    (``ep.EPRules.tip_ratio_floor``)."""
    from scipy import sparse

    ep_dir = Path(ep_dir)
    prepared = ep_dir / "prepared"
    main = prepared / "electrical-main"
    points = np.load(main / "points.npy").astype(np.float64)
    cells = np.load(prepared / "feedback/cells.npy").astype(np.int64)
    stiffness = sparse.load_npz(main / "stiffness.npz").tocsr()
    diagonal = stiffness.diagonal()
    off = stiffness - sparse.diags(diagonal)
    off.data = np.maximum(off.data, 0.0)
    with np.errstate(divide="ignore", invalid="ignore"):
        ratio = np.asarray(off.sum(1)).ravel() / diagonal
    valence = np.bincount(cells.ravel(), minlength=len(points))
    live = valence > 0
    low, high = _dihedral_extremes(points, cells)
    volume = np.abs(_tetrahedron_volumes(points, cells))
    quantile = [50, 90, 99, 99.9, 100]
    order = np.argsort(-np.where(live, ratio, -np.inf))[:worst]
    cell_of = np.full(len(points), -1, np.int64)
    cell_of[cells.ravel()] = np.repeat(np.arange(len(cells)), 4)
    return {
        "informational": True,
        "ep_nodes": int(live.sum()),
        "ep_cells": len(cells),
        "nodes_in_one_cell": int((valence == 1).sum()),
        "nodes_in_at_most_two_cells": int(((valence > 0) & (valence <= 2)).sum()),
        "row_ratio_percentiles": dict(
            zip(
                map(str, quantile),
                np.percentile(ratio[live], quantile).round(4).tolist(),
                strict=True,
            )
        ),
        "nodes_ratio_above_floor": int((ratio[live] > ratio_floor).sum()),
        "ratio_floor": ratio_floor,
        "nodes_ratio_above_0p8": int((ratio[live] > 0.8).sum()),
        "cells_min_dihedral_below_5deg": int((low < 5).sum()),
        "cells_min_dihedral_below_10deg": int((low < 10).sum()),
        "cells_max_dihedral_above_170deg": int((high > 170).sum()),
        "min_cell_volume_mm3": float(volume.min()),
        "worst_rows": [
            {
                "node": int(i),
                "ratio": float(ratio[i]),
                "cells_at_node": int(valence[i]),
                "cell_volume_mm3": float(volume[cell_of[i]]),
                "cell_dihedral_deg": [float(low[cell_of[i]]), float(high[cell_of[i]])],
            }
            for i in order
        ],
    }


def launch_validity(run_dir, ep_dir, limit=None):
    """What the first accepted step of the standard launch will find, from the files alone (CPU).

    Replays the production flags of ``coupling/feedback.py`` / ``feedback_health.py`` on the
    prepared EP mesh: the reference positions are the EP nodes mapped from the unloaded mechanics
    nodes (``MechanicalFeedback.positions``: reverse barycentric mapping, original coordinates for
    unmapped nodes); a cell whose reference volume is not finite and positive is a
    *reference-invalid* cell (``prepare_feedback``); a cell whose deformation determinant from that
    reference to the starting positions (``case.initial_position``) is not finite and positive is a
    *current-invalid* cell (``assemble_feedback``). The launch policy ``log`` rejects the step for
    any reference-invalid cell, for any mapping or CSR flag, and for more than ``limit``
    current-invalid cells at once (``InvalidDeformationPolicy.rejects``); counts below the limit
    are tolerated but reported. ``launch_would_stop`` is True when the step is rejected.
    """
    from cardioforger.coupling.invalid_deformation import DEFAULT_SIMULTANEOUS_LIMIT

    limit = DEFAULT_SIMULTANEOUS_LIMIT if limit is None else limit
    run_dir, ep_dir = Path(run_dir), Path(ep_dir)
    prepared = ep_dir / "prepared"
    main = prepared / "electrical-main"
    points_file = (main if (main / "points.npy").is_file() else prepared / "electrical") / (
        "points.npy"
    )
    with np.load(run_dir / "case/case.npz") as case:
        reference = np.asarray(case["nodes"], np.float64)
        initial = np.asarray(
            case["initial_position"] if "initial_position" in case.files else case["nodes"],
            np.float64,
        )
        labels = np.asarray(case["parameters"][:, 10]).round().astype(int)
        mechanics_cells = np.asarray(case["cells"], np.int64)
        original = np.asarray(case["original_nodes"], np.float64)
    points = np.load(points_file).astype(np.float64)
    cells = np.load(prepared / "feedback/cells.npy").astype(np.int64)
    with np.load(prepared / "mapping/mapping.npz") as mapping:
        points_index = mapping["reverse_points"]
        weights = mapping["reverse_weights"]
        owner = mapping["reverse_elements"]
        mapped = mapping["reverse_mapped"].astype(bool)
    original_ep = points * 1e-3

    def positions(nodes):
        moved = (nodes[points_index] * weights[..., None]).sum(1)
        return np.where(mapped[:, None], moved, original_ep)

    volume_original = _tetrahedron_volumes(original_ep, cells)
    volume_reference = _tetrahedron_volumes(positions(reference), cells)
    volume_initial = _tetrahedron_volumes(positions(initial), cells)
    with np.errstate(all="ignore"):
        determinant = volume_initial / volume_reference
    reference_invalid = ~(np.isfinite(volume_reference) & (volume_reference > 0))
    current_invalid = ~(np.isfinite(determinant) & (determinant > 0))
    tissue = np.isin(labels, (30, 31, 32, 33))
    mechanics_original = _tetrahedron_volumes(original, mechanics_cells)
    mechanics_reference = _tetrahedron_volumes(reference, mechanics_cells)
    bad = np.flatnonzero(reference_invalid | current_invalid)
    result = {
        "limit": int(limit),
        "ep_cells": len(cells),
        "ep_nodes": len(points),
        "reference_invalid": int(reference_invalid.sum()),
        "current_invalid": int(current_invalid.sum()),
        "current_invalid_not_reference_invalid": int((current_invalid & ~reference_invalid).sum()),
        "unmapped_nodes": int((~mapped).sum()),
        "volume_original": _volume_summary(volume_original),
        "volume_reference": _volume_summary(volume_reference, volume_original),
        "volume_initial": _volume_summary(volume_initial, volume_original),
        "mechanics_cells_non_positive_original": int((~(mechanics_original[tissue] > 0)).sum()),
        "mechanics_cells_non_positive_reference": int((~(mechanics_reference[tissue] > 0)).sum()),
        "invalid_cell_numbers_first": bad[:20].tolist(),
    }
    if len(bad):
        centre = points[cells[bad]].mean(1)
        result["invalid_centroid_mm_min"] = centre.min(0).tolist()
        result["invalid_centroid_mm_max"] = centre.max(0).tolist()
        owners = owner[cells[bad]]
        result["invalid_mechanics_cells_first"] = sorted(set(owners.ravel().tolist()))[:100]
        result["invalid_mechanics_labels"] = {
            str(int(k)): int(v)
            for k, v in zip(*np.unique(labels[owners], return_counts=True), strict=True)
        }
    reasons = []
    if result["reference_invalid"]:
        reasons.append(
            f"{result['reference_invalid']} EP cells have a non-positive reference volume "
            "(any such cell rejects the step)"
        )
    if result["current_invalid"] > limit:
        reasons.append(
            f"{result['current_invalid']} current-invalid EP cells at once exceed the limit {limit}"
        )
    result["launch_would_stop"] = bool(reasons)
    result["reasons"] = reasons
    try:  # informational, never part of the decision
        result["operator_audit"] = operator_audit(ep_dir)
    except Exception as error:  # unknown, recorded
        result["operator_audit"] = {"informational": True, "error": repr(error)}
    return result


def first_step_finite(heart, ep_dir):
    """GPU part of the pre-launch check: the production feedback flags and the first interval.

    Enables the production FULL feedback on the constructed ``heart`` (the reference flags are
    computed on the device by ``prepare_feedback``), assembles the operators at the starting
    positions and advances the electrophysiology over the first 1 ms coupling interval
    (``electrical.advance``, as ``CoupledHeart.advance`` does); reports the flag counts and the
    number of non-finite voltages afterwards. This changes the heart's electrical state: build
    the heart for this check only."""
    import torch

    ep_dir = Path(ep_dir)
    feedback = heart.enable_feedback(ep_dir / "prepared/feedback")
    assembler = feedback.assembler
    out = {"reference_invalid_gpu": int((assembler.reference_invalid_elements != 0).sum().item())}
    position = heart.mechanics.initial_state(settle=False).position
    feedback.update(heart.electrical, position)
    flags = assembler.invalid_elements
    out["current_invalid_gpu"] = int((flags == 1).sum().item())
    out["csr_missing_gpu"] = int((flags == 2).sum().item())
    electrical = heart.electrical
    electrical.advance(0.001)  # the first coupling interval (101 native updates)
    torch.cuda.synchronize()
    out["voltage_non_finite_after_first_interval"] = int(
        (~torch.isfinite(electrical.voltage)).sum().item()
    )
    out["ep_nodes"] = int(electrical.count)
    return out


def _first_times(values, nodes):
    t = values[nodes]
    t = t[np.isfinite(t)]
    return t


def _stats(t, total):
    if not len(t):
        return {"activated": 0, "of": int(total)}
    return {
        "activated": len(t),
        "of": int(total),
        "first_ms": float(t.min() * 1e3),
        "p50_ms": float(np.percentile(t, 50) * 1e3),
        "p95_ms": float(np.percentile(t, 95) * 1e3),
        "last_ms": float(t.max() * 1e3),
    }


def ep_only_activation(ep_dir, run_dir, device="cuda:0", duration_ms=300.0, log=print, **options):
    """Step the native EP and report landmark activation times (ms from t = 0, the first sinus
    stimulus). ``options`` go to ``Electrophysiology.from_prepared``."""
    import torch

    from cardioforger.electrical.activation import VentricularCoordinates
    from cardioforger.electrical.electrophysiology import Electrophysiology

    ep_dir, run_dir = Path(ep_dir), Path(run_dir)
    main = ep_dir / "prepared/electrical-main"
    torch.cuda.set_device(device)
    ep = Electrophysiology.from_prepared(main, device, cg_iterations=32, **options)
    material = np.load(main / "material.npy")
    points = np.load(main / "points.npy")
    stimulus = np.load(main / "stimulation.npy")
    steps = round(duration_ms * 1e-3 / ep.dt_seconds)
    first = torch.full((ep.count,), float("nan"), dtype=torch.float64, device=ep.device)
    stride = 10  # 0.1 ms
    torch.cuda.synchronize(device)
    started = time.perf_counter()
    for k in range(steps):
        ep.step()
        if (k + 1) % stride == 0:
            new = (ep.voltage > THRESHOLD_V) & torch.isnan(first)
            first = torch.where(new, torch.full_like(first, ep.time_seconds), first)
            if (k + 1) % 5000 == 0:
                log(f"  t = {ep.time_seconds * 1e3:.0f} ms, {time.perf_counter() - started:.0f} s")
    torch.cuda.synchronize(device)
    wall = time.perf_counter() - started
    times = first.cpu().numpy()
    cable = ep.conduction.last_activation_s.cpu().numpy() if ep.conduction is not None else None
    with np.load(main / "av-node.npz") as sensor:
        sensor_nodes = sensor["sensor_nodes"]
    with np.load(main / "conduction-system.npz") as network:
        his_nodes = network["stimulus_nodes"]
    coordinates = VentricularCoordinates(run_dir / "case/case.npz", points, material)
    ventricular = coordinates.nodes
    lv = ventricular[coordinates.distance_mm["LV"] <= coordinates.distance_mm["RV"]]
    rv = ventricular[coordinates.distance_mm["LV"] > coordinates.distance_mm["RV"]]
    ra = np.flatnonzero(material == RIGHT_ATRIUM_ID)
    la = np.flatnonzero(material == LEFT_ATRIUM_ID)
    report = {
        "duration_ms": duration_ms,
        "steps": steps,
        "wall_seconds": round(wall, 1),
        "ms_per_step": round(1e3 * wall / steps, 3),
        "threshold_v": THRESHOLD_V,
        "time_resolution_ms": stride * ep.dt_seconds * 1e3,
        "options": {k: str(v) for k, v in options.items()},
        "sinus_nodes": _stats(
            _first_times(times, stimulus[stimulus[:, 1] > 0][:, 0].astype(int)), 0
        ),
        "RA": _stats(_first_times(times, ra), len(ra)),
        "LA": _stats(_first_times(times, la), len(la)),
        "AV_sensor": _stats(_first_times(times, sensor_nodes), len(sensor_nodes)),
        "LV": _stats(_first_times(times, lv), len(lv)),
        "RV": _stats(_first_times(times, rv), len(rv)),
        "ventricles": _stats(_first_times(times, ventricular), len(ventricular)),
        "final_voltage_finite": bool(torch.isfinite(ep.voltage).all().item()),
        "relative_residual": float(ep.relative_residual),
    }
    if cable is not None:
        his = cable[his_nodes]
        report["His_ms"] = float(np.nanmin(his) * 1e3) if np.isfinite(his).any() else None
        report["cable"] = _stats(cable[np.isfinite(cable)], len(cable))
    v, a = report["ventricles"], report["AV_sensor"]
    if report.get("His_ms") is not None and v["activated"]:
        report["HV_ms"] = v["first_ms"] - report["His_ms"]
        report["total_ventricular_activation_ms"] = v["last_ms"] - v["first_ms"]
    if report.get("His_ms") is not None and a["activated"]:
        report["AH_ms"] = report["His_ms"] - a["first_ms"]
    if report["LV"]["activated"] and report["RV"]["activated"]:
        report["RV_minus_LV_onset_ms"] = report["RV"]["first_ms"] - report["LV"]["first_ms"]
    report["root12_native_reference"] = {
        "AH_ms": 80.71,
        "HV_ms": 36.19,
        "RV_minus_LV_onset_ms": 4.86,
        "total_ventricular_activation_ms": 76.26,
        "source": "recorded conduction-property timing (candidate 4)",
    }
    np.save(
        ep_dir / f"activation-first-crossing-{int(duration_ms)}ms.npy", times.astype(np.float32)
    )
    (ep_dir / f"ep-only-{int(duration_ms)}ms.json").write_text(json.dumps(report, indent=1) + "\n")
    return report
