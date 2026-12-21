"""Start pose of the atrioventricular shells: the tricuspid's relaxed pose and the first-frame move.

The tricuspid shell is built as a stress-free funnel (the reference) with chord rest lengths of the
closed design pose. A beat that starts the shell at the reference starts it with chords up to 3.3
times their rest length (26 to 39 of the 75 over 1.2 times on every counted heart, case 250 as well)
and the tension-only chords pull the leaflets 13 to 26 mm toward their anchors in the first record
interval (2 ms; the replay prescribes that motion as 7 to 13 m/s of wall speed and the blood
follows: 8 to 22 m/s at 4 ms). The mitral valve, whose reference matches its chord rest
lengths, moves 0.08 to 0.40 mm.

``relax`` advances the shells of a valves stage (the beat's own ``ShellHeartValves``, built as the
default launch profile builds them, ``valve_closure.shell_valves``) at zero pressure, with the
supports fixed, until the tricuspid (and the mitral, for the decision below) rests: the largest
free node has moved less than ``DRIFT_TOL_MM`` from its pose of the last ``WINDOW`` steps (the
largest distance of any of the last ``WINDOW`` + 1 poses to the newest, so a fast oscillation
cannot pass as rest); the largest free-node speed is recorded. The state is
the beat's own dynamics (same law, chords, damping, contact, executor and step), nothing else;
the leaflets creep for 1 to 1.5 s before they settle (a first tolerance of 1e-4 m/s on the speed
refused heart 823, whose pose had stopped moving at 0.9 s with the speed still at 1.7e-4 m/s after
3 s; the excursion over 5 ms is the measure of rest), so the window is ``MAX_S`` = 3 s and a
shell that has not settled by then is refused (:class:`StartPoseError`, gate
``tricuspid_start_pose``). The tricuspid's relaxed pose is written as ``start_vertices_m`` of
``tricuspid.npz`` (the reference stays the stress-free funnel, the chord rest lengths are
unchanged); the mitral's only when its own relaxation moves it more than ``APPLY_ABOVE_MM`` (the
first-frame limit): it is 0.1 to 0.45 mm on the counted hearts, so the mitral files stay
bit-identical. ``right-valves.json`` gets the new file hash and a ``start_pose`` record.

``FIRST_FRAME_MOVE_LIMIT_MM`` (gate ``valve_first_frame_move``) judges the move of the first
recorded beat frame from the start pose of each shell valve: a valve's free edge cannot travel
more than the physiological peak leaflet speed times the record interval: 1 m/s (valve closure
peaks are 0.5 to 1 m/s) times 2 ms is 2 mm. Basis independent of the outcome; for hearts built
before the start pose it is reported only, for a valves stage that carries a start pose the beats
stage refuses.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from cardioforger.core.hashing import file_sha256

GATE = "tricuspid_start_pose"
MOVE_GATE = "valve_first_frame_move"
STEP_S = 0.001  # the beat's step
MAX_S = 3.0
WINDOW = 5  # steps over which the excursion of every free node must stay under DRIFT_TOL_MM
DRIFT_TOL_MM = 0.01  # the largest free-node excursion over the last WINDOW steps (the gate)
FIRST_FRAME_MOVE_LIMIT_MM = 2.0  # 1 m/s peak leaflet speed over the 2 ms record interval
APPLY_ABOVE_MM = (
    FIRST_FRAME_MOVE_LIMIT_MM  # the mitral's own start mismatch that triggers the write
)
VALVES = ("tricuspid", "mitral")  # the chordal valves; the semilunar shells have no chords


class StartPoseError(RuntimeError):
    """A shell that does not settle at zero pressure within ``MAX_S``; ``gate`` names it and
    ``numbers`` is the record."""

    gate = GATE

    def __init__(self, record):
        self.numbers = record
        bad = [v for v, r in record["valves"].items() if not r["converged"]]
        super().__init__(
            f"{GATE}: the {', '.join(bad)} shell did not come to rest at zero pressure within "
            f"{record['max_s']:g} s (largest free-node move over the last {record['window']} steps "
            + ", ".join(f"{record['valves'][v]['drift_over_last_window_mm']:.3f}" for v in bad)
            + f" mm, limit {DRIFT_TOL_MM:g}; speed "
            + ", ".join(f"{record['valves'][v]['final_max_speed_m_s']:.1e}" for v in bad)
            + " m/s)"
        )


def _free_speed(entry, free):
    return float(entry["v"][0].detach().norm(dim=1)[free].max())


def _positions(entry):
    return entry["x"][0].detach().cpu().numpy().astype(float)


def _describe(entry, x_snapshot, start, steps, converged, speed, drift_mm):
    """The record of one relaxed shell: how far it moved, its chord stretch, orifice area and the
    residual: the largest free-node excursion over the last ``WINDOW`` steps (the gate) and the
    largest free-node speed (recorded)."""
    mesh = entry["mesh"]
    free = ~np.asarray(mesh.fixed, bool)
    x = x_snapshot[0].detach().cpu().numpy().astype(float)
    moved = np.linalg.norm(x[free] - start[free], axis=1) * 1e3
    chords, anchors, rest = (
        np.asarray(mesh.chords),
        np.asarray(mesh.chord_anchors),
        np.asarray(mesh.chord_rest_m),
    )

    def ratio(pose):
        return np.linalg.norm(pose[chords[:, 0]] - anchors, axis=1) / rest

    at_start, at_rest = ratio(start), ratio(x)
    return {
        "converged": converged,
        "steps": steps,
        "settled_from_s": None if not converged else (steps - WINDOW + 1) * STEP_S,
        "final_max_speed_m_s": speed,
        "drift_limit_mm": DRIFT_TOL_MM,
        "move_from_start_mm": {"max": float(moved.max()), "mean": float(moved.mean())},
        "chord_length_over_rest_max": {
            "start": float(at_start.max()),
            "relaxed": float(at_rest.max()),
        },
        "chords_over_1p2": {
            "start": int((at_start > 1.2).sum()),
            "relaxed": int((at_rest > 1.2).sum()),
        },
        "orifice_area_mm2": float(entry["orifice"].area(x_snapshot)[0]) * 1e6,
        "drift_over_last_window_mm": drift_mm,
        "chords": len(chords),
    }


def _excursion_mm(poses, free):
    """Largest distance (mm) of any of ``poses`` to the newest, over the free nodes."""
    import torch

    newest = poses[-1]
    return float(
        max(torch.linalg.norm((p - newest)[0][free], dim=1).max() for p in poses[:-1]) * 1e3
    )


def settle(shells, valves=VALVES, *, max_s=MAX_S, log=print):
    """``(positions, record)``: the shells advanced at zero pressure until each of ``valves`` has
    its free nodes within ``DRIFT_TOL_MM`` of their poses of the last ``WINDOW`` steps (or
    ``max_s`` is over). ``positions[valve]`` is the local-frame pose at the step the valve settled
    (the end pose of an unsettled one)."""
    import torch

    load = torch.zeros(4, dtype=torch.float64, device=shells.device)
    entries = {v: shells.valves[v] for v in valves}
    free = {
        v: torch.as_tensor(~np.asarray(e["mesh"].fixed, bool), device=shells.device)
        for v, e in entries.items()
    }
    start = {v: _positions(e) for v, e in entries.items()}
    snapshot, record = {}, {}
    last = {v: [] for v in valves}  # the poses of the last WINDOW + 1 steps
    drift = dict.fromkeys(valves, float("inf"))
    steps = round(max_s / STEP_S)
    for k in range(steps):
        shells.advance(load, STEP_S, k * STEP_S)
        for v in valves:
            if v in snapshot:
                continue
            last[v] = [*last[v][-WINDOW:], entries[v]["x"].detach().clone()]
            if len(last[v]) > WINDOW:
                drift[v] = _excursion_mm(last[v], free[v])
                if drift[v] < DRIFT_TOL_MM:
                    snapshot[v] = (last[v][-1], k + 1, _free_speed(entries[v], free[v]))
        if len(snapshot) == len(valves):
            break
    for v in valves:
        converged = v in snapshot
        x, count, speed = (
            snapshot[v]
            if converged
            else (entries[v]["x"].detach().clone(), steps, _free_speed(entries[v], free[v]))
        )
        record[v] = _describe(entries[v], x, start[v], count, converged, speed, drift[v])
        log(
            f"start pose {v}: {'settled' if converged else 'NOT settled'} after {count} ms, moved "
            f"{record[v]['move_from_start_mm']['max']:.2f} mm, chord max "
            f"{record[v]['chord_length_over_rest_max']['relaxed']:.3f} of rest, area "
            f"{record[v]['orifice_area_mm2']:.1f} mm2"
        )
    positions = {
        v: snapshot[v][0][0].cpu().numpy().astype(float)
        if v in snapshot
        else _positions(entries[v])
        for v in valves
    }
    return positions, {
        "max_s": max_s,
        "step_s": STEP_S,
        "window": WINDOW,
        "drift_limit_mm": DRIFT_TOL_MM,
        "valves": record,
    }


def decide(record):
    """Which valves get a start pose: the tricuspid always; the mitral only when its own
    relaxation moves it more than ``APPLY_ABOVE_MM``. Returns the names."""
    apply = ["tricuspid"]
    mitral = record["valves"].get("mitral")
    if mitral is not None and mitral["move_from_start_mm"]["max"] > APPLY_ABOVE_MM:
        apply.append("mitral")
    return apply


def write(valves_dir, positions, record, apply):
    """Write ``start_vertices_m`` into the ``apply`` valves' files of ``valves_dir/ring-valves``
    (fixed supports exactly as the reference), the new hashes and the ``start_pose`` record into
    ``right-valves.json``. Returns the manifest."""
    ring = Path(valves_dir) / "ring-valves"
    manifest_path = ring / "right-valves.json"
    manifest = json.loads(manifest_path.read_text())
    for name in apply:
        path = ring / f"{name}.npz"
        with np.load(path, allow_pickle=False) as saved:
            arrays = {key: saved[key] for key in saved.files}
        reference = np.asarray(arrays["reference_vertices_m"], float)
        fixed = np.asarray(arrays["fixed_mask"], bool)
        start = np.asarray(positions[name], float).copy()
        if start.shape != reference.shape or not np.isfinite(start).all():
            raise ValueError(f"The relaxed {name} pose must be finite and match the reference")
        start[fixed] = reference[fixed]
        arrays["start_vertices_m"] = start
        np.savez(path, **arrays)
        manifest["files_sha256"][f"{name}.npz"] = file_sha256(path)
    manifest["start_pose"] = {
        "rule": "relaxed at zero pressure under the beat's own shell dynamics "
        "(valve_start_pose.settle); reference and chord rest lengths unchanged",
        "applied": list(apply),
        **record,
    }
    manifest_path.write_text(json.dumps(manifest, indent=1) + "\n")
    return manifest


def relax(valves_dir, device, *, log=print):
    """Relax and write the start poses of the valves stage ``valves_dir`` (its ``ring-valves`` as
    built by ``right_valves_prepare``): ``(manifest, record)``. Raises :class:`StartPoseError`
    (the record on it) when the tricuspid or the mitral has not settled."""
    from cardioforger.components.ct_mesh import valve_closure

    shells = valve_closure.shell_valves(valves_dir, device)
    positions, record = settle(shells, log=log)
    del shells
    if not all(r["converged"] for r in record["valves"].values()):
        raise StartPoseError(record)
    apply = decide(record)
    record["applied"] = apply
    record["mitral_rule"] = (
        f"the mitral gets a start pose only when its relaxation moves it over {APPLY_ABOVE_MM:g} mm"
    )
    manifest = write(valves_dir, positions, record, apply)
    return manifest, record


# --------------------------------------------------------------------------- the first-frame move
def judge_first_frame(record, limit_mm=FIRST_FRAME_MOVE_LIMIT_MM):
    """Per valve: the move of the first recorded frame from the start pose (``record`` is the
    ``first_frame_displacement`` of ``shell-valves.json``), its status against ``limit_mm`` and the
    basis. Valves of an older record (no start-pose key) are judged from the reference pose."""
    if not record:
        return None
    start = record.get("start_pose_to_first_recorded_frame")
    source = "start pose"
    if start is None:
        start, source = record["reference_pose_to_first_recorded_frame"], "reference pose"
    valves = {
        valve: {
            "max_mm": row["max_mm"],
            "mean_mm": row["mean_mm"],
            "vertices_over_1mm": row["vertices_over_1mm"],
            "status": "refused" if row["max_mm"] > limit_mm else "pass",
        }
        for valve, row in start.items()
    }
    return {
        "gate": MOVE_GATE,
        "time_s": record.get("time_s"),
        "limit_mm": limit_mm,
        "basis": "1 m/s peak leaflet speed over the 2 ms record interval",
        "measured_from": source,
        "valves": valves,
        "status": "refused" if any(v["status"] == "refused" for v in valves.values()) else "pass",
    }


def check_first_frame_move(run_output, valves_dir):
    """The beats stage's check: the first-frame move of every shell valve against the limit. It
    refuses (returns ``refuse=True``) only for a valves stage that carries a start pose
    (``right_valve_records.start_pose`` of ``ct-valves.json``); for older valves the judgement is
    a report. Returns ``(judgement or None, refuse)``."""
    path = Path(run_output) / "shell-valves" / "shell-valves.json"
    if not path.is_file():
        return None, False
    judgement = judge_first_frame(json.loads(path.read_text()).get("first_frame_displacement"))
    if judgement is None:
        return None, False
    receipt = Path(valves_dir) / "ct-valves.json"
    records = (
        json.loads(receipt.read_text()).get("right_valve_records") if receipt.is_file() else None
    )
    built_with_start = bool(records and (records.get("start_pose") or {}).get("applied"))
    judgement["enforced"] = built_with_start
    return judgement, built_with_start and judgement["status"] == "refused"
