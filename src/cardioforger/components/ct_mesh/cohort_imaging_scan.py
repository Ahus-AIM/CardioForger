"""Run the unchanged MR scanner, then sample its native scene at each cine phase center.

    python -m cardioforger.components.ct_mesh.cohort_imaging_scan REQUEST.json GT_DIR

The accepted cines' ``scanner-and-gt-exact-clock.py`` (case 853's ``img853/mr/inputs``)
without change of logic: the request goes through the shared imaging runner (``runner.run``), the
native categorical ground truth is sampled at every cine phase center from the same scene, and the
scanner receipt is verified with ``publication.require_scanner_result`` and bound to the ground
truth. The scanner receipt, not a preview, is the product.
"""

import argparse
import contextlib
import dataclasses
import hashlib
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch

from cardioforger.components.ct_mesh import cohort_imaging_a4c as a4c_rule
from cardioforger.core.hashing import file_sha256
from cardioforger.imaging import cli, frames, parts, runner, settings
from cardioforger.imaging.mr.slice import slab_points
from cardioforger.imaging.publication import require_scanner_result
from cardioforger.imaging.scene import (
    circuits,
    heart_envelope,
    tube_overlap,
    vessel_continuity,
)
from cardioforger.imaging.scene.shell_leaflets import RecordShellSource


def interpolate(record, stamp, prepared):
    upper = int(np.searchsorted(record.times, stamp))
    nearest = int(np.argmin(abs(record.times - stamp)))
    if abs(record.times[nearest] - stamp) <= 1e-9:
        return (
            frames.beat_frame_to_imaging(
                record, nearest, prepared.parts.node_count, prepared.parts.mesh_identity
            ),
            [float(record.times[nearest])] * 2,
        )
    if upper == 0 or upper == len(record.times):
        raise ValueError(f"No accepted geometry brackets cine phase {stamp:.9f}")
    lower = upper - 1
    endpoints = [float(record.times[j]) for j in (lower, upper)]
    a, b = (
        frames.beat_frame_to_imaging(
            record, index, prepared.parts.node_count, prepared.parts.mesh_identity
        )
        for index in (lower, upper)
    )
    w = (stamp - endpoints[0]) / (endpoints[1] - endpoints[0])
    position = (1 - w) * a.positions_m + w * b.positions_m
    binding = hashlib.sha256()
    binding.update(a.source_identity.encode())
    binding.update(b.source_identity.encode())
    binding.update(np.float64(stamp).tobytes())
    binding.update(position.tobytes())
    return dataclasses.replace(
        a, time_s=stamp, positions_m=position, source_identity=binding.hexdigest()
    ), endpoints


SHARED_CHECKS = "scene-checks-shared.json"
"""The scene checks of a cine (``acquisition/``): the three views of one stage are taken at the same
cine clocks from the same scene, and their ``heart_envelope``, ``tube_overlap``,
and ``circuits`` records are identical (532, 748 and 853: all frames, a4c, a2c and the
aortic-root view). The records depend on the frame and the scene, not on the plane, so
the first view measures them and the later views read them back under a key made of the frame's
source identity, the scene and mesh identities, the raster spacings and the definitions of the
checks. ``vessel_continuity`` paints a raster of its own (about 35 s a frame), so it is measured
on four declared phases of the cine only (``continuity_phases``) and kept in the shared file under
a key of its own, which a view with the same phase reads back.

``tube_overlap`` repeats between two runs of the same code to within 8e-5 relative (one
``wall_ml`` of 853 frame 9: 42.63975 against 42.636375): a recorded measure, not a verdict."""


def check_key(prepared, frame, spacing_m):
    blob = json.dumps(
        [
            frame.source_identity,
            prepared.scene.identity,
            prepared.parts.mesh_identity,
            float(spacing_m),
            circuits.SPACING_M,
            circuits.MARGIN_M,
            heart_envelope.DEFINITION,
            tube_overlap.DEFINITION,
            circuits.DEFINITION,
        ]
    )
    return hashlib.sha256(blob.encode()).hexdigest()


def continuity_key(prepared, frame, spacing_m):
    blob = json.dumps(
        [
            check_key(prepared, frame, spacing_m),
            vessel_continuity.DEFINITION,
            vessel_continuity.PROVISIONAL,
        ]
    )
    return hashlib.sha256(blob.encode()).hexdigest()


CONTINUITY_RULE = (
    "four of the cine's phases: the first; the end systole (the phase of the fewest left "
    "ventricular pixels in the central plane, first one on a tie); mid diastole (the phase "
    "midway, rounded down, between the end systole and the last phase); the last"
)


def continuity_phases(lv_pixels):
    """The 0-based phases of the continuity measure from the left ventricular pixel count of every
    cine phase (``CONTINUITY_RULE``): sorted, without repeats."""
    n = len(lv_pixels)
    systole = int(np.argmin(lv_pixels))
    return sorted({0, systole, (systole + n - 1) // 2, n - 1})


def continuity_checks(prepared, frame, spacing_m, shared):
    """``(vessel_continuity record, "measured" or "reused")`` of one frame."""
    key = continuity_key(prepared, frame, spacing_m)
    if key in shared:
        return shared[key], "reused"
    shared[key] = vessel_continuity.measure_frame(prepared, frame)
    return shared[key], "measured"


def scene_checks(prepared, frame, spacing_m, shared):
    """``((heart_envelope, tube_overlap, circuits) records, "measured" or "reused")`` of one frame;
    ``shared`` is the dictionary of the cine's shared file (updated here)."""
    key = check_key(prepared, frame, spacing_m)
    if key in shared:
        found = shared[key]
        names = ("heart_envelope", "tube_overlap", "circuits")
        return tuple(found[name] for name in names), "reused"
    records = (
        heart_envelope.measure_frame(prepared, frame, spacing_m=spacing_m),
        tube_overlap.measure_frame(prepared, frame, spacing_m=spacing_m),
        circuits.measure_frame(prepared, frame),
    )
    names = ("heart_envelope", "tube_overlap", "circuits")
    shared[key] = dict(zip(names, records, strict=True))
    return records, "measured"


def load_shared(path):
    path = Path(path)
    return json.loads(path.read_text()) if path.is_file() else {}


def save_shared(path, shared):
    path = Path(path)
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(shared, allow_nan=False) + "\n")
    temporary.replace(path)


WORKERS = 1
"""Processes that measure the scene checks of one cine on its card: this one and ``WORKERS - 1``
worker processes (``--worker``), each with its own prepared scene. The measures of a frame do not
depend on the frame order (exact painter), so the records equal a serial run's. One (serial) is the
default: about the same wall time as two with 4 GiB less card memory (see
``cohort_imaging.SCAN_WORKERS``)."""
CHECK_COST = 1.0
CONTINUITY_COST = 1.75
"""Relative cost of the three scene checks of a frame and of one continuity record (about 20 s and
35 s on an RTX 5090), to share the items between the processes."""


@contextlib.contextmanager
def linear_shell_sampling(prepared):
    """The shell source's native linear interpolation on each exact cine center, for the display
    clock ground truth: the same static shell, thickness, painter, mesh order and scene as used
    by the scanner."""
    shells = [
        layer.source
        for layer in prepared.scene.layers
        if isinstance(getattr(layer, "source", None), RecordShellSource)
    ]
    if not shells:
        raise ValueError("This cine must carry the same four accepted shell histories as mechanics")
    if set(shells[0].valve_names) != {"aortic", "mitral", "pulmonary", "tricuspid"}:
        raise ValueError("The GT acquisition requires all four moving shell histories")
    saved = [(source, source.sample) for source in shells]
    for source, sample in saved:

        def linear(time, positions, *, policy="exact", source_frame=None, use=sample):
            return use(time, positions, policy="linear", source_frame=source_frame)

        source.sample = linear
    try:
        yield
    finally:
        for source, sample in saved:
            source.sample = sample


def measure_items(prepared, beat_record, spacing_m, times, items, shared, say=print):
    """Measure the scene checks of ``items`` = ``[("checks" | "continuity", phase index)]`` into
    ``shared`` (the records under their keys); the cine's linear shell sampling must be active."""
    cache = prepared.cache
    cache.clear()
    with torch.no_grad():
        for kind, k in items:
            frame, _ = interpolate(beat_record, float(times[k]), prepared)
            started = time.perf_counter()
            if kind == "checks":
                scene_checks(prepared, frame, spacing_m, shared)
            else:
                continuity_checks(prepared, frame, spacing_m, shared)
            say(f"{kind} phase {k + 1}: {time.perf_counter() - started:.1f} s")


def split_items(items, processes):
    """The items shared out over ``processes`` by cost, longest first, to the least loaded."""
    cost = {"checks": CHECK_COST, "continuity": CONTINUITY_COST}
    loads, parts_ = [0.0] * processes, [[] for _ in range(processes)]
    for item in sorted(items, key=lambda i: (-cost[i[0]], i[1])):
        target = loads.index(min(loads))
        parts_[target].append(item)
        loads[target] += cost[item[0]]
    return [sorted(part, key=lambda i: (i[0] != "checks", i[1])) for part in parts_]


def start_worker(request, scratch, items, spacing_m, times):
    """Launch one worker process for ``items`` on the parent's device; its records go to
    ``scratch / "records.json"``."""
    scratch.mkdir(parents=True, exist_ok=True)
    job = {"items": items, "spacing_m": spacing_m, "times": [float(t) for t in times]}
    (scratch / "items.json").write_text(json.dumps(job) + "\n")
    log = (scratch / "worker.log").open("w")
    process = subprocess.Popen(
        [
            sys.executable,
            "-m",
            "cardioforger.components.ct_mesh.cohort_imaging_scan",
            "--worker",
            str(request),
            str(scratch),
        ],
        stdout=log,
        stderr=subprocess.STDOUT,
    )
    return process, scratch / "records.json"


def worker_main(request, scratch):
    """The worker process: prepare the scene of the request as the scan does (no rendering) and
    measure the items of ``scratch / "items.json"``."""
    from cardioforger.imaging.runner import engine_args, memory_policy
    from cardioforger.imaging.session import ImagingSession

    resolved = settings.resolve(request)
    document = resolved.document
    output = Path(document["output"]["directory"])
    (job,) = resolved.jobs
    args = engine_args(document, job, output)
    session = ImagingSession(document["execution"]["cache_budget_bytes"])
    work = json.loads((scratch / "items.json").read_text())
    shared = {}
    with session.activate(), memory_policy(document["execution"]):
        acquisition = cli.prepare_mr(args)
        prepared = acquisition.prepared
        with linear_shell_sampling(prepared):
            measure_items(
                prepared,
                args.beat_record,
                work["spacing_m"],
                work["times"],
                [tuple(i) for i in work["items"]],
                shared,
                say=lambda text: print(text, flush=True),
            )
    temporary = scratch / "records.tmp"
    temporary.write_text(json.dumps(shared, allow_nan=False) + "\n")
    temporary.replace(scratch / "records.json")


def categorical(args, acquisition, gt_dir, request=None, workers=WORKERS):
    prepared = acquisition.prepared
    job = acquisition.renderer.start(prepared, acquisition.frames)
    protocol = job.protocol
    device = prepared.device
    with np.load(args.output / "cine.npz", allow_pickle=False) as cine:
        times = cine["phase_times_s"].copy()
        magnitude = cine["magnitude"]
        if magnitude.shape != (len(times), *protocol.matrix):
            raise ValueError("MR and native phase inventory disagree")
        if not np.isfinite(magnitude).all() or np.max(magnitude) <= 0:
            raise ValueError("Scanner phase data must be finite and nonempty")
    grid = job.grid
    # The A4C rule judges the plane at the cine's phase clock: the pinned 0.0399 s, or the duration
    # the request declared for a cycle other than 0.8 s (``cohort_imaging.declared_clock``, passed
    # to the prescription as well).
    judged = protocol.declared_timing["phase_duration_s"] if protocol.declared_timing else None
    judged = a4c_rule.PHASE_DURATION_S if judged is None else judged
    if (
        tuple(protocol.fov_m) != (a4c_rule.FOV_M, a4c_rule.FOV_M)
        or tuple(protocol.matrix) != (a4c_rule.MATRIX, a4c_rule.MATRIX)
        or not np.isclose(protocol.slice_thickness_m, a4c_rule.SLICE_M)
        or not np.isclose(protocol.phase_duration_s, judged)
    ):
        raise ValueError(
            "The cine's field of view, matrix, slice or phase duration is not the grid the A4C "
            f"rule judged ({a4c_rule.FOV_M} m, {a4c_rule.MATRIX}, {a4c_rule.SLICE_M} m, "
            f"{judged} s): {protocol.fov_m}, {protocol.matrix}, "
            f"{protocol.slice_thickness_m}, {protocol.phase_duration_s}"
        )
    central_protocol = dataclasses.replace(protocol, slice_subsamples=1)
    points_m = slab_points(grid, job.plane, central_protocol, device)[0]
    index = torch.floor(grid.to_grid(points_m) / grid.spacing_m).to(torch.long)
    size = index.new_tensor(grid.shape)
    if not bool(((index >= 0) & (index < size)).all()):
        raise ValueError("A central acquisition pixel lies outside its exact scanner raster")
    x, y, z = index.unbind(-1)
    gt_dir.mkdir(parents=True, exist_ok=True)
    path = gt_dir / f"{args.output.name}.npz"
    metadata_path = path.with_suffix(".json")
    arrays, brackets, ids, frames_ = [], [], [], []
    shared_path = gt_dir.resolve().parents[1] / SHARED_CHECKS
    shared = load_shared(shared_path)
    seconds = {}
    started = time.perf_counter()
    # The scan is finished. For display-clock GT the linear shell sampling applies (see
    # ``linear_shell_sampling``).
    with linear_shell_sampling(prepared), torch.no_grad():
        cache = prepared.cache
        cache.clear()
        for raw_stamp in times:
            stamp = float(raw_stamp)
            frame, endpoints = interpolate(args.beat_record, stamp, prepared)
            raster = cache.get(frame, prepared.parts, grid, prepared.scene)
            arrays.append(raster.part_id[x, y, z].cpu().numpy().astype(np.uint16))
            brackets.append(endpoints)
            ids.append(frame.source_identity)
            frames_.append(frame)
            print(f"Ground truth {args.output.name} at {stamp:.9f} s", flush=True)
        seconds["labels"] = time.perf_counter() - started
        lv = parts.part_ids()["lumen:LV"]
        phases = continuity_phases([int(np.count_nonzero(a == lv)) for a in arrays])
        spacing = grid.spacing_m
        keys = [check_key(prepared, f, spacing) for f in frames_]
        ckeys = {k: continuity_key(prepared, frames_[k], spacing) for k in phases}
        todo = [("checks", k) for k, key in enumerate(keys) if key not in shared]
        todo += [("continuity", k) for k in phases if ckeys[k] not in shared]
        started = time.perf_counter()
        shares = split_items(todo, workers)
        mine, launched = shares[0], []
        scratch = gt_dir / f"{args.output.name}-workers"
        for number, part in enumerate(shares[1:], start=1):
            if part:
                launched.append(start_worker(request, scratch / str(number), part, spacing, times))
        measure_items(prepared, args.beat_record, spacing, times, mine, shared)
        save_shared(shared_path, shared)
        for process, records in launched:
            if process.wait() != 0 or not records.is_file():
                raise RuntimeError(f"A scene-check worker failed: see {records.parent}/worker.log")
            shared.update(json.loads(records.read_text()))
        save_shared(shared_path, shared)
        seconds["scene_checks"] = time.perf_counter() - started
    measured = {k for kind, k in todo if kind == "checks"}
    measured_c = {k for kind, k in todo if kind == "continuity"}
    envelopes, occupancy, painted_circuits, check_source = [], [], [], []
    for k, key in enumerate(keys):
        found = shared[key]
        envelopes.append(found["heart_envelope"])
        occupancy.append(found["tube_overlap"])
        painted_circuits.append(found["circuits"])
        check_source.append("measured" if k in measured else "reused")
    continuity = [shared[ckeys[k]] for k in phases]
    continuity_source = ["measured" if k in measured_c else "reused" for k in phases]
    print(
        f"Scene checks {args.output.name}: labels {seconds['labels']:.1f} s, checks "
        f"{seconds['scene_checks']:.1f} s on {1 + len(launched)} process(es), "
        f"{len(todo)} items measured, {len(keys) + len(phases) - len(todo)} read back",
        flush=True,
    )
    volume = np.stack(arrays)
    if len(np.unique(volume)) < 4:
        raise ValueError("The native central plane does not contain meaningful tissue classes")
    required = ("LV", "LA", "RV", "RA") if args.output.name == "a4c" else ("LV", "LA")
    ids_by_name = parts.part_ids()
    counts = {
        chamber: np.count_nonzero(volume == ids_by_name[f"lumen:{chamber}"], axis=(1, 2)).tolist()
        for chamber in ("LV", "LA", "RV", "RA")
    }
    if any(min(counts[chamber]) == 0 for chamber in required):
        raise ValueError(f"{args.output.name} leaves an intended chamber outside the acquisition")
    change = np.count_nonzero(volume[1:] != volume[:-1], axis=(1, 2)).tolist()
    if len(times) > 1 and not any(change):
        raise ValueError("Cine anatomy never moves at the measured phase clocks")
    with path.open("xb") as stream:
        np.savez_compressed(
            stream,
            part_id=volume,
            phase_times_s=times,
            pixel_centres_native_m=points_m.cpu().numpy(),
        )
    seen = set(np.unique(volume))
    role_by_id = {
        str(part_id): {"name": name, "role": assignment.role if assignment else None}
        for name, part_id in parts.part_ids().items()
        for assignment in [prepared.materials.assignment.parts.get(name)]
        if part_id in seen
    }
    with metadata_path.open("x") as stream:
        json.dump(
            {
                "schema": "mr-native-phase-centre-ground-truth-v1",
                "status": "complete",
                "scanner_job": args.output.name,
                "scanner_directory": str(args.output),
                "metadata_sha256": file_sha256(args.output / "metadata.json"),
                "cine_sha256": file_sha256(args.output / "cine.npz"),
                "mesh_identity": prepared.parts.mesh_identity,
                "scene_identity": prepared.scene.identity,
                "plane": job.plane.to_dict(),
                "sampling": (
                    "Central-slice categories at pixel centres in the same canonical "
                    "painted 1.5 mm material raster. Rows increase along normal cross "
                    "readout and columns along readout in native acquisition coordinates."
                ),
                "motion": (
                    "Native linear interpolation of surrounding accepted myocardial and "
                    "moving shell states at the display phase centre. K-space uses "
                    "individual acquisition clocks."
                ),
                "native_endpoint_times_s": brackets,
                "geometry_ids": ids,
                "source_manifest_sha256": file_sha256(Path(args.run) / "beat-manifest.json"),
                "parts": role_by_id,
                "chamber_pixels_by_phase": counts,
                "heart_envelope": {
                    "definition": heart_envelope.DEFINITION,
                    "closing_voxels": heart_envelope.CLOSING_VOXELS,
                    "erosion_voxels": heart_envelope.EROSION_VOXELS,
                    "frames": envelopes,
                },
                "tube_overlap": {"definition": tube_overlap.DEFINITION, "frames": occupancy},
                "circuits": {"definition": circuits.DEFINITION, "frames": painted_circuits},
                "vessel_continuity": {
                    "definition": vessel_continuity.DEFINITION,
                    "provisional": vessel_continuity.PROVISIONAL,
                    "rule": CONTINUITY_RULE,
                    "phases": [k + 1 for k in phases],
                    "source": continuity_source,
                    "frames": continuity,
                    "flags_by_tube": vessel_continuity.summary(continuity, [k + 1 for k in phases]),
                },
                "scene_checks_source": {"file": str(shared_path), "frames": check_source},
                "changed_pixels_from_preceding_phase": change,
                "max_exact_frame_clock_roundoff_s": 1e-9,
                "payload_sha256": file_sha256(path),
                "phase_times_s": times.tolist(),
            },
            stream,
            indent=2,
            allow_nan=False,
        )
        stream.write("\n")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("request", type=Path)
    p.add_argument("ground_truth", type=Path)
    p.add_argument("--worker", action="store_true", help="internal: a scene-check worker process")
    p.add_argument("--workers", type=int, default=WORKERS, help="processes per cine (1 = serial)")
    args = p.parse_args()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    if args.worker:  # ``ground_truth`` is the worker's scratch folder
        worker_main(args.request, args.ground_truth)
        return
    resolved = settings.resolve(args.request)
    original = cli.run_mr

    def with_gt(namespace, *, acquisition=None):
        outcome = original(namespace, acquisition=acquisition)
        categorical(namespace, acquisition, args.ground_truth, args.request, args.workers)
        return outcome

    cli.run_mr = with_gt
    try:
        output = runner.run(resolved)
    finally:
        cli.run_mr = original
    for job in resolved.jobs:
        path = require_scanner_result(output.output, job["id"])
        manifest = args.ground_truth / f"{job['id']}.json"
        document = json.loads(manifest.read_text())
        if Path(document["scanner_directory"]) != path:
            raise ValueError(
                "The canonical scanner receipt and ground truth point to different results"
            )
        print(f"Scanner and exact phase GT verified for {job['id']}: {path}", flush=True)


if __name__ == "__main__":
    main()
