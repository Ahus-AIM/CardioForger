"""Follow a heart run while it is being written (``connected-flow-replay --follow``).

What the replay reads from the heart run, all from its beat record
(``core/beat_record.py``): ``beat-manifest.json`` (layout, cadence, provenance, status),
``beat-static.npz`` (mesh, shell topology) and, per accepted export step, ``time_s``,
``position``, ``velocity``, ``fluid_flow_m3_s_av_mv_pv`` / ``circulation`` (port flows) and the
world shell positions ``shell_*_position_m`` (leaflet histories). Nothing else (no metrics, no
checkpoints, no ECG or voltage).

How the heart run publishes it: ``BeatRecordWriter`` appends accepted steps only (in-step
retries never reach it; the writer refuses decreasing times, so a record never rolls back) and
hands every ``chunk_steps`` steps to one writer thread, which builds the chunk under
``<chunk>.partial`` and renames it when complete (``record_zarr.write_chunk``; layout 2:
``_savez_atomic``). The manifest lists chunks only at checkpoints and at the end, where its
status becomes ``complete`` or ``error-exit``. The follower therefore uses the existing atomic
rename as the commit marker: it serves exactly the renamed chunks with consecutive indices from
0 (never a ``.partial`` and nothing after a gap), hashes each one when it first reads it, and
once the status is final, requires the manifest's chunk list to start with the consumed chunks
byte for byte (same sha256). No change to the heart run is needed.

The replay derives two quantities from the whole saved history: the grid box (bounding box of
all boundary nodes) and the per-face leaflet edge envelope (marker subdivision). A follower
cannot know them in advance, so it takes both from a finished reference record
(``--envelope-from``, e.g. the previous beat), checks every followed frame against them and
stops with a clear error if a frame leaves them. A finished replay with the same
``--envelope-from`` reproduces a followed one.
"""

import hashlib
import json
import math
import re
import time
from pathlib import Path

import numpy as np

from cardioforger.core.beat_record import MANIFEST, ZARR_STORE, _UnifiedRecord

_ZARR_CHUNK = re.compile(r"^c(\d{6})$")
_NPZ_CHUNK = re.compile(r"^beat-(\d{6})\.npz$")
FINAL_STATUSES = ("complete", "error-exit")


class FollowError(RuntimeError):
    """The followed heart run failed, stalled or changed under the follower."""


def _chunk_digest(path):
    from cardioforger.core.record_zarr import _tree_digest

    path = Path(path)
    if path.is_dir():
        return _tree_digest(path)
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 22), b""):
            digest.update(block)
    return digest.hexdigest(), path.stat().st_size


class FollowedSource:
    """Committed prefix of a beat record that may still be growing."""

    def __init__(self, run, *, poll_s=1.0, timeout_s=900.0, clock=time.monotonic, sleep=None):
        if not (math.isfinite(poll_s) and poll_s > 0 and math.isfinite(timeout_s)):
            raise ValueError("Follow poll interval and timeout must be finite and positive")
        self.run = Path(run)
        self.poll_s, self.timeout_s = float(poll_s), float(timeout_s)
        self._clock, self._sleep = clock, sleep or time.sleep
        self.chunks = []  # consumed chunk entries, manifest form
        self.manifest = None
        self.final = False
        self.status = None
        self.stats = {"polls": 0, "waits": 0, "wait_s": 0.0, "hash_s": 0.0, "chunks": 0}
        self._last_progress = self._clock()

    # ---- listing
    def _read_manifest(self):
        path = self.run / MANIFEST
        if not path.is_file():
            return None
        return json.loads(path.read_text())  # written by atomic replace

    def _committed(self, manifest):
        """Committed chunk names in index order, stopping at the first gap."""
        if int(manifest.get("layout_version", 1)) >= 3:
            directory, pattern, prefix = self.run / ZARR_STORE, _ZARR_CHUNK, f"{ZARR_STORE}/"
        else:
            directory, pattern, prefix = self.run, _NPZ_CHUNK, ""
        found = {}
        if directory.is_dir():
            for path in directory.iterdir():
                match = pattern.match(path.name)
                if match:
                    found[int(match.group(1))] = prefix + path.name
        names = []
        while len(names) in found:
            names.append(found[len(names)])
        return names

    def _entry(self, index, name):
        from cardioforger.core.beat_record import _open_chunk

        path = self.run / name
        began = time.perf_counter()
        sha, size = _chunk_digest(path)
        self.stats["hash_s"] += time.perf_counter() - began
        chunk = _open_chunk(path)
        try:
            times = np.asarray(chunk["time_s"], dtype=np.float64)
        finally:
            close = getattr(chunk, "close", None)
            if close is not None:
                close()
        if times.ndim != 1 or not len(times) or np.any(np.diff(times) <= 0):
            raise FollowError(f"Committed chunk {name} has no strictly increasing clocks")
        return {
            "file": name,
            "index": index,
            "first_step": sum(c["n_steps"] for c in self.chunks),
            "n_steps": len(times),
            "t_first": float(times[0]),
            "t_last": float(times[-1]),
            "sha256": sha,
            "bytes": size,
        }

    def refresh(self):
        """Take newly committed chunks; returns the number added. Raises if the record changed."""
        self.stats["polls"] += 1
        manifest = self._read_manifest()
        if manifest is None:
            return 0
        if self.manifest is not None and manifest.get("created_unix_s") != self.manifest.get(
            "created_unix_s"
        ):
            raise FollowError("The followed beat record was recreated under the follower")
        self.manifest = manifest
        self.status = manifest.get("status")
        names = self._committed(manifest)
        consumed = [c["file"] for c in self.chunks]
        if names[: len(consumed)] != consumed:
            raise FollowError("Committed chunks of the followed record disappeared or moved")
        added = 0
        for index in range(len(consumed), len(names)):
            entry = self._entry(index, names[index])
            if self.chunks and entry["t_first"] <= self.chunks[-1]["t_last"]:
                raise FollowError(f"Chunk {names[index]} does not continue the accepted clocks")
            self.chunks.append(entry)
            added += 1
        if added:
            self._last_progress = self._clock()
            self.stats["chunks"] = len(self.chunks)
        if self.status in FINAL_STATUSES:
            self._finalize(manifest)
        return added

    def _finalize(self, manifest):
        """The writer is closed: its manifest must list the consumed chunks unchanged."""
        official = manifest.get("chunks", [])
        if len(official) < len(self.chunks):
            raise FollowError("The final manifest lists fewer chunks than were consumed")
        for mine, theirs in zip(self.chunks, official, strict=False):
            if any(mine[k] != theirs.get(k) for k in ("file", "n_steps", "sha256")):
                raise FollowError(
                    f"Consumed chunk {mine['file']} differs from the final manifest entry"
                )
        for extra in official[len(self.chunks) :]:
            # Listed by the closed writer but not yet read here (published between polls).
            entry = self._entry(len(self.chunks), extra["file"])
            if entry["sha256"] != extra.get("sha256"):
                raise FollowError(f"Chunk {extra['file']} differs from its manifest sha256")
            self.chunks.append(entry)
        self.chunks = [
            dict(c, arrays=o.get("arrays"))
            for c, o in zip(self.chunks, official[: len(self.chunks)], strict=True)
        ]
        self.final = True

    # ---- views
    @property
    def last_time_s(self):
        return self.chunks[-1]["t_last"] if self.chunks else None

    @property
    def frames(self):
        return sum(c["n_steps"] for c in self.chunks)

    def record(self):
        """A ``BeatRecord`` over the consumed chunks (the manifest as the reader expects it)."""
        if self.manifest is None or not self.chunks:
            raise FollowError("No committed chunk in the followed record yet")
        manifest = dict(self.manifest)
        manifest["chunks"] = [dict(c) for c in self.chunks]
        manifest["steps"] = self.frames
        return _UnifiedRecord(self.run, manifest=manifest)

    def failure_text(self):
        path = self.run / "failure.json"
        if not path.is_file():
            return "no failure.json"
        try:
            failure = json.loads(path.read_text())
        except ValueError:
            return "unreadable failure.json"
        return (
            f"{failure.get('error_type', 'error')}: {failure.get('error', '')} "
            f"(last accepted t = {failure.get('last_accepted_time_s')} s)"
        )

    # ---- waiting
    def wait(self, ready):
        """Poll until ``ready(self)`` or the record is final; raise on a stall."""
        began = self._clock()
        waited = False
        while True:
            self.refresh()
            if ready(self) or self.final:
                break
            if self._clock() - self._last_progress > self.timeout_s:
                raise FollowError(
                    f"No new accepted heart frames for {self.timeout_s:.0f} s (record status "
                    f"{self.status!r}, last accepted t = {self.last_time_s} s); the heart run "
                    f"stopped without closing its record? {self.failure_text()}"
                )
            waited = True
            self._sleep(self.poll_s)
        if waited:
            self.stats["waits"] += 1
            self.stats["wait_s"] += self._clock() - began
        return self

    def require_beyond(self, time_s):
        """Frames strictly after ``time_s`` (the right-sided linear sample needs them)."""
        self.wait(lambda s: s.last_time_s is not None and s.last_time_s > time_s + 1e-9)
        if self.last_time_s is None or (
            self.last_time_s <= time_s + 1e-9 and self.status != "complete"
        ):
            raise FollowError(
                f"The followed heart run ended with status {self.status!r} at accepted "
                f"t = {self.last_time_s} s before the replay needed t > {time_s:.6f} s: "
                f"{self.failure_text()}"
            )

    def wait_for_more(self):
        """Block until more chunks are committed (True) or the record is final (False)."""
        count = len(self.chunks)
        self.wait(lambda s: len(s.chunks) > count)
        if len(self.chunks) > count:
            return True
        if self.status != "complete":
            raise FollowError(
                f"The followed heart run ended with status {self.status!r} at accepted "
                f"t = {self.last_time_s} s: {self.failure_text()}"
            )
        return False

    def report(self):
        return {
            "source_status": self.status,
            "source_final": self.final,
            "chunks_consumed": len(self.chunks),
            "frames_consumed": self.frames,
            "last_time_s": self.last_time_s,
            "commit_marker": (
                "renamed chunk groups with consecutive indices (the writer's .partial -> final "
                "rename); final manifest entries checked by sha256"
            ),
            "poll_s": self.poll_s,
            "timeout_s": self.timeout_s,
            **{k: round(v, 3) if isinstance(v, float) else v for k, v in self.stats.items()},
        }


# --------------------------------------------------------------------------------------
# Lazily known output clocks


def certain_stamps(times_s, start, target_end, interval_ms, *, final):
    """Output clocks (``vortical_replay.output_times``) that no later frame can change.

    ``final``: no frame will follow (the record is complete, or it already extends past
    ``target_end``). Otherwise only clocks more than 2 ns before the last frame are fixed: a
    later native clock lies after the last frame and can only add or merge clocks there. The
    finished replay uses ``end = min(times[-1], start + duration)``; so does a final follower.
    """
    from cardioforger.flow.vortical_replay import output_times

    times = np.asarray(times_s, dtype=np.float64)
    last = float(times[-1])
    if final or last > target_end + 1e-9:
        return output_times(times, start, min(last, target_end), interval_ms), True
    stamps = output_times(times, start, target_end, interval_ms)
    return stamps[stamps < last - 2e-9], False


# --------------------------------------------------------------------------------------
# Envelope from a finished reference record


def leaflet_edge_bound(positions_m, triangles):
    """``LinearLeafletHistory.edge_length_bound_m`` of a stack of world surfaces."""
    points = np.asarray(positions_m)
    faces = np.asarray(triangles)
    edge = points[:, faces[:, [1, 2, 0]]] - points[:, faces[:, [0, 1, 2]]]
    return np.linalg.norm(edge, axis=-1).max(axis=(0, 2))


def boundary_points(sides, frames=slice(None)):
    """Boundary nodes of the given replays (left, right) over ``frames``, as in the grid rule."""
    parts = [
        side.source_positions_m[frames][:, np.unique(side.boundary_triangles)]
        for side in sides
        if side is not None
    ]
    return np.concatenate(parts, axis=1)


def grid_box(points, *, padding_m, spacing_m):
    """The replay's grid rule: bounding box plus padding (scalar or per axis, m), FFT-friendly
    cell counts."""
    from scipy.fft import next_fast_len

    origin = points.min(axis=(0, 1)) - padding_m
    extent = points.max(axis=(0, 1)) + padding_m - origin
    shape = tuple(next_fast_len(math.ceil(length / spacing_m)) for length in extent)
    return origin, shape


def reference_envelope(args, *, both, leaflet_names, padding_m):
    """Grid box and leaflet edge envelope of the finished reference record ``--envelope-from``.

    ``padding_m``: the replay's grid padding (x, y, z) in metres."""
    from cardioforger.core.beat_record import open_source_run, shell_histories
    from cardioforger.flow.connected_flow_geometry import prepare_connected_replay
    from cardioforger.flow.right_heart_geometry import prepare_right_heart_replay

    reference = Path(args.envelope_from).resolve()
    record = open_source_run(reference)
    left = prepare_connected_replay(
        reference,
        case_path=args.case,
        include_aortic_root=args.aortic_root,
        boundary_path=getattr(args, "boundary_geometry", None),
        record=record,
        validate=False,
    )
    right = (
        prepare_right_heart_replay(reference, case_path=args.case, record=record, validate=False)
        if both
        else None
    )
    spacing = args.spacing_mm / 1000
    padding_m = np.broadcast_to(np.asarray(padding_m, dtype=np.float64), (3,)).copy()
    origin, shape = grid_box(boundary_points((left, right)), padding_m=padding_m, spacing_m=spacing)
    allowance = float(getattr(args, "envelope_edge_allowance", 1.0))
    if not (math.isfinite(allowance) and allowance >= 1):
        raise ValueError("--envelope-edge-allowance must be finite and at least 1")
    edges = {}
    if leaflet_names:
        histories = shell_histories(record)
        for name, record_name in leaflet_names.items():
            shell = histories[record_name]
            edges[name] = leaflet_edge_bound(shell["positions_m"], shell["triangles"]) * allowance
    # Clearance to the box faces, per axis: half the padding unless given explicitly.
    margin = getattr(args, "envelope_min_margin_mm", None)
    margin_m = padding_m / 2 if margin is None else np.full(3, float(margin) / 1000)
    return {
        "reference": str(reference),
        "reference_frames": len(record),
        "reference_clock_s": [float(record.times[0]), float(record.times[-1])],
        "origin": np.asarray(origin, dtype=np.float64),
        "shape": tuple(int(n) for n in shape),
        "edge_bounds": edges,
        "edge_allowance": allowance,
        "min_margin_m": margin_m,
        "case_sha256": left.provenance.get("source_case_sha256"),
    }


def check_reference(envelope, replay):
    """The reference must be a run of the same prepared case (its boundary nodes then span
    the same anatomy; port lattices may differ, they follow each record's first frame)."""
    if envelope["case_sha256"] != replay.provenance.get("source_case_sha256"):
        raise ValueError(
            f"--envelope-from {envelope['reference']} is a run of another mechanics case"
        )


def check_box(envelope, spacing_m, points, times_s):
    """Every frame keeps ``min_margin_m`` to the grid faces; raise with the first offender."""
    low = envelope["origin"] + envelope["min_margin_m"]
    high = (
        envelope["origin"]
        + np.asarray(envelope["shape"], dtype=np.float64) * spacing_m
        - envelope["min_margin_m"]
    )
    outside = ((points < low) | (points > high)).any(axis=(1, 2))
    if outside.any():
        frame = int(np.flatnonzero(outside)[0])
        margins = np.atleast_1d(envelope["min_margin_m"]) * 1000
        margin_mm = ", ".join(f"{value:.1f}" for value in margins)
        raise FollowError(
            f"Source frame t = {float(times_s[frame]):.6f} s leaves the --envelope-from grid "
            f"box minus ({margin_mm}) mm (box from "
            f"{envelope['reference']}); use a reference beat that covers this motion"
        )


def envelope_report(envelope):
    return {
        "reference": envelope["reference"],
        "reference_frames": envelope["reference_frames"],
        "reference_clock_s": envelope["reference_clock_s"],
        "grid_rule": "bounding box of the reference record's boundary nodes plus --padding-mm "
        "per axis",
        "edge_rule": "per-face maximum leaflet edge length of the reference record times "
        f"{envelope['edge_allowance']}",
        "edge_allowance": envelope["edge_allowance"],
        "minimum_margin_mm": (np.atleast_1d(envelope["min_margin_m"]) * 1000).tolist(),
        "followed_frame_checks": "every frame inside the box minus the margin; leaflet edges "
        "within the envelope (interface sampling check)",
    }


# --------------------------------------------------------------------------------------
# Extending the device histories


def check_extension(old, new, name):
    """``new`` (rebuilt from a longer record) must extend ``old`` bit for bit."""
    count = len(old.times_s)
    static = (
        "source_node_ids",
        "reference_nodes_m",
        "boundary_triangles",
        "boundary_group_ids",
        "boundary_region_ids",
        "connector_boundary_triangles",
    )
    for field in static:
        if not np.array_equal(getattr(old, field), getattr(new, field)):
            raise FollowError(f"{name}-heart static {field} changed between followed snapshots")
    for field in ("times_s", "source_positions_m", "source_velocities_m_s", "hydraulic_flows_m3_s"):
        if len(getattr(new, field)) < count or not np.array_equal(
            getattr(new, field)[:count], getattr(old, field)
        ):
            raise FollowError(f"{name}-heart accepted {field} changed between followed snapshots")
    if new.motion_mode != old.motion_mode or new.flow_mode != old.flow_mode:
        raise FollowError(f"{name}-heart motion/flow law changed between followed snapshots")


def extend_device_boundary(device, old, new):
    """Append the new frames of ``new`` to a ``ConnectedDeviceBoundary`` built from ``old``."""
    import torch

    count = len(old.times_s)
    tail = slice(count, None)

    def append(current, values):
        return torch.cat(
            (current, torch.tensor(values[tail], device=current.device, dtype=current.dtype))
        )

    device.positions = append(device.positions, new.source_positions_m)
    device.velocities = append(device.velocities, new.source_velocities_m_s)
    device.flows = append(device.flows, new.hydraulic_flows_m3_s)
    device.times = np.asarray(new.times_s)
    device.replay = new


def extend_leaflet_history(history, fresh, name):
    """Adopt the longer ``fresh`` history; the prepared edge envelope must still cover it."""
    count = len(history.times_s)
    if len(fresh.times_s) < count or not np.array_equal(fresh.times_s[:count], history.times_s):
        raise FollowError(f"{name} leaflet clocks changed between followed snapshots")
    import torch

    if not torch.equal(fresh.positions[:count], history.positions):
        raise FollowError(f"{name} leaflet positions changed between followed snapshots")
    over = fresh.edge_length_bound_m > history.edge_length_bound_m
    if over.any():
        ratio = float((fresh.edge_length_bound_m / history.edge_length_bound_m).max())
        raise FollowError(
            f"{name} leaflet edges exceed the --envelope-from edge envelope by up to "
            f"{(ratio - 1) * 100:.2f}% ({int(over.sum())} faces); raise "
            "--envelope-edge-allowance or use a reference beat that covers this motion"
        )
    history.times_s = fresh.times_s
    history.positions = fresh.positions
    bound = history.edge_length_bound_m
    # in place: the leaflet boundary's report holds this dict; keep the envelope note
    kept = {k: history.metadata[k] for k in ("edge_envelope",) if k in history.metadata}
    metadata = {**fresh.metadata, **kept}
    history.metadata.clear()
    history.metadata.update(metadata)
    history.edge_length_bound_m = bound
