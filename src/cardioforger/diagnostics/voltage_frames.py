"""Transmembrane-voltage snapshots of an EP trace, for wave videos.

``ecg-trace --voltage-frames-every-ms`` records the voltage of selected EP nodes (and of
the His-Purkinje cables, when present) on a fixed time grid. Values are stored as
float16 millivolts in chunk files with an ``index.json``; float16 resolves 0.03-0.06 mV
in the -90..+50 mV range, far below what a color map shows. The playback schedule maps
a video frame to a recorded time, so slow motion and real time come from the same frames.
"""

import hashlib
import json
import math
from contextlib import contextmanager, suppress
from pathlib import Path

import numpy as np
import torch

INDEX = "index.json"


@contextmanager
def preserve_accepted_frames():
    """Flush registered accepted-state recorders without masking a solver error."""
    recorders = []
    try:
        yield recorders
    except BaseException as error:
        for recorder in recorders:
            try:
                recorder.flush()
            except Exception as flush_error:
                error.add_note(f"Failed to preserve accepted voltage frames: {flush_error!r}")
        raise
    else:
        for recorder in recorders:
            recorder.flush()


def configure_coupled_frames(args, heart, state, mechanical_dt_s):
    """Prepare optional display export on accepted mechanical endpoints only."""
    every_ms = getattr(args, "voltage_frames_every_ms", None)
    nodes_path = getattr(args, "voltage_frame_nodes", None)
    if every_ms is None:
        if nodes_path is not None:
            raise ValueError("Voltage frame nodes require --voltage-frames-every-ms")
        return None
    interval = every_ms * 1e-3
    ratio = interval / mechanical_dt_s
    if (
        not math.isfinite(interval)
        or interval < mechanical_dt_s - 1e-12
        or abs(ratio - round(ratio)) > 1e-8
    ):
        raise ValueError("Coupled voltage interval must be a positive multiple of mechanical dt")
    nodes = None if nodes_path is None else np.load(nodes_path, allow_pickle=False)
    if nodes is not None and (
        nodes.ndim != 1
        or nodes.dtype.kind not in "iu"
        or not len(nodes)
        or (nodes < 0).any()
        or (nodes >= heart.electrical.voltage.numel()).any()
        or len(np.unique(nodes)) != len(nodes)
    ):
        raise ValueError("Voltage frame nodes must be unique EP node indices in source order")
    recorder = FrameRecorder(
        args.output / "voltage-frames",
        every_ms,
        state.time_s,
        mechanical_dt_s,
        nodes=nodes,
        conduction=getattr(heart.electrical, "conduction", None),
    )
    recorder.index["coupled_sampling"] = {
        "policy": "initial-loaded-state-and-accepted-coupled-endpoints-v1",
        "run_id": heart.run_id,
        "mechanical_dt_s": mechanical_dt_s,
        "electrical_dt_s": heart.electrical.dt_seconds,
        "electrical_clock_mode": getattr(heart.electrical, "clock_mode", "upstream"),
        "initial_electrical_next_update_time_s": heart.electrical.time_seconds,
        "physical_time": "Accepted mechanical endpoint; voltage is its carried EP state",
        "excluded": "Rejected pressure trials and retry attempts; no voltage interpolation",
    }
    return recorder


class FrameRecorder:
    """Buffers voltage snapshots on the trace's time grid and writes them in chunks."""

    def __init__(self, directory, every_ms, start_time_s, dt_s, nodes=None, conduction=None):
        steps = every_ms * 1e-3 / dt_s
        if every_ms <= 0 or abs(steps - round(steps)) > 1e-6:
            raise ValueError("Voltage frame interval must be a whole number of EP steps")
        self.directory = Path(directory)
        if self.directory.exists() and any(self.directory.iterdir()):
            raise ValueError("Use a new voltage-frame directory")
        self.directory.mkdir(parents=True, exist_ok=True)
        self.every_s = every_ms * 1e-3
        self.dt_s = dt_s
        self.start_time_s = start_time_s
        self.next_index = 0
        self.nodes = None if nodes is None else torch.as_tensor(np.asarray(nodes, np.int64))
        self.conduction = conduction
        self.buffer, self.chunks = [], []
        self.sink, self.keep_files = None, True
        self.index = {
            "every_ms": every_ms,
            "start_time_s": start_time_s,
            "units": "millivolt, float16",
            "nodes": None if nodes is None else len(self.nodes),
            "nodes_sha256": None
            if nodes is None
            else hashlib.sha256(np.asarray(nodes, np.int64).tobytes()).hexdigest(),
            "purkinje_nodes": None if conduction is None else int(conduction.voltage.numel()),
            "chunks": self.chunks,
        }

    def observe(self, voltage, time_s, *, endpoint=False):
        """Store a snapshot when ``time_s`` reaches the next grid time (start included).

        ``endpoint`` marks the last accepted step of a segment. The beat record exports
        that step even off its export cadence, so an off-grid endpoint frame goes to the
        sink (folded voltage) at its own time; the gridded frame files never receive it.
        """
        target = self.start_time_s + self.next_index * self.every_s
        if time_s < target - 0.5 * self.dt_s:
            if endpoint and self.sink is not None:
                self.sink(self._frame(voltage, time_s))
            return
        frame = self._frame(voltage, target)
        if self.sink is not None:
            self.sink(frame)
        if self.keep_files:
            self.buffer.append(frame)
        self.next_index += 1

    def _frame(self, voltage, time_s):
        if self.nodes is not None and self.nodes.device != voltage.device:
            self.nodes = self.nodes.to(voltage.device)
        values = voltage if self.nodes is None else voltage[self.nodes]
        frame = {"time_s": time_s, "tissue": (values * 1000).half().cpu()}
        if self.conduction is not None:
            frame["purkinje"] = (self.conduction.voltage * 1000).half().cpu()
        return frame

    def route_to(self, sink, *, keep_files):
        """Also hand each recorded frame to ``sink`` (the unified beat record).

        With ``keep_files=False`` this recorder keeps and writes nothing itself.
        """
        self.sink, self.keep_files = sink, keep_files
        if not keep_files:
            with suppress(OSError):
                self.directory.rmdir()

    def flush(self):
        if not self.buffer:
            return
        name = f"chunk-{len(self.chunks):06d}.npz"
        arrays = {
            "time_s": np.array([f["time_s"] for f in self.buffer]),
            "tissue": torch.stack([f["tissue"] for f in self.buffer]).numpy(),
        }
        if self.conduction is not None:
            arrays["purkinje"] = torch.stack([f["purkinje"] for f in self.buffer]).numpy()
        np.savez(self.directory / name, **arrays)
        self.chunks.append(
            {"file": name, "frames": len(self.buffer), "first_time_s": self.buffer[0]["time_s"]}
        )
        self.buffer = []
        temporary = self.directory / (INDEX + ".partial")
        temporary.write_text(json.dumps(self.index, indent=1))
        temporary.replace(self.directory / INDEX)


def schedule_times(segments, every_ms):
    """Frame times and per-frame steps (ms) for ``[start, end, ms_per_frame]`` segments.

    Times are ms after the recording start. Each segment covers ``[start, end)`` and the
    next starts where it ends; the last frame is the end of the last segment. Every time
    must fall on the recording grid.
    """
    times, steps = [], []
    for number, (start, end, step) in enumerate(segments):
        if step <= 0 or end <= start or (number and start != segments[number - 1][1]):
            raise ValueError("Segments must be contiguous with a positive frame step")
        count = int(np.ceil((end - start) / step - 1e-9))
        times.extend(start + step * np.arange(count))
        steps.extend([step] * count)
        if number == len(segments) - 1:
            times.append(end)
            steps.append(step)
    times = np.round(np.asarray(times, float), 9)
    off_grid = np.abs(times / every_ms - np.round(times / every_ms)) > 1e-6
    if off_grid.any():
        raise ValueError(f"Frame time {times[off_grid][0]} ms is not on the recording grid")
    return times, np.asarray(steps, float)
