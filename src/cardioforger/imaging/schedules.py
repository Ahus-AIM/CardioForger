"""Expand declared acquisition variants and check each engine's actual sample clocks."""

import copy
import hashlib
import json

import numpy as np

from cardioforger.imaging.settings import MODE_FIELDS, MODES, _object


def _store(value, components):
    text = json.dumps(value, indent=2)
    key = hashlib.sha256(text.encode()).hexdigest()
    components[key] = {"text": text, "source": "derived", "original_sha256": None}
    return key


def _positive(value, name, integer=False):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or value <= 0:
        raise ValueError(f"{name}: expected positive number")
    if integer and type(value) is not int:
        raise ValueError(f"{name}: expected integer")
    return value


def _coverage(times, required, field, *, exact=False, nearest=False):
    required = np.asarray(required, dtype=float).reshape(-1)
    times = np.asarray(times, dtype=float)
    if not len(required) or not len(times):
        raise ValueError(f"{field}: empty source or acquisition schedule")
    if required.min() < times[0] - 1e-9 or required.max() > times[-1] + 1e-9:
        raise ValueError(
            f"{field}: required [{required.min()}, {required.max()}] s outside "
            f"saved [{times[0]}, {times[-1]}] s"
        )
    if exact:
        indices = np.searchsorted(times, required)
        indices = np.minimum(indices, len(times) - 1)
        previous = np.maximum(indices - 1, 0)
        error = np.minimum(abs(times[indices] - required), abs(times[previous] - required))
        bad = error > 1e-9
        if bad.any():
            raise ValueError(f"{field}: no exact saved sample at {required[bad][0]:.12g} s")
    if nearest:
        from cardioforger.imaging.ct.gating import default_max_gap, nearest_frames

        nearest_frames(required, times, default_max_gap(times))


def _pose(job, raw, record, source, components, roles, anatomy_model=None):
    view = job.get("view")
    if view is None:
        return
    modality = job["modality"]
    if "kind" in view:
        from cardioforger.imaging.frames import beat_frame_to_imaging
        from cardioforger.imaging.inputs import load_inputs
        from cardioforger.imaging.materials import RoleAssignment
        from cardioforger.imaging.mr.planes import four_chamber_plane, short_axis_plane
        from cardioforger.imaging.us.probe import apical_probe

        _case, _record, parts = load_inputs(
            record,
            source["case"],
            RoleAssignment.from_dict(json.loads(components[roles]["text"])),
            "cpu",
        )
        start = raw.get("start_time_s", float(record.times[0]))
        from cardioforger.imaging.frames import record_index, select_index

        rows = select_index(record_index(record), start=start)
        if not rows:
            raise ValueError("No saved geometry at the requested pose start")
        first = rows[0][1]
        if modality == "us" and raw.get("motion_sampling") == "linear_saved_state":
            first = max(0, int(np.searchsorted(record.times, start, side="right")) - 1)
        frame = beat_frame_to_imaging(record, first, parts.node_count, parts.mesh_identity)
        if modality == "mr" and view["kind"] in ("a4c", "short_axis"):
            if view["kind"] == "a4c":
                anterior = (
                    anatomy_model.patient_direction_to_native((0, 1, 0))
                    if anatomy_model is not None
                    else None
                )
                plane, provenance = four_chamber_plane(
                    parts, frame, view.get("fraction", 0.5), anterior=anterior
                )
                if anterior is not None:
                    raw["provenance"] = raw.get("provenance", "") + " " + provenance
            else:
                plane, _ = short_axis_plane(parts, frame, view.get("fraction", 0.5))
            view = plane.to_dict()
        elif modality == "us" and view["kind"] == "apical":
            from pathlib import Path
            from tempfile import TemporaryDirectory

            from cardioforger.imaging.scene.layer import load_scene
            from cardioforger.imaging.us.renderer import USRenderer

            scene = None
            if "scene" in job:
                with TemporaryDirectory(prefix="cardiac-imaging-pose-") as directory:
                    path = Path(directory) / "scene.json"
                    path.write_text(components[job["scene"]]["text"])
                    scene = load_scene(path, parts, _case.nodes)
            standoff, _ = USRenderer(job.get("seed", 0))._standoff(scene)
            probe, _ = apical_probe(parts, frame, standoff)
            view = probe.to_dict()
        else:
            raise ValueError(f"Unsupported anatomical pose rule for {modality}: {view}")
        job["view"] = view
    if modality == "us":
        if set(view) != {"origin_m", "axis", "lateral_axis"}:
            raise ValueError("US view requires only origin_m, axis and lateral_axis")
        if raw.get("probe") is not None and raw["probe"] != view:
            raise ValueError("Conflicting view and protocol probe")
        raw["probe"] = view
    elif modality == "mr":
        if set(view) != {"center_m", "normal", "readout_axis"}:
            raise ValueError("MR view requires only center_m, normal and readout_axis")
        if raw.get("plane") is not None and raw["plane"] != view:
            raise ValueError("Conflicting view and protocol plane")
        raw["plane"] = view
    else:
        raise ValueError("CT scanner geometry belongs in acquisition, not a slice view")


def _declare_phase_duration(raw, duration, name):
    """The declared cine clock of an MR job (``timing.phase_duration_s``): the protocol's phase
    duration is replaced, everything else of the protocol kept but two values that follow the
    clock. A segmented cine history reads ``lines_per_segment`` lines of one phase per beat in
    ``lines * TR``, which must fit the phase: the protocol's lines are kept when they do (0.0399 s
    holds 14 lines of TR 2.8 ms, so the pinned clinical protocol is unchanged) and else reduced to
    the lines that fit. The rhythm's ``fixed_until_s`` (the part of the beat a changed RR leaves
    as it is, the diastasis absorbing the change) keeps its share of the cycle: it is scaled by the
    ratio of the declared to the pinned phase duration (a cycle of 0.598 s keeps 0.412 s of the
    0.55 s of 0.798 s). The deviation is written into the protocol (``declared_timing``, in the
    scanner metadata) with the duration it replaced."""
    if "cine_history" not in raw:
        raise ValueError(f"{name}.timing.phase_duration_s: only a cine-history MR protocol")
    previous = raw["phase_duration_s"]
    lines = raw["cine_history"]["lines_per_segment"]
    fits = int(np.floor(duration / (raw["tr_ms"] * 1e-3) + 1e-9))
    if fits < 1:
        raise ValueError(f"{name}.timing.phase_duration_s: not one TR")
    raw["phase_duration_s"] = duration
    raw["cine_history"] = {**raw["cine_history"], "lines_per_segment": min(lines, fits)}
    declared = {
        "phase_duration_s": duration,
        "lines_per_segment": min(lines, fits),
        "pinned_phase_duration_s": previous,
    }
    if raw.get("rhythm"):
        pinned = raw["rhythm"]["fixed_until_s"]
        scaled = round(pinned * duration / previous, 4)
        raw["rhythm"] = {**raw["rhythm"], "fixed_until_s": scaled}
        declared |= {"fixed_until_s": scaled, "pinned_fixed_until_s": pinned}
    raw["declared_timing"] = declared


def resolve_job(job, components, record, source, window, *, roles, anatomy_model=None):
    kind, name = job["modality"], job["id"]
    component_key = "acquisition" if kind == "ct" else "protocol"
    raw = json.loads(components[job[component_key]]["text"])
    initial = copy.deepcopy(raw)
    timing = job.get("timing", {})
    allowed = {
        "ct": {"start_s", "phase_schedule", "source_padding_s"},
        "mr": {"start_s", "phases", "phase_duration_s"},
        "us": {"start_s", "frames", "volumes", "frame_interval_s"},
    }[kind]
    if timing.keys() - allowed:
        raise ValueError(f"{name}.timing: fields not valid for {kind}")
    for key, value in timing.items():
        if key in ("frames", "phases", "volumes"):
            _positive(value, f"{name}.timing.{key}", integer=True)
            raw[key] = value
        elif key == "frame_interval_s":
            raw[key] = _positive(value, "frame interval")
        elif key == "start_s":
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise ValueError(f"{name}.timing.start_s: expected seconds")
            raw["start_time_s"] = value
        elif key == "phase_duration_s":
            _declare_phase_duration(raw, _positive(value, f"{name}.timing.phase_duration_s"), name)
    if "source_padding_s" in timing:
        job["source_padding_s"] = _positive(timing["source_padding_s"], "source padding")
    _pose(job, raw, record, source, components, roles, anatomy_model)
    if kind != "ct" and "phase_schedule" in timing:
        raise ValueError("Only CT has phase_schedule")
    if kind == "ct" and timing.get("phase_schedule"):
        from cardioforger.imaging.ct.acquisition import CTAcquisition

        if "start_s" in timing:
            raise ValueError("CT timing cannot combine start_s and phase_schedule")
        schedule = _object(timing["phase_schedule"], "schedule", f"{name}.phase_schedule")
        if "centres_s" in schedule:
            if set(schedule) - {"centres_s", "placement"}:
                raise ValueError("Use either explicit centres or a range")
            centres = schedule["centres_s"]
        else:
            _positive(schedule["step_s"], "phase step_s")
            if schedule["end_s"] <= schedule["start_s"]:
                raise ValueError("CT phase schedule requires start_s < end_s")
            centres = ct_phases(schedule["start_s"], schedule["end_s"], schedule["step_s"])
        if not centres:
            raise ValueError("CT phase schedule is empty")
        placement = _object(schedule.get("placement", {"kind": "centred"}), "placement", name)
        if placement.get("kind") not in ("centred", "video-v1"):
            raise ValueError("Unknown CT placement kind")
        duration = CTAcquisition.from_dict(raw).scan_duration_s
        result = []
        for index, centre in enumerate(centres):
            start = centre - duration / 2
            if placement["kind"] == "video-v1":
                start = min(
                    start,
                    placement["acquisition_end_s"]
                    - duration
                    - placement.get("end_guard_s", 0.0005),
                )
                start = round(start, placement.get("round_digits", 6))
            child = copy.deepcopy(job)
            child["id"] = f"{name}-{index:04d}"
            # Each phase is its own acquisition: independent detector noise (seed and seed + 1).
            child["seed"] = job["seed"] + 2 * index
            child["nominal_phase_s"] = centre
            child["timing"] = {"start_s": start}
            if placement.get("source_padding_s", 0):
                child["source_padding_s"] = _positive(placement["source_padding_s"], "padding")
            child["acquisition"] = _store(raw, components)
            result.extend(resolve_job(child, components, record, source, window, roles=roles))
        return result
    if kind == "ct":
        from cardioforger.imaging.ct import effects, gating
        from cardioforger.imaging.ct.acquisition import CTAcquisition

        acquisition = CTAcquisition.from_dict(raw)
        gate = job.get("gating", {})
        if "prospective_phase" in gate:
            if "phase_window" in gate or "r_peaks_s" not in gate:
                raise ValueError("Prospective gating requires R-peaks and excludes phase_window")
            raw["start_time_s"] = gating.prospective_window(
                acquisition, gate["r_peaks_s"], gate["prospective_phase"]
            ).start_s
            acquisition = CTAcquisition.from_dict(raw)
        required = acquisition.times_s
        _coverage(record.times, required, f"{name}.geometry", nearest=True)
        _frame, _weight, index = effects.exposure_frames(
            acquisition, record.times, gating.default_max_gap(record.times)
        )
        used = np.unique(index)
        interval = [
            acquisition.start_time_s - acquisition.exposure.duration_s / 2,
            acquisition.start_time_s
            + acquisition.scan_duration_s
            + acquisition.exposure.duration_s / 2,
        ]
        _coverage(record.times, interval, f"{name}.exposure")
        job["sample_times_s"] = required.tolist()
    elif kind == "mr":
        from cardioforger.imaging.mr.kspace import line_times, map_lines_to_frames
        from cardioforger.imaging.mr.protocol import MRProtocol

        protocol = MRProtocol.from_dict(raw)
        if protocol.plane is None:
            raise ValueError(f"{name}: provide a view or an explicit MR plane")
        start = protocol.start_time_s
        interval = [start, start + protocol.phases * protocol.phase_duration_s]
        selected = np.flatnonzero(
            (record.times >= start - 1e-12) & (record.times <= interval[1] + 1e-12)
        )
        if not len(selected):
            raise ValueError(f"{name}: no source geometry in acquisition")
        index, _gap = map_lines_to_frames(protocol, record.times[selected])
        sample_times = line_times(protocol)
        used = np.unique(np.r_[selected[0], selected[index.reshape(-1)]])
        job["sample_times_s"] = np.asarray(sample_times).tolist()
        if protocol.needs_flow_source:
            if "flow" not in source:
                raise ValueError(f"{name}: MR protocol requires matching spatial flow")
            from cardioforger.imaging.frames import flow_index

            _coverage(
                [t for t, _ in flow_index(source["flow"])],
                record.times[selected],
                f"{name}.flow",
                exact=True,
            )
    else:
        from cardioforger.imaging.us.protocol import USProtocol
        from cardioforger.imaging.us.realism import apply_overrides

        effects = job.get("effects", {})
        if not isinstance(effects, dict):
            raise ValueError("US effects must be a named scalar map")
        protocol = apply_overrides(
            USProtocol.from_dict(raw), [f"{k}={v}" for k, v in effects.items()]
        )
        if effects:
            raw = protocol.to_dict()
        if protocol.probe is None:
            raise ValueError(f"{name}: provide a view or an explicit US probe")
        modes = job.setdefault("modes", [{"kind": "bmode"}])
        seen = set()
        for mode in modes:
            _object(mode, "mode", f"{name}.modes")
            mode_kind = mode.get("kind")
            if mode_kind not in MODES or mode_kind in seen:
                raise ValueError(f"{name}: unsupported or duplicate US mode {mode_kind}")
            if mode.keys() - MODE_FIELDS[mode_kind]:
                raise ValueError(f"{name}: fields invalid for {mode_kind}")
            seen.add(mode_kind)
        if not seen:
            raise ValueError("US modes cannot be empty")
        starts = protocol.start_time_s + protocol.frame_interval_s * np.arange(protocol.frames)
        if protocol.snapshot_clock == "nearest_saved":
            from cardioforger.imaging.us.fast import snapshot_starts

            if seen != {"bmode"}:
                raise ValueError("Saved-state snapshot clock supports B-mode only")
            starts, _requested = snapshot_starts(protocol, record.times, protocol.frames)
        start = float(starts[0])
        sample_times = starts[:, None] + protocol.pulse_repetition_interval_s * np.arange(
            protocol.transmits
        )
        interval = [
            start,
            float(starts[-1]) + protocol.pulse_repetition_interval_s * protocol.transmits,
        ]
        _coverage(record.times, interval, f"{name}.geometry")
        if protocol.motion_sampling == "frame_snapshot":
            _coverage(record.times, sample_times, f"{name}.geometry", nearest=True)
        used = np.flatnonzero(
            (record.times >= start - 1e-12) & (record.times <= interval[1] + 1e-12)
        )
        job["sample_times_s"] = sample_times.tolist()
        first = max(0, int(np.searchsorted(record.times, interval[0], side="right")) - 1)
        last = min(len(record.times) - 1, int(np.searchsorted(record.times, interval[1])))
        used = np.arange(first, last + 1)
        job["load_interval_s"] = [float(record.times[first]), float(record.times[last])]
    _coverage(record.times, interval, f"{name}.geometry")
    if window:
        _coverage([window["start_s"], window["end_s"]], interval, f"{name}.window")
    if record.static.shells:
        fields = [f"shell_{valve}_position_m" for valve in record.static.shells]
        for index in used:
            # Validate exactly the same shell poses without decoding unrelated
            # full-heart position/velocity, electrical and diagnostic arrays.
            frame = next(record.iter_arrays(fields, start=int(index), stop=int(index) + 1))
            for valve, field in zip(record.static.shells, fields, strict=True):
                pose = frame[field]
                if pose is None or not np.isfinite(pose).all():
                    raise ValueError(f"{name}: missing actual {valve} at {frame['time_s']} s")
    job["source_interval_s"] = interval
    job["source_frame_indices"] = used.tolist()
    if raw != initial:
        job[component_key] = _store(raw, components)
    return [job]


def ct_phases(start_s, end_s, step_s):
    """Scan centers every ``step_s`` from ``start_s`` up to (excluding) ``end_s``."""
    return [start_s + step_s * i for i in range(round((end_s - start_s) / step_s))]
