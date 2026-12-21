"""Identity-checked implicit interval fluxes for prescribed native left-heart replay."""

import hashlib
import json
from dataclasses import replace
from pathlib import Path

import numpy as np


def array_hash(value):
    return hashlib.sha256(np.ascontiguousarray(value).tobytes()).hexdigest()


def validate_flux_policy(replay):
    mode = getattr(replay, "flow_mode", "interpolated")
    if mode not in ("interpolated", "interval-endpoint"):
        raise ValueError("Unknown connected replay source-flow policy")
    if mode == "interval-endpoint":
        proof = replay.provenance.get("interval_endpoint_flux", {})
        if (
            replay.motion_mode != "linear"
            or not proof.get("source_geometry_fingerprint")
            or proof.get("source_geometry_fingerprint")
            != replay.provenance.get("source_geometry_fingerprint")
            or proof.get("identity") != "accepted-coarse-flow-intervals-v1"
            or proof.get("source_times_sha256") != array_hash(replay.times_s)
            or proof.get("source_flows_sha256") != array_hash(replay.hydraulic_flows_m3_s)
        ):
            raise ValueError(
                "Interval-endpoint flux needs linear motion and verified accepted-step identity"
            )


def accepted_interval_proof(replay, metrics_path, *, tolerance_s=1e-9):
    """Verify contiguous accepted steps, exact exported flows and source geometry."""
    path = Path(metrics_path)
    if not path.is_file():
        raise ValueError(
            "Interval-endpoint flux requires source metrics.json with every accepted step"
        )
    raw = path.read_bytes()
    metrics = json.loads(raw)
    configuration = metrics.get("configuration", {}).get("coarse_flow", {})
    if configuration.get(
        "model"
    ) != "boundary-harmonic-potential-two-way-valves-v1" or configuration.get(
        "geometry_fingerprint"
    ) != replay.provenance.get("source_geometry_fingerprint"):
        raise ValueError("Accepted flow timeline and replay source geometry identity differ")
    steps = metrics.get("steps", [])
    if not steps:
        raise ValueError("Accepted source flow timeline is missing")
    times, flows, previous = [], [], None
    for step in steps:
        try:
            time = float(step["time_s"])
            dt = float(step["mechanical_dt_seconds"])
            flow = np.asarray(step["coarse_flow"]["flow_m3_s"], dtype=np.float64)
        except (KeyError, TypeError, ValueError) as error:
            raise ValueError(
                "Accepted timeline requires time, native dt and all three coarse flows"
            ) from error
        if (
            not np.isfinite(time)
            or not np.isfinite(dt)
            or dt <= 0
            or flow.shape != (3,)
            or not np.isfinite(flow).all()
        ):
            raise ValueError("Accepted source timeline must contain finite native steps/flows")
        start = time - dt
        if previous is None:
            times.append(start)
        elif time <= previous or abs(start - previous) > tolerance_s:
            raise ValueError("Accepted source timeline has a gap or repeated endpoint")
        times.append(time)
        flows.append(flow)
        previous = time
    native = np.asarray(times, dtype=np.float64)
    if (
        "segment_start_time_s" in metrics
        and abs(float(metrics["segment_start_time_s"]) - native[0]) > tolerance_s
    ):
        raise ValueError("Accepted source segment start differs from its first native interval")
    source = np.asarray(replay.times_s)
    selected = np.flatnonzero(
        (native >= source[0] - tolerance_s) & (native <= source[-1] + tolerance_s)
    )
    expected = native[selected]
    if len(expected) != len(source) or not np.allclose(expected, source, rtol=0, atol=tolerance_s):
        raise ValueError(
            "Interval-endpoint flux rejects skipped source frames; export every accepted step"
        )
    for frame, endpoint in enumerate(selected):
        if endpoint > 0 and not np.array_equal(
            replay.hydraulic_flows_m3_s[frame], flows[endpoint - 1]
        ):
            raise ValueError("Exported source flow differs from the accepted interval endpoint")
    return {
        "identity": "accepted-coarse-flow-intervals-v1",
        "source_metrics_sha256": hashlib.sha256(raw).hexdigest(),
        "source_geometry_fingerprint": configuration["geometry_fingerprint"],
        "source_times_sha256": array_hash(replay.times_s),
        "source_flows_sha256": array_hash(replay.hydraulic_flows_m3_s),
        "native_intervals": len(source) - 1,
        "clock_tolerance_s": tolerance_s,
        "contract": "q_(n+1) held per native interval; final endpoint uses last interval",
        "point_ownership": "Initialization uses the right interval at internal native knots",
        "endpoint_stage_ownership": (
            "Completed interval for endpoint forcing/audit; advances split at native knots"
        ),
        "scope": "Coarse left-heart accepted intervals; no guessed sparse average or new flow law",
    }


def select_source_flow(replay, mode, source_directory):
    if mode == "interpolated":
        if getattr(replay, "flow_mode", "interpolated") != mode:
            raise ValueError(
                "Changing prepared source-flow policy requires explicit re-preparation"
            )
        return replay
    if mode != "interval-endpoint":
        raise ValueError("Unknown connected replay source-flow policy")
    if replay.motion_mode != "linear":
        raise ValueError("Interval-endpoint source flow requires --source-motion linear")
    proof = accepted_interval_proof(replay, Path(source_directory) / "metrics.json")
    return replace(
        replay,
        flow_mode=mode,
        provenance={
            **replay.provenance,
            "interval_endpoint_flux": proof,
            "hydraulic_flows": (
                "Accepted q_(n+1) held per native interval; MV remains unconstrained; "
                "external global closure remains explicit"
            ),
        },
    )


class _IntervalLeafletHistory:
    def __init__(self, history, interval_s):
        self.history, self.interval_s = history, interval_s

    def __getattr__(self, name):
        return getattr(self.history, name)

    def sample(self, stamp):
        return self.history.sample(stamp, interval_s=self.interval_s)


def boundary_for_native_interval(boundary, index):
    """Pure interval view: endpoint positions unchanged, rates/flux use this bracket."""
    from functools import partial

    from cardioforger.flow.combined_heart_boundary import CombinedHeartBoundary
    from cardioforger.flow.connected_flow_boundary import ConnectedDeviceBoundary
    from cardioforger.flow.leaflet_flow_boundary import LeafletFlowBoundary

    stage = object.__new__(type(boundary))
    stage.__dict__.update(boundary.__dict__)
    # The graphed wall and leaflet samples select the right-sided source interval themselves;
    # a view forces this bracket, so it samples eagerly through the overridden poses/histories.
    if isinstance(boundary, LeafletFlowBoundary):
        stage.boundary = boundary_for_native_interval(boundary.boundary, index)
        interval = tuple(map(float, boundary.times[index : index + 2]))
        stage.histories = {
            name: _IntervalLeafletHistory(history, interval)
            for name, history in boundary.histories.items()
        }
        stage.leaflet_graph = False
    elif isinstance(boundary, CombinedHeartBoundary):
        stage.left = boundary_for_native_interval(boundary.left, index)
        stage.right = (
            None if boundary.right is None else boundary_for_native_interval(boundary.right, index)
        )
    elif isinstance(boundary, ConnectedDeviceBoundary):
        if getattr(boundary.replay, "flow_mode", "interpolated") != "interval-endpoint":
            raise ValueError("Native interval views require the interval-endpoint flux policy")
        stage.source_pose = partial(boundary.source_pose, interval_index=index)
        stage.sample_graph = False
    else:
        raise TypeError("Unsupported native interval boundary adapter")
    return stage


def native_interval_plan(times_s, start, end):
    """Split an advance at native knots, without moving clocks or sample positions."""
    times = np.asarray(times_s, dtype=np.float64)
    if (
        times.ndim != 1
        or len(times) < 2
        or not np.isfinite(times).all()
        or np.any(np.diff(times) <= 0)
    ):
        raise ValueError("Native advance requires finite increasing source clocks")
    rounding = 16 * np.finfo(np.float64).eps * max(1.0, float(abs(times).max()))
    if (
        not np.isfinite(start)
        or not np.isfinite(end)
        or end <= start
        or start < times[0] - rounding
        or end > times[-1] + rounding
    ):
        raise ValueError("Native advance must remain inside accepted source history")
    nearest = int(abs(times - start).argmin())
    index = (
        nearest
        if abs(times[nearest] - start) <= rounding
        else int(np.searchsorted(times, start, side="right")) - 1
    )
    index = min(index, len(times) - 2)
    plan = []
    while index < len(times) - 1:
        endpoint = min(float(times[index + 1]), end)
        plan.append((index, endpoint))
        if endpoint >= end - rounding:
            break
        index += 1
    return plan


def advance_native_intervals(solver, dt_s, times_s, stage_factory, *, max_substeps=10000):
    """Endpoint-forced native stages, with one requested-advance rollback/budget."""
    fields = (
        "velocity",
        "pressure_pa",
        "time_s",
        "step_count",
        "last_boundary_solve",
        "_boundary_previous",
    )
    original = tuple(getattr(solver, key) for key in fields)
    total, stages, last_stage = 0, [], None
    try:
        plan = native_interval_plan(times_s, solver.time_s, solver.time_s + dt_s)
        for index, endpoint in plan:
            last_stage = stage_factory(index)
            metrics = solver.advance(
                endpoint - solver.time_s,
                boundary=last_stage.sample,
                max_substeps=max_substeps - total,
            )
            total += metrics["substeps"]
            stages.append(
                {"source_interval_s": [float(times_s[index]), float(times_s[index + 1])], **metrics}
            )
    except (Exception, KeyboardInterrupt):
        for key, value in zip(fields, original, strict=True):
            setattr(solver, key, value)
        raise
    result = dict(stages[-1])
    result["substeps"] = total
    result["maximum_advective_courant"] = max(s["maximum_advective_courant"] for s in stages)
    result["native_interval_stages"] = stages
    summaries = [s["substep_boundary_summary"] for s in stages]
    sums = {
        "boundary_substeps",
        "previous_guess_used_substeps",
        "previous_guess_zero_restarts",
        "reliable_residual_restarts",
        "regularized_nonconverged_substeps",
        "true_regularized_nonconverged_substeps",
        "breakdown_substeps",
        "iterations_total",
        "cfl_rejections",
    }
    combined = {}
    for key in set().union(*(s.keys() for s in summaries)):
        values = [s[key] for s in summaries if s.get(key) is not None]
        if not values:
            combined[key] = None
        elif key == "timestep_mean_s":
            combined[key] = dt_s / total
        elif key in sums:
            combined[key] = sum(values)
        elif isinstance(values[0], bool):
            combined[key] = all(values)
        elif "_min" in key:
            combined[key] = min(values)
        else:
            combined[key] = max(values)
    result["substep_boundary_summary"] = combined
    return result, last_stage
