"""Data loading and numerical summaries for a side-by-side comparison of two beats.

Used by ``scripts/compare_beats.py``. Everything here reads saved run outputs only (the beat
record through ``BeatRecord``, metrics, connected-flow replay fields); nothing is re-simulated.
A run may be split into several resumed segments; later segments replace earlier ones from
their own first saved clock onwards. Missing records stay ``None`` (unknown), never a pass.
"""

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from cardioforger.core.beat_record import BeatRecord

CHAMBERS = ("LV", "RA", "RV", "LA")  # pressure_mmhg_lv_ra_rv_la / circulation volume order
VOLUME_INDICES = (0, 3, 4, 7)  # circulation state indices of the four cavity volumes, ml
FLOW_VALVES = ("AV", "MV", "PV")  # coarse_flow.flow_m3_s order
AREA_VALVES = ("AV", "MV")  # coarse_flow.*_area_m2_av_mv order
LEAFLET_LOAD_VALVES = ("MV", "TV", "AV")  # coarse_flow.leaflet_pressure_pa_mv_tv_av order
MMHG_PA = 133.322387415


def _segment_start(times):
    return min(times) if len(times) else None


def merge_segments(segments):
    """Merge per-segment ``{clock: value}`` dicts; a later segment owns clocks >= its start."""
    merged = {}
    for segment in segments:
        start = _segment_start(list(segment))
        if start is None:
            continue
        merged = {clock: value for clock, value in merged.items() if clock < start}
        merged.update(segment)
    return dict(sorted(merged.items()))


@dataclass
class RunSet:
    """One side of the comparison: one run directory or several resumed segments."""

    label: str
    directories: list
    records: list = field(default_factory=list)  # one BeatRecord per directory
    frames: dict = field(default_factory=dict)  # clock µs -> (BeatRecord, step index)
    rows: dict = field(default_factory=dict)  # clock µs -> metrics step row
    metrics: dict = field(default_factory=dict)  # top-level metrics of the first segment
    ecg: tuple | None = None  # (times_s, names, values mV)
    setup_seconds: list = field(default_factory=list)

    @classmethod
    def load(cls, label, directories, *, valve_directory=None):
        from cardioforger.ecg.leads import LEADS

        directories = [Path(d) for d in directories]
        frames, rows, ecgs = [], [], []
        run = cls(label, directories)
        for directory in directories:
            if not directory.is_dir():
                raise FileNotFoundError(directory)
            record = BeatRecord.open(directory)
            run.records.append(record)
            frames.append({round(float(t) * 1e6): (record, i) for i, t in enumerate(record.times)})
            metrics_path = directory / "metrics.json"
            if metrics_path.is_file():
                metrics = json.loads(metrics_path.read_text())
                if not run.metrics:
                    run.metrics = {k: v for k, v in metrics.items() if k != "steps"}
                if isinstance(metrics.get("setup_seconds"), (int, float)):
                    run.setup_seconds.append(float(metrics["setup_seconds"]))
                rows.append({round(r["time_s"] * 1e6): r for r in metrics.get("steps", [])})
            ecg = record.ecg(verify=False) if record.ecg_manifest is not None else None
            if ecg is not None:
                ecgs.append((ecg["time_s"], list(LEADS), ecg["leads_v"] * 1000))
        run.frames = merge_segments(frames)
        run.rows = merge_segments(rows)
        if ecgs:
            names = ecgs[0][1]
            merged = merge_segments(
                [
                    {round(t * 1e6): v for t, v in zip(times, values, strict=True)}
                    for times, lead_names, values in ecgs
                    if lead_names == names
                ]
            )
            run.ecg = (
                np.array(list(merged)) * 1e-6,
                names,
                np.array(list(merged.values())),
            )
        if len(run.frames) < 2:
            raise ValueError(f"{label}: fewer than two heart frames in {directories}")
        return run

    @property
    def frame_times_s(self):
        return np.array(list(self.frames)) * 1e-6

    def frame_near(self, time_s, tolerance_s=0.6e-3):
        """``BeatFrame`` at the nearest clock, or None beyond ``tolerance_s``."""
        clocks = np.array(list(self.frames))
        index = int(np.argmin(np.abs(clocks - time_s * 1e6)))
        if abs(clocks[index] - time_s * 1e6) > tolerance_s * 1e6:
            return None
        record, step = self.frames[int(clocks[index])]
        return record.frame(step)

    def entries_between(self, start_s, end_s):
        """``(record, step)`` pairs of the saved steps in a window, in clock order."""
        return [
            entry
            for clock, entry in self.frames.items()
            if start_s - 1e-7 <= clock * 1e-6 <= end_s + 1e-7
        ]

    def rows_between(self, start_s, end_s):
        return [r for c, r in self.rows.items() if start_s * 1e6 - 1 <= c <= end_s * 1e6 + 1]


def frame_series(entries, keys):
    """Stack small arrays of saved steps ``[(record, step)]``: {key: (n, ...) array} + ``time_s``.

    A key the record does not hold stays ``None`` (unknown), never zero-filled.
    """
    out = {key: [] for key in ("time_s", *keys)}
    for record, step in entries:
        frame = record.frame(step)
        out["time_s"].append(frame.time_s)
        for key in keys:
            value = getattr(frame, key, None)
            out[key].append(None if value is None else np.array(value))
    result = {"time_s": np.array(out["time_s"])}
    for key in keys:
        values = out[key]
        result[key] = None if any(v is None for v in values) else np.array(values)
    return result


def nested(row, dotted):
    value = row
    for part in dotted.split("."):
        if not isinstance(value, dict) or part not in value:
            return None
        value = value[part]
    return value


def row_series(rows, dotted, width=None):
    """Time series of a (possibly vector) metrics field; NaN where a row lacks it."""
    values = []
    for row in rows:
        value = nested(row, dotted)
        if value is None:
            values.append(np.full(width or 1, np.nan))
        else:
            values.append(np.atleast_1d(np.asarray(value, dtype=float)))
    if not values:
        return np.empty((0, width or 1))
    width = width or max(len(v) for v in values)
    return np.array([v if len(v) == width else np.full(width, np.nan) for v in values])


def valve_events(times_s, area_m2, *, floor_m2=None, fraction=0.05):
    """Opening, peak and closure clocks of one orifice-area history in the window.

    Open means area above ``max(2 * floor, fraction * peak)``. Opening is the first rise
    through that threshold (or the window start when already open), closure the first fall
    after the peak (``None`` when still open at the window end). ``None`` everywhere when
    the area never exceeds the threshold.
    """
    times_s, area = np.asarray(times_s, float), np.asarray(area_m2, float)
    good = np.isfinite(area)
    times_s, area = times_s[good], area[good]
    if not len(area):
        return {"opening_s": None, "peak_s": None, "closure_s": None, "peak_area_m2": None}
    floor = float(np.min(area)) if floor_m2 is None else float(floor_m2)
    peak = int(np.argmax(area))
    threshold = max(2 * floor, fraction * float(area[peak]))
    if area[peak] <= threshold:
        return {
            "opening_s": None,
            "peak_s": None,
            "closure_s": None,
            "peak_area_m2": float(area[peak]),
            "threshold_m2": threshold,
        }
    above = area > threshold
    rises = np.flatnonzero(above[1:] & ~above[:-1]) + 1
    before = rises[rises <= peak]
    opening = times_s[before[-1]] if len(before) else (times_s[0] if above[0] else None)
    falls = np.flatnonzero(~above[1:] & above[:-1]) + 1
    after = falls[falls > peak]
    closure = times_s[after[0]] if len(after) else None
    return {
        "opening_s": None if opening is None else float(opening),
        "peak_s": float(times_s[peak]),
        "closure_s": None if closure is None else float(closure),
        "peak_area_m2": float(area[peak]),
        "threshold_m2": threshold,
    }


def signed_volumes_ml(times_s, flow_m3_s):
    """Forward and reverse volumes (ml) of one flow history by the trapezoid rule."""
    times_s, flow = np.asarray(times_s, float), np.asarray(flow_m3_s, float)
    good = np.isfinite(flow)
    times_s, flow = times_s[good], flow[good]
    if len(flow) < 2:
        return None, None
    dt = np.diff(times_s)
    forward = np.clip(flow, 0, None)
    reverse = np.clip(-flow, 0, None)
    trapezoid = lambda f: float(np.sum(0.5 * (f[1:] + f[:-1]) * dt) * 1e6)  # noqa: E731
    return trapezoid(forward), trapezoid(reverse)


def tension_onset_ms(times_s, tension_pa, *, fraction=0.1, floor_pa=1e3):
    """Per-element mechanical activation proxy: first clock (ms from the first frame) at which
    active tension exceeds ``fraction`` of its window maximum; NaN when the maximum stays
    below ``floor_pa`` or the element is already above threshold in the first frame."""
    tension = np.asarray(tension_pa, float)
    times_ms = (np.asarray(times_s, float) - float(times_s[0])) * 1e3
    peak = tension.max(axis=0)
    threshold = fraction * peak
    above = tension > threshold[None]
    first = np.argmax(above, axis=0)
    onset = times_ms[first].astype(float)
    onset[(peak < floor_pa) | ~above.any(axis=0) | above[0]] = np.nan
    return onset


def lead_agreement(time_a, values_a, time_b, values_b, names, start_s, end_s, step_s=1e-3):
    """Per-lead Pearson correlation and max |A-B| (mV) on a common window clock grid."""
    grid = np.arange(0.0, end_s - start_s + 1e-12, step_s)
    out = {}
    for j, name in enumerate(names):
        a = np.interp(grid, time_a, values_a[:, j], left=np.nan, right=np.nan)
        b = np.interp(grid, time_b, values_b[:, j], left=np.nan, right=np.nan)
        good = np.isfinite(a) & np.isfinite(b)
        if good.sum() < 3:
            out[name] = {"correlation": None, "max_abs_difference_mV": None}
            continue
        a, b = a[good], b[good]
        denominator = np.std(a) * np.std(b)
        correlation = (
            float(np.mean((a - a.mean()) * (b - b.mean())) / denominator)
            if denominator > 0
            else None
        )
        out[name] = {
            "correlation": correlation,
            "max_abs_difference_mV": float(np.max(np.abs(a - b))),
        }
    return out


def plane_points(plane, xy_mm):
    """World metres of display samples (mm in-plane coordinates) on an anatomy plane (mm)."""
    xy = np.asarray(xy_mm, float)
    return (plane["origin"] + xy[..., :1] * plane["u"] + xy[..., 1:] * plane["v"]) * 1e-3


def display_grid(center_xy_mm, half_mm, step_mm):
    """Regular sample lattice (rows = increasing v, columns = increasing u) in plane mm."""
    x = center_xy_mm[0] + np.arange(-half_mm, half_mm + 1e-9, step_mm)
    y = center_xy_mm[1] + np.arange(-half_mm, half_mm + 1e-9, step_mm)
    gx, gy = np.meshgrid(x, y)
    return x, y, np.stack((gx, gy), -1)


def in_plane_vorticity(u_grid, v_grid, step_mm):
    """Plane-normal vorticity (1/s) of in-plane components on a regular grid (NaN outside)."""
    step = step_mm * 1e-3
    dv_du = np.gradient(v_grid, step, axis=1)
    du_dv = np.gradient(u_grid, step, axis=0)
    return dv_du - du_dv


class CoarseFlowSampler:
    """Analytic coarse harmonic LV/LA velocity of saved potential coefficients, masked to the
    cavity cut of the same frame (as ``coarse_inspection.coarse_cuts``)."""

    def __init__(self, coarse_geometry_path, degree, cavities, *, geometry=None):
        import torch

        from cardioforger.flow.coarse_flow import HarmonicBasis
        from cardioforger.flow.coarse_flow_geometry import load_coarse_flow_geometry

        flow = load_coarse_flow_geometry(coarse_geometry_path) if geometry is None else geometry
        faces = flow.source_node_ids[flow.triangles]
        self.torch = torch
        self.bases = {
            name: HarmonicBasis(
                flow.reference_source_nodes_m[np.unique(faces[flow.chamber_ids == i])].mean(0),
                degree=degree,
            )
            for i, name in enumerate(("LV", "LA"))
        }
        self.cavities = cavities

    def sample(self, frame, plane, xy_mm):
        """Velocity (…, 3) m/s on the samples of a ``BeatFrame``; NaN outside the LV/LA cut."""
        from cardioforger.diagnostics import anatomy
        from cardioforger.diagnostics.coarse_inspection import inside_segments

        flat = xy_mm.reshape(-1, 2)
        velocity = np.full((len(flat), 3), np.nan)
        world = plane_points(plane, flat)
        for chamber in ("LV", "LA"):
            coefficient = getattr(frame, f"fluid_{chamber}_potential_coefficients")
            if coefficient is None:
                return None
            segments = anatomy.surface_segments(
                frame.position * 1000, self.cavities[chamber], plane
            )
            mask = inside_segments(flat, segments)
            if not mask.any():
                continue
            points = self.torch.as_tensor(world[mask], dtype=self.torch.float64)
            _, gradient = self.bases[chamber].evaluate(points)
            coefficient = self.torch.as_tensor(coefficient)
            velocity[mask] = self.torch.einsum("pmc,m->pc", gradient, coefficient).numpy()
        return velocity.reshape(*xy_mm.shape[:-1], 3)


class ReplayFlow:
    """Connected-flow replay output (``flow-LH-*.npz`` / ``flow-FH-*.npz`` MAC fields)."""

    def __init__(self, directory):
        self.directory = Path(directory)
        from cardioforger.flow.replay_fields import field_paths

        self.files = field_paths(self.directory, groups=("LH", "FH"))

    def __bool__(self):
        return bool(self.files)

    def path_near(self, time_s, tolerance_ms=1):
        if not self.files:
            return None
        clocks = np.array(list(self.files))
        index = int(np.argmin(np.abs(clocks - time_s * 1e3)))
        return (
            self.files[int(clocks[index])]
            if abs(clocks[index] - time_s * 1e3) <= (tolerance_ms + 1e-6)
            else None
        )

    @staticmethod
    def load(path):
        """Cell-centered velocity (opposite MAC faces averaged), validity mask and leaflets."""
        from cardioforger.flow.replay_fields import open_flow_file

        with open_flow_file(path) as data:
            if str(data["velocity_layout"]) != "mac-lower-faces":
                raise ValueError("Replay sampling expects MAC lower-face velocities")
            velocity = data["velocity_m_s"].astype(float)
            field = {
                "mask": data["fluid_mask"].copy(),
                "origin": data["origin_m"].astype(float),
                "spacing": float(data["spacing_m"]),
                "time_s": float(data["time_s"]),
                "leaflets": {
                    name: (
                        data[f"leaflet_{name}_position_m"].copy(),
                        data[f"leaflet_{name}_triangles"].copy(),
                        data[f"leaflet_{name}_triangle_thickness_m"].astype(float)
                        if f"leaflet_{name}_triangle_thickness_m" in data.files
                        else None,
                    )
                    for name in ("AV", "MV", "TV", "PV")
                    if f"leaflet_{name}_position_m" in data.files
                },
            }
        centred = velocity.copy()
        valid = field["mask"].copy()
        for c in range(3):
            centred[c] = 0.5 * (velocity[c] + np.roll(velocity[c], -1, axis=c))
            edge = [slice(None)] * 3
            edge[c] = -1
            valid[tuple(edge)] = False
        field["velocity"], field["valid"] = centred, valid
        return field

    @staticmethod
    def sample_field(field, plane, xy_mm):
        """Nearest fluid-cell velocity on display samples; NaN outside fluid."""
        flat = xy_mm.reshape(-1, 2)
        index = np.rint((plane_points(plane, flat) - field["origin"]) / field["spacing"]).astype(
            int
        )
        inside = np.all((index >= 0) & (index < np.array(field["valid"].shape)), axis=1)
        out = np.full((len(flat), 3), np.nan)
        ids = index[inside]
        keep = field["valid"][ids[:, 0], ids[:, 1], ids[:, 2]]
        rows = np.flatnonzero(inside)[keep]
        ids = ids[keep]
        out[rows] = field["velocity"][:, ids[:, 0], ids[:, 1], ids[:, 2]].T
        return out.reshape(*xy_mm.shape[:-1], 3)

    @staticmethod
    def sample(path, plane, xy_mm):
        """Nearest fluid-cell velocity (averaged opposing MAC faces); NaN outside fluid."""
        field = ReplayFlow.load(path)
        return ReplayFlow.sample_field(field, plane, xy_mm), field["time_s"], field["spacing"]


def wall_time_summary(rows, start_s, end_s):
    """Recorded solver wall time in the window: total s, s per simulated ms, retries."""
    window = [r for r in rows if start_s - 1e-9 <= r["time_s"] <= end_s + 1e-9]
    walls = [r.get("wall_seconds") for r in window]
    retries = [r.get("solver_retry_count") for r in window]
    if not window:
        return {"steps": 0, "wall_s": None, "s_per_ms": None, "retries": None}
    span_ms = (window[-1]["time_s"] - window[0]["time_s"]) * 1e3 + (
        window[0].get("mechanical_dt_seconds") or 0
    ) * 1e3
    wall = sum(walls) if all(isinstance(w, (int, float)) for w in walls) else None
    return {
        "steps": len(window),
        "wall_s": wall,
        "s_per_ms": wall / span_ms if wall is not None and span_ms > 0 else None,
        "retries": sum(retries) if all(isinstance(r, int) for r in retries) else None,
    }


def gate_summary(rows):
    """Numeric checks recorded per step (reduced passive valves, coarse flow, mechanics)."""
    if not rows:
        return {}
    out = {}
    for valve in ("mitral", "tricuspid", "aortic"):
        prefix = f"passive_valves.{valve}."
        crossings = [nested(r, prefix + "chord_crossing_count") for r in rows]
        boundary = [nested(r, prefix + "projected_boundary_intersections") for r in rows]
        injective = [nested(r, prefix + "self_injective") for r in rows]
        if all(v is None for v in crossings + boundary + injective):
            continue
        out[f"{valve}_reduced_chord_crossings"] = int(sum(v or 0 for v in crossings))
        out[f"{valve}_reduced_boundary_intersections"] = int(sum(v or 0 for v in boundary))
        out[f"{valve}_reduced_non_injective_steps"] = int(sum(v is False for v in injective))
    jacobian = [r.get("minimum_jacobian") for r in rows]
    if all(isinstance(v, (int, float)) for v in jacobian):
        out["minimum_jacobian"] = float(min(jacobian))
    mismatch = [r.get("volume_mismatch_ml") for r in rows]
    if all(isinstance(v, (int, float)) for v in mismatch):
        out["max_abs_volume_mismatch_ml"] = float(max(abs(v) for v in mismatch))
    blood = [nested(r, "coarse_flow.total_blood_volume_ml") for r in rows]
    if all(isinstance(v, (int, float)) for v in blood):
        out["blood_volume_drift_ml"] = float(blood[-1] - blood[0])
    return out


# ----------------------------------------------------------------------------- imaging (§6.6)

IMAGING_PANELS = (
    ("ct", "CT short-axis stack", "ct-short-axis-stack.png"),
    ("mr", "MR cine, four-chamber", "mr-cine-4ch.png"),
    ("us", "Ultrasound, apical four-chamber", "us-apical-4ch.png"),
)


def _gray(values, low, high):
    scaled = np.clip((np.asarray(values, float) - low) / max(high - low, 1e-12), 0, 1)
    return np.repeat((scaled * 255).astype(np.uint8)[..., None], 3, axis=-1)


def _tile(images, columns):
    rows = -(-len(images) // columns)
    h, w = images[0].shape[:2]
    out = np.zeros((rows * h + (rows - 1) * 4, columns * w + (columns - 1) * 4, 3), np.uint8)
    for i, image in enumerate(images):
        r, c = divmod(i, columns)
        out[r * (h + 4) : r * (h + 4) + h, c * (w + 4) : c * (w + 4) + w] = image
    return out


def load_imaging(directory):
    """Read a render directory into display frames per modality.

    Returns ``{key: {"title", "frames": [uint8 RGB], "times_s": array | None,
    "static": Path | None, "caption"}}`` for every modality found; frames come from the
    ``*-render/*.npz`` arrays (times from their saved clocks) and fall back to the top-level
    PNG as a static image. A missing directory returns ``None``.
    """
    if directory is None or not Path(directory).is_dir():
        return None
    directory = Path(directory)
    out = {}
    for key, title, png in IMAGING_PANELS:
        entry = {"title": title, "frames": [], "times_s": None, "static": None, "caption": ""}
        try:
            if key == "ct" and (directory / "ct-render/short-axis-stack.npz").is_file():
                with np.load(directory / "ct-render/short-axis-stack.npz") as saved:
                    hu, fractions = saved["hu"], saved["fractions"]
                    stamp = float(saved["frame_time_s"])
                window = [150.0, 700.0]
                meta = directory / "ct-render/short-axis-stack.json"
                if meta.is_file():
                    window = json.loads(meta.read_text()).get("window_hu", window)
                level, width = window
                slices = [_gray(s, level - width / 2, level + width / 2)[::2, ::2] for s in hu]
                entry["frames"] = [_tile(slices, 4)]
                entry["times_s"] = None
                entry["caption"] = (
                    f"{len(hu)} slices base→apex (fractions {fractions.min():.2f}-"
                    f"{fractions.max():.2f}), window level/width {level:g}/{width:g} HU, "
                    f"one reconstruction centred {stamp:.3f} s"
                )
                entry["stamp_s"] = stamp
            elif key == "mr" and (directory / "mr-render/cine.npz").is_file():
                with np.load(directory / "mr-render/cine.npz") as saved:
                    magnitude, times = saved["magnitude"], saved["phase_times_s"]
                top = float(np.percentile(magnitude, 99.5))
                entry["frames"] = [_gray(m, 0, top) for m in magnitude]
                entry["times_s"] = np.asarray(times, float)
                entry["caption"] = f"{len(times)} cine phases (segmented acquisition clocks)"
            elif key == "us" and (directory / "us-render/bmode.npz").is_file():
                with np.load(directory / "us-render/bmode.npz") as saved:
                    frames, times = saved["frames"], saved["frame_times_s"]
                entry["frames"] = [_gray(f, 0, 1) for f in frames]
                entry["times_s"] = np.asarray(times, float)
                entry["caption"] = f"{len(times)} B-mode frames"
        except (KeyError, ValueError, OSError) as error:
            entry["frames"], entry["caption"] = [], f"unreadable render arrays: {error}"
        if not entry["frames"] and (directory / png).is_file():
            entry["static"] = directory / png
            entry["caption"] = entry["caption"] or "static render (no frame arrays found)"
        if entry["frames"] or entry["static"] is not None:
            out[key] = entry
    return out


# ----------------------------------------------------------------------------- EP activation

ACTIVATION_NAMES = ("activation-times.pt",)


def find_activation_export(directories):
    """``activation-times.pt`` (``ecg-trace --activation-threshold-v``) in a run directory,
    its ``trace``/``ecg-trace`` subdirectory or beside it; the last segment wins."""
    found = None
    for directory in directories:
        directory = Path(directory)
        for candidate in (
            directory / "activation-times.pt",
            directory / "trace" / "activation-times.pt",
            directory / "ecg-trace" / "activation-times.pt",
            directory.parent / "activation-times.pt",
        ):
            if candidate.is_file():
                found = candidate
                break
    return found


def load_activation_export(path):
    """(activation times s with NaN for never/already-active nodes, EP points mm, metadata)."""
    import torch

    saved = torch.load(path, map_location="cpu", weights_only=True)
    times = saved["activation_time_s"].double().numpy().copy()
    times[~np.isfinite(times)] = np.nan
    points = np.asarray(saved["points_mm"], dtype=float)
    if points.shape != (len(times), 3):
        raise ValueError(f"Activation export points do not match its node count: {path}")
    return (
        times,
        points,
        {
            "threshold_v": float(saved.get("threshold_v", np.nan)),
            "start_time_s": float(saved.get("start_time_s", np.nan)),
            "path": str(path),
        },
    )


def activation_difference(a_ms, b_ms, mask=None):
    """|A-B| statistics over entries active in both, plus the one-sided count."""
    a_ms, b_ms = np.asarray(a_ms, float), np.asarray(b_ms, float)
    mask = np.ones(len(a_ms), bool) if mask is None else np.asarray(mask, bool)
    both = np.isfinite(a_ms) & np.isfinite(b_ms) & mask
    diff = np.abs(a_ms - b_ms)[both]
    return {
        "elements_compared": len(diff),
        "max_abs_ms": float(diff.max()) if len(diff) else None,
        "p99_abs_ms": float(np.percentile(diff, 99)) if len(diff) else None,
        "mean_abs_ms": float(diff.mean()) if len(diff) else None,
        "onset_only_one_side": int(((np.isfinite(a_ms) ^ np.isfinite(b_ms)) & mask).sum()),
    }
