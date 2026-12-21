"""Inspect accepted coarse potential fields and actual shell states, without a solve.

The harmonic field is evaluated analytically at display samples inside physical
cavity cuts. This adapter is distinct from certified resolved-MAC/tracer replay.
Fixed-support shell states receive a rigid display placement, never deformation.
"""

import copy
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import torch

from cardioforger.core.beat_record import BeatRecord, display_arrays, frame_digest
from cardioforger.core.hashing import file_sha256
from cardioforger.diagnostics import anatomy
from cardioforger.diagnostics.inspection_bundle import (
    COARSE_FLOW_SCOPE,
    native_wall_display_arrays,
    prepare_inspection_cache,
)
from cardioforger.flow.coarse_flow import HarmonicBasis
from cardioforger.flow.coarse_flow_geometry import load_coarse_flow_geometry


def inside_segments(points, segments):
    """Even/odd interior of closed planar surface cuts; no velocity modification."""
    points, segments = np.asarray(points), np.asarray(segments)
    if not len(segments):
        return np.zeros(len(points), dtype=bool)
    a, b = segments[:, 0], segments[:, 1]
    y = points[:, None, 1]
    crossing = (a[None, :, 1] > y) != (b[None, :, 1] > y)
    dy = b[:, 1] - a[:, 1]
    hit_x = a[:, 0] + (y - a[:, 1]) * (b[:, 0] - a[:, 0]) / np.where(dy != 0, dy, 1)
    return ((crossing & (points[:, None, 0] < hit_x)).sum(1) % 2).astype(bool)


def coarse_cuts(source, geometry, bases, resolution):
    """Analytic accepted LV/LA velocities on one fixed display lattice per view."""
    from cardioforger.diagnostics.connected_flow_video import projected_direction

    cuts = {}
    points_3d, velocities_3d = [], []
    for name in anatomy.VIEW_NAMES:
        plane = geometry.VIEWS[name]
        lo, hi = np.asarray(geometry.LIMITS[name])
        step = (hi - lo) / resolution
        x = lo[0] + (np.arange(resolution) + 0.5) * step[0]
        y = lo[1] + (np.arange(resolution) + 0.5) * step[1]
        xy = np.stack(np.meshgrid(x, y), -1).reshape(-1, 2)
        world_mm = plane["origin"] + xy[:, :1] * plane["u"] + xy[:, 1:] * plane["v"]
        selected, values = [], []
        for chamber in ("LV", "LA"):
            segments = anatomy.surface_segments(
                source["position"] * 1000, geometry.CAVITIES[chamber], plane
            )
            mask = inside_segments(xy, segments)
            points = torch.as_tensor(world_mm[mask] * 0.001, dtype=torch.float64)
            _, gradient = bases[chamber].evaluate(points)
            coefficient = torch.as_tensor(source[f"fluid_{chamber}_potential_coefficients"])
            velocity = torch.einsum("pmc,m->pc", gradient, coefficient).numpy()
            selected.append(xy[mask])
            values.append(velocity)
            points_3d.append(world_mm[mask][::12])
            velocities_3d.append(velocity[::12])
        samples, velocity = np.concatenate(selected), np.concatenate(values)
        direction, speed, _ = projected_direction(velocity, plane)
        corners = np.array([[-0.5, -0.5], [0.5, -0.5], [0.5, 0.5], [-0.5, 0.5]]) * step
        polygons = samples[:, None] + corners
        cuts[name] = (samples, direction, speed, polygons, np.arange(len(samples)))
    source["coarse_velocity_points_mm"] = np.concatenate(points_3d)
    source["coarse_velocity_m_s"] = np.concatenate(velocities_3d)
    return cuts


def prepare(args, output):
    """Build a portable bundle only after source/shell clocks and identities pass."""
    from cardioforger.diagnostics.connected_flow_video import (
        frame_milliseconds,
        playback_frame_milliseconds,
    )

    began = time.monotonic()
    if args.coarse_grid < 5 or args.coarse_grid > 257:
        raise ValueError("Coarse display grid must be between 5 and 257")
    if any(
        getattr(args, key, None)
        for key in (
            "replay_bundle",
            "fields",
            "tracers",
            "recipe",
            "native_fields",
            "valve_flow_bundle",
            "source",
            "source_metrics",
        )
    ):
        raise ValueError("Choose accepted coarse source or archived/resolved flow inputs")
    if any(
        getattr(args, key, None) is None
        for key in ("anatomy", "coarse_geometry", "coarse_valves", "start_s")
    ):
        raise ValueError(
            "Coarse source needs --anatomy, --coarse-geometry, --coarse-valves and --start-s"
        )
    source_dir = Path(args.coarse_source)
    metrics_path = source_dir / "metrics.json"
    metrics = json.loads(metrics_path.read_text())
    rows = metrics["steps"]
    record = BeatRecord.open(source_dir)
    world_protocol = record.static.world_shell_protocol
    if "aortic" not in record.static.shells or "mitral" not in record.static.shells:
        raise ValueError("The saved beat record carries no AV/MV shell history")
    keys = {round(float(t) * 1e9): i for i, t in enumerate(record.times)}
    expected = [
        r["coarse_flow"].get(
            "accepted_shell_area_m2_av_mv",
            r["coarse_flow"].get(
                "raw_shell_area_m2_av_mv", r["coarse_flow"]["effective_area_m2_av_mv"]
            ),
        )
        for r in rows
    ]
    areas = np.column_stack(
        (record.series("shell_aortic_area_m2"), record.series("shell_mitral_area_m2"))
    )
    try:
        order = [keys[round(r["time_s"] * 1e9)] for r in rows]
    except KeyError as error:
        raise ValueError("Shell and accepted source clocks differ") from error
    if not np.array_equal(areas[order], expected):
        raise ValueError("Saved shell areas differ from accepted shell area history")
    geometry, _ = anatomy.load_from_directory(args.anatomy)
    if (
        len(geometry.CELLS) != metrics["mechanical_tetrahedra"]
        or len(geometry.REFERENCE) != metrics["mechanical_nodes"]
    ):
        raise ValueError("Anatomy topology dimensions differ from accepted source")
    case_metadata = json.loads((Path(args.anatomy) / "case.json").read_text())
    if case_metadata["source_sha256"] != metrics["configuration"]["case"]["source_sha256"]:
        raise ValueError("Anatomy case differs from accepted source configuration")
    flow = load_coarse_flow_geometry(args.coarse_geometry)
    if flow.fingerprint() != metrics["configuration"]["coarse_flow"]["geometry_fingerprint"]:
        raise ValueError("Coarse geometry differs from accepted configuration")
    degree = metrics["configuration"]["coarse_flow"]["options"]["degree"]
    global_faces = flow.source_node_ids[flow.triangles]
    bases = {
        name: HarmonicBasis(
            flow.reference_source_nodes_m[np.unique(global_faces[flow.chamber_ids == i])].mean(0),
            degree=degree,
        )
        for i, name in enumerate(("LV", "LA"))
    }
    clocks = (
        playback_frame_milliseconds(
            args.start_s,
            args.duration_ms,
            args.frame_step_ms,
            args.fps,
            args.playback_speed,
            allow_partial=args.allow_partial_window,
        )
        if args.playback_speed is not None
        else frame_milliseconds(
            args.start_s,
            args.duration_ms,
            args.frame_step_ms,
            allow_partial=args.allow_partial_window,
        )
    )
    end_s = args.start_s + args.duration_ms / 1000
    history = [r for r in rows if args.start_s - 1e-10 <= r["time_s"] <= end_s + 1e-10]
    if (
        history
        and history[0]["time_s"] > args.start_s + 1e-10
        and abs(float(metrics["segment_start_time_s"]) - args.start_s) <= 1e-10
    ):
        initial = record.at_time(args.start_s, tolerance_s=1e-10)
        history.insert(
            0,
            {
                "time_s": initial.time_s,
                "pressure_mmhg_lv_ra_rv_la": initial.pressure_mmhg_lv_ra_rv_la.copy(),
            },
        )
    if (
        not history
        or history[0]["time_s"] > args.start_s + 1e-10
        or history[-1]["time_s"] < end_s - 1e-10
    ):
        raise ValueError("Accepted history does not span the requested complete window")
    source_hashes, cache = {}, []
    accepted = {round(r["time_s"] * 1000): r for r in history}
    for ms in clocks:
        try:
            frame = record.at_time(ms / 1000, tolerance_s=1e-10)
        except ValueError as error:
            raise ValueError(
                "Inspection requires matching accepted shell and heart clocks"
            ) from error
        if frame.shell_aortic_position_m is None or frame.shell_mitral_position_m is None:
            raise ValueError("Inspection requires matching accepted shell and heart clocks")
        source = display_arrays(frame, record.static)
        source = {
            key: value
            for key, value in source.items()
            if key in ("time_s", "position", "pressure_mmhg_lv_ra_rv_la")
            or key.startswith(("fluid_", "valve_"))
        }
        source.update(native_wall_display_arrays(frame, record.static))
        source_hashes[f"beat-us-{round(frame.time_s * 1e6):09d}"] = frame_digest(frame)
        if ms not in accepted or not np.allclose(
            source["pressure_mmhg_lv_ra_rv_la"],
            accepted[ms]["pressure_mmhg_lv_ra_rv_la"],
            rtol=0,
            atol=1e-9,
        ):
            raise ValueError("Saved anatomy and accepted pressure history differ")
        source["shell_time_s"] = np.array(frame.time_s)
        tracer = {"position_m": np.empty((0, 3)), "status": np.empty(0, dtype=np.int32)}
        cache.append((source, tracer, coarse_cuts(source, geometry, bases, args.coarse_grid)))
    record_hashes = {
        path.name: file_sha256(path)
        for role in ("static", "shell")
        for path in record.files()[role]
    }
    descriptor = {
        "configuration": {
            "source": str(source_dir),
            "fps": args.fps,
            "duration_ms": args.duration_ms,
            "allow_partial_window": args.allow_partial_window,
            **({"world_shell_protocol": world_protocol} if world_protocol else {}),
        },
        "source_frames": source_hashes,
        "flow_scope": COARSE_FLOW_SCOPE,
        "renderer_sha256": {"coarse_inspection.py": file_sha256(Path(__file__))},
        "anatomy_sha256": {
            "case.npz": file_sha256(Path(args.anatomy) / "case.npz"),
            "coarse-flow.npz": file_sha256(args.coarse_geometry),
            "anatomy.py": file_sha256(Path(anatomy.__file__)),
            "anatomy_planes.json": file_sha256(anatomy.DEFAULT_PLANES),
            **{
                f"{v}.npz": file_sha256(Path(args.coarse_valves) / f"{v}.npz")
                for v in record.static.shells
                if (Path(args.coarse_valves) / f"{v}.npz").is_file()
            },
        },
        "record_layout": record.layout,
        "record_sha256": record_hashes,
        "archive_sha256": hashlib.sha256(
            json.dumps(record_hashes, sort_keys=True).encode()
        ).hexdigest(),
        "producer_metrics_sha256": file_sha256(metrics_path),
        "inspection_metadata": {
            "preparation": (
                "Exact accepted anatomy/shell samples and analytic coarse harmonic "
                "velocities on masked display cells"
            ),
            "display_caption": (
                "Coupled coarse LV/LA flow · no resolved valve barriers\n"
                + (
                    "Four actual WORLD shells · native physical walls from accepted heart nodes"
                    if world_protocol
                    else "AV/MV lagged shells, rigid display placement · TV reduced diagnostic"
                )
            ),
            "shell_placement": (
                "actual-solved-world-no-registration"
                if world_protocol
                else "rigid-native-annulus-registration-of-fixed-support-shell"
            ),
            "flow_display_grid": args.coarse_grid,
            "anatomy_opacity": 0.25,
            "flow_3d_vectors": True,
            "flow_kind": "coarse_harmonic",
            "shell_sample_policy": "Exact accepted shell and heart clocks; no interpolation",
        },
    }
    manifest = output / "coarse-source.json"
    manifest.write_text(json.dumps(descriptor, indent=2) + "\n")
    return prepare_inspection_cache(
        manifest,
        output,
        descriptor,
        cache,
        np.array([r["time_s"] for r in history]),
        np.array([r["pressure_mmhg_lv_ra_rv_la"] for r in history]),
        anatomy,
        geometry,
        ecg=args.ecg,
        began=began,
    )


def run(args):
    from cardioforger.diagnostics.inspection_video import run as inspect

    began = time.monotonic()
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=False)
    bundle = prepare(args, output)
    if args.prepare_only:
        return {
            "inspection_bundle": str(bundle),
            "encoded": False,
            "prepare_wall_seconds": time.monotonic() - began,
        }
    render = copy.copy(args)
    render.coarse_source = None
    render.replay_bundle = bundle
    render.ecg = None
    render.output = output / "render"
    render.preset = args.preset or "standard-views"
    return inspect(render)
