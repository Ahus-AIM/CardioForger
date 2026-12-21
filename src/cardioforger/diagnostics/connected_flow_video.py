"""Saved anatomy, computed connected flow and passive tracers prepared for display.

Preparation never synthesizes a velocity field or interpolates anatomy: native MAC
CBS4/3 velocity cuts and a separately completed bounded tracer pass are archived as a
render bundle. Movies, PNGs and the browser view are rendered only by the PyVista
inspection pipeline (``inspection_video``); this module has no drawing code.
"""

import hashlib
import json
import math
import time
from pathlib import Path

import numpy as np

from cardioforger.core.artifacts import recorded_path
from cardioforger.core.beat_record import (
    BeatRecord,
    display_arrays,
    frame_key,
    producer_step_digest,
    run_ecg,
)
from cardioforger.core.hashing import file_sha256
from cardioforger.diagnostics.anatomy import load_anatomy_helper
from cardioforger.flow.flow_tracers import TracerStatus
from cardioforger.flow.vortical_tracer_replay import read_field


def add_arguments(parser):
    from cardioforger.diagnostics.inspection_video import (
        add_arguments as inspection_args,
    )

    inspection_args(parser)
    for flag in ("source", "fields", "tracers", "anatomy", "output", "settings", "source-metrics"):
        parser.add_argument("--" + flag, type=Path, required=flag == "output")
    parser.add_argument("--start-s", type=float)
    parser.add_argument(
        "--coarse-source",
        type=Path,
        help="Completed heart run: inspect saved coupled LV/LA potential flow and shells",
    )
    parser.add_argument("--coarse-geometry", type=Path, help="Matching prepared coarse-flow.npz")
    parser.add_argument(
        "--coarse-valves", type=Path, help="Matching prepared valve geometry directory"
    )
    parser.add_argument(
        "--coarse-grid", type=int, default=61, help="Coarse-field display samples per plane axis"
    )
    parser.add_argument("--duration-ms", type=int, default=800)
    parser.add_argument(
        "--allow-partial-window",
        action="store_true",
        help="Explicitly render a partial saved-motion interval; no complete-cycle claim",
    )
    parser.add_argument("--frame-step-ms", type=int, default=40)
    parser.add_argument("--fps", type=float, default=10)
    parser.add_argument(
        "--native-fields",
        type=Path,
        help="Rebuild actual native voxel cuts from saved fields for a replay bundle",
    )
    parser.add_argument("--flow-colors", choices=("direction", "speed"), default="direction")
    parser.add_argument(
        "--valve-overlay",
        action="store_true",
        help="Draw leaflets as a white shell cut with a dark rim and a translucent 1.5 mm band "
        "(recipe valve_overlay); default output is unchanged",
    )
    parser.add_argument(
        "--interpolate-flow",
        action="store_true",
        help="Display only: sample velocity at small plane pixels by fluid-masked trilinear "
        "interpolation in space and, between two saved clocks, linearly in time (no tracers); "
        "default is the piecewise-constant 1.5 mm voxel display",
    )
    parser.add_argument(
        "--interpolation-pixel-mm",
        type=float,
        default=0.5,
        help="Pixel size of the --interpolate-flow display (default 0.5 mm)",
    )
    parser.add_argument(
        "--restyle-bundle",
        action="store_true",
        help="Restyle verified cached inputs, retaining the old recipe and linking its data",
    )
    parser.add_argument(
        "--playback-speed",
        type=float,
        help="Simulation seconds per playback second; nearest saved frames, no interpolation",
    )
    parser.add_argument(
        "--save-render-bundle",
        action="store_true",
        help="Archive compact lossless display inputs for RAM-independent replay",
    )
    parser.add_argument(
        "--prepare-only",
        action="store_true",
        help="Validate inputs and save a render bundle without encoding",
    )
    parser.add_argument(
        "--replay-bundle",
        type=Path,
        help="Re-encode a verified render-bundle.json using its saved configuration",
    )


def field_file_name(producer, ms):
    """Native field file of a connected-flow producer: ``flow-FH-*`` for a two-sided (full-heart)
    run, ``flow-LH-*`` for the left heart only."""
    prefix = "FH" if producer.get("heart") == "both" else "LH"
    return f"flow-{prefix}-{ms:06d}.npz"


def source_frame(record, producer, ms):
    """Source heart step of a native clock and the digest its producer recorded for it.

    The producer records ``source_digests`` (sha256 of the stored files); the entry of the
    stored file holding this step must match the record's own checksum.
    """
    try:
        frame = record.at_time(ms / 1000, tolerance_s=1e-10)
    except ValueError as error:
        raise ValueError(f"Missing anatomy frame at {ms} ms") from error
    try:
        digest = producer_step_digest(
            producer["source_provenance"]["source_frame_sha256"], record, ms / 1000
        )
    except KeyError as error:
        raise ValueError(f"The flow producer did not record the source step at {ms} ms") from error
    return frame, digest


def blend_shell_leaflets(source, field_paths, *, world_static=None):
    """Leaflets between two saved clocks: the shell positions of both, linearly blended.

    ``field_paths`` is ``(first, second, weight)``; topology and thickness are identical in
    both. Only positions are interpolated, never meshes or colors.
    """
    first, second, weight = field_paths
    other = {key: np.array(value) for key, value in source.items()}
    replaced = shell_leaflets_from_field(source, first, world_static=world_static)
    shell_leaflets_from_field(other, second, world_static=world_static)
    for valve in replaced:
        key = f"valve_{valve}_position_m"
        if source[key].shape != other[key].shape:
            raise ValueError("Leaflet shells differ between the bracketing flow clocks")
        source[key] = (1 - weight) * source[key] + weight * other[key]
    return replaced


def shell_leaflets_from_field(source, field_path, *, world_static=None):
    """Replace the reduced AV/MV of a source frame by the shell leaflets the replay used.

    Replay fields with resolved leaflets save ``leaflet_AV_*``/``leaflet_MV_*``; the source
    frame's ``valve_aortic``/``valve_mitral`` arrays are the reduced passive valves, which
    are not the fluid obstacles. Returns the valve names replaced. For an explicit
    WORLD record, require the same accepted body/topology and retain its actual
    recorded anchor/chord arrays; no placement or registration is applied.
    """
    from cardioforger.flow.replay_fields import open_flow_file

    replaced = []
    with open_flow_file(field_path) as data:
        for short, valve in (
            ("AV", "aortic"),
            ("MV", "mitral"),
            ("TV", "tricuspid"),
            ("PV", "pulmonary"),
        ):
            key = f"leaflet_{short}_position_m"
            if key not in data.files:
                continue
            if world_static is not None:
                shell = world_static.shells[valve]
                count = len(shell.reference_vertices_m)
                recorded = source[f"valve_{valve}_position_m"]
                body = data[key]
                if (
                    not world_static.world_shell_protocol
                    or shell.coordinate_system != "world"
                    or body.shape != (count, 3)
                    or not np.array_equal(data[f"leaflet_{short}_triangles"], shell.triangles)
                    or not np.allclose(body, recorded[:count], rtol=0, atol=1e-12)
                ):
                    raise ValueError("Replay leaflet differs from accepted WORLD body/topology")
                thickness = f"leaflet_{short}_triangle_thickness_m"
                if thickness in data and not np.array_equal(
                    data[thickness], shell.triangle_thickness_m
                ):
                    raise ValueError("Replay thickness differs from accepted WORLD leaflet")
                # Already the same physical body. Keep its actual recorded anchor
                # endpoints and edges intact; no registration or anchor reconstruction.
                replaced.append(valve)
                continue
            source[f"valve_{valve}_position_m"] = data[key].copy()
            source[f"valve_{valve}_triangles"] = data[f"leaflet_{short}_triangles"].copy()
            source[f"valve_{valve}_chord_edges"] = np.empty((0, 2), dtype=np.int64)
            thickness = f"leaflet_{short}_triangle_thickness_m"
            if thickness in data.files:
                source[f"valve_{valve}_triangle_thickness_m"] = data[thickness].astype(float)
            replaced.append(valve)
    return replaced


def frame_milliseconds(start_s, duration_ms, step_ms, *, allow_partial=False):
    """Select actual native clocks; partial recorded intervals require explicit opt-in."""
    if not math.isfinite(start_s) or abs(start_s * 1000 - round(start_s * 1000)) > 1e-7:
        raise ValueError("The display start must match a native millisecond clock")
    integer_stride = (
        isinstance(duration_ms, (int, np.integer))
        and not isinstance(duration_ms, bool)
        and isinstance(step_ms, (int, np.integer))
        and not isinstance(step_ms, bool)
        and duration_ms > 0
        and step_ms > 0
        and duration_ms % step_ms == 0
    )
    if not integer_stride or (not allow_partial and (duration_ms < 800 or duration_ms % 800)):
        raise ValueError(
            "Positive integer duration and exact frame stride required"
            if allow_partial
            else "Complete 800 ms cycles and an exact frame stride required"
        )
    return np.arange(round(start_s * 1000), round(start_s * 1000) + duration_ms + 1, step_ms)


def projected_direction(velocity_m_s, plane):
    """Unit direction in the fixed anatomical plane, with actual 3-D speed."""
    velocity = np.asarray(velocity_m_s)
    uv = np.column_stack((velocity @ plane["u"], velocity @ plane["v"]))
    lengths = np.linalg.norm(uv, axis=1)
    good = np.isfinite(velocity).all(axis=1) & (lengths > 1e-10)
    result = np.zeros_like(uv)
    result[good] = uv[good] / lengths[good, None]
    return result, np.linalg.norm(velocity, axis=1), good


def direction_colors(direction, speed, maximum_speed, *, mirror_x=False):
    """Screen direction hue and fixed log-speed brightness; still pixels are black.

    All views have depth increasing downwards; A3C also mirrors the lateral axis.
    Cardinal hues: up red, right green, down blue, left magenta.
    """
    from matplotlib.colors import hsv_to_rgb

    direction = np.asarray(direction, dtype=float)
    speed = np.asarray(speed, dtype=float)
    if (
        direction.shape != (*speed.shape, 2)
        or not np.isfinite(direction).all()
        or not np.isfinite(speed).all()
        or np.any(speed < 0)
        or not math.isfinite(maximum_speed)
        or maximum_speed <= 0
    ):
        raise ValueError(
            "Finite directions, nonnegative speeds and a positive color scale required"
        )
    dx = -direction[..., 0] if mirror_x else direction[..., 0]
    turns = np.mod(np.arctan2(dx, -direction[..., 1]), 2 * np.pi) / (2 * np.pi)
    hue = np.interp(turns, [0, 0.25, 0.5, 0.75, 1], [0, 1 / 3, 2 / 3, 5 / 6, 1])
    # A cycle-fixed log knee keeps near-zero flow dark instead of almost saturated.
    brightness = np.clip(np.log1p(10 * speed / maximum_speed) / np.log(11), 0, 1)
    brightness = np.where((np.linalg.norm(direction, axis=-1) > 0) & (speed >= 1e-4), brightness, 0)
    return hsv_to_rgb(np.stack((hue, np.ones_like(hue), brightness), axis=-1))


def playback_frame_milliseconds(
    start_s, duration_ms, native_step_ms, fps, speed, *, allow_partial=False
):
    """Sample a complete playback interval using only native source clocks.

    Each output frame represents a half-open playback interval. The final source
    endpoint remains available for the pressure history but is not held for an
    extra output interval. Nearest-frame selection introduces no synthetic motion.
    """
    native = frame_milliseconds(start_s, duration_ms, native_step_ms, allow_partial=allow_partial)
    if not math.isfinite(fps) or not math.isfinite(speed) or fps <= 0 or speed <= 0:
        raise ValueError("Positive finite FPS and playback speed required")
    count = duration_ms / 1000 / speed * fps
    if count < 1 or abs(count - round(count)) > 1e-8:
        raise ValueError("The requested duration must contain an integer number of output frames")
    offsets = np.arange(round(count)) * speed * 1000 / fps
    indices = np.rint(offsets / native_step_ms).astype(int)
    if np.any(np.diff(indices) <= 0) or indices[-1] >= len(native) - 1:
        raise ValueError(
            "Output cadence exceeds unique native frames; synthetic frames are disabled"
        )
    return native[indices]


def exact_frame(path, stamp, label):
    if not path.is_file():
        raise ValueError(f"Missing {label} frame: {path}")
    with np.load(path, allow_pickle=False) as data:
        value = data["time_s"]
        if value.ndim != 0 or not np.isfinite(value):
            raise ValueError(f"A finite scalar {label} clock is required")
        actual = float(value)
    if abs(actual - stamp) > 1e-10:
        raise ValueError(f"{label} clock differs from the selected native source clock")


def certify_producer(producer):
    """Require saved numerical checks, without claiming physical validation."""
    if not producer.get("complete") or not producer.get("steps"):
        raise ValueError("A complete nonempty flow producer is required")
    for index, row in enumerate(producer["steps"]):
        dense = row.get("dense_surface", {})
        if not dense.get("finite_sampled_velocity") or not dense.get("finite_geometry_and_targets"):
            raise ValueError("A nonfinite dense fluid audit prevents rendering")
        if index == 0:
            continue  # Initial projected state has no time-advance substeps.
        summary = row.get("substep_boundary_summary", {})
        if (
            summary.get("boundary_substeps", 0) < 1
            or summary.get("true_regularized_nonconverged_substeps") != 0
            or summary.get("breakdown_substeps") != 0
        ):
            raise ValueError("An uncertified fluid substep prevents rendering")
        courant = summary.get("maximum_advective_courant", float("nan"))
        limit = summary.get("max_actual_cfl_limit", float("nan"))
        if not math.isfinite(courant) or not math.isfinite(limit) or not 0 <= courant <= limit:
            raise ValueError("A missing or failed actual CFL check prevents rendering")


def run(args):
    if getattr(args, "coarse_source", None):
        from cardioforger.diagnostics.coarse_inspection import run as coarse_inspect

        return coarse_inspect(args)
    if getattr(args, "replay_bundle", None) and getattr(args, "native_fields", None):
        return prepare_native_bundle(args)
    native_prepare = getattr(args, "prepare_only", False) and getattr(
        args, "save_render_bundle", False
    )
    if getattr(args, "replay_bundle", None) or not native_prepare:
        # General scene movies use the PyVista inspection pipeline. Older render bundles
        # are converted to inspection bundles (with --restyle-bundle after renderer changes).
        from cardioforger.diagnostics.inspection_video import run as inspect

        return inspect(args)
    missing = [
        name
        for name in (
            "source",
            "fields",
            "tracers",
            "anatomy",
            "settings",
            "source_metrics",
            "start_s",
        )
        if getattr(args, name, None) is None
        and not (name == "tracers" and getattr(args, "no_tracers", False))
    ]
    if missing:
        raise ValueError("Native rendering requires: " + ", ".join(missing))
    if getattr(args, "no_tracers", False) and getattr(args, "tracers", None) is not None:
        raise ValueError("Choose --tracers or --no-tracers")
    producer_bytes = (args.fields / "metrics.json").read_bytes()
    producer = json.loads(producer_bytes)
    if getattr(args, "no_tracers", False):
        return prepare_without_tracers(args, producer, producer_bytes)
    tracer_manifest = json.loads((args.tracers / "manifest.json").read_text())
    source_metrics = json.loads(args.source_metrics.read_text())
    if (
        hashlib.sha256(args.settings.read_bytes()).hexdigest()
        != source_metrics["configuration"]["runtime_settings_sha256"]
    ):
        raise ValueError("Pressure settings differ from the accepted source run")
    if not producer.get("complete") or not tracer_manifest.get("complete"):
        raise ValueError("A complete flow producer and complete bounded tracer pass are required")
    if recorded_path(producer["source"]).resolve() != args.source.resolve():
        raise ValueError("Anatomy source differs from the computed flow source")
    if recorded_path(tracer_manifest["fields"]).resolve() != args.fields.resolve():
        raise ValueError("Tracers belong to different computed fluid fields")
    if (
        tracer_manifest.get("producer_metrics_sha256") != hashlib.sha256(producer_bytes).hexdigest()
        or tracer_manifest.get("prepared_sha256") != producer["prepared_sha256"]
        or not tracer_manifest.get("producer_complete_at_start")
    ):
        raise ValueError("Tracers must belong to this completed immutable fluid producer")
    if not producer.get("fluid_domain_connected"):
        raise ValueError("This preview requires the connected fluid producer")
    certify_producer(producer)
    field_hashes = {row["file"]: row["sha256"] for row in tracer_manifest["field_inputs"]}
    playback_speed = getattr(args, "playback_speed", None)
    clocks = (
        frame_milliseconds(
            args.start_s,
            args.duration_ms,
            args.frame_step_ms,
            allow_partial=getattr(args, "allow_partial_window", False),
        )
        if playback_speed is None
        else playback_frame_milliseconds(
            args.start_s,
            args.duration_ms,
            args.frame_step_ms,
            args.fps,
            playback_speed,
            allow_partial=getattr(args, "allow_partial_window", False),
        )
    )
    record = BeatRecord.open(args.source)
    frames = []
    for ms in clocks:
        frame, _ = source_frame(record, producer, ms)
        field = args.fields / field_file_name(producer, ms)
        tracer = args.tracers / f"tracers-{ms:06d}.npz"
        for path, label in ((field, "fluid"), (tracer, "tracer")):
            exact_frame(path, ms / 1000, label)
        if hashlib.sha256(field.read_bytes()).hexdigest() != field_hashes.get(field.name):
            raise ValueError("Native fluid changed after tracer advection")
        frames.append((frame.index, field, tracer))
    if not math.isfinite(args.fps) or args.fps <= 0:
        raise ValueError("Positive playback FPS required")
    args.output.mkdir(parents=True, exist_ok=False)
    return prepare_frames(args, record, frames, producer, tracer_manifest)


def interpolated_native_cuts(field, geometry, names, templates, pixel_mm):
    """Smooth display cuts (:mod:`flow_interpolation`); ``field`` may be ``(a, b, weight)``."""
    from cardioforger.diagnostics.flow_interpolation import (
        CentredField,
        interpolated_cut,
    )

    if isinstance(field, tuple):
        centred = (CentredField(field[0]), CentredField(field[1]), float(field[2]))
    else:
        centred = CentredField(field)
    cuts = {}
    for name in names:
        velocity, centres, polygons, ids = interpolated_cut(
            centred, geometry.VIEWS[name], geometry.LIMITS[name], pixel_mm, templates
        )
        direction, speed, _ = projected_direction(velocity, geometry.VIEWS[name])
        cuts[name] = (centres, direction, speed, polygons, ids)
    return cuts


def native_cuts(field, geometry, names, templates, interpolation_pixel_mm=None):
    if interpolation_pixel_mm is not None:
        return interpolated_native_cuts(field, geometry, names, templates, interpolation_pixel_mm)
    from cardioforger.diagnostics.flow_slices import (
        native_cell_values,
        voxel_plane_sections,
    )

    signature = (field.fluid_mask.shape, tuple(field.origin_m), tuple(field.spacing_m))
    if templates:
        if not np.allclose(field.spacing_m, templates["spacing"], rtol=0, atol=1e-15):
            raise ValueError("Native grid spacing changed during the saved cycle")
        offset = (field.origin_m - templates["lattice_origin"]) / field.spacing_m
        if not np.allclose(offset, np.rint(offset), rtol=0, atol=1e-8):
            raise ValueError("Saved field crop does not align with the native voxel lattice")
        if templates["signature"] != signature:
            # Writers crop empty margins while preserving the original world lattice.
            origin, spacing = templates["lattice_origin"], templates["spacing"]
            templates.clear()
            templates.update(lattice_origin=origin, spacing=spacing)
    if "signature" not in templates:
        templates.setdefault("lattice_origin", field.origin_m.copy())
        templates.setdefault("spacing", field.spacing_m.copy())
        templates["signature"] = signature
        for name in names:
            templates[name] = voxel_plane_sections(
                field.fluid_mask.shape,
                field.origin_m,
                field.spacing_m,
                geometry.VIEWS[name],
                geometry.LIMITS[name],
            )
    cuts = {}
    for name in names:
        ids, polygons, velocity = native_cell_values(field, *templates[name])
        direction, speed, _ = projected_direction(velocity, geometry.VIEWS[name])
        cuts[name] = (polygons.mean(axis=1), direction, speed, polygons, ids)
    return cuts


def no_tracer_frames(args, producer, producer_bytes):
    """Native frames for a flow-only display: no tracer pass, so any saved field cadence.

    The tracer pass normally records the field hashes; here they are recorded at
    preparation, after the producer and source-frame checks.
    """
    source_metrics = json.loads(args.source_metrics.read_text())
    if (
        hashlib.sha256(args.settings.read_bytes()).hexdigest()
        != source_metrics["configuration"]["runtime_settings_sha256"]
    ):
        raise ValueError("Pressure settings differ from the accepted source run")
    if not producer.get("complete"):
        raise ValueError("A complete flow producer is required")
    if recorded_path(producer["source"]).resolve() != args.source.resolve():
        raise ValueError("Anatomy source differs from the computed flow source")
    if not producer.get("fluid_domain_connected"):
        raise ValueError("This preview requires the connected fluid producer")
    certify_producer(producer)
    if getattr(args, "playback_speed", None) is not None:
        raise ValueError("--no-tracers shows every native frame; use --frame-step-ms and --fps")
    clocks = frame_milliseconds(
        args.start_s,
        args.duration_ms,
        args.frame_step_ms,
        allow_partial=getattr(args, "allow_partial_window", False),
    )
    record = BeatRecord.open(args.source)
    frames, field_inputs, listed = [], [], set()

    def exact_field(clock):
        field = args.fields / field_file_name(producer, clock)
        exact_frame(field, clock / 1000, "fluid")
        if field.name not in listed:
            listed.add(field.name)
            field_inputs.append({"file": field.name, "sha256": file_sha256(field)})
        return field

    interpolate = getattr(args, "interpolate_flow", False)
    saved = (
        sorted(
            int(path.stem.rsplit("-", 1)[1])
            for path in args.fields.glob(field_file_name(producer, 0).replace("000000", "*"))
        )
        if interpolate
        else []
    )
    for ms in clocks:
        frame, _ = source_frame(record, producer, ms)
        if interpolate and ms not in saved:
            # Display time between two saved flow clocks: both are used, blended linearly.
            after = np.searchsorted(saved, ms)
            if after == 0 or after == len(saved):
                raise ValueError("A display time outside the saved flow clocks cannot be bracketed")
            low, high = int(saved[after - 1]), int(saved[after])
            frames.append(
                (
                    frame.index,
                    (exact_field(low), exact_field(high), (ms - low) / (high - low)),
                    None,
                )
            )
            continue
        frames.append((frame.index, exact_field(ms), None))
    manifest = {
        "complete": True,
        "skipped": True,
        "count": 0,
        "scope": "No passive tracers: flow-only display, no tracer pass was run",
        "fields": str(args.fields.resolve()),
        "producer_metrics_sha256": hashlib.sha256(producer_bytes).hexdigest(),
        "prepared_sha256": producer.get("prepared_sha256"),
        "field_inputs": field_inputs,
    }
    return record, frames, manifest


def prepare_without_tracers(args, producer, producer_bytes):
    record, frames, manifest = no_tracer_frames(args, producer, producer_bytes)
    if not math.isfinite(args.fps) or args.fps <= 0:
        raise ValueError("Positive playback FPS required")
    args.output.mkdir(parents=True, exist_ok=False)
    return prepare_frames(args, record, frames, producer, manifest)


def prepare_native_bundle(request):
    """Recompute only display cuts; share existing anatomy/tracer arrays losslessly."""
    from argparse import Namespace

    from cardioforger.diagnostics.video_bundle import read_bundle, write_bundle

    if not getattr(request, "prepare_only", False):
        raise ValueError(
            "--native-fields only prepares a render bundle: add --prepare-only, then render "
            "the result with --replay-bundle (PyVista inspection)"
        )
    manifest = Path(request.replay_bundle)
    metadata, previous, times, chambers, states = read_bundle(manifest, allow_renderer_change=True)
    fields = Path(request.native_fields)
    producer_bytes = (fields / "metrics.json").read_bytes()
    producer = json.loads(producer_bytes)
    certify_producer(producer)
    tracer_manifest = metadata["tracer_manifest"]
    if hashlib.sha256(producer_bytes).hexdigest() != tracer_manifest["producer_metrics_sha256"]:
        raise ValueError("Native fields do not belong to the archived display inputs")
    field_hashes = {row["file"]: row["sha256"] for row in tracer_manifest["field_inputs"]}
    helper, geometry, _ = load_anatomy_helper(
        recorded_path(metadata["anatomy"]), allow_archived=request.restyle_bundle
    )
    cache, templates = [], {}
    for source, tracer, _ in previous:
        ms = round(float(source["time_s"]) * 1000)
        recorded = producer["source_provenance"]["source_frame_sha256"].values()
        if metadata["source_frames"][frame_key(ms / 1000)] not in recorded:
            raise ValueError("Native field source differs from the cached anatomy")
        path = fields / field_file_name(producer, ms)
        if file_sha256(path) != field_hashes.get(path.name):
            raise ValueError("Native field differs from the recorded tracer producer")
        stamp, field, *_ = read_field(path)
        if abs(stamp - float(source["time_s"])) > 1e-10:
            raise ValueError("Native fluid and source clocks differ")
        cache.append((source, tracer, native_cuts(field, geometry, helper.VIEW_NAMES, templates)))
    options = dict(metadata["configuration"])
    options.update(
        output=request.output,
        anatomy=recorded_path(metadata["anatomy"]),
        settings=recorded_path(metadata.get("settings_path", manifest.parent / "settings.xml")),
        flow_colors=request.flow_colors,
        native_fields=fields,
        replay_bundle=manifest,
        native_voxel_spacing_mm=(field.spacing_m * 1000).tolist(),
    )
    options["ecg_trace"] = metadata.get("ecg_trace")
    args = Namespace(**options)
    args.output.mkdir(parents=True, exist_ok=False)
    source_archive = recorded_path(
        metadata.get(
            "source_archive_path",
            metadata.get("archive_path", manifest.parent / "render-bundle.npz"),
        )
    )
    output = write_bundle(
        args.output,
        args,
        cache,
        times,
        chambers,
        states,
        producer,
        tracer_manifest,
        geometry.CASE,
        source_archive=source_archive,
        source_digest=lambda p, ms: metadata["source_frames"][frame_key(ms / 1000)],
    )
    return {
        "render_bundle": str(output),
        "frames": len(cache),
        "native_voxel_spacing_mm": args.native_voxel_spacing_mm,
        "encoded": False,
    }


def prepare_frames(args, record, frames, producer, tracer_manifest):
    """Validate preflighted native frames and archive them as a render bundle.

    Movies are rendered only by the PyVista inspection pipeline (``inspection_video``);
    this step prepares its lossless display inputs and never draws. All pressure
    histories are the saved source pressures.
    """
    from cardioforger.diagnostics.video_bundle import write_bundle

    began = time.monotonic()
    helper, geometry, _ = load_anatomy_helper(args.anatomy, allow_archived=args.restyle_bundle)
    world_static = record.static if record.static.world_shell_protocol else None
    if world_static is not None:
        args.world_shell_protocol = world_static.world_shell_protocol
    from cardioforger.diagnostics.inspection_bundle import native_wall_display_arrays

    window = (record.times >= args.start_s - 1e-10) & (
        record.times <= args.start_s + args.duration_ms / 1000 + 1e-10
    )
    times = record.times[window]
    chambers = record.series("pressure_mmhg_lv_ra_rv_la")[window]
    states = record.series("circulation")[window]
    if len(times) < 2 or not np.all(np.diff(times) > 0):
        raise ValueError("A complete increasing source pressure history is required")
    if (
        abs(times[0] - args.start_s) > 1e-10
        or abs(times[-1] - args.start_s - args.duration_ms / 1000) > 1e-10
    ):
        raise ValueError("Source pressure history does not span the full displayed cycle")
    source_metrics = json.loads(args.source_metrics.read_text())
    recorded = {round(row["time_s"] * 1e6): row for row in source_metrics["steps"]}
    for stamp, pressure in zip(times, chambers, strict=True):
        row = recorded[round(stamp * 1e6)]
        np.testing.assert_allclose(pressure, row["pressure_mmhg_lv_ra_rv_la"], rtol=0, atol=1e-9)
    from cardioforger.diagnostics.inspection_bundle import read_ecg

    ecg_directory = getattr(args, "ecg", None)
    ecg_source = ecg_directory if ecg_directory is not None else run_ecg(args.source)
    args.ecg_trace = read_ecg(ecg_source, times[0], times[-1]) if ecg_source is not None else None
    cache, templates = [], {}
    for index, field_path, tracer_path in frames:
        frame = record.frame(index)
        source = {
            key: np.array(value) for key, value in display_arrays(frame, record.static).items()
        }
        source.update(native_wall_display_arrays(frame, record.static))
        if isinstance(field_path, tuple):
            if blend_shell_leaflets(source, field_path, world_static=world_static):
                args.shell_leaflets_from_fields = True
        elif shell_leaflets_from_field(source, field_path, world_static=world_static):
            args.shell_leaflets_from_fields = True
        if tracer_path is None:  # --no-tracers
            tracer = {
                "position_m": np.empty((0, 3)),
                "status": np.empty(0, dtype=np.int8),
                "speed_m_s": np.empty(0),
            }
        else:
            with np.load(tracer_path, allow_pickle=False) as data:
                tracer = {key: data[key].copy() for key in data.files}
        active = tracer["status"] == TracerStatus.ACTIVE
        if (
            not np.isfinite(tracer["position_m"][active]).all()
            or not np.isfinite(tracer["speed_m_s"][active]).all()
            or np.any(tracer["speed_m_s"] < 0)
        ):
            raise ValueError("Nonfinite active tracer positions or invalid speeds")
        if isinstance(field_path, tuple):
            low, high = read_field(field_path[0])[1], read_field(field_path[1])[1]
            field, display_field = low, (low, high, field_path[2])
        else:
            _, field, *_ = read_field(field_path)
            display_field = field
        pixel_mm = args.interpolation_pixel_mm if getattr(args, "interpolate_flow", False) else None
        cuts = native_cuts(
            field if pixel_mm is None else display_field,
            geometry,
            helper.VIEW_NAMES,
            templates,
            pixel_mm,
        )
        args.native_voxel_spacing_mm = (field.spacing_m * 1000).tolist()
        cache.append((source, tracer, cuts))
    manifest = write_bundle(
        args.output,
        args,
        cache,
        times,
        chambers,
        states,
        producer,
        tracer_manifest,
        geometry.CASE,
        source_digest=lambda p, ms: producer_step_digest(
            p["source_provenance"]["source_frame_sha256"], record, ms / 1000
        ),
    )
    return {
        "render_bundle": str(manifest),
        "frames": len(cache),
        "encoded": False,
        "prepare_wall_seconds": time.monotonic() - began,
    }
