"""One-command preparation, reproducible inspection recipes and streamed MP4 export."""

import argparse
import copy
import importlib.metadata
import json
import math
import os
import subprocess
import time
from pathlib import Path

import numpy as np

from cardioforger.core.hashing import file_sha256
from cardioforger.diagnostics.inspection_bundle import (
    SCHEMA,
    VIEW_NAMES,
    prepare_inspection_bundle,
    read_inspection_bundle,
)
from cardioforger.diagnostics.inspection_scene import PRESETS, InspectionScene
from cardioforger.diagnostics.mp4 import rawvideo_command, select_encoder

RECIPE_SCHEMA = "cardiac-scene-1"
RENDERER_FILES = (
    "connected_flow_video.py",
    "inspection_bundle.py",
    "inspection_scene.py",
    "inspection_electrical.py",
    "inspection_electrical_scene.py",
    "ecg_input.py",
    "inspection_video.py",
    "inspection_browser.py",
    "inspection_fields.py",
    "inspection_physiology.py",
    "inspection_pv.py",
    "inspection_curves.py",
    "inspection_strain.py",
    "inspection_valve_flow.py",
    "inspection_valves.py",
    "inspection_valve_context.py",
    "inspection_player.py",
    "inspection_player_page.html.in",
)


def add_arguments(parser):
    group = parser.add_argument_group("PyVista inspection (optional visualization extra)")
    group.add_argument("--preset", choices=PRESETS)
    group.add_argument(
        "--valve-closeups",
        action="store_true",
        help="Add synchronized native aortic and mitral 3D close-ups",
    )
    group.add_argument(
        "--valve-attachment-context",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Show or hide the native attachment neighborhood in valve close-ups",
    )
    group.add_argument(
        "--valve-context-source",
        type=Path,
        help="Shell run for leaflet IDs, fixed supports and attachment context",
    )
    group.add_argument(
        "--valve-context-prepared",
        type=Path,
        help="Matching prepared mechanics and valve registration for context preparation",
    )
    group.add_argument(
        "--strain-prepared",
        type=Path,
        help="Prepared mechanics case for native LV longitudinal contour strain",
    )
    group.add_argument(
        "--strain-curves",
        type=Path,
        help="Reuse a small saved LV longitudinal-strain observer JSON",
    )
    group.add_argument(
        "--valve-flow-prepared",
        type=Path,
        help="Prepared model with matching native mitral/aortic annuli",
    )
    group.add_argument(
        "--valve-flow-replay",
        type=Path,
        help="Detailed replay fields for native valve Q and jet-core observers",
    )
    group.add_argument(
        "--valve-flow-curves", type=Path, help="Reuse a small saved valve-flow observer JSON"
    )
    group.add_argument(
        "--physiology-source",
        type=Path,
        help="Mechanical run for synchronized voltage, active tension and LV/LA PV panels",
    )
    group.add_argument(
        "--physiology-prepared",
        type=Path,
        help="Matching prepared model with mechanics, electrical-main and mapping",
    )
    group.add_argument(
        "--voltage-source",
        type=Path,
        help="Run with the matching voltage recording (default: physiology source)",
    )
    group.add_argument(
        "--physiology-comparison",
        type=Path,
        help="Verified matched-capture record when voltages were recorded in a separate run",
    )
    group.add_argument(
        "--physiology-panels",
        action="store_true",
        help="Show archived electrical/active tension and LV/LA PV panels within standard-views",
    )
    group.add_argument("--wave-scene", type=Path, help="Prepared electrical surface scene NPZ")
    group.add_argument("--wave-vtu", type=Path, help="Prepare electrical scene/nodes from EP.vtu")
    group.add_argument("--wave-case", type=Path)
    group.add_argument("--wave-electrical", type=Path)
    group.add_argument("--wave-mapping", type=Path)
    group.add_argument(
        "--wave-schedule", type=json.loads, help="EP-only [[start,end,step], ...] ms"
    )
    group.add_argument("--wave-include-endpoint", action="store_true")
    group.add_argument("--recipe", type=Path, help="Replay a saved scene.json")
    group.add_argument("--ecg", type=Path, help="Committed ECG directory for initial preparation")
    group.add_argument("--inspection-fps", type=float, help="Override cached playback FPS")
    group.add_argument("--interactive", action="store_true", help="Open a local Trame viewer")
    group.add_argument("--port", type=int, default=8080)
    group.add_argument(
        "--host", default="127.0.0.1", help="Interactive viewer bind IP; loopback by default"
    )
    group.add_argument("--export-format", choices=("mp4", "png", "both"), default=None)
    group.add_argument("--encoder", choices=("auto", "nvenc", "software"), default=None)
    group.add_argument("--window-size", type=int, nargs=2, metavar=("WIDTH", "HEIGHT"))
    group.add_argument("--view", choices=VIEW_NAMES)
    group.add_argument("--frame", type=int, help="Native frame for initial inspection / PNG")
    group.add_argument(
        "--maximum-speed",
        type=float,
        help="Fixed whole-movie brightness scale in m/s; faster flow is clipped",
    )
    group.add_argument(
        "--no-tracers",
        action="store_true",
        help="Flow-only display: no tracer pass in native preparation (any saved field "
        "cadence, e.g. 1 ms) and tracers off in the scene",
    )
    group.add_argument(
        "--lumen-proxies",
        action="store_true",
        help="Draw solid lumen-proxy labels (vessel stubs, valve regions) as translucent "
        "lumen, not tissue",
    )
    group.add_argument(
        "--tracers-in-pool",
        action="store_true",
        help="Draw only slab tracers inside each view's blood-pool cut, never over tissue",
    )
    group.add_argument(
        "--frames",
        type=int,
        nargs=2,
        metavar=("FIRST", "STOP"),
        help="MP4 native frame range, exclusive stop",
    )


def renderer_hashes():
    return {name: file_sha256(Path(__file__).with_name(name)) for name in RENDERER_FILES}


def versions():
    return {
        name: importlib.metadata.version(name)
        for name in (
            "pyvista",
            "vtk",
            "numpy",
            "matplotlib",
            "pillow",
            "trame",
            "trame-vtk",
            "trame-vuetify",
        )
    }


def default_recipe(metadata, arrays):
    maximum = 1e-4
    for key, speeds in arrays.items():
        if key.endswith("/coarse_velocity_m_s"):
            maximum = max(maximum, float(np.linalg.norm(speeds, axis=1).max(initial=1e-4)))
        if key.endswith("/flow_speed"):
            direction = arrays[key.removesuffix("flow_speed") + "flow_direction"]
            visible = np.linalg.norm(direction, axis=-1) > 0
            maximum = max(maximum, float(np.max(speeds[visible], initial=1e-4)))
    return {
        "schema": RECIPE_SCHEMA,
        "preset": "standard-views",
        "view": "A4C",
        "window_size": [2560, 1920]
        if metadata.get("physiology") and metadata.get("valve_context")
        else [2560, 1200]
        if metadata.get("valve_context")
        else [2560, 1600]
        if metadata.get("physiology")
        else [1920, 1200],
        "frame": 0,
        "frames": [0, len(arrays["frame_times_s"])],
        "fps": metadata["fps"],
        "flow_colors": "direction",
        "maximum_speed_m_s": maximum,
        "tissue": True,
        "flow": True,
        "tracers": not metadata.get("tracers_skipped", False),
        "tracers_in_pool": False,
        "valve_overlay": False,
        "lumen_proxies": False,
        "valve_closeups": bool(metadata.get("valve_context")),
        "valve_attachment_context": True,
        "physiology_panels": bool(metadata.get("physiology")),
        "physiology_colormap": "magma",
        "longitudinal_strain": bool(metadata.get("longitudinal_strain")),
        "valve_flow": bool(metadata.get("valve_flow")),
        "voltage_clim_mv": metadata.get("physiology", {}).get("voltage_clim_mv", [-90.0, 40.0]),
        "active_tension_clim_kpa": metadata.get("physiology", {}).get(
            "active_tension_clim_kpa", [0.0, 1.0]
        ),
        "encoder": "auto",
        "export_format": "both",
        "cameras": {},
    }


def validate_recipe(recipe, arrays):
    if recipe.get("schema") != RECIPE_SCHEMA or recipe["preset"] not in PRESETS:
        raise ValueError("Unsupported inspection recipe / preset")
    size = recipe["window_size"]
    if len(size) != 2 or any(type(v) is not int or v < 320 or v > 8192 or v % 2 for v in size):
        raise ValueError("Even image dimensions between 320 and 8192 required")
    count = len(arrays["frame_times_s"])
    if type(recipe["frame"]) is not int or not 0 <= recipe["frame"] < count:
        raise ValueError("Frame outside saved native timeline")
    first, stop = recipe["frames"]
    if any(type(v) is not int for v in (first, stop)) or not 0 <= first < stop <= count:
        raise ValueError("Invalid native frame range")
    if not math.isfinite(recipe["fps"]) or recipe["fps"] <= 0:
        raise ValueError("Positive finite playback FPS required")
    if not math.isfinite(recipe["maximum_speed_m_s"]) or recipe["maximum_speed_m_s"] <= 0:
        raise ValueError("Positive finite fixed speed scale required")
    switches = (
        "tracers_in_pool",
        "valve_overlay",
        "lumen_proxies",
        "physiology_panels",
        "valve_closeups",
        "valve_attachment_context",
        "longitudinal_strain",
        "valve_flow",
    )
    if any(type(recipe.get(key, False)) is not bool for key in switches):
        raise ValueError("Boolean tracer-pool / valve-overlay switches required")
    if recipe["view"] not in VIEW_NAMES or recipe["flow_colors"] not in ("direction", "speed"):
        raise ValueError("Unknown view / flow color mapping")
    if recipe["encoder"] not in ("auto", "nvenc", "software") or recipe["export_format"] not in (
        "mp4",
        "png",
        "both",
    ):
        raise ValueError("Unknown encoder / export format")
    if recipe.get("physiology_panels", False):
        from cardioforger.diagnostics.inspection_pv import pv_histories

        pv_histories(arrays)
        if "physiology_triangles" not in arrays:
            raise ValueError(
                "Physiology panels need an augmented bundle with recorded scalar fields"
            )
        if recipe.get("physiology_colormap") != "magma":
            raise ValueError("Physiology panels use the recorded Magma colormap")
        for field in ("voltage_clim_mv", "active_tension_clim_kpa"):
            limits = np.asarray(recipe.get(field, []), dtype=float)
            if limits.shape != (2,) or not np.isfinite(limits).all() or limits[1] <= limits[0]:
                raise ValueError("Finite increasing fixed physiology color limits required")
    if recipe.get("valve_closeups", False):
        for valve in ("aortic", "mitral"):
            for field in ("fixed_indices", "leaflet_ids", "context_triangles", "context_labels"):
                if f"valve_context/{valve}/{field}" not in arrays:
                    raise ValueError(
                        "Valve close-ups require an augmented bundle with native attachment context"
                    )
    for enabled, clock, field, columns in (
        ("longitudinal_strain", "strain_times_s", "lv_longitudinal_strain_percent", 3),
        ("valve_flow", "valve_flow_times_s", "valve_volume_flow_ml_s", 2),
        ("valve_flow", "valve_flow_times_s", "valve_jet_core_axial_velocity_m_s", 2),
    ):
        if recipe.get(enabled, False):
            times = np.asarray(arrays.get(clock, []))
            values = np.asarray(arrays.get(field, []))
            if (
                times.shape != arrays["frame_times_s"].shape
                or not np.allclose(times, arrays["frame_times_s"], atol=1e-10, rtol=0)
                or values.shape != (count, columns)
                or not np.isfinite(values).all()
            ):
                raise ValueError("Derived observers require finite curves at every native frame")
    for camera in recipe["cameras"].values():
        for key in ("position", "focal_point", "up"):
            if np.asarray(camera[key]).shape != (3,) or not np.isfinite(camera[key]).all():
                raise ValueError("Invalid saved camera")
        if not math.isfinite(camera["parallel_scale"]) or camera["parallel_scale"] <= 0:
            raise ValueError("Invalid saved camera scale")


def save_recipe(path, bundle, recipe, scene):
    from cardioforger.diagnostics.inspection_curves import relative_curve_paths

    document = {
        **relative_curve_paths(recipe, Path(path).parent),
        "frame": scene.index,
        "cameras": scene.cameras(),
        "bundle": os.path.relpath(bundle, Path(path).parent),
        "bundle_sha256": file_sha256(bundle),
        "renderer_sha256": renderer_hashes(),
        "versions": versions(),
    }
    temporary = Path(path).with_suffix(".tmp")
    temporary.write_text(json.dumps(document, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)
    return document


def load_recipe(path, *, restyle=False):
    recipe = json.loads(Path(path).read_text())
    if recipe.get("schema") != RECIPE_SCHEMA:
        raise ValueError("Unsupported scene recipe")
    bundle = (Path(path).parent / recipe["bundle"]).resolve()
    if file_sha256(bundle) != recipe["bundle_sha256"]:
        raise ValueError("Recipe input bundle changed")
    if not restyle and (
        recipe["renderer_sha256"] != renderer_hashes() or recipe["versions"] != versions()
    ):
        raise ValueError(
            "Inspection renderer/environment changed; use the recorded revision or --restyle-bundle"
        )
    from cardioforger.diagnostics.inspection_curves import CURVE_INPUTS

    for key in CURVE_INPUTS:
        if key in recipe:
            observer = (Path(path).parent / recipe[key]).resolve()
            if file_sha256(observer) != recipe.get(key + "_sha256"):
                raise ValueError("Recipe observer metadata changed")
            recipe[key] = str(observer)
    return bundle, recipe


def export_movie(scene, output, recipe):
    """Stream RGB frames into one encoder, preserving unique native frame clocks."""
    began = time.monotonic()
    executable, codec, fallback = select_encoder(recipe["encoder"])
    width, height = recipe["window_size"]
    movie = Path(output) / "cardiac-cycle-fluid.mp4"
    temporary = movie.with_name("cardiac-cycle-fluid.partial.mp4")
    options = (
        ["-gpu", "0", "-preset", "p4", "-cq", "19"]
        if codec == "h264_nvenc"
        else ["-threads", "2", "-preset", "veryfast", "-crf", "19"]
    )
    command = rawvideo_command(
        temporary,
        (width, height),
        recipe["fps"],
        executable=executable,
        codec=codec,
        codec_options=options,
    )
    render_seconds, pipe_seconds = 0.0, 0.0
    with (Path(output) / "encoder.log").open("wb") as log:
        worker = subprocess.Popen(command, stdin=subprocess.PIPE, stderr=log)
        try:
            for index in range(*recipe["frames"]):
                started = time.monotonic()
                scene.update(index)
                frame = scene.render()
                render_seconds += time.monotonic() - started
                started = time.monotonic()
                worker.stdin.write(np.ascontiguousarray(frame[:, :, :3]).tobytes())
                pipe_seconds += time.monotonic() - started
            worker.stdin.close()
            if worker.wait(timeout=60):
                raise RuntimeError("Video encoder failed; see encoder.log")
            temporary.replace(movie)
        except BaseException:
            worker.kill()
            worker.wait()
            temporary.unlink(missing_ok=True)
            raise
    return {
        "movie": movie.name,
        "movie_sha256": file_sha256(movie),
        "encoder": codec,
        "encoder_fallback_reason": fallback,
        "encoder_command": command,
        "ffmpeg_version": subprocess.check_output([executable, "-version"], text=True).splitlines()[
            0
        ],
        "export_wall_seconds": time.monotonic() - began,
        "frame_update_render_readback_seconds": render_seconds,
        "pipe_write_seconds_including_backpressure": pipe_seconds,
    }


def export_scene(scene, bundle, output, recipe):
    """Save the selected PNG and/or movie plus their exact scene and provenance."""
    from PIL import Image

    output = Path(output)
    scene.plotter.window_size = recipe["window_size"]
    selected = scene.index
    recipe = save_recipe(output / "scene.json", bundle, recipe, scene)
    report = {
        "schema": "cardiac-inspection-export-1",
        "complete": False,
        "recipe_sha256": file_sha256(output / "scene.json"),
    }
    (output / "provenance.json").write_text(json.dumps(report, indent=2) + "\n")
    if recipe["export_format"] in ("png", "both"):
        scene.update(selected)
        Image.fromarray(scene.render()).save(output / "inspection.png")
        report["png_sha256"] = file_sha256(output / "inspection.png")
    if recipe["export_format"] in ("mp4", "both"):
        report.update(export_movie(scene, output, recipe))
        # Replaying a saved export must use the encoder that actually succeeded.
        recipe["encoder"] = "nvenc" if report["encoder"] == "h264_nvenc" else "software"
    scene.update(selected)
    save_recipe(output / "scene.json", bundle, recipe, scene)
    report["recipe_sha256"] = file_sha256(output / "scene.json")
    report.update(
        complete=True,
        native_times_s=(
            scene.arrays["frame_times_s"][slice(*recipe["frames"])].tolist()
            if "movie" in report
            else [float(scene.arrays["frame_times_s"][selected])]
        ),
        selected_frame=selected,
        selected_time_s=float(scene.arrays["frame_times_s"][selected]),
        frames=recipe["frames"][1] - recipe["frames"][0] if "movie" in report else 1,
        playback_fps=recipe["fps"],
        scope=scene.metadata["scope"],
        allow_partial_window=scene.metadata.get("allow_partial_window", False),
        window_scope=scene.metadata.get("window_scope", "Complete 800 ms cycles"),
        source_window_duration_ms=scene.metadata.get("source_window_duration_ms"),
        limitations=scene.metadata["limitations"],
        renderer=scene.plotter.render_window.GetClassName(),
        opengl_capabilities=scene.plotter.render_window.ReportCapabilities(),
        input_archive_sha256=scene.metadata["archive_sha256"],
        physiology=scene.metadata.get("physiology"),
        valve_context=scene.metadata.get("valve_context"),
        longitudinal_strain=scene.metadata.get("longitudinal_strain"),
        valve_flow=scene.metadata.get("valve_flow"),
        valve_closeups=recipe.get("valve_closeups", False) and recipe["preset"] == "standard-views",
        valve_attachment_context=recipe.get("valve_attachment_context", True),
        physiology_panels=recipe.get("physiology_panels", False)
        and recipe["preset"] == "standard-views",
    )
    (output / "provenance.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    return report


def run(args):
    if getattr(args, "preset", None) == "electrical-wave":
        from cardioforger.diagnostics.inspection_electrical import run as electrical

        return electrical(args)
    try:
        versions()
    except importlib.metadata.PackageNotFoundError as exc:
        raise RuntimeError(
            "Install the locked visualization extra: uv sync --locked --extra visualization"
        ) from exc
    began = time.monotonic()
    if args.recipe and args.replay_bundle:
        raise ValueError("Choose --recipe or --replay-bundle")
    if args.native_fields:
        raise ValueError("Prepare native cuts separately before opening an inspection preset")
    inherited = None
    if args.recipe:
        bundle, inherited = load_recipe(args.recipe, restyle=args.restyle_bundle)
    else:
        bundle = args.replay_bundle
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=False)
    if bundle is None:
        from cardioforger.diagnostics.connected_flow_video import run as native_run

        native = copy.copy(args)
        native.preset = native.recipe = None
        native.interactive = False
        native.output = output / "native"
        native.prepare_only = native.save_render_bundle = True
        bundle = Path(native_run(native)["render_bundle"])
    source_schema = json.loads(Path(bundle).read_text()).get("schema")
    if source_schema != SCHEMA:
        bundle = prepare_inspection_bundle(
            bundle, output, restyle=args.restyle_bundle, ecg=args.ecg
        )
    else:
        if args.ecg:
            raise ValueError(
                "Portable bundles use their saved ECG; supply --ecg during preparation"
            )
        # Share immutable prepared geometry instead of duplicating it per export.
        bundle = Path(bundle).resolve()
    if getattr(args, "physiology_source", None):
        from cardioforger.diagnostics.inspection_physiology import (
            augment_inspection_bundle,
        )

        if not args.physiology_prepared:
            raise ValueError("--physiology-source requires --physiology-prepared")
        bundle = augment_inspection_bundle(
            bundle,
            args.physiology_source,
            args.physiology_prepared,
            args.voltage_source or args.physiology_source,
            output / "physiology",
            comparison=args.physiology_comparison,
        )
    elif any(
        getattr(args, field, None)
        for field in ("physiology_prepared", "voltage_source", "physiology_comparison")
    ):
        raise ValueError("Physiology preparation inputs require --physiology-source")
    if getattr(args, "valve_context_source", None):
        from cardioforger.diagnostics.inspection_valve_context import (
            augment_valve_context,
        )

        if not args.valve_context_prepared:
            raise ValueError("--valve-context-source requires --valve-context-prepared")
        bundle = augment_valve_context(
            bundle, args.valve_context_source, args.valve_context_prepared, output / "valve-context"
        )
    elif getattr(args, "valve_context_prepared", None):
        raise ValueError("--valve-context-prepared requires --valve-context-source")
    metadata, arrays = read_inspection_bundle(bundle)
    from cardioforger.diagnostics.inspection_curves import prepare_observers

    curve_paths = prepare_observers(args, bundle, metadata, arrays, output, inherited)
    recipe = inherited or default_recipe(metadata, arrays)
    if curve_paths:
        recipe.update(curve_paths)
        recipe["longitudinal_strain"] = bool(metadata.get("longitudinal_strain"))
        recipe["valve_flow"] = bool(metadata.get("valve_flow"))
    if getattr(args, "valve_context_source", None):
        defaults = default_recipe(metadata, arrays)
        for field in ("valve_closeups", "valve_attachment_context", "window_size"):
            recipe[field] = defaults[field]
    if getattr(args, "physiology_source", None):
        defaults = default_recipe(metadata, arrays)
        for field in (
            "physiology_panels",
            "physiology_colormap",
            "voltage_clim_mv",
            "active_tension_clim_kpa",
            "window_size",
        ):
            recipe[field] = defaults[field]
    if inherited:
        recipe["parent_recipe_sha256"] = file_sha256(args.recipe)
    for field in ("preset", "window_size", "view", "frame", "frames", "encoder"):
        if getattr(args, field, None) is not None:
            recipe[field] = getattr(args, field)
    if args.export_format:
        recipe["export_format"] = args.export_format
    if args.inspection_fps is not None:
        recipe["fps"] = args.inspection_fps
    if args.preset == "flow":
        recipe["tissue"] = False
    if not inherited:
        recipe["flow_colors"] = args.flow_colors
    if getattr(args, "maximum_speed", None) is not None:
        recipe["maximum_speed_m_s"] = args.maximum_speed
    if getattr(args, "no_tracers", False):
        recipe["tracers"] = False
    for field in (
        "tracers_in_pool",
        "valve_overlay",
        "lumen_proxies",
        "physiology_panels",
        "valve_closeups",
    ):
        if getattr(args, field, False):
            recipe[field] = True
    if getattr(args, "valve_attachment_context", None) is not None:
        recipe["valve_attachment_context"] = args.valve_attachment_context
    validate_recipe(recipe, arrays)
    scene = InspectionScene(metadata, arrays, recipe)
    prepare_seconds = time.monotonic() - began
    try:
        save_recipe(output / "scene.json", bundle, recipe, scene)
        if args.prepare_only:
            return {
                "inspection_bundle": str(bundle),
                "recipe": str(output / "scene.json"),
                "encoded": False,
                "prepare_wall_seconds": prepare_seconds,
            }
        if args.interactive:
            from cardioforger.diagnostics.inspection_browser import serve

            return serve(
                scene,
                bundle,
                output,
                recipe,
                port=args.port,
                host=getattr(args, "host", "127.0.0.1"),
            )
        report = export_scene(scene, bundle, output, recipe)
        report.update(
            prepare_wall_seconds=prepare_seconds, total_wall_seconds=time.monotonic() - began
        )
        (output / "provenance.json").write_text(
            json.dumps(report, indent=2, allow_nan=False) + "\n"
        )
        return report
    finally:
        scene.close()
