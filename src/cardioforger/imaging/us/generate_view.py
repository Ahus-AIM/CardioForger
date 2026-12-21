"""One default path from prepared anatomy and a named view to recorded US images."""

import copy
import html
import json
import math
import sys
from pathlib import Path

import numpy as np

from cardioforger.anatomy.model import AnatomicalModel, _digest, default_model_path
from cardioforger.core.hashing import file_sha256
from cardioforger.imaging.execution import fast_numpy_allocations
from cardioforger.imaging.materials import default_config_path
from cardioforger.imaging.publication import (
    require_scanner_result,
    require_us_acquisition,
)
from cardioforger.imaging.scene.layer import model_default_scene
from cardioforger.imaging.scene.subvalvular import (
    SubvalvularSpec,
    TricuspidSubvalvularSpec,
)
from cardioforger.imaging.settings import US_NATIVE_DEVICE_MEMORY_LIMIT_BYTES

from .pose_sampler import (
    LEVEL_ORDER,
    VIEWS,
    FaceSpec,
    Pose,
    PoseSampler,
    Shift,
    find_source_frame,
    load_source_frame,
)
from .protocol import USProtocol


def merge(base, updates):
    """Apply only the versioned preset's declared changes to its base contract."""
    result = copy.deepcopy(base)
    for key, value in updates.items():
        result[key] = merge(result.get(key, {}), value) if isinstance(value, dict) else value
    return result


def preset(name=None):
    """The selected preset, or a named variant declared on top of the base."""
    path = default_config_path("us_view_default.json")
    values = json.loads(path.read_text())
    if values["schema"] != 1:
        raise ValueError("Unsupported US view preset")
    candidates = values.pop("candidates", {})
    name = name or values.pop("selected", values["name"])
    values.pop("selected", None)
    if name == values["name"]:
        return values
    if name not in candidates:
        raise ValueError(f"Unknown US view preset version {name}")
    candidate = candidates[name]
    provenance = f"{values['provenance']} {name}: {candidate['provenance']}"
    return merge(values, {**candidate, "name": name, "extends": values["name"]}) | {
        "provenance": provenance
    }


def attach_recipe(model, spec, output):
    """Declare the intraventricular recipe without changing fitted anatomy arrays."""
    kind = "subvalvular" if spec.valve == "mitral" else "tricuspid_subvalvular"
    value = spec.recipe()
    expected = model.document.get("attached_detail_specs", {}).get(kind)
    if expected is not None:
        if expected != _digest(value):
            raise ValueError("Prepared intraventricular recipe differs from the default recipe")
        return model.path
    doc = copy.deepcopy(model.document)
    origin = model.path.parent

    def absolute(name):
        return str((origin / name).resolve())

    doc["context"] = absolute(doc["context"])
    doc["files"] = {absolute(name): digest for name, digest in doc["files"].items()}
    for position in doc["positions"].values():
        for key in ("volume", "pericardium"):
            if key in position:
                position[key] = absolute(position[key])
    for key in ("recipe", "source_model", "interfaces"):
        if key in doc.get("pericardium", {}):
            doc["pericardium"][key] = absolute(doc["pericardium"][key])
    recipe = output / (kind + ".json")
    recipe.write_text(json.dumps(value, indent=2) + "\n")
    doc.setdefault("attached_detail_specs", {})[kind] = _digest(value)
    doc["files"][str(recipe)] = file_sha256(recipe)
    doc["identity"] = _digest({k: v for k, v in doc.items() if k != "identity"})
    path = output / (
        "prepared-model.json" if kind == "subvalvular" else "prepared-model-biventricular.json"
    )
    path.write_text(json.dumps(doc, indent=2) + "\n")
    return path


def face_air_warnings(records, config):
    """Named warnings for selected windows that still leave resolvable air under the probe face.

    Only a preset that carries the preference selects by face air, so only then is a window with
    air a notable outcome; the numbers come from the selection record of each nominal pose.
    """
    rule = config.get("pose_selection") or {}
    if "face_air_bin_mm" not in rule:
        return []
    warnings = {}
    for record in records:
        chosen = record.get("contact_window_selection")
        if not chosen or chosen["selected_bin"] == 0:
            continue
        key = (tuple(chosen["group"]), tuple(chosen["selected_contact_mm"]))
        if key in warnings:  # the apical views share one window and one warning
            warnings[key]["poses"].append(record["id"])
            continue
        views = chosen["selected_views"]
        worst = max(views, key=lambda v: views[v]["max_air_path_mm"] or 0.0)
        numbers = views[worst]
        warnings[key] = {
            "name": "air_under_probe_face",
            "poses": [record["id"]],
            "bin_mm": chosen["bin_mm"],
            "selected_bin": chosen["selected_bin"],
            "worst_view": worst,
            "max_air_path_mm": numbers["max_air_path_mm"],
            "p95_air_path_mm": numbers["p95_air_path_mm"],
            "fraction_gap_over_tolerance": numbers["fraction_gap_over_tolerance"],
            "tolerance_mm": numbers["tolerance_mm"],
            "windows_audited": chosen["stages"]["audited_for_air"],
            "old_choice_kept": chosen["old_choice_kept"],
            "stages": chosen["stages"],
        }
    warnings = list(warnings.values())
    for w in warnings:
        w["message"] = (
            f"{', '.join(w['poses'])}: the window with the least air under the probe face still "
            f"leaves up to {w['max_air_path_mm']:.2f} mm (view {w['worst_view']}; p95 "
            f"{w['p95_air_path_mm']:.2f} mm; {w['fraction_gap_over_tolerance']:.1%} of the "
            f"footprint above {w['tolerance_mm']:g} mm; lowest bin starts at "
            f"{(w['selected_bin']) * w['bin_mm']:g} mm; {w['windows_audited']} windows that "
            "keep the named view audited"
            + ("; the original choice was kept" if w["old_choice_kept"] else "")
            + "). The pose is kept; review the image before use."
        )
    return warnings


def add_arguments(parser):
    parser.add_argument(
        "--view", "--views", dest="views", choices=VIEWS, nargs="+", default=["A4C"]
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--dimension",
        choices=("2d", "3d"),
        default="2d",
        help="2D named view or 3D LV snapshot volume (default: 2d)",
    )
    parser.add_argument(
        "--volume-prescription",
        type=Path,
        help="Audited LV volume window report; writes a canonical 3D request",
    )
    parser.add_argument(
        "--volume-elevation-lines",
        type=int,
        help="Elevation sectors for a volume (default: audited grid)",
    )
    parser.add_argument(
        "--volume-elevation-span-deg",
        type=float,
        help="Named 3D acquisition elevation width in degrees (default: 60)",
    )
    parser.add_argument(
        "--volume-azimuth-lines",
        type=int,
        help="Azimuth directions for a volume (default: audited grid)",
    )
    parser.add_argument(
        "--sax-start-depth-cm",
        type=float,
        help="First transverse plane depth for volumes (default: 4 cm)",
    )
    parser.add_argument(
        "--sax-orientation",
        choices=("probe", "lv"),
        help="Volume transverse-plane orientation (default: probe)",
    )
    parser.add_argument("--anatomy", type=Path, help="default: current prepared model for --case")
    parser.add_argument("--case", type=Path, help="default: anatomy's exact prepared case")
    parser.add_argument("--run", type=Path, help="default: anatomy's pinned saved simulation")
    parser.add_argument("--flow", type=Path, help="default: run's sibling replay with metrics.json")
    parser.add_argument("--source-frame", type=Path, help="pinned geometry used for view landmarks")
    parser.add_argument("--start-time", type=float, help="default: anatomy's pinned source clock")
    parser.add_argument("--frames", type=int, default=1)
    parser.add_argument(
        "--strain",
        action="store_true",
        help="Export EchoXFlow strain annotations and point overlays (2D)",
    )
    parser.add_argument("--fps", type=float, help="output cadence; default: acquisition preset")
    parser.add_argument(
        "--align-saved-frames",
        action="store_true",
        help="Snap frame-snapshot acquisition clocks to distinct saved states",
    )
    parser.add_argument("--variation", choices=("nominal", *LEVEL_ORDER), default="nominal")
    parser.add_argument("--samples", type=int, default=1, help="pose samples per view")
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument(
        "--pose-manifest", type=Path, help="reuse an existing audited pose manifest"
    )
    parser.add_argument("--pose-id", help="pose ID from --pose-manifest (one view)")
    parser.add_argument(
        "--method",
        choices=("native", "fast"),
        default="native",
        help="native channel RF (2D default); fast selects coherent PSF",
    )
    parser.add_argument(
        "--artifact-motion-mm",
        type=float,
        help="3D delayed-return apparent-range drift amplitude; physical probe stays fixed",
    )
    parser.add_argument(
        "--artifact-motion-period-s",
        type=float,
        help="3D artifact drift period (default: 5 s when enabled)",
    )
    parser.add_argument("--depth-cm", type=float, help="default: A4C/A2C/A3C/A5C 22; PLAX 16")
    parser.add_argument("--sector-deg", type=float)
    parser.add_argument("--transmits", type=int, help="explicit transmit count per frame")
    parser.add_argument(
        "--rotation-deg", type=float, default=0, help="probe rotation about its beam"
    )
    parser.add_argument(
        "--foreshorten-deg", type=float, default=0, help="contact-centered elevation tilt"
    )
    parser.add_argument("--elevation-focus-cm", type=float)
    parser.add_argument(
        "--focus-depth-cm",
        type=float,
        help="Explicit transmit focal depth for the requested acquisition",
    )
    parser.add_argument("--preset", help="us_view_default.json version; default: its selection")
    parser.add_argument("--lung-clutter-strength", type=float)
    parser.add_argument("--gain-db", type=float)
    parser.add_argument("--dynamic-range-db", type=float)
    parser.add_argument(
        "--receiver-noise-amplitude",
        type=float,
        help="Multiply every enabled receiver noise amplitude; preserves their acquisition sites",
    )
    parser.add_argument("--tgc-db-per-cm", type=float)
    parser.add_argument("--lung", choices=("native", "water"))
    parser.add_argument("--bone", choices=("native", "water"))
    parser.add_argument(
        "--psf-bank", type=Path, help="explicit matching scanner calibration; else automatic cache"
    )
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument(
        "--plan-only", action="store_true", help="write poses and requests without CUDA rendering"
    )


@fast_numpy_allocations()
def plan(args):
    if getattr(args, "strain", False) and (
        getattr(args, "dimension", "2d") != "2d"
        or getattr(args, "volume_prescription", None) is not None
    ):
        raise ValueError("--strain requires a 2D acquisition")
    if getattr(args, "align_saved_frames", False) and (
        args.method != "fast"
        or getattr(args, "dimension", "2d") != "2d"
        or getattr(args, "volume_prescription", None) is not None
    ):
        raise ValueError("Saved-frame alignment requires 2D with explicit --method fast")
    if getattr(args, "psf_bank", None) is not None and args.method != "fast":
        raise ValueError("--psf-bank requires explicit --method fast")
    if getattr(args, "volume_prescription", None) is not None:
        from .volume_generate import plan_volume

        return plan_volume(args)
    if getattr(args, "dimension", "2d") == "3d":
        from .volume_generate import plan_named_volume

        return plan_named_volume(args)
    if any(
        getattr(args, k, None) is not None
        for k in (
            "volume_elevation_lines",
            "volume_elevation_span_deg",
            "volume_azimuth_lines",
            "sax_start_depth_cm",
            "sax_orientation",
            "artifact_motion_mm",
            "artifact_motion_period_s",
        )
    ):
        raise ValueError("Volume sampling requires a volume prescription")
    config = preset(getattr(args, "preset", None))
    base_protocol = json.loads(default_config_path(config["protocol_base"]).read_text())
    selected = merge(base_protocol, config["protocol_overrides"])
    for key in ("gain_db", "tgc_db_per_cm"):
        if getattr(args, key) is None:
            setattr(args, key, selected["display"][key])
    if args.sector_deg is None:
        args.sector_deg = selected["sector_angle_deg"]
    for key in ("lung", "bone"):
        if getattr(args, key) is None:
            setattr(args, key, config["acoustic_policy"][key])
    fps = getattr(args, "fps", None)
    if fps is not None and (not math.isfinite(fps) or fps <= 0):
        raise ValueError("fps must be finite and positive")
    if args.frames < 1 or args.samples < 1:
        raise ValueError("frames and samples must be positive")
    if args.variation == "nominal" and args.samples != 1:
        raise ValueError("Multiple poses require --variation low, medium or high")
    if not 30 <= args.sector_deg <= 90:
        raise ValueError("sector-deg must be between 30 and 90")
    for value in (args.gain_db, args.tgc_db_per_cm, args.start_time):
        if value is not None and not math.isfinite(value):
            raise ValueError("Display controls and source time must be finite")
    dynamic_range = getattr(args, "dynamic_range_db", None)
    noise_amplitude = getattr(args, "receiver_noise_amplitude", None)
    for name, value in (
        ("dynamic-range-db", dynamic_range),
        ("receiver-noise-amplitude", noise_amplitude),
    ):
        if value is not None and (not math.isfinite(value) or value <= 0):
            raise ValueError(f"{name} must be finite and positive")
    if bool(args.pose_manifest) != bool(args.pose_id):
        raise ValueError("--pose-manifest and --pose-id must be supplied together")
    focus = getattr(args, "elevation_focus_cm", None)
    strength = getattr(args, "lung_clutter_strength", None)
    if focus is not None and (not math.isfinite(focus) or focus < 0):
        raise ValueError("elevation-focus-cm must be finite and nonnegative")
    if strength is not None and (not math.isfinite(strength) or not 0 <= strength <= 2):
        raise ValueError("lung-clutter-strength must lie between0 and2")
    model = AnatomicalModel.load(args.anatomy or default_model_path(args.case))
    source_frame = args.source_frame or find_source_frame(model)
    arrays = load_source_frame(model, source_frame)
    case = args.case or model.context.input_path("case").parent
    run = (args.run or Path(model.document["source_frame"]["source_run"])).resolve()
    print(  # the heart is the model's own when no --anatomy or --case names another
        f"heart: anatomical model {model.path} (identity {model.identity[:8]}), case {case}, "
        f"run {run}",
        file=sys.stderr,
        flush=True,
    )
    flow = (args.flow or run.parent / "replay").resolve()
    if not (flow / "metrics.json").is_file():
        raise ValueError("Matching saved flow is required: supply --flow with its metrics.json")
    start = args.start_time if args.start_time is not None else model.document["time_s"]
    depths = {
        v: (args.depth_cm if args.depth_cm is not None else config["depth_cm"][v]) * 10
        for v in VIEWS
    }
    if any(not math.isfinite(d) or not 10 <= d <= 220 for d in depths.values()):
        raise ValueError("Requested depth must lie between 1 and 22 cm")
    sampler = PoseSampler(
        model,
        arrays,
        sector_deg=args.sector_deg,
        depth_mm=depths,
        face=FaceSpec.from_protocol(selected),
        face_bin_mm=(config.get("pose_selection") or {}).get("face_air_bin_mm"),
    )
    if args.pose_manifest:
        manifest = json.loads(args.pose_manifest.read_text())
        if manifest["anatomy_identity"] != model.identity:
            raise ValueError("Pose manifest belongs to different prepared anatomy")
        records = [p for p in manifest["poses"] if p["id"] == args.pose_id]
        if len(records) != 1 or records[0]["view"] not in args.views or len(args.views) != 1:
            raise ValueError("Selected pose ID must exist and match the requested single view")
        record = records[0]
        geometry = record["pose_mm"]
        pose = Pose(
            *(np.asarray(geometry[k]) for k in ("origin", "axis", "lateral", "target", "contact"))
        )
        shift = Shift(**record["shift"]) if record["shift"] is not None else None
        audited = sampler.describe(record["view"], pose, shift)
        records = [
            {**audited, "id": record["id"], "source_manifest": str(args.pose_manifest.resolve())}
        ]
    else:
        records = sampler.sample(
            args.views,
            [] if args.variation == "nominal" else [args.variation],
            kinds=["joint"],
            per_cell=args.samples,
            seed=args.seed,
        )
        if args.variation != "nominal":
            records = [p for p in records if not p["id"].endswith("-nominal")]
    rotation_deg = getattr(args, "rotation_deg", 0)
    foreshorten_deg = getattr(args, "foreshorten_deg", 0)
    if not all(math.isfinite(v) for v in (rotation_deg, foreshorten_deg)):
        raise ValueError("Probe rotation and foreshortening tilt must be finite")
    if rotation_deg or foreshorten_deg:
        from dataclasses import replace

        from .pose_sampler import rotation

        adjusted = []
        for record in records:
            geometry = record["pose_mm"]
            pose = Pose(
                *(
                    np.asarray(geometry[k])
                    for k in ("origin", "axis", "lateral", "target", "contact")
                )
            )
            pose = sampler.tilt(pose, elevation_deg=foreshorten_deg)
            pose = replace(pose, lateral=rotation(pose.axis, rotation_deg) @ pose.lateral)
            shift = Shift(**record["shift"]) if record.get("shift") else None
            adjusted.append(
                {
                    **sampler.describe(record["view"], pose, shift),
                    "id": record["id"],
                    "extra_rotation_deg": rotation_deg,
                    "foreshorten_tilt_deg": foreshorten_deg,
                }
            )
        records = adjusted
    if any(p["status"] == "rejected" for p in records):
        reasons = "; ".join(
            f"{p['id']}: {p['reason']}"
            for p in records
            if p["status"] == "rejected" and "reason" in p
        )
        raise ValueError(
            "A sampled pose has no skin entry; review sampling instead of inventing a fallback. "
            + reasons
        )
    warnings = face_air_warnings(records, config)
    for warning in warnings:
        print(f"WARNING {warning['name']}: {warning['message']}", file=sys.stderr)
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    model_path = attach_recipe(model, SubvalvularSpec(), output)
    model_path = attach_recipe(AnatomicalModel.load(model_path), TricuspidSubvalvularSpec(), output)
    protocol = merge(
        json.loads(default_config_path(config["protocol_base"]).read_text()),
        config["protocol_overrides"],
    )
    if fps is not None:
        protocol["frame_interval_s"] = 1 / fps
    transmits = getattr(args, "transmits", None)
    if transmits is not None:
        if transmits < 1:
            raise ValueError("transmits must be positive")
        protocol["transmit"]["transmits"] = transmits
    if getattr(args, "align_saved_frames", False):
        protocol.setdefault("acquisition", {})["snapshot_clock"] = "nearest_saved"
    if getattr(args, "focus_depth_cm", None) is not None:
        protocol["transmit"]["focus_depth_m"] = args.focus_depth_cm / 100
    if getattr(args, "elevation_focus_cm", None) is not None:
        protocol["array"]["elevation_focus_m"] = args.elevation_focus_cm / 100
    if getattr(args, "lung_clutter_strength", None) is not None:
        protocol.setdefault("receive", {})["lung_clutter_strength"] = args.lung_clutter_strength
    if dynamic_range is not None:
        protocol["display"]["dynamic_range_db"] = dynamic_range
    if noise_amplitude is not None:
        receiver = protocol.setdefault("receive", {})
        enabled = [
            key
            for key in ("noise_db", "noise_floor_db", "noise_floor_post_gain_db")
            if receiver.get(key) is not None
        ]
        if not enabled:
            raise ValueError("Receiver noise multiplier requires enabled native noise components")
        for key in enabled:
            receiver[key] += 20 * math.log10(noise_amplitude)
    materials = json.loads(default_config_path(config["materials_base"]).read_text())
    materials["roles"] = merge(materials["roles"], config["material_overrides"])
    materials_path = output / "materials.json"
    materials_path.write_text(json.dumps(materials, indent=2) + "\n")
    scene_base = model_default_scene(model, "us") or default_config_path(
        "scene_full_echo_close.json"
    )
    scene = json.loads(scene_base.read_text())
    # Materialise relative layer recipes so source provenance survives output relocation.
    for layer in scene["layers"]:
        if isinstance(layer["spec"], str):
            # Outputs must survive removal of the checkout that generated them.
            source_recipe = (scene_base.parent / layer["spec"]).resolve()
            recipes = output / "recipes"
            recipes.mkdir(exist_ok=True)
            recipe = recipes / f"{layer['layer']}.json"
            recipe.write_text(source_recipe.read_text())
            layer["spec"] = str(recipe)
        if layer["layer"] == "anatomy":
            layer["spec"].update(
                model=str(model_path),
                acoustic_policy={"lung": args.lung, "bone": args.bone},
                attenuation_policy="material_paths",
            )
    scene["subvalvular"] = SubvalvularSpec().recipe()
    scene["tricuspid_subvalvular"] = TricuspidSubvalvularSpec().recipe()
    scene_path = output / "scene.json"
    scene_path.write_text(json.dumps(scene, indent=2) + "\n")
    roles_path = output / "roles.json"
    roles_path.write_bytes(default_config_path("roles_karlsruhe_default.json").read_bytes())
    paths = []
    for record in records:
        folder = output / record["id"]
        folder.mkdir()
        p = copy.deepcopy(protocol)
        p.update(
            probe=record["probe"],
            depth_m=depths[record["view"]] / 1000,
            frames=args.frames,
            start_time_s=start,
            sector_angle_deg=args.sector_deg,
        )
        p["transmit"]["transmit_span_deg"] = args.sector_deg
        p["display"].update(gain_db=args.gain_db, tgc_db_per_cm=args.tgc_db_per_cm)
        p["acquisition"]["image_formation"] = "coherent_psf" if args.method == "fast" else "native"
        if args.psf_bank:
            p["acquisition"]["psf_bank"] = str(args.psf_bank.resolve())
        USProtocol.from_dict(p)
        protocol_path = folder / "protocol.json"
        protocol_path.write_text(json.dumps(p, indent=2) + "\n")
        request = {
            "schema": 1,
            "name": "generate-us-view-" + record["id"],
            "source": {
                "case": str(case.resolve()),
                "run": str(run.resolve()),
                "flow": str(flow.resolve()),
                "flow_provenance": str(flow / "metrics.json"),
                "anatomy": str(model_path),
            },
            "roles": str(roles_path),
            "scenes": {"us": str(scene_path)},
            "jobs": [
                {
                    "id": record["id"],
                    "modality": "us",
                    "scene": "us",
                    "protocol": str(protocol_path),
                    "materials": str(materials_path),
                    "seed": args.seed,
                    "output": {"previews": True},
                }
            ],
            "output": {"directory": str(folder / "scanner")},
            "execution": {
                "device": args.device,
                "device_memory_limit_bytes": US_NATIVE_DEVICE_MEMORY_LIMIT_BYTES,
                "workspace_reserve_bytes": 2000000000,
            },
        }
        path = folder / "request.json"
        path.write_text(json.dumps(request, indent=2) + "\n")
        paths.append(str(path))
    manifest = {
        "schema": 1,
        "entrypoint": "generate-us-view",
        "preset": config,
        "status": "planned",
        "strain": getattr(args, "strain", False),
        "method": args.method,
        "anatomy": str(model.path),
        "anatomy_identity": model.identity,
        "render_anatomy": str(model_path),
        "source_frame": str(source_frame),
        "poses": records,
        "warnings": warnings,
        "requests": paths,
        "seed": args.seed,
        "results": [],
    }
    (output / "generation.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return output, manifest


def generate(args, *, session=None):
    from cardioforger.imaging.runner import run
    from cardioforger.imaging.settings import resolve

    output, manifest = plan(args)
    path = output / "generation.json"
    if args.plan_only:
        print(path)
        return 0
    manifest["status"] = "running"
    try:
        for request_path in manifest["requests"]:
            path.write_text(json.dumps(manifest, indent=2) + "\n")
            request = json.loads(Path(request_path).read_text())
            job = request["jobs"][0]
            resolved = resolve(request_path)
            run(resolved, session=session)
            scanner = Path(request["output"]["directory"])
            result = require_scanner_result(scanner, job["id"])
            require_us_acquisition(
                result,
                protocol=job["protocol"],
                materials=job["materials"],
                acoustic_policy={"lung": args.lung, "bone": args.bone},
                attenuation_policy="material_paths",
            )
            if "volume" in job:
                from cardioforger.imaging.publication import (
                    require_us_volume_acquisition,
                )

                require_us_volume_acquisition(result, job["volume"])
            metadata = json.loads((result / "metadata.json").read_text())
            manifest["results"].append(
                {
                    "id": job["id"],
                    "scanner": str(scanner),
                    "directory": str(result),
                    "timing_s": metadata["timing_s"],
                    "image_formation": metadata.get("image_formation", {"method": "native"}),
                }
            )
            if manifest.get("strain"):
                from .strain import generate as generate_strain

                manifest["results"][-1]["strain"] = generate_strain(
                    request_path,
                    output / "EchoXFlow",
                    view=job["id"].split("-")[0],
                    chest=manifest["anatomy_identity"],
                    device=args.device,
                )
                rows = [v["strain"]["recording"] for v in manifest["results"]]
                (output / "EchoXFlow/croissant.json").write_text(
                    json.dumps(
                        {"recordSet": [{"@id": "recordings", "name": "recordings", "data": rows}]},
                        indent=2,
                    )
                    + "\n"
                )
        manifest["status"] = "complete"
    except BaseException as error:
        manifest.update(status="failed", error=f"{type(error).__name__}: {error}")
        raise
    finally:
        path.write_text(json.dumps(manifest, indent=2) + "\n")
    if manifest.get("dimension") == "3d":
        from .volume_review import write_scanner_review

        request = json.loads(Path(manifest["requests"][0]).read_text())
        job = request["jobs"][0]
        page = write_scanner_review(
            request["output"]["directory"],
            job["id"],
            output / "index.html",
            volume_path=job["volume"],
            acquisition_contract={
                "protocol": job["protocol"],
                "materials": job["materials"],
                "acoustic_policy": {"lung": args.lung, "bone": args.bone},
                "attenuation_policy": "material_paths",
            },
        )
        print(page)
        return 0
    cards = []
    for result in manifest["results"]:
        strain = result.get("strain")
        image = (
            Path(strain["preview"])
            if strain
            else Path(result["directory"]) / "preview-frame-000.png"
        )
        relative = image.relative_to(output)
        cards.append(
            f"<figure><img src='{relative}'>"
            f"<figcaption>{html.escape(result['id'])}</figcaption></figure>"
        )
        if strain:
            movie = image.with_suffix(".mp4")
            if movie.is_file():
                cards.append(f"<video controls loop src='{movie.relative_to(output)}'></video>")
    (output / "index.html").write_text(
        "<!doctype html><meta charset='utf-8'>"
        "<meta name='viewport' content='width=device-width,initial-scale=1'>"
        "<title>Generated ultrasound views</title><style>"
        "body{font:16px system-ui;background:#101822;color:#eef3fa;margin:24px}"
        "main{max-width:1000px;margin:auto}img{max-width:100%;max-height:65vh}a{color:#9cd5ff}</style><main>"
        "<h1>Generated ultrasound views</h1><p>One recorded preset and audited probe poses. "
        + (
            "Fast coherent-PSF approximation; deep myocardium can be brighter than native. "
            if args.method == "fast"
            else "Native acoustic calculation. "
        )
        + "Gain and TGC remain fixed across each sequence.</p>"
        + (
            "<p>Model-derived strain points; 30 rows x 5 depths per chamber and valve trackers. "
            "A single frame shows point layout only. "
            "<a href='EchoXFlow/croissant.json'>EchoXFlow strain dataset</a>.</p>"
            if manifest.get("strain")
            else ""
        )
        + "".join(cards)
        + "<a href='generation.json'>Resolved generation, poses, settings and timings</a></main>"
    )
    print(output / "index.html")
    return 0
