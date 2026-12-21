"""Canonical named-view planning extended by an explicitly audited LV volume."""

import copy
import json
import math
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from cardioforger.anatomy.model import AnatomicalModel, Position
from cardioforger.core.hashing import file_sha256
from cardioforger.imaging.materials import default_config_path

from .protocol import USProbe, USProtocol
from .volume_geometry import sector_planes
from .volume_protocol import VolumeSpec
from .volume_request import VolumeRequest


def plan_volume(args):
    from .generate_view import merge, plan, preset

    if args.method != "fast":
        raise ValueError(
            "US native 3D is not implemented; explicitly select --method fast for volume PSF"
        )
    if args.views != ["A4C"] or args.variation != "nominal" or args.samples != 1:
        raise ValueError("Audited LV volumes require one fast apical prescription")
    if getattr(args, "volume_elevation_span_deg", None) is not None:
        raise ValueError("An audited volume prescription owns its elevation extent")
    if args.pose_manifest or args.pose_id:
        raise ValueError("A volume prescription already supplies its physical probe")
    path = Path(args.volume_prescription).resolve()
    audit = json.loads(path.read_text())
    if audit["status"] != "geometry_candidate":
        raise ValueError("Volume prescription has not passed geometry coverage")
    best = audit["best"]
    if not best["prescription"]["support_margin_passed"] or not best["central_contact"]["passed"]:
        raise ValueError("Volume prescription requires support coverage and physical contact")
    preflight = Path(audit["preflight"])
    preflight = preflight / "report.json"
    if file_sha256(preflight) != audit["preflight_sha256"]:
        raise ValueError("Volume source prescription changed since the window audit")
    inputs = json.loads(preflight.read_text())
    source = inputs["source"]
    adjusted = copy.copy(args)
    adjusted.dimension = "2d"
    adjusted.volume_prescription = None
    adjusted.volume_elevation_lines = None
    adjusted.volume_azimuth_lines = None
    adjusted.sax_start_depth_cm = None
    adjusted.sax_orientation = None
    adjusted.artifact_motion_mm = None
    adjusted.artifact_motion_period_s = None
    if adjusted.source_frame is None:
        from cardioforger.core.artifacts import repository_root

        generation_path = Path(inputs["generation"])
        if file_sha256(generation_path) != inputs["generation_sha256"]:
            raise ValueError("Pinned source generation changed since the volume audit")
        source_frame = Path(json.loads(generation_path.read_text())["source_frame"])
        adjusted.source_frame = (
            source_frame if source_frame.is_absolute() else repository_root() / source_frame
        )
    for key in ("anatomy", "case", "run", "flow"):
        supplied = getattr(args, key)
        if supplied is not None and Path(supplied).resolve() != Path(source[key]).resolve():
            raise ValueError(f"Volume {key} differs from audited source")
        setattr(adjusted, key, Path(source[key]))
    config = preset(getattr(args, "preset", None))
    base = merge(
        json.loads(default_config_path(config["protocol_base"]).read_text()),
        config["protocol_overrides"],
    )
    original = VolumeSpec.from_dict(best["volume"])
    start = original.start_time_s if args.start_time is None else args.start_time
    if args.fps is not None and (not math.isfinite(args.fps) or args.fps <= 0):
        raise ValueError("Volume fps must be finite and positive")
    interval = original.volume_interval_s if args.fps is None else 1 / args.fps
    spec = replace(
        original,
        start_time_s=start,
        volumes=args.frames,
        volume_interval_s=interval,
        geometry="sector_stack",
        azimuth_lines=(
            original.azimuth_lines
            if getattr(args, "volume_azimuth_lines", None) is None
            else args.volume_azimuth_lines
        ),
        elevation_lines=(
            original.elevation_lines
            if getattr(args, "volume_elevation_lines", None) is None
            else args.volume_elevation_lines
        ),
        near_m=base["image"]["near_m"],
        radial_samples=math.ceil(
            (original.far_m - base["image"]["near_m"])
            / (original.far_m - original.near_m)
            * (original.radial_samples - 1)
        )
        + 1,
    )
    spec.require_saved_times(original.times_s)
    if args.depth_cm is not None and abs(args.depth_cm / 100 - original.far_m) > 1e-9:
        raise ValueError("Volume depth override requires a new coverage audit")
    if args.sector_deg is not None and args.sector_deg != original.azimuth_span_deg:
        raise ValueError("Volume angular override requires a new coverage audit")
    adjusted.start_time, adjusted.fps = start, 1 / interval
    adjusted.depth_cm, adjusted.sector_deg = spec.far_m * 100, spec.azimuth_span_deg
    model = AnatomicalModel.load(adjusted.anatomy)
    if model.identity != audit["anatomy_identity"]:
        raise ValueError("Volume audit belongs to different prepared anatomy")
    probe = USProbe(**best["probe"])
    o = np.asarray(probe.origin_m)
    transformed = model.native_to_volume(
        np.stack([o, o + probe.axis, o + probe.lateral_axis]), Position.US
    )
    axis, lateral = transformed[1:] - transformed[0]
    axis /= np.linalg.norm(axis)
    lateral /= np.linalg.norm(lateral)
    pose = {
        "id": "LV3D-nominal",
        "view": "A4C",
        "shift": None,
        "pose_mm": {
            "origin": transformed[0].tolist(),
            "contact": transformed[0].tolist(),
            "axis": axis.tolist(),
            "lateral": lateral.tolist(),
            "target": (transformed[0] + 100 * axis).tolist(),
        },
    }
    pose_document = {"anatomy_identity": model.identity, "poses": [pose]}
    with TemporaryDirectory(prefix="cardiac-volume-pose-") as temporary:
        pose_path = Path(temporary) / "poses.json"
        pose_path.write_text(json.dumps(pose_document, indent=2) + "\n")
        adjusted.pose_manifest, adjusted.pose_id = pose_path, "LV3D-nominal"
        output, manifest = plan(adjusted)
    retained_pose = output / "volume-pose.json"
    retained_pose.write_text(json.dumps(pose_document, indent=2) + "\n")
    manifest["poses"][0]["source_manifest"] = str(retained_pose)
    manifest["volume_prescription"] = {"path": str(path), "sha256": file_sha256(path)}
    request_path = Path(manifest["requests"][0])
    request = json.loads(request_path.read_text())
    job = request["jobs"][0]
    protocol_path = Path(job["protocol"])
    protocol = json.loads(protocol_path.read_text())
    reference = copy.deepcopy(protocol)
    reference["depth_m"] = config["depth_cm"]["A4C"] / 100
    reference["sector_angle_deg"] = base["sector_angle_deg"]
    reference["image"] = copy.deepcopy(base["image"])
    protocol["depth_m"] = spec.far_m
    # The focused acquisition owns one or more receive lines per transmit.
    # Preserve its 72 transmissions; use a small native angular oversampling
    # before the requested 64-line volume output instead of relaxing that guard.
    protocol["image"]["lines"] = max(spec.azimuth_lines, protocol["transmit"]["transmits"])
    protocol["image"]["samples_axial"] = max(
        spec.radial_samples,
        math.ceil(
            (spec.far_m - protocol["image"]["near_m"])
            / (spec.far_m - spec.near_m)
            * (spec.radial_samples - 1)
        )
        + 1,
    )
    from cardioforger.core.beat_record import BeatRecord
    from cardioforger.core.shape_variant import Mesh, heart_frame

    with np.load(Path(source["case"]) / "case.npz", allow_pickle=False) as case:
        mesh = Mesh(
            case["initial_position"],
            case["cells"],
            case["parameters"][:, 10].astype(int),
            case["triangles"],
            case["surface_ids"],
            case["fixed"].any(1),
        )
    record = BeatRecord.open(source["run"])
    ed_index = record.step_index(original.start_time_s, tolerance_s=1e-9)
    positions = next(record.iter_arrays(["position"], ed_index, ed_index + 1))["position"]
    frame = heart_frame(mesh, positions)
    bind_volume(
        output,
        manifest,
        spec,
        protocol,
        reference,
        frame,
        inputs["planes"][3]["extent_m"][0],
        {
            "path": str(path),
            "sha256": file_sha256(path),
            "anatomy_identity": model.identity,
            "scope": audit["contact_policy"],
            "coverage_geometry": "conservative inscribed planar pyramid within sector stack",
            "static_path_summary": {
                k: v for k, v in best["lv_target_paths"].items() if k != "paths"
            },
        },
        args,
    )
    args.lung, args.bone = adjusted.lung, adjusted.bone
    return output, manifest


def bind_volume(output, manifest, spec, protocol, reference, frame, width_m, prescription, args):
    """Attach the same strict beamspace/MPR contract to either audited pose route."""
    request_path = Path(manifest["requests"][0])
    request = json.loads(request_path.read_text())
    job = request["jobs"][0]
    protocol_path = Path(job["protocol"])
    actual_probe = USProbe(**protocol["probe"])
    start_depth = getattr(args, "sax_start_depth_cm", None)
    start_depth = 0.04 if start_depth is None else start_depth / 100
    selected = getattr(args, "sax_orientation", None) or "probe"
    # heart_frame's center is exactly halfway between the mitral-disk node
    # centroid and the LV apex at the first requested saved geometry clock.
    base = 2 * frame["centre"] - frame["apex"]
    plane_sets = {
        mode: sector_planes(
            base,
            frame["apex"],
            # Zero degrees is the physical 2D image plane, including its left/right sign.
            actual_probe.lateral_axis,
            actual_probe,
            spec,
            sax_width_m=width_m,
            sax_start_depth_m=start_depth,
            sax_orientation=mode,
        )
        for mode in ("probe", "lv")
    }
    amplitude = getattr(args, "artifact_motion_mm", None)
    period = getattr(args, "artifact_motion_period_s", None)
    if amplitude is None and period is not None:
        raise ValueError("Artifact motion period requires an explicit amplitude")
    motion = {}
    if amplitude is not None:
        from dataclasses import asdict

        from .volume_receive import ClutterMotion

        value = ClutterMotion(amplitude / 1000, 5 if period is None else period, spec.start_time_s)
        motion["clutter_motion"] = asdict(value)
    binding = VolumeRequest(
        spec,
        plane_sets[selected],
        actual_probe,
        USProtocol.from_dict(reference),
        {
            **prescription,
            **motion,
            "lv_reformat_axis": {
                "mitral_centre_m": np.asarray(base).tolist(),
                "apex_m": np.asarray(frame["apex"]).tolist(),
                "reference_time_s": spec.start_time_s,
                "definition": "mitral-disk node centroid to farthest LV endocardial apex",
                "scope": "fixed reformat centreline; physical probe and acquisition unchanged",
            },
            "sax_depth_selection": {
                "start_depth_m": start_depth,
                "end_depth_m": float(
                    (np.asarray(plane_sets[selected][-1].center_m) - actual_probe.origin_m)
                    @ np.asarray(actual_probe.axis)
                ),
                "policy": (
                    "Equal probe-depth intervals to LV base or finite-range chord limit, "
                    "whichever is shallower; common endpoint for probe and LV planes"
                ),
            },
        },
        plane_sets,
        selected,
    )
    binding.require_protocol(USProtocol.from_dict(protocol))
    volume_path = protocol_path.parent / "volume.json"
    volume_path.write_text(json.dumps(binding.to_dict(), indent=2) + "\n")
    protocol_path.write_text(json.dumps(protocol, indent=2) + "\n")
    job["volume"] = str(volume_path)
    request_path.write_text(json.dumps(request, indent=2) + "\n")
    manifest["volume"] = binding.to_dict()
    manifest["dimension"] = "3d"
    (output / "generation.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return binding


def lv_support(case, run, spec):
    """Current LV/septum, cavity and mitral support at exact saved clocks."""
    from cardioforger.core.beat_record import BeatRecord
    from cardioforger.core.shape_variant import Mesh, heart_frame
    from cardioforger.diagnostics.myocardial_strain import lv_partition

    with np.load(Path(case) / "case.npz", allow_pickle=False) as z:
        mesh = Mesh(
            z["initial_position"],
            z["cells"],
            z["parameters"][:, 10].astype(int),
            z["triangles"],
            z["surface_ids"],
            z["fixed"].any(1),
        )
    record = BeatRecord.open(run)
    indices = spec.require_saved_times(record.times)
    reference = next(record.iter_arrays(["position"], indices[0], indices[0] + 1))["position"]
    cells, _ = lv_partition(mesh, reference)
    nodes = np.union1d(np.unique(mesh.cells[cells]), mesh.surface_nodes(131)).astype(int)
    supports = []
    for index in indices:
        fields = ["position", "shell_mitral_position_m", "shell_mitral_chord_anchor_m"]
        state = next(record.iter_arrays(fields, int(index), int(index) + 1))
        if state["shell_mitral_position_m"] is None:
            raise ValueError(f"No accepted mitral geometry at {state['time_s']}")
        pieces = [state["position"][nodes], state["shell_mitral_position_m"]]
        if state["shell_mitral_chord_anchor_m"] is not None:
            pieces.append(state["shell_mitral_chord_anchor_m"])
        supports.append(np.concatenate(pieces))
    frame = heart_frame(mesh, reference)
    transverse = np.concatenate(supports) - frame["centre"]
    transverse -= (transverse @ frame["long"])[:, None] * frame["long"]
    width = float(2 * np.linalg.norm(transverse, axis=1).max() + 0.01)
    return frame, supports, width


def plan_named_volume(args):
    """Reuse the normal 2D prescription; report rather than conceal missing LV coverage.

    This route preserves the named apical contact and all source tissues. It is
    separate from plan_volume's unchanged full-coverage prescription check.
    """
    from .generate_view import plan
    from .volume_geometry import coverage

    if args.method != "fast":
        raise ValueError(
            "US native 3D is not implemented; explicitly select --method fast for volume PSF"
        )
    if len(args.views) != 1 or args.views[0] == "PLAX":
        raise ValueError("3D echo requires one fast apical view; native 3D is not implemented")
    if args.variation != "nominal" or args.samples != 1:
        raise ValueError("3D echo currently requires one nominal or explicitly pinned pose")
    adjusted = copy.copy(args)
    adjusted.dimension = "2d"
    for key in (
        "volume_elevation_lines",
        "volume_elevation_span_deg",
        "volume_azimuth_lines",
        "sax_start_depth_cm",
        "sax_orientation",
        "artifact_motion_mm",
        "artifact_motion_period_s",
    ):
        setattr(adjusted, key, None)
    adjusted.sector_deg = 60 if args.sector_deg is None else args.sector_deg
    adjusted.depth_cm = 22 if args.depth_cm is None else args.depth_cm
    adjusted.fps = 25 if args.fps is None else args.fps
    output, manifest = plan(adjusted)
    try:
        request = json.loads(Path(manifest["requests"][0]).read_text())
        job = request["jobs"][0]
        protocol = json.loads(Path(job["protocol"]).read_text())
        reference = copy.deepcopy(protocol)
        p = USProtocol.from_dict(protocol)
        spec = VolumeSpec(
            p.near_m,
            p.depth_m,
            radial_samples=p.samples_axial,
            azimuth_lines=args.volume_azimuth_lines
            if args.volume_azimuth_lines is not None
            else 96,
            elevation_lines=args.volume_elevation_lines
            if args.volume_elevation_lines is not None
            else 64,
            azimuth_span_deg=p.sector_angle_deg,
            elevation_span_deg=(
                60
                if getattr(args, "volume_elevation_span_deg", None) is None
                else args.volume_elevation_span_deg
            ),
            start_time_s=p.start_time_s,
            volumes=p.frames,
            volume_interval_s=p.frame_interval_s,
        )
        source = request["source"]
        frame, supports, width = lv_support(source["case"], source["run"], spec)
        if args.depth_cm is None:
            far = float(
                np.linalg.norm(np.concatenate(supports) - p.probe.origin_m, axis=1).max() + 0.005
            )
            if far > 0.22:
                raise ValueError("LV support exceeds the qualified 22 cm scanner range")
            spec = replace(spec, far_m=far)
        audits = [coverage(points, spec, p.probe) for points in supports]
        report = {
            "scope": (
                "LV/septal myocardial vertices, cavity and accepted mitral support; "
                "not an acoustic-window qualification"
            ),
            "complete": all(audit["complete"] for audit in audits),
            "frames": [
                {"time_s": float(t), **audit} for t, audit in zip(spec.times_s, audits, strict=True)
            ],
            "outside_policy": "Unacquired regions remain masked; no whole-LV quantification claim",
            "path_audit": (
                "Shared named-view central/fan audit; "
                "full-pyramid obstruction qualification remains separate"
            ),
        }
        path = output / "volume-coverage.json"
        path.write_text(json.dumps(report, indent=2) + "\n")
        protocol["depth_m"] = spec.far_m
        protocol["image"]["lines"] = max(spec.azimuth_lines, p.transmits)
        bind_volume(
            output,
            manifest,
            spec,
            protocol,
            reference,
            frame,
            width,
            {
                "kind": "named_view_snapshot_volume",
                "anatomy_identity": manifest["anatomy_identity"],
                "coverage_file": str(path),
                "coverage_sha256": file_sha256(path),
                "coverage_complete": report["complete"],
                "outside_policy": report["outside_policy"],
                "reference_time_s": float(spec.times_s[0]),
            },
            args,
        )
    except BaseException as error:
        manifest.update(status="failed", error=f"{type(error).__name__}: {error}")
        (output / "generation.json").write_text(json.dumps(manifest, indent=2) + "\n")
        raise
    args.lung, args.bone = adjusted.lung, adjusted.bone
    return output, manifest
