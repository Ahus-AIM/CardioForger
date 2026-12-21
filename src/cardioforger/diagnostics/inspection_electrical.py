"""Electrical inspection input preparation and exact saved-time acquisition."""

import json
import math
from pathlib import Path

import numpy as np

from cardioforger.core.beat_record import BeatRecord, open_voltage_frames
from cardioforger.core.hashing import file_sha256 as _sha256
from cardioforger.diagnostics.conduction_view import lv_frame
from cardioforger.diagnostics.ecg_input import read_ecg
from cardioforger.diagnostics.voltage_frames import schedule_times
from cardioforger.electrical.activation import CAVITY_SURFACES
from cardioforger.electrical.purkinje import NETWORK_FILE

VENTRICULAR_MATERIALS = (1, 2, 3)
VOLTAGE_LIMITS_MV = (-90.0, 40.0)
# [start, end, ms per video frame], ms after the recording start (the sinus stimulus at
# 1.6 s in the shipped example): atria, His to the end of the QRS, plateau, repolarisation,
# rest. At 30 frames/s, 0.25 ms per frame is 133x slower than real time.
DEFAULT_SCHEDULE = [
    [0, 125, 0.5],
    [125, 235, 0.25],
    [235, 330, 4.0],
    [330, 540, 1.0],
    [540, 800, 8.0],
]
ECG_LEADS = ("II", "V1", "V6")
BACKGROUND = "#15171c"
INK = "#e8eaee"
MUTED = "#9aa1ad"


def _triangles(surface):
    faces = surface.faces.reshape(-1, 4)
    if (faces[:, 0] != 3).any():
        raise ValueError("Expected a triangulated surface")
    return faces[:, 1:].astype(np.int32)


def build_scene(vtu, electrical, case_dir, output):
    import pyvista as pv

    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    mesh = pv.read(vtu)
    points = np.load(Path(electrical) / "points.npy")
    if mesh.n_points != len(points) or not np.allclose(mesh.points, points, atol=1e-4):
        raise ValueError("EP.vtu points differ from the prepared EP points")
    mesh.point_data["node"] = np.arange(mesh.n_points)
    case = np.load(Path(case_dir) / "case.npz")
    axis, septal, across = lv_frame(case)
    nodes_m = case["original_nodes"] * 1000.0
    lv = nodes_m[np.unique(case["triangles"][case["surface_ids"] == CAVITY_SURFACES["LV"]])]
    origin = lv.mean(0)

    outer = mesh.extract_surface()
    # Four-chamber cut: keep the posterior half (whole cells, no interpolated points) and
    # look at it from the front.
    cut = mesh.clip(normal=across, origin=origin, crinkle=True, invert=True).extract_surface()
    if ((cut.points - origin) @ across).mean() > 0:
        cut = mesh.clip(normal=across, origin=origin, crinkle=True, invert=False)
        cut = cut.extract_surface()
    ventricles = mesh.extract_cells(
        np.flatnonzero(np.isin(mesh.cell_data["Material"], VENTRICULAR_MATERIALS))
    ).extract_surface()
    nodes = np.unique(np.concatenate([outer["node"], cut["node"]]))
    arrays = {
        "nodes": nodes,
        "outer_points": outer.points.astype(np.float32),
        "outer_faces": _triangles(outer),
        "outer_values": np.searchsorted(nodes, outer["node"]),
        "cut_points": cut.points.astype(np.float32),
        "cut_faces": _triangles(cut),
        "cut_values": np.searchsorted(nodes, cut["node"]),
        "ventricle_points": ventricles.points.astype(np.float32),
        "ventricle_faces": _triangles(ventricles),
        "axis": axis,
        "septal": septal,
        "across": across,
        "centre": outer.points.mean(0),
        "cut_origin": origin,
    }
    network = Path(electrical) / NETWORK_FILE
    if network.exists():
        with np.load(network) as data:
            arrays.update(
                network_points=data["points_mm"].astype(np.float32),
                network_edges=data["edges"],
                network_edge_class=data["edge_class"],
            )
    np.savez_compressed(output / "scene.npz", **arrays)
    np.save(output / "nodes.npy", nodes)
    report = {
        "vtu": str(vtu),
        "vtu_sha256": _sha256(vtu),
        "electrical": str(electrical),
        "network_sha256": _sha256(network) if network.exists() else None,
        "case": str(case_dir),
        "recorded_nodes": len(nodes),
        "outer_triangles": len(arrays["outer_faces"]),
        "cut_triangles": len(arrays["cut_faces"]),
        "cut": "crinkle clip through the LV cavity centroid, normal = LV-frame anterior "
        "direction; posterior half kept",
    }
    (output / "scene.json").write_text(json.dumps(report, indent=1))
    return report


def matching_frame_indices(record_times, times_s):
    """Require actual saved geometry at each voltage time, without temporal fill."""
    available = np.asarray(record_times)
    if not len(available):
        raise ValueError("No accepted mechanical frames")
    result = []
    for time_s in times_s:
        index = int(np.argmin(np.abs(available - time_s)))
        if abs(available[index] - time_s) > 1e-9:
            raise ValueError(f"Missing accepted mechanical frame at {time_s:.9f} s")
        result.append(index)
    if len(set(result)) != len(result):
        raise ValueError("A mechanical frame cannot replace a missing distinct time")
    return result


def move_ep_points(position_m, reverse_points, reverse_weights, mapped, original_mm):
    """Same signed prepared barycentric map and unmapped policy as heart feedback."""
    result = np.array(original_mm, dtype=np.float64, copy=True)
    result[mapped] = (position_m[reverse_points[mapped]] * reverse_weights[mapped, :, None]).sum(
        1
    ) * 1000
    if not np.isfinite(result).all():
        raise ValueError("Nonfinite mapped EP display geometry")
    return result


def run(args):
    from PIL import Image

    from cardioforger.diagnostics.inspection_electrical_scene import ElectricalWaveScene
    from cardioforger.diagnostics.inspection_video import export_movie

    if args.interactive or args.recipe:
        raise ValueError(
            "Electrical inspection uses explicit saved inputs; browser recipes are not supported"
        )
    fps = args.fps if args.inspection_fps is None else args.inspection_fps
    size = args.window_size or [1280, 1300]
    if not math.isfinite(fps) or fps <= 0:
        raise ValueError("Positive finite playback FPS required")
    if not math.isfinite(args.duration_ms) or args.duration_ms <= 0:
        raise ValueError("Positive finite duration required")
    if len(size) != 2 or any(type(v) is not int or v < 320 or v > 8192 or v % 2 for v in size):
        raise ValueError("Even image dimensions between 320 and 8192 required")
    output = Path(args.output)
    if output.exists() and any(output.iterdir()):
        raise FileExistsError("Use a fresh electrical inspection output directory")
    if args.wave_vtu is not None:
        if args.wave_case is None or args.wave_electrical is None:
            raise ValueError("Scene preparation requires --wave-case and --wave-electrical")
        build_scene(args.wave_vtu, args.wave_electrical, args.wave_case, output)
        return {
            "prepared_scene": str(output / "scene.npz"),
            "recorded_nodes": str(output / "nodes.npy"),
        }
    if args.wave_scene is None or args.voltage_source is None:
        raise ValueError("Electrical inspection requires --wave-scene and --voltage-source")
    reader = open_voltage_frames(args.voltage_source)
    source = reader.index.get("coupled_sampling")
    record = BeatRecord.open(args.voltage_source) if source else None
    if source:
        if args.wave_schedule is not None:
            raise ValueError("Coupled electrical inspection uses distinct accepted native frames")
        count = round(args.duration_ms / 1000 / reader.every_s)
        if count < 1 or abs(count * reader.every_s - args.duration_ms / 1000) > 1e-10:
            raise ValueError("Duration must contain a positive integer number of voltage intervals")
        if reader.count < count + 1:
            raise ValueError("Voltage history does not include the accepted endpoint")
        times = (
            reader.start_time_s
            + np.arange(count + int(args.wave_include_endpoint)) * reader.every_s
        )
        indices = matching_frame_indices(record.times, times)
    else:
        duration = (reader.end_time_s - reader.start_time_s) * 1000
        schedule = args.wave_schedule or DEFAULT_SCHEDULE
        if schedule[-1][1] > duration + 1e-6:
            raise ValueError("Schedule ends after the voltage recording")
        relative, _ = schedule_times(schedule, reader.index["every_ms"])
        times = reader.start_time_s + relative * 1e-3
    ecg_path = Path(args.voltage_source) / "ecg" if source else Path(args.voltage_source)
    ecg_t, ecg, ecg_files = read_ecg(
        ecg_path,
        None if not source else source["run_id"],
        None if not source else source["configuration"],
        reader.start_time_s if source else None,
        reader.start_time_s + args.duration_ms / 1000 if source else None,
    )
    with np.load(args.wave_scene) as data:
        nodes = data["nodes"].copy()
    if reader.index["nodes"] is not None:
        import hashlib

        if (
            hashlib.sha256(np.asarray(nodes, np.int64).tobytes()).hexdigest()
            != reader.index["nodes_sha256"]
        ):
            raise ValueError("Recorded EP node subset differs from the scene")
    if source:
        if args.wave_mapping is None or args.wave_electrical is None:
            raise ValueError(
                "Moving electrical inspection requires matching mapping and electrical inputs"
            )
        with np.load(args.wave_mapping / "mapping.npz") as mapping:
            ids, weights, mapped = (
                mapping[k][nodes] for k in ("reverse_points", "reverse_weights", "reverse_mapped")
            )
        original = np.load(args.wave_electrical / "points.npy", mmap_mode="r")[nodes]
        if args.wave_case is None:
            raise ValueError("Moving electrical inspection requires --wave-case")
        with np.load(args.wave_case / "case.npz") as case:
            mechanical_nodes = len(case["nodes"])
    previous = None
    crossing = np.full(len(nodes), np.nan)

    def sample(index, time_s):
        nonlocal previous
        frame = reader[time_s]
        if reader.index["nodes"] is None:
            frame["tissue"] = frame["tissue"][nodes]
        if previous is not None:
            hit = np.isnan(crossing) & (previous <= -20) & (frame["tissue"] > -20)
            crossing[hit] = time_s
        previous = frame["tissue"].copy()
        moved = None
        if record is not None:
            mechanical = record.frame(indices[index])
            if mechanical.position.shape != (mechanical_nodes, 3):
                raise ValueError("Mechanical frame differs from the prepared source node layout")
            moved = move_ep_points(mechanical.position, ids, weights, mapped, original)
        return frame, moved

    output.mkdir(parents=True, exist_ok=True)
    if args.prepare_only:
        result = {
            "physical_voltage_times_s": times.tolist(),
            "physical_geometry_times_s": record.times[indices].tolist() if source else None,
            "ecg_sample_times_s": ecg_t.tolist(),
            "wave_scene": str(args.wave_scene),
            "voltage_source": str(args.voltage_source),
        }
        (output / "electrical-inputs.json").write_text(json.dumps(result, indent=2) + "\n")
        return result
    recipe = {
        "encoder": args.encoder or "auto",
        "window_size": size,
        "fps": fps,
        "frames": [0, len(times)],
    }
    scene = ElectricalWaveScene(args.wave_scene, size, times, ecg_t, ecg, sample)
    try:
        # A still uses an independent traversal; do not perturb first-crossing history.
        report = export_movie(scene, output, recipe)
        saved_crossing = crossing.copy()
        scene.update(min(len(times) - 1, int(np.argmin(abs(times - (reader.start_time_s + 0.18))))))
        Image.fromarray(scene.render()).save(output / "inspection.png")
        crossing[:] = saved_crossing
    finally:
        scene.close()
    if source:
        np.savez_compressed(
            output / "sampled-surface-activation.npz",
            ep_nodes=nodes,
            first_upward_minus20mV_s=crossing,
            sample_interval_s=reader.every_s,
        )
    paths = [args.wave_scene, reader.directory / "index.json", *reader.files(), *ecg_files]
    if source:
        paths += [
            args.wave_case / "case.npz",
            args.wave_mapping / "mapping.npz",
            args.wave_electrical / "points.npy",
            *record.files()["heart"],
        ]
    from cardioforger.diagnostics.inspection_video import renderer_hashes

    report.update(
        renderer_sha256=renderer_hashes(),
        voltage_limits_mv=list(VOLTAGE_LIMITS_MV),
        physical_voltage_times_s=times.tolist(),
        physical_geometry_times_s=record.times[indices].tolist() if source else None,
        ecg_sample_times_s=ecg_t.tolist(),
        ecg_leads=["II", "V1", "V6"],
        inputs_sha256={str(p): _sha256(p) for p in paths},
        limits=(
            "Recorded voltage and ECG; frozen EP or exact same-time coupled geometry. "
            "Reference cable geometry; no looping or inferred tissue voltage."
        ),
    )
    (output / "electrical-inspection.json").write_text(json.dumps(report, indent=2) + "\n")
    return report
