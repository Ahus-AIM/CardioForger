"""Portable, data-only inspection caches prepared once from verified display inputs."""

import json
import time
from pathlib import Path

import numpy as np

from cardioforger.core.artifacts import recorded_path
from cardioforger.core.hashing import file_sha256
from cardioforger.diagnostics.anatomy import load_anatomy_helper
from cardioforger.diagnostics.video_bundle import read_bundle
from cardioforger.flow.flow_tracers import TracerStatus, project_slab

VIEW_NAMES = ("A2C", "A3C", "A4C", "PLAX", "SAX")
SCHEMA = "cardiac-inspection-1"
COARSE_FLOW_SCOPE = "Accepted coupled coarse LV/LA harmonic potential flow"


def flow_limitations(
    flow_scope, resolved_leaflets=False, *, world_shells=False, interpolated_flow=False
):
    """Retain the verified producer's right-heart scope in portable captions."""
    if flow_scope == COARSE_FLOW_SCOPE:
        if world_shells:
            return (
                "Accepted coupled coarse LV/LA potential flow; actual four-valve WORLD "
                "shell states and source-gathered native physical walls. No resolved jets, "
                "vortices or local wall-impermeability certificate. Leaflets are not "
                "resolved fluid barriers. No temporal interpolation."
            )
        return (
            "Accepted coupled coarse LV/LA potential flow; no resolved jets, vortices or "
            "local wall-impermeability certificate. AV/MV are actual lagged fixed-support "
            "shell states, rigidly placed for display; TV is the reduced diagnostic model. "
            "Leaflets are not resolved fluid barriers. No temporal interpolation."
        )
    both = flow_scope == (
        "Connected prescribed-wall left plus right heart viscous 3D flow qualification"
    )
    omitted = (
        "resolved two-way fluid coupling, developed periodic flow"
        if both
        else "developed periodic flow, right-heart flow"
    )
    leaflets = (
        "shell leaflets saved with the replay fields were fluid obstacles and are drawn. "
        if resolved_leaflets
        else "valve-free fluid. Leaflets are anatomy, not fluid obstacles. "
    )
    return f"Prescribed-wall diagnostic; {leaflets}No {omitted} or calibrated physiology. " + (
        "Display interpolation: velocity vectors are interpolated trilinearly in space "
        "(fluid cells only) and linearly in time between saved clocks, then coloured; "
        "the saved fields are unchanged."
        if interpolated_flow
        else "Fixed native cuts only; no spatial/temporal interpolation."
    )


# Exact source bindings carried through both existing display-cache formats.
NATIVE_WALL_FIELDS = (
    "source_node_ids",
    "boundary_triangles",
    "physical_face_mask",
    "boundary_source_triangle_ids",
    "position_m",
)


def native_wall_display_arrays(frame, static):
    """Gather accepted native walls; reference cages never enter this payload."""
    if not static.world_shell_protocol:
        return {}
    from cardioforger.core.world_shell_record import VALVES

    if set(static.shells) != set(VALVES):
        raise ValueError("WORLD display requires the exact four-valve cohort")
    result = {}
    for name in VALVES:
        wall = static.shells[name].native_wall
        for field in NATIVE_WALL_FIELDS[:-1]:
            result[f"native_wall_{name}_{field}"] = wall[field].copy()
        result[f"native_wall_{name}_position_m"] = frame.position[wall["source_node_ids"]].copy()
    return result


def native_wall_metadata(protocol):
    if not protocol:
        return {}
    from cardioforger.core.world_shell_record import VALVES

    return {
        "world_shell_protocol": protocol,
        "native_walls": {
            name: {
                "role": "physical-native-wall",
                "frame_policy": "accepted-heart-node-gather",
                "faces": "physical-mask-only",
                "reference_cage_role": "reference-scaffold-only",
            }
            for name in VALVES
        },
    }


def validate_native_walls(arrays, metadata):
    """Portable walls retain their source IDs, mask and exact same-frame gather."""
    info = metadata.get("native_walls")
    present = any("/native_wall_" in key for key in arrays)
    if not info:
        if present or metadata.get("world_shell_protocol"):
            raise ValueError("Native-wall payload requires explicit WORLD source metadata")
        return
    from cardioforger.core.world_shell_record import PRESSURE_ORDER, PROTOCOL, VALVES

    protocol = metadata.get("world_shell_protocol", {})
    if (
        set(info) != set(VALVES)
        or not isinstance(protocol, dict)
        or protocol.get("protocol") != PROTOCOL
        or protocol.get("coordinate_system") != "world"
        or protocol.get("native_wall_role") != "authoritative-source-node-gather"
        or protocol.get("area_order") != list(VALVES)
        or protocol.get("pressure_order") != list(PRESSURE_ORDER)
        or set(protocol.get("valves", {})) != set(VALVES)
        or any(
            not isinstance(protocol.get(k), str) or not protocol[k]
            for k in ("case_identity", "prepared_identity", "source_epoch_id")
        )
    ):
        raise ValueError("WORLD native walls require the exact four-valve source protocol")
    expected = native_wall_metadata(metadata["world_shell_protocol"])["native_walls"]
    if info != expected:
        raise ValueError("Unsupported native physical-wall display policy")
    for i in range(len(arrays["frame_times_s"])):
        heart = arrays[f"frame/{i}/position_mm"]
        if len(heart) != protocol.get("node_count"):
            raise ValueError("Native-wall source node count differs from WORLD protocol")
        for name in VALVES:
            key = f"frame/{i}/native_wall_{name}_"
            if any(key + field not in arrays for field in NATIVE_WALL_FIELDS):
                raise ValueError("Incomplete native-wall display source")
            ids, tri, mask, face_ids, points = (arrays[key + f] for f in NATIVE_WALL_FIELDS)
            if (
                ids.ndim != 1
                or ids.dtype.kind not in "iu"
                or not len(ids)
                or len(np.unique(ids)) != len(ids)
                or ids.min() < 0
                or ids.max() >= len(heart)
                or tri.ndim != 2
                or tri.shape[1:] != (3,)
                or tri.dtype.kind not in "iu"
                or not len(tri)
                or tri.min() < 0
                or tri.max() >= len(ids)
                or np.any(np.diff(np.sort(tri, axis=1), axis=1) == 0)
                or mask.dtype != bool
                or mask.shape != (len(tri),)
                or not mask.any()
                or face_ids.dtype.kind not in "iu"
                or face_ids.shape != (len(tri),)
                or np.any(face_ids < 0)
                or len(np.unique(face_ids)) != len(face_ids)
                or points.shape != (len(ids), 3)
                or points.dtype not in (np.float32, np.float64)
                or not np.array_equal(points * 1000, heart[ids])
            ):
                raise ValueError(
                    "Native physical-wall geometry differs from accepted source gather"
                )
            if i:
                for field in NATIVE_WALL_FIELDS[:-1]:
                    if not np.array_equal(
                        arrays[key + field], arrays[f"frame/0/native_wall_{name}_{field}"]
                    ):
                        raise ValueError(
                            "Native-wall topology/source binding changed between frames"
                        )


def rgb(color):
    """Keep the hex palette independent of a plotting backend."""
    value = color.lstrip("#")
    return np.array([int(value[i : i + 2], 16) for i in (0, 2, 4)], dtype=np.uint8)


def polygon_mesh(polygons, colors, depths):
    """Pack physical polygons into VTK connectivity without spatial resampling."""
    if not len(polygons):
        return np.empty((0, 3)), np.empty(0, dtype=np.int64), np.empty((0, 3), dtype=np.uint8)
    lengths = np.asarray([len(polygon) for polygon in polygons])
    offsets = np.r_[0, np.cumsum(lengths)]
    flat = np.concatenate(polygons)
    owners = np.repeat(np.arange(len(polygons)), lengths)
    keep = np.ones(len(flat), dtype=bool)
    # Remove padded/repeated vertices in batches, retaining polygon and vertex order.
    for length in np.unique(lengths):
        indices = np.flatnonzero(lengths == length)
        group = flat[offsets[indices, None] + np.arange(length)]
        equal = np.all(group[:, :, None] == group[:, None, :], axis=-1)
        unique = ~np.any(np.tril(equal, k=-1), axis=-1)
        keep[offsets[indices, None] + np.arange(length)] = unique
    counts = np.bincount(owners[keep], minlength=len(polygons))
    valid = counts >= 3
    keep &= valid[owners]
    points = np.column_stack((flat[keep], np.asarray(depths)[owners[keep]]))
    counts = counts[valid]
    starts = np.r_[0, np.cumsum(counts + 1)][:-1]
    faces = np.empty(len(points) + len(counts), dtype=np.int64)
    faces[starts] = counts
    vertex_slots = np.ones(len(faces), dtype=bool)
    vertex_slots[starts] = False
    faces[vertex_slots] = np.arange(len(points))
    return points, faces, np.asarray(colors, dtype=np.uint8).reshape(-1, 3)[valid]


def _validate(arrays, metadata):
    stamps = arrays["frame_times_s"]
    history = arrays["history_times_s"]
    if (
        stamps.ndim != 1
        or not len(stamps)
        or not np.isfinite(stamps).all()
        or np.any(np.diff(stamps) <= 0)
        or history.ndim != 1
        or len(history) < 2
        or not np.isfinite(history).all()
        or np.any(np.diff(history) <= 0)
        or stamps[0] < history[0] - 1e-10
        or stamps[-1] > history[-1] + 1e-10
    ):
        raise ValueError("Finite increasing native frame/history clocks required")
    if arrays["chambers_mmhg"].shape != (len(history), 4):
        raise ValueError("Pressure history must have four signed chamber columns")
    if "ecg_times_s" in arrays:
        ecg_times = arrays["ecg_times_s"]
        if (
            ecg_times.ndim != 1
            or arrays["ecg_ii_mv"].shape != ecg_times.shape
            or np.any(np.diff(ecg_times) <= 0)
        ):
            raise ValueError("ECG needs matching signed mV samples at increasing native times")
        if "ecg_leads_mv" in arrays and arrays["ecg_leads_mv"].shape != (len(ecg_times), 12):
            raise ValueError("Twelve-lead ECG needs one row of 12 leads per native sample")
    if metadata["views"] != list(VIEW_NAMES):
        raise ValueError("The five named physical views are required")
    for key, value in arrays.items():
        if value.dtype.hasobject or not (
            np.issubdtype(value.dtype, np.number) or value.dtype == bool
        ):
            raise ValueError(f"Numeric data-only inspection array required: {key}")
        if not np.isfinite(value).all():
            raise ValueError(f"Nonfinite inspection array: {key}")
    validate_native_walls(arrays, metadata)
    if metadata.get("physiology"):
        from cardioforger.diagnostics.inspection_physiology import validate_physiology

        validate_physiology(arrays, metadata)
    elif "physiology_triangles" in arrays or "chambers_volume_ml" in arrays:
        raise ValueError("Physiology fields require source metadata")
    if metadata.get("valve_context"):
        from cardioforger.diagnostics.inspection_valve_context import (
            validate_valve_context,
        )

        validate_valve_context(arrays, metadata)
    elif any(key.startswith("valve_context/") for key in arrays):
        raise ValueError("Valve context arrays require source metadata")
    for plane in metadata["planes"].values():
        basis = np.asarray([plane[k] for k in ("u", "v", "normal")])
        if basis.shape != (3, 3) or not np.allclose(basis @ basis.T, np.eye(3), atol=1e-8, rtol=0):
            raise ValueError("An orthonormal physical viewing plane is required")
    triangles = arrays["surface_triangles"]
    if triangles.ndim != 2 or triangles.shape[1] != 3 or triangles.dtype.kind not in "iu":
        raise ValueError("Integer surface triangle connectivity required")
    for index in range(len(stamps)):
        prefix = f"frame/{index}"
        position = arrays[f"{prefix}/position_mm"]
        if position.ndim != 2 or position.shape[1] != 3:
            raise ValueError("Native node positions must have three physical coordinates")
        if np.any(triangles < 0) or np.any(triangles >= len(position)):
            raise ValueError("Surface connectivity outside the native node array")
        for name in VIEW_NAMES:
            base = f"{prefix}/{name}"
            speed = arrays[f"{base}/flow_speed"]
            if (
                speed.ndim != 1
                or arrays[f"{base}/flow_direction"].shape != (len(speed), 2)
                or np.any(speed < 0)
            ):
                raise ValueError("Native fluid directions and nonnegative speeds must match")


def write_inspection_bundle(output, arrays, metadata):
    """Publish a complete cache without referencing external paths."""
    output = Path(output)
    _validate(arrays, metadata)
    archive = output / "inspection.npz"
    with archive.open("xb") as stream:
        np.savez(stream, **arrays)  # Fast replay; preparation is a separate cost.
    manifest = {
        **metadata,
        "schema": SCHEMA,
        "archive": archive.name,
        "archive_sha256": file_sha256(archive),
        "units": {
            "geometry": "mm",
            "time": "s",
            "pressure": "mmHg",
            "speed": "m/s",
            **(
                {"voltage": "mV", "active_tension": "kPa", "volume": "ml"}
                if metadata.get("physiology")
                else {}
            ),
        },
        "capabilities": {
            "fixed_native_flow_cuts": []
            if metadata.get("flow_kind") == "coarse_harmonic"
            else list(VIEW_NAMES),
            **(
                {"fixed_coarse_flow_cuts": list(VIEW_NAMES)}
                if metadata.get("flow_kind") == "coarse_harmonic"
                else {}
            ),
            "anatomy_3d": True,
            "arbitrary_flow_slices": False,
            "valve_closeups": bool(metadata.get("valve_context")),
            "synchronized_physiology": bool(metadata.get("physiology")),
        },
    }
    path = output / "inspection-bundle.json"
    path.write_text(json.dumps(manifest, indent=2, allow_nan=False) + "\n")
    return path


def read_inspection_bundle(path):
    path = Path(path)
    metadata = json.loads(path.read_text())
    if metadata.get("schema") != SCHEMA:
        raise ValueError("Unsupported inspection bundle schema")
    archive = path.parent / metadata["archive"]
    if file_sha256(archive) != metadata["archive_sha256"]:
        raise ValueError("Inspection archive changed")
    with np.load(archive, allow_pickle=False) as saved:
        arrays = {key: saved[key] for key in saved.files}
    _validate(arrays, metadata)
    return metadata, arrays


def _union_clock(parts, clock, columns):
    """Merge saved samples of consecutive segments on one clock, keeping first occurrences."""
    times = np.concatenate([arrays[clock] for arrays in parts])
    keys = np.rint(times * 1e6).astype(np.int64)
    _, first = np.unique(keys, return_index=True)
    merged = {clock: times[first]}
    for column in columns:
        merged[column] = np.concatenate([arrays[column] for arrays in parts])[first]
    return merged


def merge_inspection_bundles(paths, output):
    """Join consecutive inspection bundles into one timeline without resampling.

    Each segment is a complete bounded tracer pass, so tracers are re-seeded at segment
    starts. Frames repeated at a shared boundary keep the earlier segment's copy. Pressure
    and ECG histories are joined so strips span the whole merged interval with one cursor.
    """
    if len(paths) < 2:
        raise ValueError("Merging needs at least two inspection bundles")
    parts = [read_inspection_bundle(path) for path in paths]
    if any(metadata.get("physiology") or metadata.get("valve_context") for metadata, _ in parts):
        raise ValueError(
            "Merge native bundles before adding synchronized physiology fields or valve context"
        )
    first_metadata, first_arrays = parts[0]
    shared = ("surface_triangles", "surface_rgb")
    for metadata, arrays in parts[1:]:
        if metadata["planes"] != first_metadata["planes"] or any(
            not np.array_equal(arrays[key], first_arrays[key]) for key in shared
        ):
            raise ValueError("Merged inspection bundles need the same anatomy and planes")
        if metadata["scope"] != first_metadata["scope"]:
            raise ValueError("Merged inspection bundles need the same flow scope")
        if any(
            metadata.get(k) != first_metadata.get(k)
            for k in ("world_shell_protocol", "native_walls")
        ):
            raise ValueError("Merged inspection bundles need the same WORLD source cohort")
    merged = {key: first_arrays[key] for key in shared}
    merged.update(
        _union_clock([arrays for _, arrays in parts], "history_times_s", ["chambers_mmhg"])
    )
    if all("ecg_times_s" in arrays for _, arrays in parts):
        columns = ["ecg_ii_mv"] + (
            ["ecg_leads_mv"] if all("ecg_leads_mv" in a for _, a in parts) else []
        )
        merged.update(_union_clock([arrays for _, arrays in parts], "ecg_times_s", columns))
    stamps, segments, last = [], [], -np.inf
    for path, (metadata, arrays) in zip(paths, parts, strict=True):
        kept = 0
        for index, stamp in enumerate(arrays["frame_times_s"]):
            if stamp <= last + 1e-9:
                continue
            prefix, target = f"frame/{index}/", f"frame/{len(stamps)}/"
            for key, value in arrays.items():
                if key.startswith(prefix):
                    merged[target + key[len(prefix) :]] = value
            stamps.append(float(stamp))
            last = stamp
            kept += 1
        segments.append(
            {
                "bundle": str(Path(path).resolve()),
                "bundle_sha256": file_sha256(path),
                "archive_sha256": metadata["archive_sha256"],
                "first_time_s": float(arrays["frame_times_s"][0]),
                "last_time_s": float(arrays["frame_times_s"][-1]),
                "frames_kept": kept,
            }
        )
    merged["frame_times_s"] = np.asarray(stamps)
    metadata = {
        key: value
        for key, value in first_metadata.items()
        if key not in ("schema", "archive", "archive_sha256", "units", "capabilities")
    }
    metadata.update(
        source_window_duration_ms=round((stamps[-1] - stamps[0]) * 1000),
        source_frames={
            name: sha for meta, _ in parts for name, sha in meta.get("source_frames", {}).items()
        },
        merged_segments=segments,
        limitations=first_metadata["limitations"]
        + (
            ""
            if all(meta.get("tracers_skipped") for meta, _ in parts)
            else " Tracers re-seeded at each segment start: "
            + ", ".join(f"{row['first_time_s']:.3f}" for row in segments[1:])
            + " s (bounded tracer passes)."
        ),
    )
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    return write_inspection_bundle(output, merged, metadata)


def read_ecg(source, first_s, last_s):
    """Keep committed leads on their actual signed electrical sample clock.

    ``source`` is an ECG store directory or an already read store (``run_ecg``).
    """
    from cardioforger.core.beat_record import read_ecg_store
    from cardioforger.ecg.leads import LEADS

    store = source if isinstance(source, dict) else read_ecg_store(source)
    times, values = store["time_s"], store["leads_v"] * 1000
    if values.shape != (len(times), len(LEADS)):
        raise ValueError("Invalid committed ECG sample dimensions")
    if not np.isfinite(times).all() or not np.isfinite(values).all() or np.any(np.diff(times) <= 0):
        raise ValueError("Finite increasing committed ECG samples required")
    # Match native source/field clock tolerance without rounding committed ECG times.
    selected = (times >= first_s - 1e-10) & (times <= last_s + 1e-10)
    return {
        "time_s": times[selected].tolist(),
        "lead_ii_mv": values[selected, LEADS.index("II")].tolist(),
        "leads": list(LEADS),
        "leads_mv": values[selected].tolist(),
        "manifest_sha256": store["manifest_sha256"],
        "scope": "Uncalibrated synthetic 12-lead ECG; unfiltered signed linear mV",
    }


def prepare_inspection_bundle(manifest, output, *, restyle=False, ecg=None):
    """Convert immutable saved inputs; never run a simulation or tracer pass."""
    began = time.monotonic()
    metadata, cache, times, chambers, _ = read_bundle(manifest, allow_renderer_change=restyle)
    if metadata["tracer_manifest"].get("complete") is not True:  # also set when skipped
        raise ValueError("A complete bounded tracer pass is required")
    helper, geometry, _ = load_anatomy_helper(
        recorded_path(metadata["anatomy"]), allow_archived=restyle
    )
    return prepare_inspection_cache(
        manifest, output, metadata, cache, times, chambers, helper, geometry, ecg=ecg, began=began
    )


def prepare_inspection_cache(
    manifest, output, metadata, cache, times, chambers, helper, geometry, *, ecg=None, began=None
):
    """Archive physical sections from prevalidated native or coarse display inputs."""
    began = time.monotonic() if began is None else began
    protocol = metadata["configuration"].get("world_shell_protocol")
    valves = dict(helper.VALVES)
    if protocol:
        for name, tag in (("aortic", 35), ("mitral", 37), ("tricuspid", 36), ("pulmonary", 34)):
            valves.setdefault(name, (tag, None, geometry.REGIONS[tag][1]))
    support = {
        tag: helper.exterior_faces(geometry.CELLS[tag == geometry.LABELS])
        for tag, _, _ in valves.values()
    }
    arrays = {
        "frame_times_s": np.array([float(source["time_s"]) for source, _, _ in cache]),
        "history_times_s": times,
        "chambers_mmhg": chambers,
    }
    if ecg is None:
        from cardioforger.core.beat_record import run_ecg

        source = metadata["configuration"].get("source")
        if source:
            ecg = run_ecg(recorded_path(source))
    ecg = read_ecg(ecg, times[0], times[-1]) if ecg is not None else metadata.get("ecg_trace")
    if ecg and ecg.get("time_s"):
        arrays["ecg_times_s"] = np.asarray(ecg["time_s"])
        arrays["ecg_ii_mv"] = np.asarray(ecg["lead_ii_mv"])
        if ecg.get("leads_mv"):
            from cardioforger.ecg.leads import LEADS

            if ecg.get("leads") != list(LEADS):
                raise ValueError("ECG lead order differs from the standard twelve leads")
            arrays["ecg_leads_mv"] = np.asarray(ecg["leads_mv"])
    surfaces, surface_colors = [], []
    for tag in sorted(set(geometry.LABELS)):
        if 30 <= tag < 40 and tag not in (35, 36, 37):
            faces = helper.exterior_faces(geometry.CELLS[tag == geometry.LABELS])
            surfaces.append(faces)
            surface_colors.append(np.tile(rgb(geometry.REGIONS[tag][1]), (len(faces), 1)))
    arrays["surface_triangles"] = np.concatenate(surfaces)
    arrays["surface_rgb"] = np.concatenate(surface_colors)
    planes = {}
    for name in VIEW_NAMES:
        planes[name] = {
            **{
                key: np.asarray(geometry.VIEWS[name][key]).tolist()
                for key in ("origin", "u", "v", "normal")
            },
            "limits_mm": np.asarray(geometry.LIMITS[name]).tolist(),
            "mirror_x": name == "A3C",
        }
    for index, (source, tracer, cuts) in enumerate(cache):
        prefix = f"frame/{index}"
        position = source["position"] * 1000
        arrays[f"{prefix}/position_mm"] = position
        arrays[f"{prefix}/tracer_mm"] = tracer["position_m"] * 1000
        arrays[f"{prefix}/tracer_status"] = tracer["status"]
        for key in ("shell_time_s", "coarse_velocity_points_mm", "coarse_velocity_m_s"):
            if key in source:
                arrays[f"{prefix}/{key}"] = source[key]
        for valve in valves:
            for suffix in ("position_m", "triangles", "chord_edges"):
                key = f"valve_{valve}_{suffix}"
                arrays[f"{prefix}/{key}"] = source[key]
        # Leaflet shell thickness and valves outside the helper's set (pulmonary shell from
        # full-heart replay fields) feed the optional high-contrast leaflet overlay.
        for key in source:
            if key.startswith("native_wall_"):
                arrays[f"{prefix}/{key}"] = np.asarray(source[key])
            if key.startswith("valve_") and (
                key.endswith("_triangle_thickness_m")
                or (
                    key.split("_")[1] not in helper.VALVES
                    and key.endswith(("_position_m", "_triangles"))
                )
            ):
                arrays[f"{prefix}/{key}"] = np.asarray(source[key])
        for name in VIEW_NAMES:
            plane = geometry.VIEWS[name]
            polygons, tags = geometry.slice_polygons(position, plane)
            order = np.argsort(np.where(tags >= 60, 0, 1), kind="stable")
            keep = [i for i in order if tags[i] not in (35, 36, 37)]
            polygons = [polygons[i] for i in keep]
            colors = [rgb(geometry.REGIONS[int(tags[i])][1]) for i in keep]
            depths = [0 if tags[i] >= 60 else 0.02 + j * 1e-8 for j, i in enumerate(keep)]
            lines, line_colors = [], []
            for valve, (tag, _, color) in valves.items():
                nodes = source[f"valve_{valve}_position_m"] * 1000
                thickness = source.get(f"valve_{valve}_triangle_thickness_m")
                shells = helper.leaflet_sections(
                    nodes,
                    source[f"valve_{valve}_triangles"],
                    plane,
                    **({"thickness_mm": thickness * 1000} if thickness is not None else {}),
                )
                chords = helper.chord_sections(nodes, source[f"valve_{valve}_chord_edges"], plane)
                polygons.extend(shells + chords)
                colors.extend([rgb(color)] * (len(shells) + len(chords)))
                depths.extend([0.04] * (len(shells) + len(chords)))
                segments = geometry.surface_segments(position, support[tag], plane)
                lines.extend(segments)
                line_colors.extend([rgb("#8897a8")] * len(segments))
            segments = geometry.surface_segments(
                position, geometry.TRIANGLES[geometry.SURFACE_IDS == 161], plane
            )
            lines.extend(segments)
            line_colors.extend([rgb("#00bdc5")] * len(segments))
            view_prefix = f"{prefix}/{name}"
            points, faces, colors = polygon_mesh(polygons, colors, depths)
            arrays[f"{view_prefix}/points"] = points
            arrays[f"{view_prefix}/faces"] = faces
            arrays[f"{view_prefix}/rgb"] = colors
            arrays[f"{view_prefix}/lines"] = np.asarray(lines).reshape(-1, 2, 2)
            arrays[f"{view_prefix}/line_rgb"] = np.asarray(line_colors, dtype=np.uint8).reshape(
                -1, 3
            )
            if len(cuts[name]) != 5:
                raise ValueError("Inspection requires native voxel cuts; first use --native-fields")
            _, direction, speed, polygons, _ = cuts[name]
            arrays[f"{view_prefix}/flow_direction"] = direction
            arrays[f"{view_prefix}/flow_speed"] = speed
            arrays[f"{view_prefix}/flow_polygons"] = polygons
            flow_points, flow_faces, _ = polygon_mesh(
                polygons, np.zeros((len(polygons), 3)), np.full(len(polygons), 0.01)
            )
            arrays[f"{view_prefix}/flow_points"] = flow_points
            arrays[f"{view_prefix}/flow_faces"] = flow_faces
            active = tracer["status"] == TracerStatus.ACTIVE
            _selected, projected, alpha = project_slab(tracer["position_m"][active], plane)
            arrays[f"{view_prefix}/tracer_xy"] = projected
            arrays[f"{view_prefix}/tracer_alpha"] = alpha
            walls = tracer["status"] == TracerStatus.WALL_CROSSING
            _, projected, _ = project_slab(tracer["position_m"][walls], plane)
            arrays[f"{view_prefix}/wall_xy"] = projected
    return write_inspection_bundle(
        output,
        arrays,
        {
            "views": list(VIEW_NAMES),
            "planes": planes,
            "fps": metadata["configuration"]["fps"],
            "allow_partial_window": metadata["configuration"].get("allow_partial_window", False),
            "source_window_duration_ms": metadata["configuration"].get("duration_ms"),
            "window_scope": (
                "Partial saved-motion interval; no complete-cycle claim"
                if metadata["configuration"].get("allow_partial_window", False)
                else "Complete 800 ms cycles"
            ),
            "source_manifest_sha256": file_sha256(manifest),
            "source_renderer_sha256": metadata["renderer_sha256"],
            "source_anatomy_sha256": metadata["anatomy_sha256"],
            "source_archive_sha256": metadata["archive_sha256"],
            "source_frames": metadata["source_frames"],
            "producer_metrics_sha256": metadata["producer_metrics_sha256"],
            "scope": metadata["flow_scope"],
            "ecg_scope": ecg.get("scope") if ecg else None,
            "ecg_manifest_sha256": ecg.get("manifest_sha256") if ecg else None,
            "limitations": flow_limitations(
                metadata["flow_scope"],
                metadata["configuration"].get("shell_leaflets_from_fields", False),
                world_shells=bool(protocol),
                interpolated_flow=bool(metadata["configuration"].get("interpolate_flow", False)),
            ),
            "tracers_skipped": bool(
                metadata.get("tracer_manifest", {"skipped": True}).get("skipped")
            ),
            "resolved_leaflet_obstacles": bool(
                metadata["configuration"].get("shell_leaflets_from_fields", False)
            ),
            "valves": {name: color for name, (_, _, color) in valves.items()},
            "region_colors": {str(int(tag)): row[1] for tag, row in geometry.REGIONS.items()},
            "preparation": "Exact native tetrahedron, physical shell/chord and MAC voxel cuts",
            **metadata.get("inspection_metadata", {}),
            **native_wall_metadata(protocol),
            "geometry_prepare_wall_seconds": time.monotonic() - began,
        },
    )


PRESCRIBED_GEOMETRY_SCHEMA = "prescribed-aortic-geometry-inspection-1"


def validate_prescribed_geometry(arrays):
    """Validate a separate geometry-design cache; fractions are never native time."""
    allowed = {
        "root_vertices_m",
        "root_triangles",
        "closed_vertices_m",
        "open_vertices_m",
        "leaflet_triangles",
        "triangle_leaflet_ids",
        "fixed_mask",
        "attachment_leaflet_vertex_ids",
        "attachment_root_vertex_ids",
        "opening_fraction",
        "pose_vertices_m",
    }
    if set(arrays) != allowed:
        raise ValueError(
            "Design-only arrays required; native clocks, ECG, pressure and flow are forbidden"
        )
    for name in ("root_vertices_m", "closed_vertices_m", "open_vertices_m"):
        value = np.asarray(arrays[name])
        if value.ndim != 2 or value.shape[1] != 3 or not len(value) or not np.isfinite(value).all():
            raise ValueError("Finite geometry points required")
    closed, opened = arrays["closed_vertices_m"], arrays["open_vertices_m"]
    if closed.shape != opened.shape:
        raise ValueError("Prescribed endpoints need identical material topology")
    for name, count in (
        ("root_triangles", len(arrays["root_vertices_m"])),
        ("leaflet_triangles", len(closed)),
    ):
        triangles = np.asarray(arrays[name])
        if (
            triangles.ndim != 2
            or triangles.shape[1] != 3
            or not len(triangles)
            or not np.issubdtype(triangles.dtype, np.integer)
            or triangles.min() < 0
            or triangles.max() >= count
        ):
            raise ValueError("Valid indexed triangles required")
    leaf = np.asarray(arrays["triangle_leaflet_ids"])
    if (
        leaf.shape != (len(arrays["leaflet_triangles"]),)
        or not np.issubdtype(leaf.dtype, np.integer)
        or not np.isin(leaf, [0, 1, 2]).all()
    ):
        raise ValueError("Three-cusp face labels required")
    fixed = np.asarray(arrays["fixed_mask"])
    if (
        fixed.shape != (len(closed),)
        or fixed.dtype != np.bool_
        or not np.array_equal(closed[fixed], opened[fixed])
    ):
        raise ValueError("Prescribed supports must remain fixed")
    li, ri = arrays["attachment_leaflet_vertex_ids"], arrays["attachment_root_vertex_ids"]
    if (
        li.ndim != 1
        or ri.shape != li.shape
        or not len(li)
        or any(not np.issubdtype(v.dtype, np.integer) for v in (li, ri))
        or li.min() < 0
        or li.max() >= len(closed)
        or ri.min() < 0
        or ri.max() >= len(arrays["root_vertices_m"])
    ):
        raise ValueError("Indexed shared attachment required")
    if not np.array_equal(np.unique(li), np.flatnonzero(fixed)):
        raise ValueError("All fixed supports must have shared root attachment correspondence")
    if not np.array_equal(closed[li], arrays["root_vertices_m"][ri]) or not np.array_equal(
        opened[li], closed[li]
    ):
        raise ValueError("Root and leaflet attachment vertices must coincide exactly")
    fraction = np.asarray(arrays["opening_fraction"])
    if (
        fraction.ndim != 1
        or len(fraction) < 2
        or not np.isfinite(fraction).all()
        or np.any((fraction < 0) | (fraction > 1))
    ):
        raise ValueError("Finite prescribed opening fractions in [0,1] required")
    poses = np.asarray(arrays["pose_vertices_m"])
    if poses.shape != (len(fraction), *closed.shape) or not np.isfinite(poses).all():
        raise ValueError("Exact prescribed pose arrays required")
    if not np.array_equal(poses[:, fixed], np.broadcast_to(closed[fixed], poses[:, fixed].shape)):
        raise ValueError("Every prescribed attachment must remain exactly fixed")
    for fraction_value, endpoint in ((0, closed), (1, opened)):
        selected = poses[fraction == fraction_value]
        if len(selected) and not np.array_equal(
            selected, np.broadcast_to(endpoint, selected.shape)
        ):
            raise ValueError("Declared closed/open poses must match design endpoints")


def write_prescribed_geometry_bundle(output, arrays, metadata):
    """Write an explicit design-only variant, without cardiac history fields."""
    validate_prescribed_geometry(arrays)
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    archive = output / "geometry.npz"
    with archive.open("xb") as stream:
        np.savez_compressed(stream, **arrays)
    manifest = {
        **metadata,
        "schema": PRESCRIBED_GEOMETRY_SCHEMA,
        "archive": archive.name,
        "archive_sha256": file_sha256(archive),
        "units": {"geometry": "m", "opening_fraction": "dimensionless"},
        "scope": "Geometry prototype — prescribed opening, not a simulated beat",
        "interpolation": (
            "Linear material-vertex interpolation between declared design endpoints; "
            "no physical clock, pressure, ECG or flow."
        ),
    }
    path = output / "geometry-bundle.json"
    path.write_text(json.dumps(manifest, indent=2, allow_nan=False) + "\n")
    return path


def read_prescribed_geometry_bundle(path):
    """Reject native cardiac bundles and changed design data."""
    path = Path(path)
    metadata = json.loads(path.read_text())
    if metadata.get("schema") != PRESCRIBED_GEOMETRY_SCHEMA:
        raise ValueError("Prescribed geometry schema required")
    archive = (path.parent / metadata["archive"]).resolve()
    if (
        not archive.is_relative_to(path.parent.resolve())
        or file_sha256(archive) != metadata["archive_sha256"]
    ):
        raise ValueError("Geometry archive path or hash differs")
    with np.load(archive, allow_pickle=False) as saved:
        arrays = {key: saved[key].copy() for key in saved.files}
    validate_prescribed_geometry(arrays)
    return metadata, arrays
