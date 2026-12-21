"""Persistent model-motion tracks constrained to the current complete echo plane.

The model's material displacement supplies the ideal speckle-advection reference.
Closest current-plane tissue support handles through-plane exchange explicitly;
this is a 2D reference convention, not independently validated image optical flow.
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np

from cardioforger.components.echo_strain_dataset import (
    CHAMBERS,
    MYOCARDIUM,
    idealised_reference_map,
    material_grid,
    track_grid,
)
from cardioforger.components.echo_tracker_geometry import LocalMotionBlend, leaflet_coverage
from cardioforger.components.echo_valve_trackers import leaflet_grid
from cardioforger.core.beat_record import BeatRecord
from cardioforger.diagnostics.echo_strain import project
from cardioforger.flow.coarse_flow_geometry import LOCAL_FACES, _keys
from cardioforger.imaging.publication import require_scanner_result
from cardioforger.imaging.us.ground_truth import cartesian_geometry
from cardioforger.imaging.us.protocol import USProbe, USProtocol


def orient_curve(points, components, probe):
    """Orient initial chains geometrically; never redistribute a tracked curve."""
    centres = points[:, 0] if points.ndim == 3 else points
    local = (centres - probe.origin_m) @ probe.rotation().T
    pieces = [np.flatnonzero(components == i) for i in np.unique(components)]
    pieces.sort(key=lambda ids: tuple(local[ids].mean(0)[[0, 2]]))
    order, ids = [], []
    for component, rows in enumerate(pieces):
        if tuple(local[rows[0]][[0, 2]]) > tuple(local[rows[-1]][[0, 2]]):
            rows = rows[::-1]
        order.extend(rows)
        ids.extend([component] * len(rows))
    return np.asarray(order, dtype=int), np.asarray(ids, dtype=int)


def plane_segments(vertices, triangles, probe):
    """Exact midsurface-plane intersections with parent triangle coordinates."""
    distance = (vertices - probe.origin_m) @ np.asarray(probe.elevation_axis)
    distance[np.abs(distance) < 1e-12] = 0
    d = distance[triangles]
    candidates = np.flatnonzero((d.min(1) <= 0) & (d.max(1) >= 0))
    segments, weights, faces = [], [], []
    for face in candidates:
        tri = triangles[face]
        hit = {}
        for a, b in ((0, 1), (1, 2), (2, 0)):
            if abs(d[face, a]) < 1e-12:
                hit[(int(tri[a]), int(tri[a]))] = np.eye(3)[a]
            if d[face, a] * d[face, b] < 0:
                f = d[face, a] / (d[face, a] - d[face, b])
                hit[tuple(sorted((int(tri[a]), int(tri[b]))))] = (1 - f) * np.eye(3)[
                    a
                ] + f * np.eye(3)[b]
        if len(hit) == 3:
            raise ValueError("A tissue triangle is coplanar with the viewing plane")
        if len(hit) != 2:
            continue
        w = np.stack(list(hit.values()))
        xyz = w @ vertices[tri]
        if np.linalg.norm(xyz[1] - xyz[0]) > 1e-12:
            segments.append(xyz)
            weights.append(w)
            faces.append(face)
    return {
        "xyz": np.asarray(segments).reshape(-1, 2, 3),
        "weights": np.asarray(weights).reshape(-1, 2, 3),
        "faces": np.asarray(faces, int),
    }


def closest_on_segments(points, segments):
    """Constrain motion predictions to current tissue without changing point IDs."""
    edges = segments["xyz"]
    if not len(edges):
        raise ValueError("No current-plane tissue support")
    direction = edges[:, 1] - edges[:, 0]
    alpha = np.clip(
        np.einsum("nsi,si->ns", points[:, None] - edges[None, :, 0], direction)
        / np.einsum("si,si->s", direction, direction),
        0,
        1,
    )
    projected = edges[None, :, 0] + alpha[..., None] * direction
    distance2 = np.sum((points[:, None] - projected) ** 2, axis=-1)
    chosen = np.argmin(distance2, axis=1)
    rows = np.arange(len(points))
    return projected[rows, chosen], chosen, alpha[rows, chosen]


def closest_material_segments(points, segments, triangles, reference_positions):
    """Match current sections in seed material coordinates, preventing accumulated drift."""
    reference = np.einsum(
        "sij,sjk->sik", segments["weights"], reference_positions[triangles[segments["faces"]]]
    )
    _, chosen, alpha = closest_on_segments(points, {"xyz": reference})
    edges = segments["xyz"][chosen]
    return (1 - alpha[:, None]) * edges[:, 0] + alpha[:, None] * edges[:, 1]


class TetraLocator:
    """Conservative spatial broad phase; exact tetrahedral membership is unchanged."""

    def __init__(self, vertices, cells):
        from scipy.spatial import cKDTree

        self.tetra = vertices[cells]
        self.lower = self.tetra.min(1)
        self.upper = self.tetra.max(1)
        centres = self.tetra.mean(1)
        self.radius = float(np.linalg.norm(self.tetra - centres[:, None], axis=-1).max()) + 1e-9
        self.tree = cKDTree(centres)


def locate_tetrahedra(points, vertices, cells, *, allow_missing=False, locator=None):
    """Attach each current-plane sample to actual myocardium for the next step."""
    if locator is None:
        locator = TetraLocator(vertices, cells)
    tetra, lower, upper = locator.tetra, locator.lower, locator.upper
    nearby = locator.tree.query_ball_point(points, locator.radius)
    nodes = np.full((len(points), 4), -1, int)
    weights = np.full((len(points), 4), np.nan)
    for i, point in enumerate(points):
        candidates = np.sort(np.asarray(nearby[i], dtype=int))
        ids = candidates[
            ((point >= lower[candidates] - 1e-10) & (point <= upper[candidates] + 1e-10)).all(1)
        ]
        if len(ids):
            t = tetra[ids]
            q = np.linalg.solve(
                np.transpose(t[:, 1:] - t[:, :1], (0, 2, 1)), (point - t[:, 0])[..., None]
            )[..., 0]
            w = np.column_stack((1 - q.sum(1), q))
            keep = np.flatnonzero(w.min(1) >= -1e-7)
            if len(keep):
                k = keep[np.argmax(w[keep].min(1))]
                nodes[i] = cells[ids[k]]
                weights[i] = np.maximum(w[k], 0)
                weights[i] /= weights[i].sum()
                continue
        if not allow_missing:
            raise ValueError("Current-plane point has no myocardial attachment")
    return nodes, weights


def advect_in_plane(nodes, weights, vertices, probe):
    """Actual material displacement, retaining only the lateral/depth components."""
    predicted = np.einsum("ij,ijk->ik", weights, vertices[nodes])
    elevation = (predicted - probe.origin_m) @ np.asarray(probe.elevation_axis)
    return predicted - elevation[:, None] * np.asarray(probe.elevation_axis)


def _topology(case):
    cells = case["cells"]
    labels = case["parameters"][:, 10].astype(int)
    n = int(max(cells.max(), case["triangles"].max()) + 1)
    faces = cells[:, LOCAL_FACES].reshape(-1, 3)
    keys = _keys(faces, n)
    _, first, counts = np.unique(keys, return_index=True, return_counts=True)
    owned = first[(counts == 1) & np.isin(labels[first // 4], MYOCARDIUM)]
    owned_keys = keys[owned]
    chamber_faces = {
        name: case["triangles"][
            (case["surface_ids"] == label) & np.isin(_keys(case["triangles"], n), owned_keys)
        ]
        for name, label in CHAMBERS.items()
    }
    myo = cells[np.isin(labels, MYOCARDIUM)]
    f = myo[:, LOCAL_FACES].reshape(-1, 3)
    _, first, counts = np.unique(_keys(f, n), return_index=True, return_counts=True)
    return myo, f[first[counts == 1]], chamber_faces


def _project(xyz, components, probe, protocol, x, z, sector):
    if np.max(abs((xyz - probe.origin_m) @ np.asarray(probe.elevation_axis))) > 1e-9:
        raise ValueError("Tracker left the prescribed current plane")
    flat = xyz.reshape(-1, 3)
    pixels, _, _, inside = project(flat, probe, protocol, x, z, sector)
    return {
        "points_world_m": xyz,
        "points_xy_pixel": pixels.reshape(*xyz.shape[:-1], 2),
        "points_xz_m": ((flat - probe.origin_m) @ probe.rotation().T)[:, [0, 2]].reshape(
            *xyz.shape[:-1], 2
        ),
        "in_sector": inside.reshape(xyz.shape[:-1]),
        "component_id": components,
        "connected_rows": np.diff(components) == 0,
    }


def apparent_strains(xyz, reliable, connected, reference_index):
    """Engineering strain of the persistent 2D tracks, with one fixed reference."""
    values = {}
    for name, axis in (("longitudinal", 1), ("transmural", 2)):
        length = np.linalg.norm(np.diff(xyz, axis=axis), axis=-1)
        reference = length[reference_index]
        a = [slice(None)] * reliable.ndim
        b = a.copy()
        a[axis] = slice(None, -1)
        b[axis] = slice(1, None)
        support = reliable[tuple(a)] & reliable[tuple(b)]
        support &= support[reference_index][None] & (reference[None] > 1e-6)
        if name == "longitudinal":
            support &= connected[..., None]
        with np.errstate(divide="ignore", invalid="ignore"):
            strain = 100 * (length / reference - 1)
        strain[~support] = np.nan
        values[name + "_strain_pct"] = strain
        values[name + "_support"] = support
    return values


def track_sections(record, case, probe, arrays, projector, support_m, *, include_valves=True):
    """Shared native chamber/leaflet correspondence; scanner supplies projection only."""
    myo, boundary, chamber_faces = _topology(case)
    tracks = {}
    frames = []
    for time in arrays["geometry_time_s"]:
        index = int(np.argmin(abs(record.times - time)))
        if abs(record.times[index] - time) > 1e-9:
            raise ValueError("Trackers require exact accepted states")
        frame = record.frame(index)
        position = np.asarray(frame.position, dtype=float)
        tissue = plane_segments(position, boundary, probe)
        motion = LocalMotionBlend(position, myo)
        reference_map = None
        result = {}
        for chamber in CHAMBERS:
            curve = plane_segments(position, chamber_faces[chamber], probe)
            if not len(curve["xyz"]):
                continue
            if chamber not in tracks:
                if reference_map is None:
                    reference_map = idealised_reference_map(position, case, probe)
                grid = material_grid(
                    position,
                    case,
                    chamber,
                    probe,
                    reference_map=reference_map,
                    smooth_normals=chamber == "RV",
                )
                if grid is None:
                    continue
                xyz = track_grid(grid, position)
                order, components = orient_curve(xyz, grid["component"], probe)
                state = {
                    "nodes": grid["nodes"][order].reshape(-1, 4),
                    "weights": grid["weights"][order].reshape(-1, 4),
                    "components": components,
                }
                xyz = xyz[order]
                seed_nodes, seed_weights = motion.attach(xyz.reshape(-1, 3))
                state.update(
                    seed_nodes=seed_nodes,
                    seed_weights=seed_weights,
                    seed_points=xyz.copy(),
                    seed_positions=position.copy(),
                )
                correction = np.zeros((30, 5))
            else:
                state = tracks[chamber]
                rv = chamber == "RV"
                predicted = advect_in_plane(
                    state["seed_nodes"] if rv else state["motion_nodes"],
                    state["seed_weights"] if rv else state["motion_weights"],
                    position,
                    probe,
                ).reshape(30, 5, 3)
                xyz = predicted.copy()
                if rv:
                    xyz[:, 0] = closest_material_segments(
                        state["seed_points"][:, 0],
                        curve,
                        chamber_faces[chamber],
                        state["seed_positions"],
                    )
                    xyz[:, -1] = closest_material_segments(
                        state["seed_points"][:, -1], tissue, boundary, state["seed_positions"]
                    )
                    # Share the through-plane support correction across the row,
                    # preserving each depth's independent blended material motion.
                    fractions = np.linspace(0, 1, 5)[None, :, None]
                    xyz[:, 1:-1] += (
                        (1 - fractions) * (xyz[:, :1] - predicted[:, :1])
                        + fractions * (xyz[:, -1:] - predicted[:, -1:])
                    )[:, 1:-1]
                else:
                    xyz[:, 0], _, _ = closest_on_segments(predicted[:, 0], curve)
                    xyz[:, -1], _, _ = closest_on_segments(predicted[:, -1], tissue)
                flat = xyz.reshape(-1, 3)
                nodes, _weights = locate_tetrahedra(flat, position, myo, allow_missing=True)
                missing = nodes[:, 0] < 0
                if missing.any():
                    flat[missing], _, _ = closest_on_segments(flat[missing], tissue)
                state["nodes"], state["weights"] = locate_tetrahedra(flat, position, myo)
                xyz = np.einsum("ij,ijk->ik", state["weights"], position[state["nodes"]]).reshape(
                    30, 5, 3
                )
                correction = np.linalg.norm(xyz - predicted, axis=-1)
            state["motion_nodes"], state["motion_weights"] = motion.attach(xyz.reshape(-1, 3))
            tracks[chamber] = state
            result[chamber] = projector(xyz, state["components"])
            result[chamber].update(
                tracking_node_ids=state["nodes"].reshape(30, 5, 4).copy(),
                tracking_barycentric_weights=state["weights"].reshape(30, 5, 4).copy(),
                plane_constraint_correction_m=correction,
                motion_node_ids=state["motion_nodes"].reshape(30, 5, -1).copy(),
                motion_node_weights=state["motion_weights"].reshape(30, 5, -1).copy(),
            )
        for name, shell in record.static.shells.items() if include_valves else ():
            vertices = getattr(frame, f"shell_{name}_position_m")
            if vertices is None:
                raise ValueError(f"Missing accepted {name} shell sample")
            for leaflet in np.unique(shell.leaflet):
                key = f"valve_{name}_leaflet_{int(leaflet)}"
                faces = np.flatnonzero(shell.leaflet == leaflet)
                curve = plane_segments(vertices, shell.triangles[faces], probe)
                if not len(curve["xyz"]):
                    continue
                if key not in tracks:
                    grid = leaflet_grid(vertices, shell.triangles, faces, probe)
                    xyz = np.einsum(
                        "ij,ijk->ik", grid["barycentric_weights"], vertices[grid["node_ids"]]
                    )
                    order, components = orient_curve(xyz, grid["component_id"], probe)
                    state = {
                        "nodes": grid["node_ids"][order],
                        "weights": grid["barycentric_weights"][order],
                        "components": components,
                    }
                    xyz = xyz[order]
                    correction = np.zeros(30)
                else:
                    state = tracks[key]
                    predicted = advect_in_plane(state["nodes"], state["weights"], vertices, probe)
                    xyz, state["components"] = leaflet_coverage(
                        predicted,
                        vertices,
                        shell.triangles,
                        faces,
                        probe,
                        state["components"],
                        return_components=True,
                    )
                    xyz, chosen, alpha = closest_on_segments(xyz, curve)
                    state["nodes"] = shell.triangles[faces[curve["faces"][chosen]]]
                    state["weights"] = (1 - alpha[:, None]) * curve["weights"][chosen, 0] + alpha[
                        :, None
                    ] * curve["weights"][chosen, 1]
                    correction = np.linalg.norm(xyz - predicted, axis=-1)
                tracks[key] = state
                result[key] = projector(xyz, state["components"])
                result[key].update(
                    tracking_node_ids=state["nodes"].copy(),
                    tracking_barycentric_weights=state["weights"].copy(),
                    plane_constraint_correction_m=correction,
                )
        frames.append(result)
        print(
            f"TRACK {len(frames)}/{len(arrays['time_s'])} t={time:.6f}", flush=True, file=sys.stderr
        )
    report = {}
    entities = sorted(set().union(*(f.keys() for f in frames)))
    for key in entities:
        example = next(f[key] for f in frames if key in f)
        for field, value in example.items():
            dtype = bool if value.dtype.kind == "b" else int if value.dtype.kind in "iu" else float
            fill = False if dtype is bool else -1 if dtype is int else np.nan
            arrays[f"inplane_{key}_{field}"] = np.stack(
                [
                    f[key][field] if key in f else np.full(value.shape, fill, dtype=dtype)
                    for f in frames
                ]
            )
        prefix = f"inplane_{key}_"
        correction = arrays[prefix + "plane_constraint_correction_m"]
        reliable = np.isfinite(correction) & (correction <= support_m)
        xyz = arrays[prefix + "points_world_m"]
        # A coalesced pair cannot be two distinct ideal tracked features. Retain
        # latent coordinates/attachments, but withhold the ambiguous image label.
        for axis in [1, 2] if key in CHAMBERS else [1]:
            distance = np.linalg.norm(np.diff(xyz, axis=axis), axis=-1)
            duplicate = distance < 1e-6
            following = [slice(None)] * reliable.ndim
            following[axis] = slice(1, None)
            reliable[tuple(following)] &= ~duplicate
        arrays[prefix + "tracking_reliable"] = reliable
        arrays[prefix + "points_xy_pixel"][~reliable] = np.nan
        arrays[prefix + "points_xz_m"][~reliable] = np.nan
        if key in CHAMBERS:
            reference_index = int(
                np.argmin(abs(arrays["geometry_time_s"] - arrays["reference_time_s"]))
            )
            strain_values = apparent_strains(
                xyz, reliable, arrays[prefix + "connected_rows"], reference_index
            )
            arrays.update({prefix + name: value for name, value in strain_values.items()})
        present = np.array([key in f for f in frames])
        arrays[f"inplane_{key}_present"] = present
        report[key] = {
            "frames_present": int(present.sum()),
            "reliable_point_fraction": float(reliable.mean()),
            "maximum_support_correction_m": float(support_m),
            "frames": len(frames),
            "point_shape": list(example["points_world_m"].shape[:-1]),
            "maximum_plane_constraint_correction_mm": float(
                np.nanmax(arrays[f"inplane_{key}_plane_constraint_correction_m"]) * 1000
            ),
        }
    return arrays, report


def build_inplane(request_path, references, *, workers=None):
    request = json.loads(Path(request_path).read_text())
    folder = require_scanner_result(request["output"]["directory"], request["jobs"][0]["id"])
    metadata = json.loads((folder / "metadata.json").read_text())
    probe = USProbe(**metadata["probe"]["pose"])
    protocol = USProtocol.from_dict(metadata["protocol"])
    references = Path(references)
    with np.load(references / "material-contours.npz") as data:
        arrays = {
            k: data[k]
            for k in data.files
            if not k.startswith(("inplane_", "unregularized_inplane_"))
        }
    with np.load(folder / "bmode.npz") as data:
        if not np.array_equal(arrays["time_s"], data["frame_times_s"]) or not np.array_equal(
            arrays["geometry_time_s"], data["source_geometry_times_s"][:, 0]
        ):
            raise ValueError("Scanner and tracker geometry clocks differ")
    record = BeatRecord.open(request["source"]["run"])
    with np.load(Path(request["source"]["case"]) / "case.npz") as data:
        case = {k: data[k] for k in ("cells", "parameters", "triangles", "surface_ids")}
    x, z, _, sector = cartesian_geometry(protocol, probe)
    arrays, report = track_sections(
        record,
        case,
        probe,
        arrays,
        lambda xyz, components: _project(xyz, components, probe, protocol, x, z, sector),
        max(abs(x[1] - x[0]), abs(z[1] - z[0])),
    )
    temp = references / "material-contours.inplane.npz"
    np.savez_compressed(temp, **arrays)
    temp.replace(references / "material-contours.npz")
    path = references / "contours.json"
    document = json.loads(path.read_text())
    document["inplane"] = {
        "entities": report,
        "tracking": (
            "persistent initial point IDs, advanced by local affine 32-node myocardial motion "
            "projected in-plane; nearest current-plane tissue constraint; "
            "no per-frame equal-arc redistribution"
        ),
        "correspondence": (
            "model-advection reference for ideal 2D tissue/speckle tracking; "
            "explicit through-plane support corrections; not independently validated optical flow"
        ),
        "strain": (
            "Engineering strain of persistent 2D tracks, fixed acquired reference; "
            "original physical 3D material strain retained separately"
        ),
        "strain_reference_time_s": float(
            arrays["geometry_time_s"][
                int(np.argmin(abs(arrays["geometry_time_s"] - arrays["reference_time_s"])))
            ]
        ),
        "outside_sector": "retained; only echo overlay is clipped",
        "spatial_revision": 3,
        "myocardial_motion": "local affine moving least squares; 32 nearby native myocardial nodes",
        "myocardial_correspondence": (
            "RV: fixed seed-material neighbourhood, boundaries matched in seed material "
            "coordinates, through-plane correction shared across each transmural row; "
            "other chambers retain incremental current-section node blends"
        ),
        "valve_coverage": (
            "ordered current leaflet curves including both endpoints of each component"
        ),
        "tracking_support": (
            "Corrections larger than one Cartesian sample or coalesced features "
            "are withheld (NaN) from image labels, never grayed or redistributed; "
            "latent native coordinates and per-point reliability remain available"
        ),
    }
    path.write_text(json.dumps(document, indent=2) + "\n")
    from cardioforger.components.echo_tracker_smoothing import smooth_inplane

    return smooth_inplane(request_path, references)


def attach_inplane(store, arrays, report, view):
    """Link current-plane curves while keeping every original material array."""
    index = [
        e
        for e in store.attrs["arrays"]
        if not e["name"].startswith(("annotations/inplane_", "annotations/unregularized_inplane_"))
    ]
    links = []

    def put(path, value, dimensions, units):
        store.create_array(path, data=value, chunks=value.shape or (), overwrite=True)
        index.append(
            {
                "name": path,
                "role": "annotation",
                "representation": "model_derived",
                "units": units,
                "dimensions": dimensions,
                "shape": list(value.shape),
                "dtype": str(value.dtype),
            }
        )

    for key in report["entities"]:
        prefix = f"inplane_{key}_"
        chamber = key in CHAMBERS
        row_dims = ["wall_row", "wall_depth"] if chamber else ["point"]
        for field, dims, units in (
            ("points_world_m", ["time", *row_dims, "xyz"], "m"),
            ("points_xy_pixel", ["time", *row_dims, "xy"], "pixel"),
            ("in_sector", ["time", *row_dims], "bool"),
            ("component_id", ["time", "wall_row" if chamber else "point"], "index"),
            ("connected_rows", ["time", "segment"], "bool"),
            ("present", ["time"], "bool"),
            ("tracking_reliable", ["time", *row_dims], "bool"),
            (
                "tracking_node_ids",
                ["time", *row_dims, "tetrahedron_vertex" if chamber else "triangle_vertex"],
                "index",
            ),
            (
                "tracking_barycentric_weights",
                ["time", *row_dims, "tetrahedron_vertex" if chamber else "triangle_vertex"],
                "1",
            ),
            ("plane_constraint_correction_m", ["time", *row_dims], "m"),
            ("temporal_regularization_displacement_m", ["time", *row_dims], "m"),
        ):
            put("annotations/" + prefix + field, arrays[prefix + field], dims, units)
        if chamber:
            for name, units in (("motion_node_ids", "index"), ("motion_node_weights", "1")):
                put(
                    "annotations/" + prefix + name,
                    arrays[prefix + name],
                    ["time", *row_dims, "motion_neighbour"],
                    units,
                )
            for name, dims, units in (
                ("longitudinal_strain_pct", ["time", "wall_segment", "wall_depth"], "%"),
                ("transmural_strain_pct", ["time", "wall_row", "transmural_segment"], "%"),
                ("longitudinal_support", ["time", "wall_segment", "wall_depth"], "bool"),
                ("transmural_support", ["time", "wall_row", "transmural_segment"], "bool"),
            ):
                put("annotations/" + prefix + name, arrays[prefix + name], dims, units)
        else:
            for name, dims, units in (
                ("curve_order", ["time", "point"], "index"),
                ("curve_connected_rows", ["time", "segment"], "bool"),
            ):
                put("annotations/" + prefix + name, arrays[prefix + name], dims, units)
        path = "annotations/" + prefix + ("contour" if chamber else "points")
        points = arrays[prefix + "points_xz_m"].reshape(len(arrays["time_s"]), -1, 2)
        put(path, points, ["time", "point", "coordinate"], "m")
        store[path].attrs.update(
            coordinate_system="probe_xz",
            tracking_convention="temporally_regularized_current_section",
        )
        link = {
            "kind": "contour" if chamber else "points",
            "label": key.replace("_", " ") + " in-plane trackers",
            "target": {
                "type": "linked_panel",
                "semantic_id": view.lower(),
                "field": "contour_points" if chamber else "landmark_points",
            },
            "target_data": {"zarr_path": "data/2d_brightness_mode", "format": "zarr_array"},
            "time": {"zarr_path": "timestamps/2d_brightness_mode", "format": "zarr_array"},
            "value": {"zarr_path": path, "format": "zarr_array"},
            "tracking_convention": "temporally_regularized_current_section",
        }
        if chamber:
            link["group_layout"] = {"group_size": 5, "endo_index": 0, "outer_index": 4}
        links.append(link)
    for entry in list(index):
        key = entry["name"].removeprefix("annotations/")
        raw_key = "unregularized_" + key
        if key.startswith("inplane_") and raw_key in arrays:
            put("annotations/" + raw_key, arrays[raw_key], entry["dimensions"], entry["units"])
    manifest = dict(store.attrs["recording_manifest"])
    manifest["annotations"] = links
    manifest["annotation_type"] = "synthetic_inplane_speckle_tracking"
    synthetic = dict(store.attrs["synthetic"])
    synthetic["inplane_tracking"] = report
    synthetic["material_tracking_note"] = (
        "Original 3D material arrays and physical strain are retained separately; "
        "displayed/linked curves use current-plane geometry."
    )
    store.attrs.update(arrays=index, recording_manifest=manifest, synthetic=synthetic)


def upgrade_recording(request, references, recording, *, view, workers=4, smooth_only=False):
    import zarr

    document = json.loads((Path(references) / "contours.json").read_text())
    if smooth_only and document.get("inplane", {}).get("spatial_revision") == 3:
        from cardioforger.components.echo_tracker_smoothing import smooth_inplane

        arrays, report = smooth_inplane(request, references)
    else:
        arrays, report = build_inplane(request, references, workers=workers)
    store = zarr.open_group(str(recording), mode="a", zarr_format=2, use_consolidated=False)
    if not np.array_equal(store["timestamps/source_geometry"][:], arrays["geometry_time_s"]):
        raise ValueError("In-plane and EchoXFlow geometry clocks differ")
    attach_inplane(store, arrays, report, view)
    zarr.consolidate_metadata(str(recording))
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("request", type=Path)
    parser.add_argument("references", type=Path)
    parser.add_argument("recording", type=Path)
    parser.add_argument("--view", required=True, choices=("A4C", "A2C", "A3C"))
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--smooth-only", action="store_true")
    args = parser.parse_args()
    print(
        json.dumps(
            upgrade_recording(
                args.request,
                args.references,
                args.recording,
                view=args.view,
                workers=args.workers,
                smooth_only=args.smooth_only,
            ),
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
