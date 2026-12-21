"""Canonical echo acquisitions with material-attached transmural supervision.

The grid is a model reference, not an image-derived or clinical strain label.
Disconnected wall pieces retain separate component IDs; no valve caps are traced.
"""

import argparse
import json
from pathlib import Path

import numpy as np

from cardioforger.components.echo_valve_trackers import (
    attach_valve_arrays,
    build_valve_annotations,
)
from cardioforger.core.beat_record import BeatRecord
from cardioforger.core.hashing import file_sha256
from cardioforger.core.jsonio import write_json
from cardioforger.diagnostics.echo_strain import project
from cardioforger.flow.coarse_flow_geometry import LOCAL_FACES, _keys
from cardioforger.imaging.publication import (
    require_scanner_result,
    require_us_acquisition,
)
from cardioforger.imaging.us.ground_truth import cartesian_geometry
from cardioforger.imaging.us.motion import saved_state_plan
from cardioforger.imaging.us.protocol import USProbe, USProtocol

CHAMBERS = {"LV": 131, "RV": 130, "LA": 133, "RA": 132}
MYOCARDIUM = (30, 31, 32, 33)


def wall_segments(positions, triangles, surface_ids, cells, labels, chamber, probe):
    """Intersect only cavity faces with a true myocardial tetrahedron owner."""
    n = len(positions)
    faces = cells[:, LOCAL_FACES].reshape(-1, 3)
    keys = _keys(faces, n)
    order = np.argsort(keys)
    keys = keys[order]
    selected = np.flatnonzero(surface_ids == CHAMBERS[chamber])
    source = triangles[selected]
    source_keys = _keys(source, n)
    left = np.searchsorted(keys, source_keys)
    right = np.searchsorted(keys, source_keys, side="right")
    owned = right - left == 1
    owner = np.full(len(source), -1)
    owner[owned] = order[left[owned]] // 4
    wall = owned & np.isin(labels[np.maximum(owner, 0)], MYOCARDIUM)
    ids = selected[wall]
    source = triangles[ids]
    from cardioforger.components.echo_inplane_trackers import plane_segments

    section = plane_segments(positions, source, probe)
    endpoints, normals, edges = [], [], []
    for xyz, weights, face in zip(
        section["xyz"], section["weights"], section["faces"], strict=True
    ):
        tri = source[face]
        normal = np.cross(
            positions[tri[1]] - positions[tri[0]], positions[tri[2]] - positions[tri[0]]
        )
        normal -= np.dot(normal, probe.elevation_axis) * np.asarray(probe.elevation_axis)
        normal /= np.linalg.norm(normal)
        endpoints.append(xyz)
        normals.append(normal)
        pair = []
        for weight in weights:
            nodes = tri[np.flatnonzero(weight)]
            pair.append((int(nodes[0]), int(nodes[0])) if len(nodes) == 1 else tuple(sorted(nodes)))
        edges.append(pair)
    if not endpoints:
        return [], [], []
    # Deterministic chain ordering, with no spatially guessed joins across openings.
    adjacency = {}
    for i, pair in enumerate(edges):
        for edge in pair:
            adjacency.setdefault(edge, []).append(i)
    if any(len(v) > 2 for v in adjacency.values()):
        raise ValueError("Nonmanifold myocardial slice")
    remaining = set(range(len(edges)))
    chains = []
    while remaining:
        seed = min(remaining)
        component, pending = set(), [seed]
        while pending:
            i = pending.pop()
            if i in component:
                continue
            component.add(i)
            for edge in edges[i]:
                pending.extend(j for j in adjacency[edge] if j not in component)
        ends = [edge for i in component for edge in edges[i] if len(adjacency[edge]) == 1]
        start = min(ends) if ends else min(edge for i in component for edge in edges[i])
        current, chain = start, []
        unused = component.copy()
        while unused:
            candidates = [j for j in adjacency[current] if j in unused]
            if len(candidates) == 2 and not chain and not ends:
                candidates = [min(candidates)]
            if len(candidates) != 1:
                raise ValueError("Ambiguous myocardial contour ordering")
            i = candidates[0]
            forward = edges[i][0] == current
            a, b = endpoints[i] if forward else endpoints[i][::-1]
            chain.append((a, b, normals[i]))
            current = edges[i][1 if forward else 0]
            unused.remove(i)
        chains.append(chain)
        remaining -= component
    chains.sort(key=lambda c: tuple(((c[0][0] - probe.origin_m) @ probe.rotation().T)[[0, 2]]))
    return chains, int(wall.sum()), int((~wall).sum())


def ray_grid(point, direction, positions, cells, *, tolerance=1e-10):
    """Exact contiguous myocardial ray intervals and five tetrahedral attachments.

    Ends at the first tissue exit, including the opposite endocardium in septa.
    The outer point is therefore a myocardial edge, not always epicardium.
    """
    tetra = positions[cells]
    # Broad phase: reject tetrahedra whose box cannot intersect the short ray.
    end = point + direction * 0.05
    lower, upper = np.minimum(point, end) - tolerance, np.maximum(point, end) + tolerance
    keep = np.flatnonzero(
        np.all(tetra.max(1) >= lower, axis=1) & np.all(tetra.min(1) <= upper, axis=1)
    )
    tetra = tetra[keep]
    matrix = np.transpose(tetra[:, 1:] - tetra[:, :1], (0, 2, 1))
    inverse = np.linalg.inv(matrix)
    b = np.einsum("nij,nj->ni", inverse, point - tetra[:, 0])
    v = np.einsum("nij,j->ni", inverse, direction)
    b = np.column_stack((1 - b.sum(1), b))
    v = np.column_stack((-v.sum(1), v))
    lo, hi = np.zeros(len(keep)), np.full(len(keep), 0.05)
    for j in range(4):
        positive, negative, flat = v[:, j] > 1e-12, v[:, j] < -1e-12, abs(v[:, j]) <= 1e-12
        lo[positive] = np.maximum(lo[positive], -b[positive, j] / v[positive, j])
        hi[negative] = np.minimum(hi[negative], -b[negative, j] / v[negative, j])
        hi[flat & (b[:, j] < -tolerance)] = -1
    valid = (hi >= lo - tolerance) & (hi > tolerance)
    ids = np.flatnonzero(valid)
    ids = ids[np.argsort(lo[ids])]
    extent = 0.0
    for i in ids:
        if lo[i] > extent + tolerance:
            break
        extent = max(extent, hi[i])
    if extent < 1e-5 or extent >= 0.05 - tolerance:
        raise ValueError("No bounded contiguous myocardial wall along the slice normal")
    distances = np.linspace(0, extent, 5)
    chosen, weights = [], []
    for s in distances:
        hits = ids[(lo[ids] <= s + tolerance) & (hi[ids] >= s - tolerance)]
        if not len(hits):
            raise ValueError("Transmural grid has a gap in its tissue attachment")
        i = hits[0]
        w = b[i] + s * v[i]
        if w.min() < -1e-7:
            raise ValueError("Invalid myocardial barycentric attachment")
        w = np.maximum(w, 0)
        chosen.append(cells[keep[i]])
        weights.append(w / w.sum())
    return np.array(chosen), np.array(weights), extent


def idealised_reference_map(positions, case, probe, *, spacing_m=0.00025):
    """Complete native medial-plane tissue/cavity map, independent of scanner FOV."""
    from scipy.ndimage import binary_dilation, distance_transform_edt

    from cardioforger.imaging.us.ground_truth import (
        cavity_slice_mask,
        tetra_slice_labels,
    )

    labels = case["parameters"][:, 10].astype(int)
    myocardial = np.isin(labels, MYOCARDIUM)
    local = (positions - probe.origin_m) @ probe.rotation().T
    cavity_faces = case["triangles"][np.isin(case["surface_ids"], list(CHAMBERS.values()))]
    nodes = np.unique(np.r_[case["cells"][myocardial].ravel(), cavity_faces.ravel()])
    vertices = local[nodes][:, [0, 2]]
    lower = np.floor(vertices.min(0) / spacing_m) * spacing_m - 0.004
    upper = np.ceil(vertices.max(0) / spacing_m) * spacing_m + 0.004
    x = np.arange(lower[0], upper[0] + spacing_m / 2, spacing_m)
    z = np.arange(lower[1], upper[1] + spacing_m / 2, spacing_m)
    tissue, _ = tetra_slice_labels(local, case["cells"], np.where(myocardial, labels, 0), x, z)
    cavity, outer_index_fields = {}, {}
    for chamber, surface_id in CHAMBERS.items():
        mask = cavity_slice_mask(local, case["triangles"][case["surface_ids"] == surface_id], x, z)
        cavity[chamber] = mask
        if mask.any():
            outer = (tissue > 0) & binary_dilation((tissue == 0) & ~mask)
            if not outer.any():
                raise ValueError("Complete idealised map has no outer myocardial edge")
            _, outer_index_fields[chamber] = distance_transform_edt(~outer, return_indices=True)
    return {
        "x_m": x,
        "z_m": z,
        "myocardial_labels": tissue,
        "cavity": cavity,
        "outer_index_fields": outer_index_fields,
        "spacing_m": spacing_m,
    }


def map_wall_normal(point, reference_map, chamber, probe):
    """Direction to the nearest outer myocardial edge of the complete idealised map."""
    from scipy.ndimage import map_coordinates

    local = (point - probe.origin_m) @ probe.rotation().T
    x, z = reference_map["x_m"], reference_map["z_m"]
    sample = np.array([[(local[2] - z[0]) / (z[1] - z[0])], [(local[0] - x[0]) / (x[1] - x[0])]])
    row, column = [
        float(
            map_coordinates(field.astype(float), sample, order=0, mode="constant", cval=np.nan)[0]
        )
        for field in reference_map["outer_index_fields"][chamber]
    ]
    dx, dz = x[0] + column * (x[1] - x[0]) - local[0], z[0] + row * (z[1] - z[0]) - local[2]
    direction = dx * np.asarray(probe.lateral_axis) + dz * np.asarray(probe.axis)
    norm = np.linalg.norm(direction)
    if not np.isfinite(norm) or norm < 1e-8:
        raise ValueError("Idealised cavity map has no resolved outward normal")
    return direction / norm


def material_grid(
    positions, case, chamber, probe, rows=30, *, reference_map=None, smooth_normals=False
):
    """Equal arc length rows across every visible medial-plane myocardial chain."""
    cells = case["cells"]
    labels = case["parameters"][:, 10].astype(int)
    chains, wall_count, excluded = wall_segments(
        positions, case["triangles"], case["surface_ids"], cells, labels, chamber, probe
    )
    if not chains:
        return None
    if reference_map is None:
        reference_map = idealised_reference_map(positions, case, probe)
    segments = [segment for chain in chains for segment in chain]
    components = np.concatenate([np.full(len(chain), i) for i, chain in enumerate(chains)])
    lengths = np.array([np.linalg.norm(b - a) for a, b, _ in segments])
    cumulative = np.r_[0, np.cumsum(lengths)]
    # Bin centers avoid valve rims, where the transmural normal is undefined.
    targets = (np.arange(rows) + 0.5) / rows * cumulative[-1]
    indices = np.searchsorted(cumulative, targets, side="right") - 1
    nodes, weights, thickness, map_weights = [], [], [], []
    myocardial_cells = cells[np.isin(labels, MYOCARDIUM)]
    seed_points = np.array(
        [
            segments[i][0]
            + (target - cumulative[i]) / lengths[i] * (segments[i][1] - segments[i][0])
            for target, i in zip(targets, indices, strict=True)
        ]
    )
    mapped_normals = np.array(
        [map_wall_normal(p, reference_map, chamber, probe) for p in seed_points]
    )
    if smooth_normals:
        # Smooth the layout direction along each native chain once. This rounds
        # the RV septal/apical turn without bridging components or moving endo.
        for component in np.unique(components[indices]):
            ids = np.flatnonzero(components[indices] == component)
            distance = targets[ids, None] - targets[None, ids]
            blend = np.exp(-0.5 * (distance / 0.006) ** 2)
            mapped_normals[ids] = blend @ mapped_normals[ids] / blend.sum(1)[:, None]
        mapped_normals /= np.linalg.norm(mapped_normals, axis=1)[:, None]
    for row, (target, i) in enumerate(zip(targets, indices, strict=True)):
        a, b, normal = segments[i]
        point = a + (target - cumulative[i]) / lengths[i] * (b - a)
        mapped = mapped_normals[row]
        # Resolve sub-voxel corners against the exact containing myocardial volume.
        # The map's direction is preferred; every accepted row retains exact tissue support.
        for map_weight in (1.0, 0.75, 0.5, 0.25, 0.0):
            direction = map_weight * mapped + (1 - map_weight) * normal
            direction /= np.linalg.norm(direction)
            try:
                node, weight, width = ray_grid(point, direction, positions, myocardial_cells)
                break
            except ValueError:
                if map_weight == 0:
                    raise
        map_weights.append(map_weight)
        nodes.append(node)
        weights.append(weight)
        thickness.append(width)
    return {
        "nodes": np.array(nodes),
        "weights": np.array(weights),
        "component": components[indices],
        "thickness_m": np.array(thickness),
        "map_normal_weight": np.array(map_weights),
        "wall_faces": wall_count,
        "excluded_faces": excluded,
    }


def track_grid(grid, positions):
    return np.einsum("...j,...jk->...k", grid["weights"], positions[grid["nodes"]])


def build_annotations(request_path, output):
    request_path, output = Path(request_path), Path(output)
    request = json.loads(request_path.read_text())
    job = request["jobs"][0]
    folder = require_scanner_result(request["output"]["directory"], job["id"])
    scene = json.loads(Path(request["scenes"]["us"]).read_text())
    anatomy_layer = next(v for v in scene["layers"] if v["layer"] == "anatomy")
    require_us_acquisition(
        folder,
        protocol=job["protocol"],
        materials=job["materials"],
        acoustic_policy=anatomy_layer["spec"]["acoustic_policy"],
        attenuation_policy="material_paths",
    )
    metadata = json.loads((folder / "metadata.json").read_text())
    protocol = USProtocol.from_dict(metadata["protocol"])
    probe = USProbe(**metadata["probe"]["pose"])
    with np.load(folder / "bmode.npz") as data:
        times = data["frame_times_s"].copy()
        geometry_times = data["source_geometry_times_s"].copy()
        shape = data["frames"].shape
        extent = data["extent_m_left_right_bottom_top"].copy()
    if np.max(np.ptp(geometry_times, axis=1)) > 1e-10:
        raise ValueError("Material labels require frame-snapshot scanner geometry")
    x, z, _, sector = cartesian_geometry(protocol, probe)
    x = np.linspace(extent[0], extent[1], shape[2])
    z = np.linspace(extent[3], extent[2], shape[1])
    record = BeatRecord.open(request["source"]["run"])
    # Common reference for all chambers, within this acquired full beat.
    window = np.flatnonzero(
        (record.times >= times[0] - 1e-9)
        & (record.times < times[0] + max(0.8, len(times) * protocol.frame_interval_s) - 1e-9)
    )
    ref_index = int(window[np.argmax(record.series("circulation")[window, 0])])
    reference = np.asarray(record.frame(ref_index).position, dtype=float)
    case_path = Path(request["source"]["case"]) / "case.npz"
    grids, info = {}, {}
    with np.load(case_path) as case:
        reference_map = idealised_reference_map(reference, case, probe)
        for chamber in CHAMBERS:
            grid = material_grid(reference, case, chamber, probe, reference_map=reference_map)
            if grid is not None:
                grids[chamber] = grid
            info[chamber] = {"status": "tracked" if grid else "outside_reference_plane"}
    arrays = {
        "time_s": times,
        "geometry_time_s": geometry_times[:, 0],
        "reference_time_s": np.array(record.times[ref_index]),
    }
    lower, upper, fractions = saved_state_plan(geometry_times[:, 0], record.times, 0)
    frames = []
    cache = {}
    for left, right, fraction in zip(lower, upper, fractions, strict=True):
        cache = {i: p for i, p in cache.items() if i in (left, right)}
        for i in (left, right):
            if i not in cache:
                cache[i] = np.asarray(record.frame(int(i)).position, dtype=float)
        frames.append((1 - fraction) * cache[left] + fraction * cache[right])
    for chamber, grid in grids.items():
        xyz = np.stack([track_grid(grid, position) for position in frames])
        reference_xyz = track_grid(grid, reference)
        projections = [
            project(points.reshape(-1, 3), probe, protocol, x, z, sector) for points in xyz
        ]
        pixels = np.stack([p[0].reshape(30, 5, 2) for p in projections])
        elevation = np.stack([p[1].reshape(30, 5) for p in projections])
        support = np.stack([p[2].reshape(30, 5) for p in projections])
        inside = np.stack([p[3].reshape(30, 5) for p in projections])
        valid = inside & (support >= 0.1)
        connected = np.diff(grid["component"]) == 0
        ref_length = np.linalg.norm(np.diff(reference_xyz, axis=0), axis=-1)
        strain = 100 * (np.linalg.norm(np.diff(xyz, axis=1), axis=-1) / ref_length - 1)
        strain[:, ~connected] = np.nan
        ref_thickness = np.linalg.norm(np.diff(reference_xyz, axis=1), axis=-1)
        radial = 100 * (np.linalg.norm(np.diff(xyz, axis=2), axis=-1) / ref_thickness - 1)
        values = {
            "points_world_m": xyz,
            "points_xy_pixel": pixels,
            "points_xz_m": (xyz - probe.origin_m) @ probe.rotation().T,
            "elevation_m": elevation,
            "elevation_relative_amplitude": support,
            "in_sector": inside,
            "longitudinal_support": valid[:, 1:] & valid[:, :-1] & connected[None, :, None],
            "transmural_support": valid[:, :, 1:] & valid[:, :, :-1],
            "geometric_support": valid,
            "longitudinal_strain_pct": strain,
            "transmural_strain_pct": radial,
            "reference_world_m": reference_xyz,
            "node_ids": grid["nodes"],
            "barycentric_weights": grid["weights"],
            "map_normal_weight": grid["map_normal_weight"],
            "component_id": grid["component"],
            "connected_rows": connected,
        }
        arrays.update({f"{chamber}_{k}": v for k, v in values.items()})
        info[chamber].update(
            components=int(grid["component"].max() + 1),
            volume_refined_normals=int((grid["map_normal_weight"] < 1).sum()),
            supported_fraction=float(valid.mean()),
            minimum_wall_mm=float(grid["thickness_m"].min() * 1000),
            maximum_wall_mm=float(grid["thickness_m"].max() * 1000),
            wall_faces=grid["wall_faces"],
            excluded_cap_faces=grid["excluded_faces"],
        )
    valve_arrays, valve_report = build_valve_annotations(
        record, geometry_times[:, 0], record.times[ref_index], probe, protocol, x, z, sector
    )
    arrays.update(valve_arrays)
    output.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        output / "idealised-reference.npz",
        x_m=reference_map["x_m"],
        z_m=reference_map["z_m"],
        myocardial_labels=reference_map["myocardial_labels"],
        **{name + "_cavity": mask for name, mask in reference_map["cavity"].items()},
    )
    np.savez_compressed(output / "material-contours.npz", **arrays)
    report = {
        "schema": 3,
        "valves": valve_report,
        "valve_tracking": "30 immutable triangle-attached points per intersecting accepted leaflet",
        "reference_map": "complete idealised medial plane, including outside scanner sector",
        "reference_map_spacing_m": reference_map["spacing_m"],
        "wall_normal": (
            "nearest non-endocardial myocardial edge on the complete map; native-volume refinement"
        ),
        "request": str(request_path.resolve()),
        "request_sha256": file_sha256(request_path),
        "case_sha256": file_sha256(case_path),
        "scanner": str(folder),
        "reference_time_s": float(record.times[ref_index]),
        "chambers": info,
        "grid_shape": [len(times), 30, 5, 3],
        "row_order": (
            "equal total arc spacing over deterministic connected myocardial slice "
            "chains; bin centres exclude valve rims"
        ),
        "depth_order": (
            "0, 0.25, 0.5, 0.75, 1 from native cavity wall to first myocardial exit; "
            "septal outer edge may be opposite endocardium"
        ),
        "tracking": (
            "immutable tetrahedral barycentric material coordinates; reference plane never resliced"
        ),
        "strain": (
            "engineering strain percent in true 3D adjacent material segments; "
            "disconnected rows are NaN"
        ),
        "support": (
            "sector membership and TX/RX relative elevation amplitude >=0.1; geometric "
            "support is not acoustic visibility"
        ),
        "limitations": (
            "Model-derived supervision; no independent clinical validation. Caps "
            "excluded. Myocardium includes septa. Thin-wall and off-plane support "
            "retained explicitly."
        ),
    }
    write_json(output / "contours.json", report)
    from cardioforger.components.echo_inplane_trackers import build_inplane

    arrays, inplane = build_inplane(request_path, output)
    report["inplane"] = inplane
    return arrays, report


def export_recording(
    request_path, output, *, case_id, view, chest, device="cuda:0", reuse_annotations=False
):
    """Write EchoXFlow-2 beamspace B-mode, linked contours and explicit extensions."""
    import torch
    import zarr

    from cardioforger.imaging.us.coupling import apply as coupling

    output = Path(output)
    annotations = output / "references" / case_id / view
    if reuse_annotations:
        report = json.loads((annotations / "contours.json").read_text())
        if report["request_sha256"] != file_sha256(request_path):
            raise ValueError("Prepared annotations belong to another acquisition request")
        if "inplane" not in report:
            raise ValueError("Prepared annotations lack the in-plane tracking reference")
        if report["inplane"].get("spatial_revision") != 3:
            from cardioforger.components.echo_inplane_trackers import build_inplane

            arrays, report["inplane"] = build_inplane(request_path, annotations)
        else:
            from cardioforger.components.echo_tracker_smoothing import smooth_inplane

            arrays, report["inplane"] = smooth_inplane(request_path, annotations)
    else:
        arrays, report = build_annotations(request_path, annotations)
    folder = Path(report["scanner"])
    metadata = json.loads((folder / "metadata.json").read_text())
    protocol = USProtocol.from_dict(metadata["protocol"])
    probe = USProbe(**metadata["probe"]["pose"])
    with np.load(folder / "envelope.npz") as data:
        envelope = torch.from_numpy(data["envelope"]).to(device)
        exposure = float(data["exposure_reference"])
    radius = torch.linspace(
        protocol.near_m, protocol.depth_m, protocol.samples_axial, device=device
    )[:, None]
    if protocol.coupling_strength and torch.device(device).type != "cuda":
        raise ValueError("Replay canonical coupling with CUDA RNG; CPU draws differ")
    if protocol.coupling_strength:
        envelope = torch.stack(
            [
                coupling(
                    frame,
                    radius,
                    protocol.sector_angle_deg,
                    exposure,
                    protocol.coupling_strength,
                    seed=protocol.coupling_seed,
                )
                for frame in envelope
            ]
        )
    polar = (
        (
            1
            + (20 * torch.log10(envelope.clamp_min(1e-12) / exposure) + protocol.gain_db)
            / protocol.dynamic_range_db
        )
        .clamp(0, 1)
        .cpu()
        .numpy()
    )
    from cardioforger.imaging.us.engine import USEngine

    engine = USEngine.display_only(protocol, device=device)
    replay = torch.stack([engine.scan_convert(frame) for frame in envelope])
    replay = (
        (
            (
                1
                + (20 * torch.log10(replay.clamp_min(1e-12) / exposure) + protocol.gain_db)
                / protocol.dynamic_range_db
            ).clamp(0, 1)
            * engine.cartesian_mask
        )
        .cpu()
        .numpy()
    )
    with np.load(folder / "bmode.npz") as data:
        replay_error = float(np.max(abs(replay - data["frames"])))
    if replay_error > 2e-6:
        raise ValueError(
            f"Canonical polar replay differs from saved Cartesian scanner: {replay_error}"
        )
    recording_id = f"{case_id}-{view}"
    store_path = output / "exams" / case_id / (recording_id + ".zarr")
    if store_path.exists():
        raise FileExistsError(store_path)
    store = zarr.open_group(str(store_path), mode="w", zarr_format=2)
    index = []

    def put(name, data, dimensions, *, role="annotation", units="1", coordinate_system=None):
        data = np.asarray(data)
        chunks = (
            (1, *data.shape[1:])
            if role != "annotation" and dimensions and dimensions[0] == "time" and data.ndim > 1
            else data.shape or ()
        )
        store.create_array(name, data=data, chunks=chunks)
        entry = {
            "name": name,
            "role": role,
            "representation": "model_derived" if role == "annotation" else "sampled",
            "units": units,
            "dimensions": dimensions,
            "shape": list(data.shape),
            "dtype": str(data.dtype),
        }
        if coordinate_system:
            entry["coordinate_system"] = coordinate_system
        index.append(entry)

    put(
        "data/2d_brightness_mode",
        np.rint(polar * 255).astype(np.uint8),
        ["time", "range", "azimuth"],
        role="image",
        units="display_code",
        coordinate_system="polar",
    )
    put("timestamps/2d_brightness_mode", arrays["time_s"], ["time"], role="timestamps", units="s")
    put("coordinates/range_m", radius.cpu().numpy()[:, 0], ["range"], role="coordinates", units="m")
    put(
        "coordinates/azimuth_rad",
        np.linspace(-1, 1, protocol.lines) * np.deg2rad(protocol.sector_angle_deg) / 2,
        ["azimuth"],
        role="coordinates",
        units="rad",
    )
    with np.load(folder / "bmode.npz") as data:
        put(
            "derived/2d_brightness_mode_cartesian",
            np.rint(data["frames"] * 255).astype(np.uint8),
            ["time", "row", "column"],
            role="image",
            units="display_code",
            coordinate_system="cartesian",
        )
        extent = data["extent_m_left_right_bottom_top"].tolist()
    put(
        "timestamps/source_geometry",
        arrays["geometry_time_s"],
        ["time"],
        role="timestamps",
        units="s",
    )
    geometry = {
        "depth_start_m": protocol.near_m,
        "depth_end_m": protocol.depth_m,
        "tilt_rad": 0.0,
        "width_rad": float(np.deg2rad(protocol.sector_angle_deg)),
    }

    def ref(name):
        return {"zarr_path": name, "format": "zarr_array"}

    panels, links = [], []
    for chamber in CHAMBERS:
        if report["chambers"][chamber]["status"] != "tracked":
            continue
        prefix = f"annotations/{chamber}"
        # Standard linked-panel points are physical lateral/depth metres, row-major.
        points = arrays[f"{chamber}_points_xz_m"][..., [0, 2]].reshape(-1, 150, 2)
        put(
            prefix + "_contour",
            points,
            ["time", "point", "coordinate"],
            units="m",
            coordinate_system="probe_xz",
        )
        for key, dims, units in (
            ("points_world_m", ["time", "wall_row", "wall_depth", "xyz"], "m"),
            ("points_xy_pixel", ["time", "wall_row", "wall_depth", "xy"], "pixel"),
            ("geometric_support", ["time", "wall_row", "wall_depth"], "bool"),
            ("in_sector", ["time", "wall_row", "wall_depth"], "bool"),
            ("longitudinal_support", ["time", "wall_segment", "wall_depth"], "bool"),
            ("transmural_support", ["time", "wall_row", "transmural_segment"], "bool"),
            ("elevation_m", ["time", "wall_row", "wall_depth"], "m"),
            ("elevation_relative_amplitude", ["time", "wall_row", "wall_depth"], "1"),
            ("longitudinal_strain_pct", ["time", "wall_segment", "wall_depth"], "%"),
            ("transmural_strain_pct", ["time", "wall_row", "transmural_segment"], "%"),
            ("node_ids", ["wall_row", "wall_depth", "tetrahedron_vertex"], "index"),
            ("barycentric_weights", ["wall_row", "wall_depth", "tetrahedron_vertex"], "1"),
            ("component_id", ["wall_row"], "index"),
            ("map_normal_weight", ["wall_row"], "1"),
            ("connected_rows", ["wall_segment"], "bool"),
            ("reference_world_m", ["wall_row", "wall_depth", "xyz"], "m"),
        ):
            put(prefix + "_" + key, arrays[f"{chamber}_{key}"], dims, units=units)
        if not panels:
            panels.append(
                {
                    "role_id": view.lower(),
                    "view_code": view,
                    "geometry": geometry,
                    "frame_timestamps": ref("timestamps/2d_brightness_mode"),
                    "linked_recording": {
                        "recording_id": recording_id,
                        "recording_zarr_path": store_path.name,
                        "relative_zarr_path": store_path.name,
                        "frames_array_path": "data/2d_brightness_mode",
                        "timestamps_array_path": "timestamps/2d_brightness_mode",
                    },
                }
            )
        links.append(
            {
                "kind": "contour",
                "label": f"{chamber} material grid: 30 rows x 5 depths",
                "target": {
                    "type": "linked_panel",
                    "semantic_id": view.lower(),
                    "field": "contour_points",
                },
                "target_data": ref("data/2d_brightness_mode"),
                "time": ref("timestamps/2d_brightness_mode"),
                "value": ref(prefix + "_contour"),
                "group_layout": {"group_size": 5, "endo_index": 0, "outer_index": 4},
            }
        )
    store.attrs.update(
        {
            "schema_version": "EchoXFlow-2",
            "exam_id": case_id,
            "recording_id": recording_id,
            "content_types": ["2d_brightness_mode", "2d_left_ventricular_strain"],
            "arrays": index,
            "recording_manifest": {
                "manifest_type": "2d+strain",
                "schema_version": 4,
                "annotation_type": "synthetic_material_strain",
                "sectors": [
                    {
                        "role_id": "bmode",
                        "view_code": view,
                        "geometry": geometry,
                        "frames": ref("data/2d_brightness_mode"),
                        "frame_timestamps": ref("timestamps/2d_brightness_mode"),
                    }
                ],
                "linked_panels": panels,
                "annotations": links,
            },
            "synthetic": {
                "chest_id": chest,
                "heart_family": "native-case-" + report["case_sha256"][:16],
                "simulation_run": str(json.loads(Path(request_path).read_text())["source"]["run"]),
                "reference_time_s": report["reference_time_s"],
                "chambers": report["chambers"],
                "contour_group_size": 5,
                "contour_group_size_note": (
                    "All chambers use 5; deliberately differs from clinical AFIRV 3-point grouping"
                ),
                "cartesian_extent_m_left_right_bottom_top": extent,
                "probe": probe.to_dict(),
                "export_device": str(device),
                "nominal_frame_rate_hz": 1 / protocol.frame_interval_s,
                "snapshot_clock": protocol.snapshot_clock,
                "maximum_clock_quantisation_s": metadata["frames"].get(
                    "maximum_clock_quantisation_s", 0
                ),
                "cartesian_replay_max_abs_error": replay_error,
                "scanner": str(folder),
                "protocol_identity": protocol.identity(),
                "geometric_support_note": report["support"],
                "disconnected_rows": (
                    "Use component_id/connected_rows; generic contour plotting may bridge gaps"
                ),
                "beamspace": (
                    "Log display codes derived from canonical saved linear polar envelope "
                    "including canonical coupling; Cartesian scanner images retained "
                    "separately. Log/interpolation order differs from Cartesian scan "
                    "conversion."
                ),
            },
        }
    )
    attach_valve_arrays(store, arrays, report["valves"], view)
    from cardioforger.components.echo_inplane_trackers import attach_inplane

    attach_inplane(store, arrays, report["inplane"], view)
    zarr.consolidate_metadata(str(store_path))
    return {
        "recordings/exam_id": case_id,
        "recordings/recording_id": recording_id,
        "recordings/zarr_path": str(store_path.relative_to(output)),
        "recordings/modes": ["2d", "strain"],
        "recordings/content_types": ["2d_brightness_mode", "2d_left_ventricular_strain"],
        "recordings/frame_counts_by_content_type": {"2d_brightness_mode": len(arrays["time_s"])},
        "recordings/median_delta_time_by_content_type": {
            "2d_brightness_mode": float(np.median(np.diff(arrays["time_s"])))
            if len(arrays["time_s"]) > 1
            else protocol.frame_interval_s
        },
        "recordings/array_paths": [v["name"] for v in store.attrs["arrays"]],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("request", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--echoxflow", action="store_true")
    parser.add_argument("--reuse-annotations", action="store_true")
    parser.add_argument("--case-id")
    parser.add_argument("--view", choices=("PLAX", "A4C", "A2C", "A3C", "A5C"))
    parser.add_argument("--chest")
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    if args.echoxflow:
        if not all((args.case_id, args.view, args.chest)):
            parser.error("--echoxflow requires --case-id, --view and --chest")
        report = export_recording(
            args.request,
            args.output,
            case_id=args.case_id,
            view=args.view,
            chest=args.chest,
            device=args.device,
            reuse_annotations=args.reuse_annotations,
        )
    else:
        _, report = build_annotations(args.request, args.output)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
