"""Construct a compact groove-dominant fat field on a coronary-fitted CT heart (LPS mm)."""

import argparse
import json
import math
from pathlib import Path

import numpy as np
import pyvista as pv
from scipy.ndimage import binary_dilation, distance_transform_edt, gaussian_filter, map_coordinates
from scipy.spatial import cKDTree

from cardioforger.components.ct_mesh import coronary_atlas, coronary_course, coronary_ostia
from cardioforger.imaging.parts import SCENE_PART_IDS

# Adjacent blood pools supporting the course's anatomical groove.
GROOVES = {
    "RCA": (130, 132),
    "dRCA": (130, 132),
    "LCx": (131, 133),
    "LAD": (130, 131),
    "PDA": (130, 131),
    "Coronary sinus": (131, 133),
    "Middle cardiac vein": (130, 131),
    "Small cardiac vein": (130, 132),
}


def smoothstep(x):
    u = np.clip(x, 0, 1)
    return u * u * (3 - 2 * u)


def courses(tree):
    points = np.array(tree["points_lps_mm"])
    lookup = {s["id"]: i for i, s in enumerate(tree["segments"])}
    for course in tree["courses"]:
        idx = [lookup[edge] for edge in course["edges"]]
        path = np.concatenate([tree["branches"][i][int(j > 0) :] for j, i in enumerate(idx)])
        radius = np.concatenate(
            [tree["branch_radius_mm"][i][int(j > 0) :] for j, i in enumerate(idx)]
        )
        keep = path >= tree["wall_exit_node"]
        bridge = tree.get("bridge")
        if course["label"] == "LAD" and bridge:
            start, end = (np.flatnonzero(path == bridge[k]) for k in ("first_node", "last_node"))
            if len(start) and len(end):
                keep[start[0] : end[-1] + 1] = False
        pos = np.flatnonzero(keep)
        for inds in np.split(pos, np.flatnonzero(np.diff(pos) > 1) + 1):
            if len(inds) < 2:
                continue
            pts = points[path[inds]]
            a = coronary_course.arc(pts)
            if a[-1] < 0.2:
                continue
            along = np.linspace(0, a[-1], 1 + int(np.ceil(a[-1] / 0.3)))
            yield (
                course["label"],
                np.column_stack([np.interp(along, a, q) for q in pts.T]),
                np.interp(along, a, radius[inds]),
                along,
            )


def vascular_courses(model):
    """External centerline runs for fat support with outer radii, in mm."""
    for side in model["trees"]:
        for name, pts, lumen, along in courses(side):
            yield side["side"], name, pts, coronary_course.outer_radius(model, lumen), along
    for vein in model.get("veins", {}).get("courses", []):
        end = vein["external_stations"]
        pts = np.asarray(vein["points_lps_mm"])[:end]
        width = np.asarray(vein["outer_radius_mm"])[:end]
        arc = coronary_course.arc(pts)
        along = np.linspace(0, arc[-1], 1 + int(np.ceil(arc[-1] / 0.3)))
        yield (
            "venous",
            vein["name"],
            np.column_stack([np.interp(along, arc, v) for v in pts.T]),
            np.interp(along, arc, width),
            along,
        )


def tube_samples(model):
    points, radii = [], []
    for side in model["trees"]:
        nodes = np.asarray(side["points_lps_mm"])
        for path, values in zip(side["branches"], side["branch_radius_mm"], strict=True):
            line = nodes[path]
            arc = coronary_course.arc(line)
            stations = np.linspace(0, arc[-1], int(np.ceil(arc[-1] / 0.2)) + 1)
            points.append(np.column_stack([np.interp(stations, arc, v) for v in line.T]))
            radii.append(np.interp(stations, arc, coronary_course.outer_radius(model, values)))
    for vein in model.get("veins", {}).get("courses", []):
        line = np.asarray(vein["points_lps_mm"])
        arc = coronary_course.arc(line)
        stations = np.linspace(0, arc[-1], int(np.ceil(arc[-1] / 0.2)) + 1)
        points.append(np.column_stack([np.interp(stations, arc, v) for v in line.T]))
        radii.append(np.interp(stations, arc, vein["outer_radius_mm"]))
    return cKDTree(np.concatenate(points)), np.concatenate(radii)


def tube_margin(tree, radii, points):
    """Exact signed margin to sampled outer balls, including larger nearby courses."""
    count = min(24, len(radii))
    distances, indices = tree.query(points, k=np.arange(1, count + 1), workers=2)
    margin = (distances - radii[indices]).min(axis=1)
    if count == len(radii):
        return margin
    largest = float(np.max(radii))
    # Any unqueried ball can beat the current margin only inside this bound.
    candidates = np.flatnonzero(distances[:, -1] < largest + margin)
    if len(candidates):
        nearby = tree.query_ball_point(
            points[candidates],
            np.maximum(0, largest + margin[candidates]) + 1e-10,
            workers=2,
            return_sorted=False,
        )
        lookup = np.concatenate(nearby).astype(int, copy=False)
        rows = np.repeat(candidates, [len(group) for group in nearby])
        signed = np.linalg.norm(points[rows] - tree.data[lookup], axis=1) - radii[lookup]
        np.minimum.at(margin, rows, signed)
    return margin


def wrap_level(x, exterior, model, low, high, radius, step=0.85):
    """Positive inside the smooth rolling-ball envelope of the heart and coronary walls."""
    origin = low - radius - 4 * step
    dims = np.ceil((high + radius + 4 * step - origin) / step).astype(int) + 1
    grid = pv.ImageData(dimensions=dims, spacing=(step,) * 3, origin=origin)
    heart = pv.PolyData(x, np.c_[np.full(len(exterior), 3), exterior].ravel())
    solid = heart.voxelize_binary_mask(reference_volume=grid).active_scalars.astype(bool)
    tissue = solid.reshape(dims, order="F")
    signed_wall = (distance_transform_edt(tissue) - distance_transform_edt(~tissue)).astype(
        np.float32
    ) * step
    # A second, smooth heart-only surface limits how far the long extracardiac
    # vessel segments can pull the wrapping envelope away from local muscle.
    wall_envelope = gaussian_filter(signed_wall, 3.6 / step)
    for side in model["trees"]:
        outer = {
            **side,
            "branch_radius_mm": [
                coronary_course.outer_radius(model, r) for r in side["branch_radius_mm"]
            ],
        }
        for tube in coronary_course.labelled_tubes(outer, n_sides=24):
            solid |= tube.voxelize_binary_mask(reference_volume=grid).active_scalars.astype(bool)
    for vein in model.get("veins", {}).get("courses", []):
        tube = coronary_course.lumen_tube(
            np.array(vein["points_lps_mm"]), np.array(vein["outer_radius_mm"]), n_sides=24
        )
        solid |= tube.voxelize_binary_mask(reference_volume=grid).active_scalars.astype(bool)
    solid = solid.reshape(dims, order="F")
    # The inner offset of the outward dilation bridges concavities and preserves
    # convex anatomy. Both original surfaces are kept separately for material exclusion.
    dilated = distance_transform_edt(~solid) <= radius / step
    inner = (distance_transform_edt(dilated).astype(np.float32) - 0.5) * step - radius
    return origin, step, gaussian_filter(inner, 4.0 / step), wall_envelope, solid


def geometry(mesh, model, spacing):
    x, wall, exterior, _ = coronary_atlas.surface_arrays(mesh)
    env = coronary_atlas.Envelope(x, exterior)
    chambers = {
        tag: cKDTree(x[np.unique(mesh["triangles"][mesh["surface_ids"] == tag])])
        for tag in (130, 131, 132, 133)
    }
    walls, outer = tube_samples(model)
    groove_points = []
    arterial_points = []
    for _, name, pts, _, _ in vascular_courses(model):
        arterial_points.append(pts)
        adjacent = GROOVES.get(name)
        if adjacent is not None:
            a, b = (chambers[tag].query(pts)[0] for tag in adjacent)
            paired = smoothstep((19 - abs(a - b)) / 12) * smoothstep((36 - np.maximum(a, b)) / 12)
            groove_points.append(pts[paired > 0.5])
    groove = cKDTree(np.concatenate(groove_points))
    arteries = cKDTree(np.concatenate(arterial_points))
    # Use true exterior cardiac-wall triangles as the eligibility surface, so free walls
    # are available at higher volumes and the long extracardiac vessels are excluded.
    tissue = mesh["cells"][np.isin(mesh["labels"], (30, 31, 32, 33))]
    myocardial = np.all(np.isin(wall, np.unique(tissue)), axis=1)
    myo_tri = x[wall[myocardial]]
    myo = cKDTree(np.vstack((myo_tri.reshape(-1, 3), myo_tri.mean(axis=1))))
    low = myo_tri.min(axis=(0, 1)) - 14
    high = myo_tri.max(axis=(0, 1)) + 14
    origin, step, wrap, wall_envelope, solid = wrap_level(x, exterior, model, low, high, radius=34)
    # Narrow-band selection at coarse resolution; exact tissue distances below.
    outside = (distance_transform_edt(~solid).astype(np.float32) - 0.5) * step
    # Raster closure can classify external recesses of another fitted heart as
    # interior. Only cull distant exterior air here; exact signed queries handle
    # chamber interiors and narrow concavities alike.
    mask = outside < 12.5
    dims = np.ceil((high - low) / spacing).astype(int) + 1
    shape = tuple(dims)
    cost = np.full(shape, np.inf, np.float32, order="F")
    clearance = np.full(shape, -spacing * 2, np.float32, order="F")
    grooves = np.zeros(shape, bool, order="F")
    yz = np.indices(tuple(dims[1:])).reshape(2, -1).T
    for i in range(dims[0]):
        xyz = low + spacing * np.column_stack((np.full(len(yz), i), yz))
        coords = (xyz - origin) / step
        near = mask[tuple(coords.round().astype(int).T)]
        rows = np.flatnonzero(near)
        dist_myo = myo.query(xyz[rows], distance_upper_bound=13)[0]
        use = np.isfinite(dist_myo)
        rows = rows[use]
        if not len(rows):
            continue
        q = xyz[rows]
        heart = coronary_ostia.distances(env, q)
        to_wall = tube_margin(walls, outer, q)
        gap = np.minimum(heart, to_wall)
        groove_distance = groove.query(q)[0]
        artery_distance = arteries.query(q)[0]
        roof = map_coordinates(wrap, coords[rows].T, order=1, prefilter=False)
        # Only the smooth exterior sets the shape of the roof. Coronary calibre
        # sets the excluded artery volume, without adding a mound around its path.
        # Regional preference varies over entire banks rather than at vessel scale.
        groove_weight = np.exp(-0.5 * (groove_distance / 13.0) ** 2)
        wall_level = map_coordinates(wall_envelope, coords[rows].T, order=1, prefilter=False)
        max_roof = wall_level + 3.5 + 3.0 * groove_weight
        # Smooth minimum of the bank-spanning roof and the local outer allowance.
        roof = -np.logaddexp(-roof, -max_roof)
        regional = 5.5 * (1 - groove_weight)
        regional += 1.2 * (1 - np.exp(-0.5 * (artery_distance / 16.0) ** 2))
        bank_weight = smoothstep((13 - dist_myo[use]) / 6)
        fill = -roof + regional + 12 * (1 - bank_weight)
        y, z = yz[rows].T
        cost[i, y, z] = fill
        clearance[i, y, z] = gap
        grooves[i, y, z] = groove_distance < 12
    return low, spacing, cost, clearance, grooves


def fat_surface(origin, spacing, roof, gap, *, vessel_gap=None):
    """Clip the roof and solid constraints independently to retain subvoxel fat films."""
    dims = np.array(roof.shape)
    corners = np.array(
        [[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0], [0, 0, 1], [1, 0, 1], [1, 1, 1], [0, 1, 1]]
    )

    # A weak or oblique film may lie entirely between lattice samples. Keep a
    # cube if both bounding surfaces leave half-spaces in it, independent of
    # whether any single corner falls between them.
    def any_corner_positive(field):
        result = np.zeros(dims - 1, bool)
        for dx, dy, dz in corners:
            result |= field[dx : dx + dims[0] - 1, dy : dy + dims[1] - 1, dz : dz + dims[2] - 1] > 0
        return result

    constraints = {"roof": roof, "heart_clearance": gap}
    if vessel_gap is not None:
        constraints["vascular_clearance"] = vessel_gap
    active = np.logical_and.reduce([any_corner_positive(value) for value in constraints.values()])
    starts = np.stack(np.nonzero(active), axis=1)
    base = np.ravel_multi_index(starts.T, dims)
    offsets = corners @ np.array([dims[1] * dims[2], dims[2], 1])
    used, conn = np.unique((base[:, None] + offsets).ravel(), return_inverse=True)
    coords = origin + spacing * np.column_stack(np.unravel_index(used, dims))
    # Freudenthal decomposition: identical diagonals from the smaller corner of every face.
    pattern = np.array(
        [[0, 1, 2, 6], [0, 5, 1, 6], [0, 4, 5, 6], [0, 7, 4, 6], [0, 3, 7, 6], [0, 2, 3, 6]]
    )
    tets = conn.reshape(-1, 8)[:, pattern].reshape(-1, 4)
    grid = pv.UnstructuredGrid({pv.CellType.TETRA: tets}, coords)
    for name, values in constraints.items():
        samples = values.ravel()[used].astype(float)
        grid[name] = np.where(samples > 0, np.maximum(samples, 1e-5), np.minimum(samples, -1e-5))
    for name in constraints:
        grid = grid.clip_scalar(scalars=name, value=0.0, invert=False)
    mesh = grid.extract_surface().triangulate().clean()
    if mesh.n_open_edges:
        # Opposite traversals of a shared cut can differ at sub-nanometre scale.
        mesh = mesh.clean(tolerance=1e-6, absolute=True)
    surface = pv.PolyData(mesh.points, mesh.faces)
    if surface.n_open_edges:
        raise ValueError("Clipped fat solid has an open or nonmanifold surface")
    return surface


def deposit(fields, volume_ml):
    """Select one monotonically nested solid by total volume on this heart."""
    if not math.isfinite(volume_ml) or volume_ml < 0:
        raise ValueError("Total fat volume must be finite and nonnegative")
    origin, spacing, cost, clearance, grooves = fields
    active = np.isfinite(cost) & (clearance > 0)
    target = round(volume_ml * 1000 / spacing**3)
    scores = cost[active]
    if target >= len(scores):
        raise ValueError("Fat volume exceeds the prepared wrapping domain")
    if target:
        bounds = np.partition(scores, [target - 1, target])
        level = float((float(bounds[target - 1]) + float(bounds[target])) / 2)
    else:
        level = float(scores.min() - spacing)
    roof = np.maximum(level - cost, -2 * spacing).astype(np.float32)
    field = np.minimum(roof, clearance)
    inside = field > 0
    # Detect contact with the truncation surface of the sampled band. A larger
    # volume then needs a larger preparation, since its true outer shape is unknown.
    if inside.any() and np.any(binary_dilation(inside) & ~np.isfinite(cost)):
        raise ValueError("The requested volume reaches the edge of the prepared wrapping domain")
    volume_per_voxel = spacing**3 / 1000
    contour = fat_surface(origin, spacing, roof, clearance) if target else pv.PolyData()
    asset = dict(
        fat_level_mm=field.ravel(order="F"),
        wrap_level_mm=roof.ravel(order="F"),
        origin_lps_mm=origin,
        dimensions=field.shape,
        spacing_mm=spacing,
        sample_indices=np.flatnonzero(inside.ravel(order="F")),
        material_id=SCENE_PART_IDS["scene:epicardial_fat"],
    )
    return (
        asset,
        contour,
        dict(
            target_ml=volume_ml,
            enclosed_surface_ml=float(contour.volume / 1000) if target else 0.0,
            fat_volume_ml=float(inside.sum() * volume_per_voxel),
            groove_volume_ml=float((inside & grooves).sum() * volume_per_voxel),
            groove_definition=(
                "Within 12 mm of a coronary course between its two adjacent chambers."
            ),
            outer_level_offset_mm=level,
            open_edges=contour.n_open_edges,
            spacing_mm=spacing,
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mesh", type=Path)
    parser.add_argument("tree", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--fat-ml", type=float, nargs="+", default=[23.0])
    args = parser.parse_args()
    mesh = coronary_atlas.read_mesh(args.mesh)
    model = json.loads(args.tree.read_text())
    binding = args.tree.with_name("attachment.npz")
    if binding.is_file():
        with np.load(binding) as attachment:
            if not np.allclose(
                mesh["nodes"][attachment["nodes"]] * 1000,
                attachment["reference_mm"],
                rtol=0,
                atol=1e-6,
            ):
                parser.error("Coronary attachment belongs to another fitted heart")
    fields = geometry(mesh, model, 0.55)
    for volume in args.fat_ml:
        asset, surface, report = deposit(fields, volume)
        out = args.output / f"{volume:g}ml"
        out.mkdir(exist_ok=True, parents=True)
        np.savez_compressed(out / "fat-occupancy.npz", **asset)
        surface.save(out / "fat-surface.vtp")
        (out / "geometry.json").write_text(json.dumps(report, indent=2) + "\n")
        print(report, flush=True)
