"""Learn major coronary courses from reference labels and generate them on a fitted heart."""

import argparse
import json
from itertools import pairwise
from pathlib import Path

import numpy as np
import pyvista as pv
from scipy import ndimage
from scipy.interpolate import RBFInterpolator
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components, dijkstra
from scipy.spatial import cKDTree
from vtkmodules.vtkFiltersCore import vtkImplicitPolyDataDistance

from cardioforger.anatomy import vascular_geometry
from cardioforger.components.ct_mesh import (
    coronary_course,
    coronary_distal,
    coronary_ostia,
    coronary_reach,
    coronary_sinuses,
    coronary_territories,
    label_interfaces,
)
from cardioforger.components.ct_mesh.tetmesh import face_keys
from cardioforger.core.hashing import file_sha256

# Equal arclength stations give each donor one vote for the course and lumen calibre.
STATIONS = np.linspace(0, 1, 51)
GENERATION_SEEDS = (2, 4, 7)
LEGACY_GENERATOR = "atlas-v1"
SINUS_GENERATOR = "sinus-roots-v2"
EXIT_GENERATOR = "sinus-roots-v3"
CALIBRE_GENERATOR = "sinus-roots-v4"
GENERATORS = (LEGACY_GENERATOR, SINUS_GENERATOR, EXIT_GENERATOR, CALIBRE_GENERATOR)
SINUS_GENERATORS = (SINUS_GENERATOR, EXIT_GENERATOR, CALIBRE_GENERATOR)
EXIT_GENERATORS = (EXIT_GENERATOR, CALIBRE_GENERATOR)
"""Generator versions. ``atlas-v1`` (the original; a configuration without a generator key means it)
places each root at the lumen point nearest the donor-warped prior. ``sinus-roots-v2`` places the
left and right roots in their own aortic sinus (``coronary_sinuses``): target at the sector centre
and ``ROOT_HEIGHT_FRACTION`` of the sinus, candidates inside the window below, and a refusal when no
candidate or the finished root lies outside it. ``sinus-roots-v3`` takes the same window but judges
the place where the course leaves the aortic wall: the candidates are the exposed outer faces of the
root wall (label 40) inside the window, each with the lumen point nearest to it as root and a
takeoff node of the lattice beside it, so the ostial passage is the short straight crossing of the
wall, at most ``EXIT_ANGLE_CAP_DEG`` from the face normal and costed by it (``route_side``); v2 is
unchanged. ``sinus-roots-v4`` is v3 with the proximal calibre rule ``proximal_calibre``: the side's
radii scaled to the aortic annulus and the stem's profile monotone non-increasing from the
ostium."""
PROXIMAL_RADIUS_PER_ANNULUS = {"left": 0.17, "right": 0.16}
PROXIMAL_SCALE_RANGE = (0.75, 1.35)
PROXIMAL_PASSAGE_MM = 5.0
"""v4: the proximal (ostial) radius of a stem is ``PROXIMAL_RADIUS_PER_ANNULUS`` of the aortic
annulus radius, a ratio of diameters: left main 4.0 mm and right coronary 3.7 mm over an annulus
of 23 mm (angiographic and CT series report a left main of 3.5 to 5 mm, a proximal right
coronary of 3 to 4.5 mm and an annulus of 21 to 26 mm; from memory, medium confidence).
The donor tree's radii are all scaled by the one factor that brings its largest proximal stem
radius to that value, within ``PROXIMAL_SCALE_RANGE``; the stem profile is then the reverse running
maximum of the scaled profile, so it never widens along the stem toward the bifurcation (a proximal
artery tapers downstream)."""
EXIT_ANGLE_CAP_DEG = 45.0
EXIT_ANGLE_WEIGHT_MM = 3.0
"""v3: the passage from the lumen point to the takeoff node may make at most ``EXIT_ANGLE_CAP_DEG``
with the outward normal of its exit face; the entry cost gains ``EXIT_ANGLE_WEIGHT_MM`` per
unit of ``1 - cos(angle)`` (3 mm at 90 degrees), next to the passage length and the root's
distance from the donor prior."""
EXIT_NODE_REACH_MM = 20.0
"""v3: a face is a candidate when a lattice node lies within this distance of its exit point (the
point one stem radius and the lattice margin outside the face): the course continues from that
node."""
ROOT_WINDOW_AZIMUTH_DEG = 30.0
ROOT_WINDOW_HEIGHT = (0.45, 0.85)
ROOT_FINAL_AZIMUTH_DEG = 40.0
ROOT_FINAL_HEIGHT = (0.35, 0.95)
"""Window of the candidate takeoffs and the wider one the finished root (after the ostial passage
and the calibre fit) must still be in, as azimuth from the sector centre and height fraction."""
NEAREST_BAND = 0.25
"""Band of height fractions kept around the reachable exit nearest the target height (relax 2)."""
CALIBRE_FLOOR_FRACTION = 0.85
"""Fraction of the smallest reference stem radius the proximal lumen may follow a narrow passage
to in the relaxed attempts (the result records it in ``ostial_calibre_fit``)."""
RELAXED_SLACK_MM = 0.15
"""Lattice slack of the relaxed attempts (relax 1 and 2) in place of the nominal 0.55 mm."""
ROOT_SLIDE_MM = 30.0
"""Arc over which the learned stem course follows the moved root (it keeps its own end)."""


def read_mesh(path):
    with np.load(path) as z:
        mesh = {key: z[key] for key in ("nodes", "cells", "labels", "triangles", "surface_ids")}
        if "groups" in z:
            mesh["groups"] = z["groups"]
        return mesh


def landmarks(mesh):
    """Landmarks and a physical frame from four chamber surfaces and four annuli."""
    x = mesh["nodes"] * 1000
    regions = []
    for tag in (130, 131, 132, 133, 171, 172, 173, 174):
        vertices = np.unique(mesh["triangles"][mesh["surface_ids"] == tag])
        if not len(vertices):
            raise ValueError(f"Heart has no surface {tag}")
        regions.append(x[vertices])
    rv, lv, ra, la, mv, tv, av, pv_center = [v.mean(0) for v in regions]
    apex_dist = np.linalg.norm(regions[1] - mv, axis=1)
    apex = regions[1][apex_dist >= np.quantile(apex_dist, 0.98)].mean(0)
    up = (mv + tv) * 0.5 - apex
    scale = np.linalg.norm(up)
    up = up / scale
    right = rv - lv
    right -= right.dot(up) * up
    right /= np.linalg.norm(right)
    frame = np.stack([right, np.cross(up, right), up], axis=1)
    marks = np.array([rv, lv, ra, la, mv, tv, av, pv_center, apex])
    return av, frame, scale, (marks - av) @ frame / scale


def resample_branch(branch):
    points = np.asarray(branch["points_lps_mm"])
    arc = np.r_[0, np.cumsum(np.linalg.norm(np.diff(points, axis=0), axis=1))]
    arc /= arc[-1]
    line = np.column_stack([np.interp(STATIONS, arc, v) for v in points.T])
    # End-cap voxels artificially narrow the diameter near the segment ends.
    radius = np.interp(np.clip(STATIONS, 0.06, 0.94), arc, branch["radius_mm"])
    return line, radius


def geometry(tree):
    branches = tree["branches"]
    if len(branches) != 3:
        return None
    nonroot = {b["end"] for b in branches}
    stem = next((b for b in branches if b["start"] not in nonroot), None)
    if stem is None:
        return None
    daughters = [b for b in branches if b["start"] == stem["end"]]
    if len(daughters) != 2:
        return None
    pairs = [resample_branch(b) for b in [stem, *daughters]]
    return np.stack([p for p, _ in pairs]), np.stack([r for _, r in pairs])


def warp(source, target, points):
    return RBFInterpolator(source, target, kernel="thin_plate_spline", smoothing=0.004)(
        points.reshape(-1, 3)
    ).reshape(points.shape)


def learn(examples, *, exclude_case=None):
    """Fit every learned distribution from independent reference cases."""
    donors = []
    bend_samples = []
    excluded = False
    for mesh_path, line_path in examples:
        doc = json.loads(Path(line_path).read_text())
        case = int(doc["case"])
        if case == exclude_case:
            excluded = True
            continue
        if doc["mask_source"] != "reference":
            raise ValueError("Use reference coronary labels to train the atlas")
        if len(doc["trees"]) != 2:
            continue
        mesh = read_mesh(mesh_path)
        origin, frame, scale, marks = landmarks(mesh)
        x, _, faces, _ = surface_arrays(mesh)
        envelope = Envelope(x, faces)
        ordered = sorted(
            doc["trees"],
            key=lambda t: (np.asarray(t["root_lps_mm"]) - origin) @ frame[:, 0],
            reverse=True,
        )
        sides = []
        for tree in ordered:
            major = geometry(tree)
            if major is None:
                sides.append(None)
                continue
            lines, radius = major
            # The signed surface distance may be negative where CT and mesh disagree.
            # Smooth this measurement in the donor's physical coordinate system.
            gap = np.stack(
                [
                    ndimage.gaussian_filter1d(envelope.query(line)[0] - r - 0.3, 2)
                    for line, r in zip(lines, radius, strict=True)
                ]
            )
            branches = tree["branches"]
            ends = {b["end"] for b in branches}
            stem = next(b for b in branches if b["start"] not in ends)
            ordered_branches = [stem, *[b for b in branches if b["start"] == stem["end"]]]
            for j, b in enumerate(ordered_branches):
                if "lv_lumen_to_muscle_mm" in b:
                    track = coronary_course.arc(np.asarray(b["points_lps_mm"]))
                    measured = (
                        np.interp(STATIONS, track / track[-1], b["lv_lumen_to_muscle_mm"]) - 0.3
                    )
                    # Only LV muscle is labeled in native CT. Use near-wall
                    # measurements where CT and fitted envelope identify the same region.
                    paired = (measured < 8) & (np.abs(measured - gap[j]) < 4)
                    valid = paired | (gap[j] >= -0.1)
                    gap[j, paired] = np.maximum(0.0, measured[paired])
                    if valid.any():
                        gap[j] = np.interp(STATIONS, STATIONS[valid], gap[j, valid])
                    else:
                        gap[j] = np.full_like(gap[j], 0.6)
            bend_samples.extend(
                coronary_course.bend_samples(
                    np.asarray(b["points_lps_mm"]), np.asarray(b["radius_mm"])
                )
                for b in [*branches, *tree.get("side_branches", [])]
            )
            sides.append(
                (lines, radius, gap, [resample_branch(b) for b in tree.get("side_branches", [])])
            )
        donors.append((case, origin, frame, scale, marks, sides))
    if exclude_case is not None and not excluded:
        raise ValueError(f"Excluded case {exclude_case} is absent from the reference inputs")
    if len({d[0] for d in donors}) != len(donors):
        raise ValueError("Duplicate donor case")
    if len(donors) < 2:
        raise ValueError("Need at least two independent reference hearts")
    average = np.median([d[4] for d in donors], axis=0)
    sides = []
    for side in range(2):
        shapes = []
        radii = []
        ids = []
        gaps = []
        laterals = []
        for case, origin, frame, scale, marks, trees in donors:
            if trees[side] is None:
                continue
            shape, radius, gap, lateral = trees[side]
            gaps.append(gap / scale)
            laterals.append(
                [
                    dict(
                        line=warp(marks, average, (line - origin) @ frame / scale)
                        .round(6)
                        .tolist(),
                        radius=(r / scale).round(6).tolist(),
                    )
                    for line, r in lateral
                ]
            )
            shapes.append(warp(marks, average, (shape - origin) @ frame / scale))
            radii.append(radius / scale)
            ids.append(case)
        if len(shapes) < 2:
            raise ValueError("Insufficient branched donor trees")

        def mismatch(a, b):
            return np.linalg.norm(a - b, axis=-1).mean()

        def match_cost(a, b):
            return min(mismatch(a, b), mismatch(a, b[[0, 2, 1]]))

        medoid = min(
            range(len(shapes)), key=lambda i: sum(match_cost(shapes[i], s) for s in shapes)
        )
        for i, shape in enumerate(shapes):
            if mismatch(shapes[medoid], shape) > mismatch(shapes[medoid], shape[[0, 2, 1]]):
                shapes[i] = shape[[0, 2, 1]]
                radii[i] = radii[i][[0, 2, 1]]
                gaps[i] = gaps[i][[0, 2, 1]]
        layout = np.median(shapes, axis=0)
        radius = ndimage.gaussian_filter1d(np.median(radii, axis=0), 2, axis=1, mode="nearest")
        # Order the right marginal by its rightward tip and the LAD by its apical tip.
        if (side == 0 and layout[1, -1, 0] < layout[2, -1, 0]) or (
            side == 1
            and np.linalg.norm(layout[1, -1] - average[-1])
            < np.linalg.norm(layout[2, -1] - average[-1])
        ):
            order = [0, 2, 1]
        else:
            order = [0, 1, 2]
        sides.append(
            dict(
                layout=layout[order].tolist(),
                radius=radius[order].tolist(),
                donors=ids,
                donor_scale_mm=[float(next(d[3] for d in donors if d[0] == case)) for case in ids],
                donor_gaps=np.round(np.asarray(gaps)[:, order], 6).tolist(),
                donor_laterals=laterals,
                donor_layouts=np.round(np.asarray(shapes)[:, order], 6).tolist(),
                donor_radii=np.round(np.asarray(radii)[:, order], 6).tolist(),
            )
        )
    atlas = dict(
        schema=2,
        landmarks=average.tolist(),
        sides=sides,
        bend_model=coronary_course.learn_bends(bend_samples),
    )
    if exclude_case is not None:
        atlas["fit_provenance"] = dict(
            training_cases=[donor[0] for donor in donors],
            excluded_case=exclude_case,
        )
    return atlas


def surface_arrays(mesh):
    x, t = mesh["nodes"] * 1000, mesh["cells"]
    dual = label_interfaces.Dual(t, len(x))
    f = dual.boundary_nodes
    tags = mesh["surface_ids"]
    tri = mesh["triangles"]
    lumen = tri[np.isin(tags, (130, 131, 132, 133, 175, 178))]
    ext = ~np.isin(face_keys(f, len(x)), face_keys(lumen, len(x)))
    wall = f[ext]
    caps = tri[np.isin(tags, (176, 177, 181, 182, 183, 184, 185, 186))]
    return x, wall, np.vstack((wall, caps)), dual


class Envelope:
    """Signed outer-envelope distance including the chamber interiors."""

    def __init__(self, x, faces):
        surface = pv.PolyData(x, np.column_stack([np.full(len(faces), 3), faces]).ravel())
        oriented = surface.compute_normals(
            auto_orient_normals=True, consistent_normals=True, split_vertices=False
        )
        self.distance = vtkImplicitPolyDataDistance()
        self.distance.SetInput(oriented)

    def query(self, points):
        signed = np.empty(len(points))
        direction = np.zeros_like(points)
        nearest = [0.0, 0.0, 0.0]
        for i, p in enumerate(points):
            signed[i] = self.distance.EvaluateFunctionAndGetClosestPoint(p, nearest)
            if abs(signed[i]) > 1e-8:
                direction[i] = (p - nearest) / signed[i]
            else:
                self.distance.EvaluateGradient(p, direction[i])
        return signed, direction


def face_frame(corners):
    u = corners[:, 1] - corners[:, 0]
    v = corners[:, 2] - corners[:, 0]
    n = np.cross(u, v)
    u = u / np.linalg.norm(u, axis=1)[:, None]
    n = n / np.linalg.norm(n, axis=1)[:, None]
    return np.stack([u, np.cross(n, u), n], axis=1)


def bind_surface(x, faces, points):
    """Bind a nearest material point and store its coronary offset in the local wall frame."""
    poly = pv.PolyData(x, np.column_stack([np.full(len(faces), 3), faces]).ravel())
    ids, nearest = poly.find_closest_cell(points, return_closest_point=True)
    tri = faces[ids]
    corners = x[tri]
    frame = face_frame(corners)
    edges = corners[:, 1:] - corners[:, :1]
    gram = edges @ edges.transpose(0, 2, 1)
    uv = np.linalg.solve(gram, (edges @ (nearest - corners[:, 0])[:, :, None]))[:, :, 0]
    bary = np.column_stack([1 - uv.sum(1), uv])
    offset = np.einsum("ijk,ik->ij", frame, points - nearest)
    return tri, bary, offset


def move_surface(node_positions_mm, tri, bary, offset):
    """Carry the material footpoint with the heart; rotate its offset with the wall."""
    corners = node_positions_mm[tri]
    return (bary[:, :, None] * corners).sum(1) + np.einsum(
        "ij,ijk->ik", offset, face_frame(corners)
    )


def segment_clear(x, y, ra, rb, envelope, wall_mm, gap_mm):
    length = np.linalg.norm(y - x)
    t = np.linspace(0, 1, max(3, int(np.ceil(length / 0.3)) + 1))[:, None]
    # At endpoints the caller already checked the local calibre; interpolate it.
    r = ra * (1 - t[:, 0]) + rb * t[:, 0]
    sd = np.fromiter((envelope.distance.EvaluateFunction(v) for v in (1 - t) * x + t * y), float)
    return bool(np.all(sd >= r + wall_mm + gap_mm - 0.1))


def smooth_course(points, radii, envelope, wall_mm, gap_mm):
    """Round the lattice path while retaining clearance for the complete wall."""
    curve = np.column_stack([points, radii])
    # Shortcut short runs of lattice edges only when the entire chord is clear.
    coarse = [curve[0]]
    i = 0
    while i < len(curve) - 1:
        for j in range(min(i + 6, len(curve) - 1), i, -1):
            if segment_clear(
                curve[i, :3], curve[j, :3], curve[i, 3], curve[j, 3], envelope, wall_mm, gap_mm
            ):
                break
        coarse.append(curve[j])
        i = j
    for _ in range(3):
        rounded = [coarse[0]]
        for prev, corner, nxt in zip(coarse[:-2], coarse[1:-1], coarse[2:], strict=True):
            before = 0.25 * prev + 0.75 * corner
            after = 0.25 * nxt + 0.75 * corner
            if segment_clear(before[:3], after[:3], before[3], after[3], envelope, wall_mm, gap_mm):
                rounded.extend([before, after])
            else:
                rounded.append(corner)
        coarse = [*rounded, coarse[-1]]
    dense = [coarse[0]]
    for u, v in pairwise(coarse):
        steps = max(1, int(np.ceil(np.linalg.norm(v[:3] - u[:3]))))
        dense.extend(np.linspace(u, v, steps + 1)[1:])
    return np.asarray(dense)


def ostial_obstacles(mesh, x, dual):
    """Boundary of all solid cells except the traversable aortic wall."""
    aortic = label_interfaces.arterial_lumen_owner(mesh, dual) == 175
    faces = np.concatenate(
        (
            dual.boundary_nodes[~aortic[dual.boundary_cells]],
            dual.face_nodes[aortic[dual.a] != aortic[dual.b]],
        )
    )
    return Envelope(x, faces)


def exit_outside_window(row, side, final, *, root=False):
    """Whether a located point (``coronary_sinuses.SinusFrame.locate``) lies outside the sinus
    window the generator refuses a takeoff for: not in the sector of ``side``, more than
    ``ROOT_FINAL_AZIMUTH_DEG`` from its center, or, when ``final`` (a height-fraction range, None =
    no height is held) is given, outside it (``root`` points may lie 0.25 below it). The one
    definition: the generator's check and the QA's report-only warning on delivered exits use it."""
    return bool(
        row["sector"] != side
        or abs(row["azimuth_from_centre_deg"]) > ROOT_FINAL_AZIMUTH_DEG
        or (
            final is not None
            and not final[0] - (0.25 if root else 0.0) <= row["height_fraction"] <= final[1]
        )
    )


def route_side(
    shape,
    radius,
    envelope,
    aorta,
    wall_mm,
    gap_mm,
    detail,
    gaps,
    *,
    root_window=None,
    slack_mm=0.55,
    exits=None,
    chosen=None,
):
    """Fit a connected Y graph by minimizing three path costs at one shared junction.

    ``exits`` (``sinus-roots-v3``: ``(face centroids mm, outward unit normals)`` of the exposed
    root wall) makes the takeoff candidates the faces inside ``root_window`` that have a lattice
    node within reach, with the lumen point nearest each face as its root and the angle of the
    passage to the face normal capped and costed; ``chosen`` (a dict) receives the face and the
    angle of the winning candidate."""
    # The distance field narrows the search to the epicardium near the learned course.
    # Exact triangle distances guard the final edges, independently of the voxel stencil.
    spacing = 1.5
    prior = shape.reshape(-1, 3)
    lo = np.floor((prior.min(0) - 32) / spacing) * spacing
    hi = prior.max(0) + 32
    dims = np.ceil((hi - lo) / spacing).astype(int)
    band = lo + spacing * np.indices(dims).reshape(3, -1).T
    band = band[cKDTree(prior).query(band)[0] < 32]
    sdf = np.fromiter((envelope.distance.EvaluateFunction(q) for q in band), float, count=len(band))
    margin = wall_mm + gap_mm + slack_mm
    closest = cKDTree(prior).query(band)[1]
    local_radius = radius.ravel()[closest]
    good = (sdf >= local_radius + margin) & (sdf < 13)
    local_radius = local_radius[good]
    points = band[good]
    sdf = sdf[good]
    lookup = cKDTree(points)
    a, b = lookup.query_pairs(spacing * 1.74, output_type="ndarray").T
    length = np.linalg.norm(points[a] - points[b], axis=1)
    # A signed distance is 1-Lipschitz. Only edges close to the wall need
    # explicit midpoint checks to bound the whole interval.
    threshold = np.maximum(local_radius[a], local_radius[b]) + wall_mm + gap_mm
    safe = (sdf[a] + sdf[b] - length) / 2 >= threshold
    close = np.flatnonzero(~safe)
    mid = (points[a[close]] + points[b[close]]) / 2
    mid_sd = np.fromiter(
        (envelope.distance.EvaluateFunction(q) for q in mid), float, count=len(mid)
    )
    safe[close] = (
        mid_sd + np.minimum(sdf[a[close]], sdf[b[close]]) - length[close] / 2
    ) / 2 >= threshold[close]
    a, b, length = a[safe], b[safe], length[safe]
    n = len(points)
    row = np.r_[a, b]
    col = np.r_[b, a]
    landmark = shape[0, -1]
    root_prior = shape[0, 0]
    _, component = connected_components(
        coo_matrix((np.ones(len(row)), (row, col)), shape=(n, n)), directed=False
    )
    exterior = np.flatnonzero(component == np.bincount(component).argmax())
    exterior_lookup = cKDTree(points[exterior])
    takeoff = (
        exterior[exterior_lookup.query_ball_point(root_prior, 35.0)]
        if exits is None
        else exterior[:0]
    )
    if exits is None and not len(takeoff):
        raise ValueError("No connected coronary takeoff near the aorta")
    # Restrict the ostial candidates to the local ascending lumen. The nearest
    # point on the entire aorta can belong to another limb in a cropped arch.
    roots0 = aorta.find_closest_cell(root_prior[None], return_closest_point=True)[1]
    tri = aorta.faces.reshape(-1, 4)[:, 1:]
    aortic_points = aorta.points
    local = tri[np.min(np.linalg.norm(aortic_points[tri] - roots0[0], axis=2), axis=1) < 9]
    proximal = pv.PolyData(aortic_points, np.column_stack([np.full(len(local), 3), local]).ravel())
    angle_cost = 0.0
    if exits is not None:
        faces, normals = exits
        near_prior = np.linalg.norm(faces - root_prior, axis=1) < 35.0
        faces, normals = faces[near_prior], normals[near_prior]
        offset = float(radius[0, 0]) + margin  # as clear of the other tissue as a lattice node is
        exit_points = faces + normals * offset
        clear = (
            np.fromiter(
                (envelope.distance.EvaluateFunction(q) for q in exit_points),
                float,
                count=len(exit_points),
            )
            >= offset - 0.05
        )
        gap, nearest = exterior_lookup.query(exit_points)
        reachable = gap <= EXIT_NODE_REACH_MM
        takeoff = exterior[nearest]
        _, roots = proximal.find_closest_cell(faces, return_closest_point=True)
        passage = exit_points - roots
        tract = np.linalg.norm(passage, axis=1)
        cosine = (passage * normals).sum(1) / np.maximum(tract, 1e-9)
        straight = cosine >= np.cos(np.radians(EXIT_ANGLE_CAP_DEG))
        valid = clear & reachable & straight  # what a candidate must be, whatever the window step
        inside = valid if root_window is None else root_window(faces, valid)
        if not inside.any():
            raise ValueError(
                "No coronary takeoff inside the sinus window of the aortic root "
                f"({len(faces)} exposed faces near the root prior: {int(clear.sum())} with a clear "
                f"exit point, {int((clear & reachable).sum())} within {EXIT_NODE_REACH_MM:.0f} mm "
                f"of a lattice node, {int(valid.sum())} within {EXIT_ANGLE_CAP_DEG:.0f} degrees of "
                "the wall normal, none in the window)"
            )
        faces, takeoff, roots = faces[inside], takeoff[inside], roots[inside]
        exit_points, tract, cosine = exit_points[inside], tract[inside], cosine[inside]
        angle_cost = EXIT_ANGLE_WEIGHT_MM * (1.0 - cosine)
    else:
        _, roots = proximal.find_closest_cell(points[takeoff], return_closest_point=True)
        tract = np.linalg.norm(roots - points[takeoff], axis=1)
    if root_window is not None and exits is None:
        # sinus-roots-v2: only takeoffs whose exterior node lies inside the declared window of the
        # sinus (azimuth from the sector center, height fraction) can leave the root
        inside = root_window(points[takeoff])
        if not inside.any():
            raise ValueError("No coronary takeoff inside the sinus window of the aortic root")
        takeoff, roots, tract = takeoff[inside], roots[inside], tract[inside]
    origin_error = np.linalg.norm(roots - root_prior, axis=1)
    entry_cost = tract + 0.65 * origin_error + angle_cost
    local_entry = entry_cost <= entry_cost.min() + 1.5
    if exits is not None:  # the cheapest candidate of a node comes first
        local_entry = np.flatnonzero(local_entry)
        local_entry = local_entry[np.argsort(entry_cost[local_entry], kind="stable")]
        candidate_faces, candidate_cosine = faces[local_entry], cosine[local_entry]
        candidate_exits = exit_points[local_entry]
    takeoff, roots = takeoff[local_entry], roots[local_entry]
    attachment_cost = 6 * entry_cost[local_entry]
    distances = []
    predecessors = []
    tips = []
    for i, line in enumerate(shape):
        deviation, station = cKDTree(line).query(points)
        excess = sdf - radius[i, station] - wall_mm - np.maximum(gaps[i, station], gap_mm + 0.4)
        penalty = 1 + (deviation / 3.5) ** 2 + (excess / 2.2) ** 2
        weights = length * (penalty[a] + penalty[b]) / 2
        if i == 0:
            graph = coo_matrix(
                (
                    np.r_[weights, weights, attachment_cost],
                    (np.r_[row, np.full(len(takeoff), n)], np.r_[col, takeoff]),
                ),
                shape=(n + 1, n + 1),
            ).tocsr()
            source = n
        else:
            graph = coo_matrix((np.tile(weights, 2), (row, col)), shape=(n, n)).tocsr()
            source = int(exterior[exterior_lookup.query(line[-1])[1]])
            tips.append(source)
        d, pred = dijkstra(graph, indices=source, return_predecessors=True)
        distances.append(d[:n])
        predecessors.append(pred)
    # Optimize the junction jointly: independently routed daughters can double back
    # around opposite walls or duplicate a long stretch of the main stem.
    cost = np.sum(distances, axis=0) + 2 * np.linalg.norm(points - landmark, axis=1)
    cost[tips] = np.inf
    if not np.isfinite(cost).any():
        raise ValueError("No connected exterior coronary bifurcation")
    junction = int(cost.argmin())
    paths = []
    curves = []
    widths = []
    for i, pred in enumerate(predecessors):
        index = junction
        ids = [index]
        while pred[index] >= 0:
            index = int(pred[index])
            ids.append(index)
        if i == 0:
            ids = ids[-2::-1]
            if len(ids) == 1:
                # The ostial tract itself may be the complete proximal stem.
                course = np.array([np.r_[points[ids[0]], radius[:, 0].max()]])
            winner = np.flatnonzero(takeoff == ids[0])[0]
            root = roots[winner]
            if exits is not None:
                exit_point = candidate_exits[winner]
            if exits is not None and chosen is not None:
                chosen["face"] = candidate_faces[winner]
                chosen["angle_deg"] = float(
                    np.degrees(np.arccos(np.clip(candidate_cosine[winner], -1, 1)))
                )
        if len(ids) > 1 or (i == 0 and exits is not None):
            q = points[ids] if i or exits is None else np.vstack([exit_point, points[ids]])
            arc = np.r_[0, np.cumsum(np.linalg.norm(np.diff(q, axis=0), axis=1))]
            r = np.interp(arc / arc[-1], STATIONS, radius[i])
            r[-1 if i == 0 else 0] = max(radius[0, -1], radius[1, 0], radius[2, 0])
            course = smooth_course(q, r, envelope, wall_mm, gap_mm + 0.25)
            course = coronary_course.conform(
                course, detail[i], gaps[i], envelope, wall_mm, gap_mm, fixed_end=i == 0
            )
        if i == 0:
            course = np.vstack([np.r_[root, course[0, 3]], course])
            shared = len(course) - 1
            path = np.arange(len(course))
        else:
            course = course[1:]
            path = np.r_[shared, np.arange(len(curves), len(curves) + len(course))]
        paths.append(path)
        curves.extend(course[:, :3])
        widths.extend(course[:, 3])
    p = np.asarray(curves)
    return p, np.asarray(widths), paths, float(np.linalg.norm(p[1] - p[0]))


def _seeded_donor(atlas, seed):
    """``(rng, donor)``: the generator of ``seed`` (7 without one) after it has chosen the paired
    reference donor of the tree."""
    shared = sorted(set.intersection(*(set(s["donors"]) for s in atlas["sides"])))
    if not shared:
        raise ValueError("No paired reference donor for seeded variation")
    rng = np.random.default_rng(7 if seed is None else seed)
    return rng, int(rng.choice(shared))


def donor_of_seed(atlas, seed):
    """The reference donor case whose course and calibre the tree of ``seed`` blends in."""
    return _seeded_donor(atlas, seed)[1]


def _exposed_wall_centroids(mesh, x, dual, label=40):
    """Centroids (mm) of the outer faces of the cells of ``label`` (the arterial wall) that border
    no other tissue of the heart mesh: the wall the coronary takeoff can leave through."""
    nodes, cells = dual.boundary_nodes, dual.boundary_cells
    tags, tri = mesh["surface_ids"], mesh["triangles"]
    lumen = tri[np.isin(tags, (130, 131, 132, 133, 175, 178))]
    outer = ~np.isin(face_keys(nodes, len(x)), face_keys(lumen, len(x)))
    keep = outer & (mesh["labels"][cells] == label)
    return x[nodes[keep]].mean(1)


def _exposed_wall_faces(mesh, x, envelope, dual, label=40):
    """``(centroids_mm, outward_normals)`` of the exposed outer faces of the cells of ``label``:
    the set of ``_exposed_wall_centroids`` with the unit outward normal of the envelope at each."""
    centroids = _exposed_wall_centroids(mesh, x, dual, label)
    normals = np.zeros_like(centroids)
    for i, q in enumerate(centroids):
        envelope.distance.EvaluateGradient(q, normals[i])
    norm = np.linalg.norm(normals, axis=1, keepdims=True)
    return centroids, normals / np.maximum(norm, 1e-12)


def exit_window_candidates(mesh, relax=0):
    """Whether each side has an exposed root-wall face inside a step of its sinus window at window
    relax ``relax`` (the necessary condition of ``sinus-roots-v3`` on a heart: it depends on the
    heart only, so a level for which a side has none refuses every seed and is skipped by the
    selection). Returns ``{"left": bool, "right": bool}``."""
    x, _wall, _faces, dual = surface_arrays(mesh)
    sinus = coronary_sinuses.SinusFrame(mesh)
    exposed = _exposed_wall_centroids(mesh, x, dual)
    found = {}
    for side in ("right", "left"):
        low = sinus.lowest_exposed(exposed, side, ROOT_WINDOW_AZIMUTH_DEG)
        if low is None:
            found[side] = False
            continue
        if low <= ROOT_WINDOW_HEIGHT[1] - 0.1:
            ladder = [
                (ROOT_WINDOW_AZIMUTH_DEG, ROOT_WINDOW_HEIGHT),
                (ROOT_FINAL_AZIMUTH_DEG, ROOT_FINAL_HEIGHT),
            ]
        else:
            ladder = [
                (ROOT_WINDOW_AZIMUTH_DEG, (low - 0.1, low + 0.6)),
                (ROOT_FINAL_AZIMUTH_DEG, (low - 0.3, low + 0.9)),
            ]
        if relax >= 2:
            ladder = [*ladder, (ROOT_FINAL_AZIMUTH_DEG, (-np.inf, np.inf))]
        found[side] = any(sinus.in_window(exposed, side, az, h).any() for az, h in ladder)
    return found


def first_envelope_exit(course, envelope, step_mm=0.5):
    """The first point (mm) of the polyline ``course`` on 0.5 mm samples that is outside the heart
    envelope (distance >= 0), the exit that the fit and the converter use (None: there is none)."""
    course = np.asarray(course, float)
    arc = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(course, axis=0), axis=1))]
    at = np.arange(0.0, arc[-1], step_mm)
    samples = np.column_stack([np.interp(at, arc, course[:, k]) for k in range(3)])
    outside = np.flatnonzero(
        np.fromiter((envelope.distance.EvaluateFunction(q) for q in samples), float, len(samples))
        >= 0
    )
    return None if not len(outside) else samples[outside[0]]


def proximal_calibre(radius, side, annulus_radius_mm, stem_mm=None):
    """``(radius, factor)`` of the ``sinus-roots-v4`` proximal calibre rule
    (``PROXIMAL_RADIUS_PER_ANNULUS``): ``radius`` (branch, station) scaled by the factor that
    brings the stem's (branch 0) largest radius to the target, then the stem profile replaced by its
    reverse running maximum from the first station ``PROXIMAL_PASSAGE_MM`` past the ostium on (the
    stations are equally spaced over the stem of length ``stem_mm``); the stations before keep the
    scaled donor calibre, the one the ostial passage through the wall is routed with."""
    radius = np.asarray(radius, float)
    target = PROXIMAL_RADIUS_PER_ANNULUS[side] * annulus_radius_mm
    factor = float(np.clip(target / radius[0].max(), *PROXIMAL_SCALE_RANGE))
    scaled = radius * factor
    beyond = np.ones(radius.shape[1], bool)
    if stem_mm:
        beyond = np.linspace(0, 1, radius.shape[1]) * stem_mm >= PROXIMAL_PASSAGE_MM
    tail = scaled[0][beyond]
    scaled[0][beyond] = np.maximum.accumulate(tail[::-1])[::-1]
    return scaled, factor


def generate(
    mesh,
    atlas,
    seed=None,
    lad_bridge=None,
    *,
    anterior_openings=None,
    generator=LEGACY_GENERATOR,
    window_relax=0,
):
    if generator not in GENERATORS:
        raise ValueError(f"generator must be one of {GENERATORS}, not {generator!r}")
    if window_relax not in (0, 1, 2):
        raise ValueError(f"window_relax must be 0, 1 or 2, not {window_relax!r}")
    sinus = None
    donor = None
    if seed is not None or atlas.get("schema", 1) >= 2:
        rng, donor = _seeded_donor(atlas, seed)
        fraction = float(rng.uniform(0.45, 0.85))
    x, wall, faces, dual = surface_arrays(mesh)
    envelope = Envelope(x, faces)
    obstacles = ostial_obstacles(mesh, x, dual)
    tags = mesh["surface_ids"]
    tri = mesh["triangles"][tags == 175]
    aorta = pv.PolyData(x, np.column_stack([np.full(len(tri), 3), tri]).ravel())
    lumen = Envelope(x, mesh["triangles"][np.isin(tags, (173, 175, 176))])
    origin, frame, scale, marks = landmarks(mesh)
    spec = json.loads(
        (Path(vascular_geometry.__file__).parent / "configs/vascular_template_v1.json").read_text()
    )
    wall_mm = 1000 * spec["wall_m"]
    gap_mm = 1000 * spec["epicardial_clearance_m"]
    exit_faces = None
    if generator in SINUS_GENERATORS:
        sinus = coronary_sinuses.SinusFrame(mesh)
        if generator in EXIT_GENERATORS:
            exit_faces = _exposed_wall_faces(mesh, x, envelope, dual)
            exposed = exit_faces[0]
        else:
            exposed = _exposed_wall_centroids(mesh, x, dual)
    out = []
    nodes = []
    weights = []
    offsets = []
    for side, entry in zip(("right", "left"), atlas["sides"], strict=True):
        layout = np.asarray(entry["layout"])
        radius = np.asarray(entry["radius"])
        if donor is not None:
            i = entry["donors"].index(donor)
            layout = (1 - fraction) * layout + fraction * np.asarray(entry["donor_layouts"][i])
            radius = (1 - fraction) * radius + fraction * ndimage.gaussian_filter1d(
                entry["donor_radii"][i], 2, axis=1, mode="nearest"
            )

        def to_target(line):
            return (
                warp(np.array(atlas["landmarks"]), marks, np.asarray(line)) @ frame.T * scale
                + origin
            )

        shape = to_target(layout)
        detail = to_target(entry["donor_layouts"][i]) if donor is not None else shape
        gaps = (
            np.asarray(entry["donor_gaps"][i]) * scale
            if "donor_gaps" in entry
            else np.full(radius.shape, gap_mm + 0.5)
        )
        radius = radius * scale
        reference_floor = float(min(radius[0]))
        if "donor_scale_mm" in entry:
            physical = (
                np.asarray(entry["donor_radii"])
                * np.asarray(entry["donor_scale_mm"])[:, None, None]
            )
            reference_floor = float(np.min(physical[:, 0, 0]))
            radius = (1 - fraction) * np.median(physical, axis=0) + fraction * physical[i]
            radius = ndimage.gaussian_filter1d(radius, 1.0, axis=1, mode="nearest")
        calibre_rule = None
        if generator == CALIBRE_GENERATOR:
            before = float(radius[0, 0])
            radius, factor = proximal_calibre(
                radius, side, sinus.annulus_radius_mm, coronary_course.arc(shape[0])[-1]
            )
            reference_floor *= factor
            calibre_rule = {
                "factor": factor,
                "annulus_radius_mm": sinus.annulus_radius_mm,
                "ostial_radius_before_mm": before,
                "ostial_radius_mm": float(radius[0, 0]),
            }
        window = None
        height_rule = None
        if sinus is not None:
            low = sinus.lowest_exposed(exposed, side, ROOT_WINDOW_AZIMUTH_DEG)
            if low is None:
                raise ValueError(f"The sector of the {side} coronary has no exposed aortic wall")
            if low <= ROOT_WINDOW_HEIGHT[1] - 0.1:
                height_rule, final = "sinus-window", ROOT_FINAL_HEIGHT
                target = coronary_sinuses.ROOT_HEIGHT_FRACTION[side]
                ladder = [
                    (ROOT_WINDOW_AZIMUTH_DEG, ROOT_WINDOW_HEIGHT),
                    (ROOT_FINAL_AZIMUTH_DEG, ROOT_FINAL_HEIGHT),
                ]
            else:  # the sinus is covered by tissue at the declared height: the lowest exposed wall
                height_rule, final = "lowest-exposed-wall", None  # no height is held
                target = low + 0.05
                ladder = [
                    (ROOT_WINDOW_AZIMUTH_DEG, (low - 0.1, low + 0.6)),
                    (ROOT_FINAL_AZIMUTH_DEG, (low - 0.3, low + 0.9)),
                ]
            shape = shape.copy()
            along = coronary_course.arc(shape[0])
            fade = 0.5 + 0.5 * np.cos(np.pi * np.minimum(along / ROOT_SLIDE_MM, 1.0))
            fade[-1] = 0.0  # the end of the stem (the bifurcation) stays where the atlas puts it
            shape[0] += (sinus.lumen_point(side, aorta, target) - shape[0, 0]) * fade[:, None]
            window_used = {}
            exit_chosen = {}
            if window_relax >= 2:  # nearest reachable exit of the sector, its height recorded
                ladder = [*ladder, (ROOT_FINAL_AZIMUTH_DEG, "nearest")]
                final = None

            def window(
                points, valid=None, side=side, ladder=ladder, used=window_used, target=target
            ):
                # the declared window first; the wider window of the final check when it is empty;
                # ``valid`` (v3: the faces that can serve as an exit) is part of what must be in it
                for step, (azimuth, heights) in enumerate(ladder):
                    if heights == "nearest":
                        mask = sinus.in_window(points, side, azimuth, (-np.inf, np.inf))
                        if valid is not None:
                            mask &= valid
                        if mask.any():
                            f = sinus.locate_many(points)["height_fraction"]
                            best = f[mask][np.argmin(np.abs(f[mask] - target))]
                            mask &= np.abs(f - best) <= NEAREST_BAND
                    else:
                        mask = sinus.in_window(points, side, azimuth, heights)
                        if valid is not None:
                            mask &= valid
                    if mask.any():
                        used["step"] = step
                        return mask
                return mask

        try:
            p, radii, idx, root_length = route_side(
                shape,
                radius,
                envelope,
                aorta,
                wall_mm,
                gap_mm,
                detail,
                gaps,
                root_window=window,
                **({} if window_relax < 1 else {"slack_mm": RELAXED_SLACK_MM}),
                **({} if exit_faces is None else {"exits": exit_faces, "chosen": exit_chosen}),
            )
        except ValueError as error:
            if window is None:
                raise
            raise ValueError(f"{side} tree: {error}") from error
        coronary_course.clear_major_junctions(p, radii, idx, envelope, wall_mm, gap_mm + 0.23)
        root_length = float(np.linalg.norm(p[1] - p[0]))
        exit_node = 1
        fitting = None
        calibre = None
        if "bend_model" in atlas:
            curves = []
            widths = []
            paths = []
            for j, path in enumerate(idx):
                coords, width = p[path], radii[path]
                if j == 0:
                    coords, width, root_length = coronary_ostia.tract(
                        coords, radius[0], aorta, lumen, obstacles, wall_mm, reference_floor
                    )
                curve, cut = coronary_course.fair_calibre(
                    coords,
                    width,
                    envelope,
                    wall_mm,
                    atlas["bend_model"],
                    root_length if j == 0 else 0.0,
                    ostial_obstacles=obstacles if j == 0 else None,
                )
                if j == 0:
                    nominal_radius = curve[: cut + 1, 3].copy()
                    fitting = coronary_ostia.fit_wall_clearance(
                        curve,
                        cut,
                        obstacles,
                        wall_mm,
                        reference_floor,
                        **({} if window_relax < 1 else {"floor_fraction": CALIBRE_FLOOR_FRACTION}),
                    )
                    if (
                        window_relax >= 1
                    ):  # what the relaxed attempt changed in the proximal calibre
                        delivered = curve[: cut + 1, 3]
                        where = int(np.argmin(delivered))
                        calibre = {
                            "floor_fraction": CALIBRE_FLOOR_FRACTION,
                            "reference_floor_mm": float(reference_floor),
                            "nominal_stem_radius_mm": float(nominal_radius[0]),
                            "delivered_minimum_radius_mm": float(delivered[where]),
                            "at_arc_mm": float(coronary_course.arc(curve[: cut + 1, :3])[where]),
                            "narrowed_mm": float(np.max(nominal_radius - delivered)),
                            "below_the_reference_floor": bool(delivered[where] < reference_floor),
                        }
                    indices = np.arange(len(curve))
                    shared = indices[-1]
                    exit_node = int(cut)
                else:
                    curve = curve[1:]
                    indices = np.r_[shared, np.arange(len(curves), len(curves) + len(curve))]
                curves.extend(curve[:, :3])
                widths.extend(curve[:, 3])
                paths.append(indices)
            p, radii, idx = np.asarray(curves), np.asarray(widths), paths
            root_length = float(coronary_course.arc(p[idx[0]])[exit_node])
        sinus_root = None
        if sinus is not None:
            sinus_root = {
                "root": sinus.locate(p[0]),
                "wall_exit": sinus.locate(p[exit_node]),
                "height_rule": height_rule,
                "window_step": window_used.get("step"),
                **({} if window_relax == 0 else {"window_relax": window_relax}),
                "lowest_exposed_wall_fraction": low,
            }
            if calibre_rule is not None:
                sinus_root["proximal_calibre"] = calibre_rule
            if exit_faces is not None:  # v3: the exit is the face the course leaves the wall by
                sinus_root["exit_face"] = sinus.locate(exit_chosen["face"])
                sinus_root["passage_angle_to_wall_normal_deg"] = exit_chosen["angle_deg"]
                del sinus_root["wall_exit"]  # the end of the tract is not a window quantity here
                realized = first_envelope_exit(p[idx[0]], envelope)
                if (
                    realized is not None
                ):  # where the delivered course leaves the heart (the converter's)
                    sinus_root["exit"] = sinus.locate(realized)
            for name, row in sinus_root.items():
                if name not in ("root", "wall_exit", "exit_face", "exit"):
                    continue
                if exit_outside_window(row, side, final, root=name == "root"):
                    raise ValueError(
                        f"The {side} coronary {name} left its sinus window: {json.dumps(row)}"
                    )
        extras = entry.get("donor_laterals", [])
        parents = []
        starts = []
        sources = []
        course_radii = [radii[path].tolist() for path in idx]
        candidates = []
        if extras:
            # A truncated reference can omit diagonals or marginals. Use another
            # measured attachment from the same family if the primary donor lacks one.
            source_order = [i, *rng.permutation([j for j in range(len(extras)) if j != i])]
            for source in source_order:
                layout_ref = to_target(entry["donor_layouts"][source])
                block = []
                for lateral in extras[source]:
                    guide = to_target(lateral["line"])
                    parent, station = np.unravel_index(
                        np.argmin(np.linalg.norm(layout_ref - guide[0], axis=2)),
                        layout_ref.shape[:2],
                    )
                    if source != i and (side != "left" or parent == 0):
                        continue
                    block.append(
                        (
                            int(parent),
                            float(STATIONS[station]),
                            guide,
                            np.array(lateral["radius"]) * entry["donor_scale_mm"][source],
                            source,
                        )
                    )
                candidates.extend(sorted(block, key=lambda c: (c[0], c[1])))
        other_points = [np.asarray(tree["points_lps_mm"]) for tree in out]
        other_widths = [np.asarray(tree["radius_mm"]) for tree in out]
        attempted = 0
        for parent, station, guide, rad, source in candidates:
            if source != i and parent in parents:
                continue
            attempted += 1
            host = idx[parent][exit_node:] if parent == 0 else idx[parent]
            arc = coronary_course.arc(p[host])
            attach = host[np.argmin(np.abs(arc - station * arc[-1]))]
            neighbors = (
                cKDTree(np.vstack([p, *other_points])),
                np.concatenate([radii, *other_widths]),
            )
            course = coronary_course.lateral_course(
                guide,
                rad,
                p[attach],
                neighbors,
                envelope,
                wall_mm,
                gap_mm,
                smooth_course,
                atlas.get("bend_model"),
            )
            if course is None:
                continue
            sources.append(entry["donors"][source])
            parents.append(parent)
            starts.append(station)
            idx.append(np.r_[attach, np.arange(len(p), len(p) + len(course) - 1)])
            p = np.vstack([p, course[1:, :3]])
            radii = np.r_[radii, course[1:, 3]]
            course_radii.append(course[:, 3].tolist())
        bridge = None
        if side == "left" and lad_bridge is not None:
            bridge = coronary_course.add_lad_bridge(
                p, radii, idx, mesh, envelope, wall_mm, *lad_bridge
            )
        out.append(
            dict(
                side=side,
                points_lps_mm=p.tolist(),
                radius_mm=radii.tolist(),
                branches=[v.tolist() for v in idx],
                branch_radius_mm=course_radii,
                lateral_parents=parents,
                bridge=bridge,
                lateral_stations=starts,
                lateral_donors=sources,
                reference_side_branch_candidates=attempted,
                ostial_calibre_fit=fitting,
                **({} if calibre is None else {"calibre_adaptation": calibre}),
                root_wall_length_mm=root_length,
                wall_exit_node=exit_node,
                **({} if sinus_root is None else {"sinus_root": sinus_root}),
                root_lumen_gap_mm=float(
                    np.linalg.norm(
                        aorta.find_closest_cell(p[:1], return_closest_point=True)[1] - p[:1]
                    )
                ),
            )
        )
    coronary_distal.grow(out, atlas, envelope, wall_mm, gap_mm, seed)
    if atlas.get("schema", 1) >= 2:
        territory, _ = coronary_territories.assign(mesh, out, planning=True)
        coronary_reach.extend(
            mesh,
            dual,
            out,
            territory,
            envelope,
            wall_mm,
            gap_mm,
            smooth_course,
            atlas.get("bend_model"),
        )
    coronary_distal.complete_terminals(out, atlas, envelope, wall_mm, gap_mm, seed)
    territory, report = coronary_territories.assign(mesh, out)
    for tree in out:
        p = np.asarray(tree["points_lps_mm"])
        ids, w, off = bind_surface(x, wall, p)
        # The ostium is a material point of the aortic lumen throughout a beat.
        ids[:1], w[:1], off[:1] = bind_surface(x, tri, p[:1])
        nodes.append(ids)
        weights.append(w)
        offsets.append(off)
    ids = np.concatenate(nodes)
    from . import coronary_veins

    model = dict(
        variant=dict(
            seed=seed,
            donor=donor,
            donor_weight=fraction if donor is not None else 0,
            **({} if generator == LEGACY_GENERATOR else {"generator": generator}),
        ),
        trees=out,
        wall_to_lumen_max_ratio=0.45,
        wall_mm=wall_mm,
        epicardial_clearance_mm=gap_mm,
        territories=report,
    )
    vein_options = {} if anterior_openings is None else {"anterior_openings": anterior_openings}
    model["veins"] = coronary_veins.generate(mesh, model, **vein_options)
    return (
        model,
        dict(
            nodes=ids,
            weights=np.concatenate(weights),
            local_offset_mm=np.concatenate(offsets),
            reference_mm=x[ids],
            **coronary_veins.bind(mesh, model["veins"]),
        ),
        territory,
    )


def _write_generation(output, result, attachment, territory):
    output.mkdir(parents=True, exist_ok=True)
    coronary_course.triangle_surface(result).save(output / "coronaries.vtp")
    np.savez_compressed(output / "territories.npz", leaf_id=territory)
    np.savez_compressed(output / "attachment.npz", **attachment)
    (output / "tree.json").write_text(json.dumps(result, separators=(",", ":")) + "\n")


def generate_fixed_seeds(atlas_path, mesh_path, output, *, target_case):
    """Write reproducible candidate trees and retain each generation outcome."""
    atlas = json.loads(atlas_path.read_text())
    recorded = atlas.get("fit_provenance", {}).get("training_cases", [])
    donors = set(recorded).union(*(entry["donors"] for entry in atlas["sides"]))
    if target_case in donors:
        raise ValueError(f"Case {target_case} requires an atlas refitted with that case excluded")
    mesh = read_mesh(mesh_path)
    output.mkdir(parents=True)
    receipt = dict(
        schema=1,
        target_case=target_case,
        target_mesh_sha256=file_sha256(mesh_path),
        atlas_sha256=file_sha256(atlas_path),
        atlas_donor_cases=sorted(donors),
        atlas_excluded_case=atlas.get("fit_provenance", {}).get("excluded_case"),
        seeds=GENERATION_SEEDS,
        candidates=[],
    )
    for seed in GENERATION_SEEDS:
        destination = output / f"seed-{seed}"
        try:
            result, attachment, territory = generate(mesh, atlas, seed)
        except (RuntimeError, ValueError) as error:
            receipt["candidates"].append(dict(seed=seed, status="refused", reason=str(error)))
            continue
        _write_generation(destination, result, attachment, territory)
        receipt["candidates"].append(
            dict(
                seed=seed,
                status="generated",
                donor_case=result["variant"]["donor"],
                tree_sha256=file_sha256(destination / "tree.json"),
            )
        )
    (output / "generation.json").write_text(json.dumps(receipt, indent=2) + "\n")
    return receipt


def main():
    p = argparse.ArgumentParser(description=__doc__)
    commands = p.add_subparsers(dest="command", required=True)
    fit = commands.add_parser("fit")
    fit.add_argument("output", type=Path)
    fit.add_argument(
        "--donor", nargs=2, action="append", required=True, metavar=("MESH", "REFERENCE_LINES")
    )
    fit.add_argument(
        "--exclude-case", type=int, help="Refit all distributions without this reference case"
    )
    render = commands.add_parser("generate")
    batch = commands.add_parser("generate-batch", help="Generate the fixed coronary seed list")
    for generator in (render, batch):
        generator.add_argument("atlas", type=Path)
        generator.add_argument("mesh", type=Path)
        generator.add_argument("output", type=Path)
    batch.add_argument("--target-case", type=int, required=True)
    render.add_argument(
        "--seed",
        type=int,
        help="Blend the median with a reproducibly sampled paired reference layout and calibre",
    )
    render.add_argument(
        "--generator",
        choices=GENERATORS,
        default=LEGACY_GENERATOR,
        help="Generator version (default: the original atlas-v1)",
    )
    render.add_argument(
        "--lad-bridge",
        type=float,
        nargs=2,
        metavar=("LENGTH_MM", "COVER_MM"),
        help="Explicit synthetic LAD bridge with verified ventricular muscle cover",
    )
    args = p.parse_args()
    if args.command == "fit":
        atlas = learn(args.donor, exclude_case=args.exclude_case)
        args.output.write_text(json.dumps(atlas, separators=(",", ":")) + "\n")
    elif args.command == "generate-batch":
        report = generate_fixed_seeds(
            args.atlas, args.mesh, args.output, target_case=args.target_case
        )
        if any(item["status"] != "generated" for item in report["candidates"]):
            raise SystemExit(
                f"One or more seeds were refused. See {args.output / 'generation.json'}"
            )
    else:
        mesh = read_mesh(args.mesh)
        _write_generation(
            args.output,
            *generate(
                mesh,
                json.loads(args.atlas.read_text()),
                args.seed,
                args.lad_bridge,
                generator=args.generator,
            ),
        )


if __name__ == "__main__":
    main()
