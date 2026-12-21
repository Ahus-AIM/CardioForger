"""Estimate epicardial venous courses on a fitted heart, in LPS millimetres."""

import argparse
import json
from itertools import pairwise
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter1d, map_coordinates, maximum_filter1d
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import dijkstra
from scipy.spatial import cKDTree

from . import coronary_atlas, coronary_course, groove_deposits

VENOUS_LUMEN_FRACTION = 0.85


def _resample(points):
    distance = coronary_course.arc(points)
    keep = np.r_[True, np.diff(distance) > 1e-6]
    s = np.linspace(0, distance[-1], int(np.ceil(distance[-1] / 0.55)) + 1)
    return np.stack([np.interp(s, distance[keep], v[keep]) for v in points.T], axis=1)


def generate(
    mesh, arteries, fat=None, *, anterior_openings=None, sinus_opening=None, sinus_course=None
):
    x, _, exterior, _ = coronary_atlas.surface_arrays(mesh)
    envelope = coronary_atlas.Envelope(x, exterior)
    origin, frame, scale, marks = coronary_atlas.landmarks(mesh)
    triangles = mesh["triangles"]
    tags = mesh["surface_ids"]

    def vertices(tag):
        return x[np.unique(triangles[tags == tag])]

    ids, inverse = np.unique(triangles[tags == 160], return_inverse=True)
    surface = x[ids]
    tri = inverse.reshape(-1, 3)
    edges = np.unique(np.sort(tri[:, [0, 1, 1, 2, 2, 0]].reshape(-1, 2), axis=1), axis=0)
    a, b = edges.T
    length = np.linalg.norm(surface[a] - surface[b], axis=1)
    chambers = {i: cKDTree(vertices(i)).query(surface)[0] for i in (130, 131, 132, 133)}
    artery, arterial_radius = groove_deposits.tube_samples(
        {k: v for k, v in arteries.items() if k != "veins"}
    )
    d, k = artery.query(surface, k=12)
    to_artery = (d - arterial_radius[k]).min(axis=1)
    local = (surface - origin) @ frame / scale
    av_height = marks[[4, 5], 2].mean()

    def landmark(u, v, h, adjacent):
        target = np.array([u, v, av_height + h])
        score = np.linalg.norm(local - target, axis=1) * scale
        return np.argmin(score + 0.55 * sum(chambers[c] for c in adjacent))

    # The orifice is estimated on the inferoseptal RA endocardium between the IVC
    # and tricuspid hinge. The native chamber remains intact for mechanics.
    endo = vertices(132)
    tv, ivc = cKDTree(vertices(172)), cKDTree(vertices(182))
    posterior = origin + np.array([0.07, -0.57, av_height + 0.07]) @ frame.T * scale
    thickness, nearest_ra = cKDTree(endo).query(surface)
    targets = endo[nearest_ra]
    score = (
        np.linalg.norm(targets - posterior, axis=1)
        + 0.25 * tv.query(targets)[0]
        + 0.12 * ivc.query(targets)[0]
        + 2 * thickness
    )
    if sinus_opening is None:
        root = np.argmin(np.where(thickness < 7, score, np.inf))
        if thickness[root] >= 7:
            raise ValueError("No short external approach to the right atrium")
        ostium = targets[root]
        sinus_radius, sinus_approach = 4.0, None
    else:
        ostium = np.asarray(sinus_opening["c"], dtype=float)
        axis = np.asarray(sinus_opening["axis"], dtype=float)
        axis /= np.linalg.norm(axis)
        sinus_radius = float(sinus_opening["r_in"]) - float(sinus_opening.get("margin_mm", 0.15))
        sinus_approach = ostium + 2 * sinus_radius * axis
        root = cKDTree(surface).query(sinus_approach)[1]
    lateral = landmark(-0.52, -0.44, 0.0, (131, 133))
    anterior = landmark(-0.29, 0.31, -0.12, (131,))
    apex = landmark(0.11, -0.18, -0.94, (131,))
    inferior = landmark(0.02, -0.52, -0.84, (130, 131))
    marginal = landmark(-0.46, -0.11, -0.64, (131,))
    posterolateral = landmark(-0.33, -0.55, -0.59, (131,))

    def path(stops, pair):
        # Guide within the named groove and favor room alongside existing arteries.
        p = 1 + np.maximum(4 - to_artery, 0) * 0.8
        if len(pair) == 2:
            p += 0.10 * np.abs(chambers[pair[0]] - chambers[pair[1]])
        w = length * 0.5 * (p[a] + p[b])
        graph = coo_matrix(
            (np.r_[w, w], (np.r_[a, b], np.r_[b, a])), shape=(len(surface),) * 2
        ).tocsr()
        nodes = []
        for start, end in pairwise(stops):
            costs, pred = dijkstra(graph, indices=int(start), return_predecessors=True)
            if not np.isfinite(costs[end]):
                raise ValueError("Disconnected venous epicardial landmarks")
            steps = [end]
            while steps[-1] != start:
                steps.append(int(pred[steps[-1]]))
            nodes.extend(steps[::-1][int(bool(nodes)) :])
        return surface[nodes]

    result = []
    neighbours = []
    fat_field = None if fat is None else fat["fat_level_mm"].reshape(fat["dimensions"], order="F")

    def seat(
        name, guide, r0, r1, join=None, drains_to="Right atrium", orifice=None, approach_end=None
    ):
        p = _resample(guide)
        p = gaussian_filter1d(p, 4, axis=0, mode="nearest")
        # Choose the outward side consistently across two facing banks of a groove.
        # Using a closest-face normal alone can alternate between opposing walls.
        centre = origin + marks[:4].mean(axis=0) @ frame.T * scale
        n = p - centre
        n /= np.linalg.norm(n, axis=1, keepdims=True).clip(1e-8)
        bed = p
        s = coronary_course.arc(p)
        f = s / s[-1]
        r = r0 + (r1 - r0) * f
        # Find the roof and artery crossings along the outward local surface normal.
        # Admit the attached endpoint of a tributary at its parent vessel.
        lift = r + 0.12
        for z in np.arange(0, 20.1, 0.4):
            q = bed + z * n
            d, k = artery.query(q, k=12)
            blocked = (d - arterial_radius[k]).min(1) <= r + 0.15
            blocked |= envelope.query(q)[0] <= r + 0.2
            if fat_field is not None:
                coords = ((q - fat["origin_lps_mm"]) / float(fat["spacing_mm"])).T
                below = map_coordinates(fat_field, coords, order=1, cval=-10) > 0
                lift = np.where(below, np.maximum(lift, z + r + 0.20), lift)
            for prior, lookup, width in neighbours:
                d, k = lookup.query(q, k=8)
                conflict = (d - width[k]).min(1) <= r + 0.18
                if prior == drains_to:
                    conflict &= np.linalg.norm(q - join, axis=1) > 6
                blocked |= conflict
            lift = np.where(blocked, np.maximum(lift, z + 0.45), lift)
        lift = np.maximum(lift, gaussian_filter1d(maximum_filter1d(lift, 9), 3))
        p = bed + lift[:, None] * n
        p = gaussian_filter1d(p, 5, axis=0, mode="nearest")
        if join is not None:
            weight = np.maximum(1 - (s[-1] - s) / 9, 0) ** 2
            p += weight[:, None] * (join - p[-1])
        for _ in range(14):
            sd, normal = envelope.query(p)
            push = np.maximum(r + 0.25 - sd, 0)[:, None] * normal
            for prior, lookup, radii in [("arteries", artery, arterial_radius), *neighbours]:
                ds, k = lookup.query(p, k=min(16, len(radii)))
                gaps = ds - radii[k]
                j = gaps.argmin(1)
                near = k[np.arange(len(p)), j]
                delta = p - lookup.data[near]
                delta /= np.linalg.norm(delta, axis=1, keepdims=True).clip(1e-8)
                amount = np.maximum(r + 0.25 - gaps.min(1), 0)
                if prior == drains_to:
                    amount *= np.clip((np.linalg.norm(p - join, axis=1) - 2.5) / 2.5, 0, 1)
                push += delta * amount[:, None]
            if np.max(np.linalg.norm(push, axis=1)) < 0.02:
                break
            p += 0.55 * push + 0.45 * gaussian_filter1d(push, 2, axis=0)
            if join is not None:
                p[-1] = join
        exterior_count = len(p)
        if join is None:
            staged = [p[-1], orifice] if approach_end is None else [p[-1], approach_end, orifice]
            approach = _resample(np.vstack(staged))
            p = np.vstack([p, approach[1:]])
            r = np.r_[r, np.full(len(approach) - 1, r[-1])]
        result.append(
            dict(
                name=name,
                drains_to=drains_to,
                external_stations=exterior_count,
                points_lps_mm=p.tolist(),
                outer_radius_mm=r.tolist(),
            )
        )
        neighbours.append((name, cKDTree(p), r))
        return p

    if sinus_course is None:
        cs = seat(
            "Coronary sinus",
            path([lateral, root], (131, 133)),
            2.6,
            sinus_radius,
            orifice=ostium,
            approach_end=sinus_approach,
        )
    else:
        cs = np.asarray(sinus_course["points_lps_mm"])
        rcs = np.asarray(sinus_course["outer_radius_mm"])
        host_excursion = np.linalg.norm(cs - ostium, axis=1)
        exterior_count = int(np.count_nonzero(host_excursion > 2 * rcs[-1] + 1e-6))
        result.append(
            dict(
                name="Coronary sinus",
                drains_to="Right atrium",
                external_stations=exterior_count,
                points_lps_mm=cs.tolist(),
                outer_radius_mm=rcs.tolist(),
            )
        )
        neighbours.append(("Coronary sinus", cKDTree(cs), rcs))
    # The great cardiac vein continues into the sinus. Its anterior portion is the AIV.
    great = seat(
        "Great cardiac vein",
        np.vstack(
            [
                path([apex, anterior], (130, 131)),
                path([anterior, landmark(-0.60, 0.02, -0.06, (131, 133)), lateral], (131, 133))[1:],
            ]
        ),
        0.25,
        2.6,
        join=cs[0],
        drains_to="Coronary sinus",
    )

    def tributary(name, tip, host, fraction, pair, end_radius):
        parent = host[round(fraction * (len(host) - 1))]
        end = np.argmin(np.linalg.norm(surface - parent, axis=1))
        return seat(
            name,
            path([tip, end], pair),
            0.22,
            end_radius,
            join=parent,
            drains_to="Great cardiac vein" if host is great else "Coronary sinus",
        )

    tributary("Middle cardiac vein", inferior, cs, 0.77, (130, 131), 1.55)
    tributary("Left marginal vein", marginal, great, 0.90, (131,), 1.2)
    tributary("Posterior LV vein", posterolateral, cs, 0.34, (131,), 1.35)
    # Typical small cardiac vein configuration: along the acute margin, then
    # along the right AV groove to the sinus near its atrial end.
    right_margin = landmark(0.62, -0.29, -0.49, (130,))
    right_av = landmark(0.65, -0.35, 0.02, (130, 132))
    scv_join = cs[round(0.88 * (result[0]["external_stations"] - 1))]
    end = np.argmin(np.linalg.norm(surface - scv_join, axis=1))
    seat(
        "Small cardiac vein",
        np.vstack([path([right_margin, right_av], (130,)), path([right_av, end], (130, 132))[1:]]),
        0.21,
        1.0,
        join=scv_join,
        drains_to="Coronary sinus",
    )
    # Anterior RV veins use their own orifices on the anterior right atrium.
    # Distinct from the posterior CS ostium and each other.
    orifices = [ostium]
    for index, (u, v, apical) in enumerate(((0.66, 0.03, -0.48), (0.44, 0.18, -0.37)), start=1):
        target = origin + np.array([u, v, av_height + 0.10]) @ frame.T * scale
        separate = cKDTree(orifices).query(targets)[0] > 9
        safe = (thickness < 5) & separate & (tv.query(targets)[0] > 3)
        candidate = np.argmin(
            np.where(safe, np.linalg.norm(targets - target, axis=1) + 2 * thickness, np.inf)
        )
        name = f"Anterior cardiac vein {index}"
        declared = anterior_openings.get(name) if anterior_openings is not None else None
        if declared is not None:
            orifice, exit_point = (
                np.asarray(declared[field], dtype=float) for field in ("c_in", "c_out")
            )
            axis = exit_point - orifice
            axis /= np.linalg.norm(axis)
            radius = float(declared["radius_mm"])
            approach_end = exit_point + 2 * radius * axis
            candidate = cKDTree(surface).query(approach_end)[1]
        elif not safe[candidate]:
            raise ValueError("No separate anterior right atrial venous orifice")
        else:
            orifice, radius, approach_end = targets[candidate], 0.92, None
        tip = landmark(u, v, apical, (130,))
        seat(
            name,
            path([tip, candidate], (130,)),
            0.16,
            radius,
            orifice=orifice,
            approach_end=approach_end,
        )
        orifices.append(orifice)
    return dict(
        method="Estimated epicardial veins; surface anatomy only",
        courses=result,
        estimated_ra_ostium_lps_mm=ostium.tolist(),
        **({"sinus_opening": "measured_stub_end_ring"} if sinus_opening is not None else {}),
    )


def bind(mesh, veins):
    """Attach courses to cardiac material and atrial outlets to RA endocardium."""
    points = mesh["nodes"] * 1000
    triangles = mesh["triangles"]
    exterior = triangles[mesh["surface_ids"] == 160]
    atrium = triangles[mesh["surface_ids"] == 132]
    rows, weights, offsets, ptr = [], [], [], [0]
    for course in veins["courses"]:
        path = np.asarray(course["points_lps_mm"])
        nodes, bary, offset = coronary_atlas.bind_surface(points, exterior, path)
        if course["drains_to"] == "Right atrium":
            first = course["external_stations"]
            if first < len(path):
                end = coronary_atlas.bind_surface(points, atrium, path[first:])
                use = np.linalg.norm(end[2], axis=1) < np.linalg.norm(offset[first:], axis=1)
                use[-1] = True
                for dest, source in zip((nodes, bary, offset), end, strict=True):
                    dest[np.flatnonzero(use) + first] = source[use]
        rows.append(nodes)
        weights.append(bary)
        offsets.append(offset)
        ptr.append(ptr[-1] + len(path))
    nodes = np.concatenate(rows)
    return dict(
        vein_nodes=nodes,
        vein_weights=np.concatenate(weights),
        vein_local_offset_mm=np.concatenate(offsets),
        vein_reference_mm=points[nodes],
        vein_course_ptr=np.asarray(ptr),
    )


def wall_surface(course, origin=0, n_sides=24):
    """Sweep a finite triangular wall with annular open ends, in LPS millimetres."""
    import pyvista as pv

    points = np.asarray(course["points_lps_mm"]) - origin
    outer = coronary_course.lumen_tube(
        points, np.asarray(course["outer_radius_mm"]), n_sides=n_sides, capping=False
    )
    triangles = outer.faces.reshape(-1, 4)[:, 1:]
    centers = points[outer["station"].astype(int)]
    inner = centers + VENOUS_LUMEN_FRACTION * (outer.points - centers)
    edges = triangles[:, [0, 1, 1, 2, 2, 0]].reshape(-1, 2)
    _, idx, counts = np.unique(
        np.sort(edges, axis=1), axis=0, return_index=True, return_counts=True
    )
    a, b = edges[idx[counts == 1]].T
    offset = outer.n_points
    cells = np.vstack(
        (
            triangles,
            triangles[:, ::-1] + offset,
            np.column_stack((b, a, a + offset)),
            np.column_stack((b, a + offset, b + offset)),
        )
    )
    return pv.PolyData(
        np.vstack((outer.points, inner)), np.column_stack((np.full(len(cells), 3), cells))
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("mesh", "arteries", "output"):
        parser.add_argument(key, type=Path)
    parser.add_argument("--fat", type=Path)
    args = parser.parse_args()
    mesh = coronary_atlas.read_mesh(args.mesh)
    arteries = json.loads(args.arteries.read_text())
    if args.fat:
        with np.load(args.fat) as data:
            model = generate(mesh, arteries, data)
    else:
        model = generate(mesh, arteries)
    args.output.write_text(json.dumps(model, separators=(",", ":"), allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
