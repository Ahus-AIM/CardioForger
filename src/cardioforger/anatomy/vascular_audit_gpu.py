"""CUDA port of the bounded coronary geometry screen of ``vascular_audit.audit_network``."""

import numpy as np
import torch

from cardioforger.anatomy.vascular_audit import TIE_M, lowest_near_minimum
from cardioforger.anatomy.vascular_geometry import stations
from cardioforger.imaging.scene.paint import closest_point_barycentric

QUERY_BLOCK = 8_000_000
"""Most point-triangle pairs of one chunk of ``GpuSurface.query`` (192 points against 41,000
triangles; the epicardial surfaces of the cohort have 27,000)."""


PARITY_BLOCK = 4_000_000
"""Most point-triangle pairs of a chunk of ``inside_closed_surface_gpu`` (about 200 bytes each)."""
CELLS_BLOCK = 20_000_000
"""Most point-cell pairs of one chunk of ``GpuCells.contains`` (about 10 bytes each)."""


def _t(array, device, dtype=torch.float64):
    return torch.as_tensor(np.asarray(array), dtype=dtype, device=device)


class GpuSurface:
    """Exact closest triangle with feature pseudonormals, brute force on CUDA (FP64)."""

    def __init__(self, vertices, triangles, device="cuda"):
        self.device = torch.device(device)
        self.triangles = np.asarray(triangles)
        corners = np.asarray(vertices)[self.triangles]
        self.corners = _t(corners, self.device)
        normal = np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0])
        norm = np.linalg.norm(normal, axis=1)
        if (norm <= 1e-18).any():
            raise ValueError("Degenerate triangle in vascular reference surface")
        normals = normal / norm[:, None]
        self.normals = _t(normals, self.device)
        # Edge pseudonormal: sum of the adjacent face normals. Vertex pseudonormal: sum of the
        # face normals weighted by the corner angle. ``edge[t, k]`` is the edge opposite corner k.
        faces = len(self.triangles)
        pairs = np.stack(
            [self.triangles[:, [1, 2]], self.triangles[:, [2, 0]], self.triangles[:, [0, 1]]], 1
        )
        key = np.sort(pairs.reshape(-1, 2), axis=1)
        _, inverse = np.unique(key, axis=0, return_inverse=True)
        sums = np.zeros((inverse.max() + 1, 3))
        np.add.at(sums, inverse.reshape(-1), np.repeat(normals, 3, axis=0))
        self.edge_normal = _t(sums[inverse.reshape(faces, 3)], self.device)
        angle = np.empty((faces, 3))
        for k in range(3):
            a = corners[:, (k + 1) % 3] - corners[:, k]
            b = corners[:, (k + 2) % 3] - corners[:, k]
            cosine = (a * b).sum(1) / (np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1))
            angle[:, k] = np.arccos(np.clip(cosine, -1, 1))
        flat = self.triangles.reshape(-1)
        vsum = np.zeros((flat.max() + 1, 3))
        np.add.at(vsum, flat, (angle[:, :, None] * normals[:, None, :]).reshape(-1, 3))
        self.vertex_normal = _t(vsum[self.triangles], self.device)

    def query(self, points, *, feature_normals=False, chunk=192):
        """``(closest point, normal, distance)`` as ``SurfaceDistance.query`` (numpy in/out).

        Points go in chunks of at most ``chunk`` rows and ``QUERY_BLOCK`` point-triangle pairs (the
        rows are independent, so the result does not depend on the chunk): about 170 bytes per pair
        are live, 1.4 GB at the bound."""
        points = np.asarray(points)
        chunk = max(1, min(chunk, QUERY_BLOCK // len(self.corners)))
        p_all = _t(points, self.device)
        a, b, c = (self.corners[None, :, i] for i in range(3))
        closest, best_all = [], []
        for start in range(0, len(p_all), chunk):
            p = p_all[start : start + chunk, None, :]
            shape = (p.shape[0], len(self.corners), 3)
            bary = closest_point_barycentric(
                p.expand(shape), a.expand(shape), b.expand(shape), c.expand(shape)
            )
            q = (self.corners[None] * bary[..., None]).sum(2)
            d2 = ((q - p) ** 2).sum(-1)
            best = d2.argmin(1)
            best_all.append(best)
            closest.append(q[torch.arange(len(best), device=self.device), best])
        best = torch.cat(best_all)
        projected = torch.cat(closest)
        normal = self.normals[best].clone()
        if feature_normals:
            corners = self.corners[best]
            bary = closest_point_barycentric(p_all, corners[:, 0], corners[:, 1], corners[:, 2])
            active = bary >= 1e-9
            count = active.sum(1)
            two = count == 2
            one = count == 1
            inactive = (~active).float().argmax(1)
            rows = torch.arange(len(best), device=self.device)
            normal = torch.where(two[:, None], self.edge_normal[best, inactive], normal)
            normal = torch.where(
                one[:, None], self.vertex_normal[best, active.float().argmax(1)], normal
            )
            normal = normal / torch.linalg.vector_norm(normal, dim=1, keepdim=True).clamp(min=1e-30)
            del rows
        distance = torch.linalg.vector_norm(projected - p_all, dim=1)
        return projected.cpu().numpy(), normal.cpu().numpy(), distance.cpu().numpy()


def inside_closed_surface_gpu(points, vertices, triangles, device="cuda", chunk=256):
    """Ray parity at explicit points, the arithmetic of ``inside_closed_surface`` on CUDA (chunks
    of at most 256 points and ``PARITY_BLOCK`` point-triangle pairs)."""
    device = torch.device(device)
    triangles = np.asarray(triangles)
    _, first = np.unique(np.sort(triangles, axis=1), axis=0, return_index=True)
    tri = _t(np.asarray(vertices)[triangles][first], device)
    a, b, c = tri[:, 0], tri[:, 1], tri[:, 2]
    e1, e2 = b - a, c - a
    direction = _t([1.0, 0.17320508075688773, 0.09721359549995794], device)
    h = torch.linalg.cross(direction.expand_as(e2), e2)
    determinant = (e1 * h).sum(1)
    active = determinant.abs() > 1e-18
    a, e1, e2, h, determinant = (x[active] for x in (a, e1, e2, h, determinant))
    p_all = _t(points, device)
    chunk = max(1, min(chunk, PARITY_BLOCK // max(len(a), 1)))
    out = torch.zeros(len(p_all), dtype=torch.bool, device=device)
    for start in range(0, len(p_all), chunk):
        delta = p_all[start : start + chunk, None] - a[None]
        u = (delta * h).sum(2) / determinant
        q = torch.linalg.cross(delta, e1.expand_as(delta))
        v = (q * direction).sum(2) / determinant
        distance = (q * e2).sum(2) / determinant
        hit = (u >= 0) & (v >= 0) & (u + v <= 1) & (distance > 1e-10)
        out[start : start + chunk] = hit.sum(1) % 2 == 1
    return out.cpu().numpy()


class GpuCells:
    """Exact tetrahedron membership by bounding-box candidates and barycentric tests (FP64)."""

    def __init__(self, vertices, cells, device="cuda"):
        self.device = torch.device(device)
        xyz = np.asarray(vertices)[np.asarray(cells)]
        self.xyz4 = _t(xyz[:, 3], self.device)
        self.lo = _t(xyz.min(1), self.device)
        self.hi = _t(xyz.max(1), self.device)
        self.inverse = _t(
            np.linalg.inv((xyz[:, :3] - xyz[:, 3, None]).transpose(0, 2, 1)), self.device
        )

    def contains(self, points, chunk=96):
        p_all = _t(points, self.device)
        chunk = max(1, min(chunk, CELLS_BLOCK // max(len(self.lo), 1)))
        out = torch.zeros(len(p_all), dtype=torch.bool, device=self.device)
        for start in range(0, len(p_all), chunk):
            p = p_all[start : start + chunk]
            near = (
                (p[:, None] >= self.lo[None] - 1e-12) & (p[:, None] <= self.hi[None] + 1e-12)
            ).all(2)
            row, col = torch.nonzero(near, as_tuple=True)
            coordinates = torch.einsum("nij,nj->ni", self.inverse[col], p[row] - self.xyz4[col])
            inside = (coordinates >= -1e-9).all(1) & (coordinates.sum(1) <= 1 + 1e-9)
            hit = torch.zeros(len(p), dtype=torch.bool, device=self.device)
            hit[row[inside]] = True
            out[start : start + chunk] = hit
        return out.cpu().numpy()


class GpuScreen:
    """Per-heart structures of the screen (surface, cavities, myocardial cells), built once."""

    def __init__(self, context, device="cuda"):
        self.device = torch.device(device)
        self.positions = np.asarray(context["positions_m"])
        self.surface = GpuSurface(self.positions, context["epicardial_triangles"], device)
        self.cells = GpuCells(self.positions, context["myocardium_cells"], device)
        self.cavities = {name: context[f"cavity_{name}"] for name in ("LV", "RV", "LA", "RA")}


CROSSING_BLOCK = 1 << 24
"""Most entries of one distance block of ``nearest_segment_samples`` (a block of rows times every
sample of the network; three such blocks are live at once, so about 400 MB)."""


def nearest_segment_samples(points, bounds, device, block=CROSSING_BLOCK):
    """Per sample, the distance to and the index of the nearest sample of every segment.

    ``points`` is every sample of the network, segment after segment; ``bounds`` the ``S + 1``
    segment boundaries in it. One FP64 pass over blocks of rows against all samples (the
    arithmetic of a KD-tree distance, ``sqrt((dx*dx + dy*dy) + dz*dz)``, not the matrix-product
    form of ``torch.cdist``), a segmented minimum per block without any host synchronization, one
    copy to the host at the end. Returns ``(distance, index)`` of shape ``(N, S)``; ``index`` is
    into ``points``."""
    p = _t(points, device)
    count = len(p)
    rows = max(1, block // max(count, 1))
    distance = torch.empty((count, len(bounds) - 1), dtype=torch.float64, device=device)
    index = torch.empty((count, len(bounds) - 1), dtype=torch.int64, device=device)
    columns = p.T.contiguous()
    for start in range(0, count, rows):
        a = p[start : start + rows]
        d2 = None
        for axis in range(3):
            delta = a[:, axis, None] - columns[axis][None]
            square = delta * delta
            d2 = square if d2 is None else d2 + square
            del delta
        for k in range(len(bounds) - 1):
            low, high = int(bounds[k]), int(bounds[k + 1])
            block = d2[:, low:high]
            best = block.min(1).values
            # a tie in the nearest sample: the lowest index within TIE_M, as on the CPU
            where = (block <= ((torch.sqrt(best) + TIE_M) ** 2)[:, None]).int().argmax(1)
            distance[start : start + rows, k] = best
            index[start : start + rows, k] = where + low
        del d2
    return torch.sqrt(distance).cpu().numpy(), index.cpu().numpy()


def _crossings(network, selected, samples, device):
    """``nonjunction_near_centreline_crossings`` of the screen: the pair test of the CPU reference
    (every pair of segments of different vessels, ``a`` before ``b``; nearest sample of ``b`` to
    each sample of ``a`` closer than 0.3 mm and, at a shared junction, farther than 8 mm from it),
    with the distances of all pairs from one batched device pass."""
    sizes = [len(samples[e.id]) for e in selected]
    bounds = np.concatenate([[0], np.cumsum(sizes)])
    if len(selected) < 2:
        return []
    nearest_distance, nearest_index = nearest_segment_samples(
        np.concatenate([samples[e.id] for e in selected]), bounds, device
    )
    everything = np.concatenate([samples[e.id] for e in selected])
    intersections = []
    for i, first in enumerate(selected):
        a = samples[first.id]
        rows = slice(bounds[i], bounds[i + 1])
        for j in range(i + 1, len(selected)):
            second = selected[j]
            if first.vessel == second.vessel:
                continue
            distance = nearest_distance[rows, j]
            close = distance < 0.0003
            shared = {first.upstream, first.downstream} & {second.upstream, second.downstream}
            for junction in shared:
                location = network.junctions[junction].position_m
                partner = everything[nearest_index[rows, j]]
                close &= np.linalg.norm(a - location, axis=1) > 0.008
                close &= np.linalg.norm(partner - location, axis=1) > 0.008
            if close.any():
                intersections.append(
                    {
                        "segments": [first.id, second.id],
                        "min_centreline_distance_m": float(distance[close].min()),
                        "near_samples": int(close.sum()),
                    }
                )
    return intersections


def audit_network_gpu(network, context, screen=None, device="cuda"):
    """Same report as ``vascular_audit.audit_network``; ``screen`` caches the heart structures."""
    from cardioforger.anatomy.vascular_audit import sample_segment

    network.validate()
    screen = screen or GpuScreen(context, device)
    selected = [
        e
        for e in network.segments.values()
        if e.kind == "coronary_artery" and "takeoff" not in e.id
    ]
    samples = {e.id: sample_segment(e) for e in selected}
    all_points = np.concatenate(list(samples.values()))
    myo_hits = int(screen.cells.contains(all_points).sum())
    cavity_hits = {
        name: int(inside_closed_surface_gpu(all_points, screen.positions, tri, screen.device).sum())
        for name, tri in screen.cavities.items()
    }
    base, normal, distance = screen.surface.query(all_points, feature_normals=True)
    gap = ((all_points - base) * normal).sum(1)
    radii, walls = [], []
    for edge in selected:
        s = stations(edge.points_m)
        target = np.linspace(0, s[-1], len(samples[edge.id]))
        radii.append(np.interp(target, s, edge.radius_m))
        walls.append(np.full(len(target), edge.wall_m))
    wall_clearance = distance - np.concatenate(radii) - np.concatenate(walls)
    wall_minima = {}
    offset = 0
    for edge in selected:
        count = len(samples[edge.id])
        local = wall_clearance[offset : offset + count]
        index = lowest_near_minimum(local)
        wall_minima[edge.id] = {
            "clearance_m": float(local.min()),
            "point_m": samples[edge.id][index].tolist(),
        }
        offset += count
    intersections = _crossings(network, selected, samples, screen.device)
    report = {
        "status": "verified_limited"
        if not any(cavity_hits.values())
        and myo_hits == 0
        and gap.min() >= -0.0002
        and wall_clearance.min() >= -1e-6
        and not intersections
        else "rejected",
        "sample_step_m": 0.0005,
        "signed_distance_policy": (
            "closest-feature pseudonormal; edge sums and angle-weighted vertices"
        ),
        "coronary_centreline_samples": len(all_points),
        "inside_chamber_samples": cavity_hits,
        "inside_native_myocardium_samples": myo_hits,
        "minimum_signed_epicardial_face_gap_m": float(gap.min()),
        "minimum_epicardial_wall_clearance_m": float(wall_clearance.min()),
        "wall_clearance_minima": wall_minima,
        "samples_more_than_0_2mm_inside_epicardium": int((gap < -0.0002).sum()),
        "nonjunction_near_centreline_crossings": intersections,
        "junction_max_gap_m": max(
            float(np.linalg.norm(e.points_m[0] - network.junctions[e.upstream].position_m))
            for e in network.segments.values()
        ),
        "scope": (
            "0.5 mm centreline samples, native myocardial cells, exact cavity triangles and "
            "local epicardial face signs and sampled wall clearance; gross routing screen only. "
            "Continuous wall intersections, clinical course and fluid-ready lumen unions "
            "remain unqualified."
        ),
    }
    return report
