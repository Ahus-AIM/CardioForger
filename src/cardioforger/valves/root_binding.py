"""Wall-bound world registration of the rounded aortic shell.

The rounded shell runs in its local template frame with a static contact root. The default
("annular") world registration moves the whole shell rigidly with the annulus nodes
(``shell_frames.registered_shell_positions``), so on a data version whose aortic wall is a
meshed lumen (surface 175) the contact root leaves the wall during the beat. The "wall"
registration binds the shell to the mesh instead:

* every contact-root vertex is embedded in the lumen surface at the registration reference
  state (closest lumen triangle and its barycentric coordinates; the design offset, at most
  about 1 mm at the splices, is dropped), so the world contact root is a point set of the
  moving lumen: ``root(x) = sum_k b_k x[tri_k]``;
* the leaflets (and any other shell point) are carried by the mean-value coordinates
  (Ju, Schaefer and Warren 2005) of the closed root cage (root triangles plus a fan on the
  inlet and outlet rings) at the reference state, evaluated on the same cage at the moving
  state. A point on the cage moves with it; points inside stay inside under the small,
  smooth cage motion of the beat.
"""

from dataclasses import dataclass

import numpy as np
import torch
from scipy.spatial import cKDTree

REGISTRATIONS = ("annular", "wall")
ROOT_LUMEN_SURFACE = 175
ON_SURFACE_M = 1e-9  # metres; shell points on the root (hinge) coincide exactly


def _closest_point_triangle(p, a, b, c):
    """Closest point on triangles and its barycentric coordinates (Ericson 5.1.5)."""
    ab, ac, ap = b - a, c - a, p - a
    d1, d2 = (ab * ap).sum(1), (ac * ap).sum(1)
    bp, cp = p - b, p - c
    d3, d4 = (ab * bp).sum(1), (ac * bp).sum(1)
    d5, d6 = (ab * cp).sum(1), (ac * cp).sum(1)
    va = d3 * d6 - d5 * d4
    vb = d5 * d2 - d1 * d6
    vc = d1 * d4 - d3 * d2
    denom = va + vb + vc
    with np.errstate(divide="ignore", invalid="ignore"):
        v = vb / denom
        w = vc / denom
    bary = np.stack((1 - v - w, v, w), 1)
    regions = (
        ((d1 <= 0) & (d2 <= 0), lambda: np.tile([1.0, 0, 0], (len(p), 1))),
        ((d3 >= 0) & (d4 <= d3), lambda: np.tile([0, 1.0, 0], (len(p), 1))),
        ((d6 >= 0) & (d5 <= d6), lambda: np.tile([0, 0, 1.0], (len(p), 1))),
    )
    done = np.zeros(len(p), bool)
    for mask, value in regions:
        take = mask & ~done
        bary[take] = value()[take]
        done |= take
    with np.errstate(divide="ignore", invalid="ignore"):
        tab = d1 / (d1 - d3)
        tac = d2 / (d2 - d6)
        tbc = (d4 - d3) / ((d4 - d3) + (d5 - d6))
    edges = (
        ((vc <= 0) & (d1 >= 0) & (d3 <= 0), np.stack((1 - tab, tab, 0 * tab), 1)),
        ((vb <= 0) & (d2 >= 0) & (d6 <= 0), np.stack((1 - tac, 0 * tac, tac), 1)),
        ((va <= 0) & ((d4 - d3) >= 0) & ((d5 - d6) >= 0), np.stack((0 * tbc, 1 - tbc, tbc), 1)),
    )
    for mask, value in edges:
        take = mask & ~done
        bary[take] = value[take]
        done |= take
    point = bary[:, :1] * a + bary[:, 1:2] * b + bary[:, 2:] * c
    return point, bary


def embed_on_surface(points, vertices, triangles, k=16):
    """(triangle ids, barycentric (n, 3), distance) of the closest surface point per point."""
    points = np.asarray(points, float)
    corners = vertices[triangles]
    _, near = cKDTree(corners.mean(1)).query(points, k=min(k, len(triangles)))
    near = near.reshape(len(points), -1)
    best = np.full(len(points), np.inf)
    best_tri = np.zeros(len(points), np.int64)
    best_bary = np.zeros((len(points), 3))
    for column in range(near.shape[1]):
        t = corners[near[:, column]]
        point, bary = _closest_point_triangle(points, t[:, 0], t[:, 1], t[:, 2])
        d = np.linalg.norm(points - point, axis=1)
        better = d < best
        best[better], best_bary[better] = d[better], bary[better]
        best_tri[better] = near[better, column]
    return best_tri, best_bary, best


def mean_value_weights(points, cage, triangles, device="cpu"):
    """Mean-value coordinates (P, V) of ``points`` w.r.t. a closed, consistently oriented
    triangle cage (Ju, Schaefer and Warren 2005), float64 on ``device``. Points on the cage get
    the barycentric coordinates of their closest triangle: those within ``ON_SURFACE_M`` and
    those the angle test of the formula finds on a triangle (``pi - h < 1e-10``, up to about
    20 nm off a face at root scale). The formula drops that triangle, so evaluated there it
    interpolated the rest of the cage: a leaflet vertex passing an inlet or outlet fan within
    1-20 nm was carried 5-9 mm off for one frame (mv7 ec AV at 1.797 and 1.929 s)."""
    points, cage = np.asarray(points, float), np.asarray(cage, float)
    tri = np.asarray(triangles, np.int64)
    face, bary, distance = embed_on_surface(points, cage, tri)
    on_surface = distance < ON_SURFACE_M
    weights = np.zeros((len(points), len(cage)))
    for row in np.flatnonzero(on_surface):
        weights[row, tri[face[row]]] = bary[row]
    todo = np.flatnonzero(~on_surface)
    if len(todo):
        interior, on_triangle = _interior_weights(points[todo], cage, tri, device)
        weights[todo] = interior
        for row in todo[on_triangle]:
            weights[row] = 0.0
            weights[row, tri[face[row]]] = bary[row]
    return weights


def _interior_weights(points, cage, tri, device):
    """Mean-value weights (P, V) and the rows that lie on a cage triangle (P,)."""
    x = torch.as_tensor(points, dtype=torch.float64, device=device)
    v = torch.as_tensor(cage, dtype=torch.float64, device=device)
    f = torch.as_tensor(tri, dtype=torch.int64, device=device)
    d_vec = v[None] - x[:, None]
    d = d_vec.norm(dim=2)
    u = d_vec / d[..., None]
    u1, u2, u3 = u[:, f[:, 0]], u[:, f[:, 1]], u[:, f[:, 2]]
    lengths = torch.stack(((u2 - u3).norm(dim=2), (u3 - u1).norm(dim=2), (u1 - u2).norm(dim=2)), 2)
    th = 2 * torch.asin((lengths / 2).clamp(0, 1))  # (P, T, 3)
    h = th.sum(2) / 2
    dd = d[:, f]  # (P, T, 3)
    on_triangle = torch.pi - h < 1e-10
    sin_th = torch.sin(th)
    nxt, prv = sin_th.roll(-1, 2), sin_th.roll(1, 2)
    c = 2 * torch.sin(h)[..., None] * torch.sin(h[..., None] - th) / (nxt * prv) - 1
    sign = torch.sign((u1 * torch.cross(u2, u3, dim=2)).sum(2))
    s = sign[..., None] * torch.sqrt((1 - c**2).clamp_min(0))
    degenerate = (s.abs() <= 1e-12).any(2) | on_triangle
    w = (th - c.roll(-1, 2) * th.roll(1, 2) - c.roll(1, 2) * th.roll(-1, 2)) / (
        dd * nxt * s.roll(1, 2)
    )
    w = torch.nan_to_num(w.masked_fill(degenerate[..., None], 0.0), nan=0.0, posinf=0.0, neginf=0.0)
    local = torch.zeros((len(x), len(v)), dtype=torch.float64, device=device)
    local.index_add_(1, f.reshape(-1), w.reshape(len(x), -1))
    on_row = on_triangle.any(1)
    total = local.sum(1, keepdim=True)
    local = local / torch.where(on_row[:, None], torch.ones_like(total), total)
    return local.cpu().numpy(), on_row.cpu().numpy()


def _ring_fan(ring, centre, flip):
    ring = np.asarray(ring)
    fan = np.stack((ring, np.roll(ring, -1), np.full(len(ring), centre)), 1)
    return fan[:, [1, 0, 2]] if flip else fan


def _ordered_ring(ids, triangles):
    """Order the boundary loop through ``ids`` along the triangle boundary edges."""
    ids = set(int(i) for i in ids)
    count = {}
    directed = {}
    for t in triangles:
        for a, b in ((t[0], t[1]), (t[1], t[2]), (t[2], t[0])):
            key = (min(a, b), max(a, b))
            count[key] = count.get(key, 0) + 1
            directed[(int(a), int(b))] = True
    nxt = {
        a: b for (a, b) in directed if count[(min(a, b), max(a, b))] == 1 and a in ids and b in ids
    }
    start = min(nxt)
    loop = [start]
    while nxt.get(loop[-1], start) != start:
        loop.append(nxt[loop[-1]])
        if len(loop) > len(ids):
            raise ValueError("Contact-root ring is not one boundary loop")
    if len(loop) != len(ids):
        raise ValueError("Contact-root ring ids differ from its boundary loop")
    return np.asarray(loop)


@dataclass(frozen=True)
class RootWallBinding:
    lumen_nodes: np.ndarray  # (R, 3) mesh node ids of the lumen triangle of each root vertex
    barycentric: np.ndarray  # (R, 3)
    cage_triangles: np.ndarray  # (C, 3): root triangles + inlet/outlet fans (outward)
    inlet: np.ndarray
    outlet: np.ndarray
    reference_positions: np.ndarray  # mesh positions of the registration reference state
    reference_cage: np.ndarray  # (R + 2, 3)
    design_offset_m: np.ndarray  # (R,) dropped root-to-lumen offsets at the reference state

    def root(self, positions):
        positions = np.asarray(positions, float)
        return np.einsum("rk,rkc->rc", self.barycentric, positions[self.lumen_nodes])

    def cage(self, positions):
        root = self.root(positions)
        return np.vstack((root, root[self.inlet].mean(0), root[self.outlet].mean(0)))

    def carry(self, reference_points, positions, device="cpu"):
        """World points of shell points given in the reference-state annular pose."""
        weights = mean_value_weights(
            reference_points, self.reference_cage, self.cage_triangles, device
        )
        return weights @ self.cage(positions)

    def summary(self):
        return {
            "registration": "wall",
            "root_vertices": len(self.barycentric),
            "cage_triangles": len(self.cage_triangles),
            "dropped_design_offset_mm_median_max": [
                float(np.median(self.design_offset_m) * 1e3),
                float(self.design_offset_m.max() * 1e3),
            ],
        }


def build_root_wall_binding(
    root_reference, root_triangles, inlet, outlet, reference_positions, lumen_triangles
):
    """Bind the contact root (world, at the reference state) to the lumen surface."""
    reference_positions = np.asarray(reference_positions, float)
    root_reference = np.asarray(root_reference, float)
    root_triangles = np.asarray(root_triangles, np.int64)
    lumen_triangles = np.asarray(lumen_triangles, np.int64)
    if not len(lumen_triangles):
        raise ValueError("Wall registration needs the root lumen surface 175")
    tri, bary, offset = embed_on_surface(root_reference, reference_positions, lumen_triangles)
    inlet = _ordered_ring(inlet, root_triangles)
    outlet = _ordered_ring(outlet, root_triangles)
    n = len(root_reference)
    # The fans close the tube with the orientation of the root triangles' boundary edges.
    cage = np.vstack((root_triangles, _ring_fan(inlet, n, True), _ring_fan(outlet, n + 1, True)))
    binding = RootWallBinding(
        lumen_nodes=lumen_triangles[tri],
        barycentric=bary,
        cage_triangles=cage,
        inlet=inlet,
        outlet=outlet,
        reference_positions=reference_positions,
        reference_cage=np.zeros(0),
        design_offset_m=offset,
    )
    reference_cage = binding.cage(reference_positions)
    volume = np.einsum(
        "ij,ij->i",
        reference_cage[cage[:, 0]],
        np.cross(reference_cage[cage[:, 1]], reference_cage[cage[:, 2]]),
    ).sum()
    if volume < 0:
        cage = cage[:, [1, 0, 2]]
    edges = {}
    for t in cage:
        for a, b in ((t[0], t[1]), (t[1], t[2]), (t[2], t[0])):
            edges[(int(a), int(b))] = edges.get((int(a), int(b)), 0) + 1
    if any(v != 1 or edges.get((b, a)) != 1 for (a, b), v in edges.items()):
        raise ValueError("Contact-root cage is not a closed, consistently oriented surface")
    return RootWallBinding(
        lumen_nodes=binding.lumen_nodes,
        barycentric=bary,
        cage_triangles=cage,
        inlet=inlet,
        outlet=outlet,
        reference_positions=reference_positions,
        reference_cage=reference_cage,
        design_offset_m=offset,
    )
