"""Watertight triangle meshes of the lumen and outer wall surface of a vessel system.

The surface is the zero level set of the analytic field of ``vessel_sdf`` (lumen: the signed
distance, wall: the distance minus the local wall thickness), extracted by marching tetrahedra on
a lattice of ``spacing_mm`` restricted to the blocks that touch the surface. Every lattice cube is
cut into six Kuhn tetrahedra, so neighboring cubes agree on the face diagonals and the mesh is
closed without any junction special case; vertices are shared through their lattice edge. Each
vertex is then moved along the field gradient onto the exact level set, which removes the
interpolation error of the extraction and leaves the chord sag of the triangles.
"""

from dataclasses import dataclass

import numpy as np
import torch

from cardioforger.anatomy.vessel_graph import SYSTEMS, VesselGraph
from cardioforger.anatomy.vessel_sdf import GraphSDF, segment_table

LEVELS = ("lumen", "wall")
BLOCK = 12
LIPSCHITZ = 1.5
# cube corner c has lattice offset (c & 1, c >> 1 & 1, c >> 2 & 1); the six Kuhn tetrahedra
_TETS = np.array(
    [[0, a, a | b, 7] for a, b in [(1, 2), (1, 4), (2, 1), (2, 4), (4, 1), (4, 2)]], np.int64
)
_CORNER = np.array([[c & 1, (c >> 1) & 1, (c >> 2) & 1] for c in range(8)], np.int64)


@dataclass(frozen=True)
class SurfaceMesh:
    vertices: torch.Tensor
    triangles: torch.Tensor

    def edge_counts(self):
        """Number of triangles on every undirected edge (2 everywhere when watertight)."""
        t = self.triangles.long()
        e = torch.cat([t[:, [0, 1]], t[:, [1, 2]], t[:, [2, 0]]])
        e = e.sort(1)[0]
        key = e[:, 0] * (len(self.vertices) + 1) + e[:, 1]
        return torch.unique(key, return_counts=True)[1]

    @property
    def watertight(self):
        c = self.edge_counts()
        return bool(len(c)) and bool((c == 2).all())

    @property
    def euler_characteristic(self):
        return len(self.vertices) - len(self.edge_counts()) + len(self.triangles)

    def area_mm2(self):
        v, t = self.vertices.double(), self.triangles.long()
        return float(
            0.5
            * torch.cross(v[t[:, 1]] - v[t[:, 0]], v[t[:, 2]] - v[t[:, 0]], dim=1).norm(dim=1).sum()
        )

    def volume_mm3(self):
        v, t = self.vertices.double(), self.triangles.long()
        return float((v[t[:, 0]] * torch.cross(v[t[:, 1]], v[t[:, 2]], dim=1)).sum() / 6.0)


def level_field(sdf: GraphSDF, system, level):
    """Callable points [P,3] -> field [P] whose zero set is the lumen or the outer wall surface."""
    s = SYSTEMS.index(system)

    def field(points):
        r = sdf.distance(points)
        d = r.distance[:, s]
        return d if level == "lumen" else d - r.wall_mm[:, s]

    return field


def system_sdf(graph: VesselGraph, system, spacing_mm, device="cuda:0"):
    """GraphSDF whose reach covers the wall surface of ``system`` at ``spacing_mm``."""
    keep = graph.node_system == SYSTEMS.index(system)
    wall = float(graph.wall_mm[keep].max(initial=0.0))
    reach = wall + 6.0 * spacing_mm
    return GraphSDF(graph, device=device, reach_mm=reach, cell_mm=max(reach, 2.0))


def _active_blocks(graph, system, field, spacing, pad, device):
    t = segment_table(graph)
    keep = t["system"] == SYSTEMS.index(system)
    if not keep.any():
        return None, None
    a, b = t["a"][keep], t["b"][keep]
    rr = np.maximum(t["ra"], t["rb"])[keep] + np.maximum(t["wa"], t["wb"])[keep] + pad
    lo_all = (np.minimum(a, b) - rr[:, None]).min(0)
    hi_all = (np.maximum(a, b) + rr[:, None]).max(0)
    edge = BLOCK * spacing
    dims = np.ceil((hi_all - lo_all) / edge).astype(np.int64)
    lo = np.floor((np.minimum(a, b) - rr[:, None] - lo_all) / edge).astype(np.int64)
    hi = np.floor((np.maximum(a, b) + rr[:, None] - lo_all) / edge).astype(np.int64)
    lo, hi = np.clip(lo, 0, dims - 1), np.clip(hi, 0, dims - 1)
    ids = []
    for chunk in np.array_split(np.arange(len(lo)), max(len(lo) // 4000, 1)):
        span = hi[chunk] - lo[chunk] + 1
        count = span.prod(1)
        seg = np.repeat(np.arange(len(chunk)), count)
        off = np.arange(count.sum()) - np.repeat(np.cumsum(count) - count, count)
        sp = span[seg]
        cell = lo[chunk][seg] + np.stack(
            [off // (sp[:, 1] * sp[:, 2]), (off // sp[:, 2]) % sp[:, 1], off % sp[:, 2]], 1
        )
        ids.append(np.unique((cell[:, 0] * dims[1] + cell[:, 1]) * dims[2] + cell[:, 2]))
    ids = np.unique(np.concatenate(ids))
    cell = np.stack([ids // (dims[1] * dims[2]), (ids // dims[2]) % dims[1], ids % dims[2]], 1)
    centre = lo_all + (cell + 0.5) * edge
    value = field(torch.as_tensor(centre, dtype=torch.float32, device=device)).cpu().numpy()
    near = np.abs(value) <= LIPSCHITZ * 0.5 * np.sqrt(3.0) * edge + spacing
    return lo_all, cell[near]


def _march(values, corner_pos, corner_key):
    """Triangles of one batch of cubes: [C,8] values, [C,8,3] positions, [C,8] int64 node ids."""
    tets = torch.as_tensor(_TETS, device=values.device)
    fv = values[:, tets]
    pv = corner_pos[:, tets]
    kv = corner_key[:, tets]
    fv, pv, kv = fv.reshape(-1, 4), pv.reshape(-1, 4, 3), kv.reshape(-1, 4)
    inside = fv < 0
    n_in = inside.sum(1)
    mixed = (n_in > 0) & (n_in < 4)
    fv, pv, kv, inside, n_in = fv[mixed], pv[mixed], kv[mixed], inside[mixed], n_in[mixed]
    if len(fv) == 0:
        return None
    # the vertex of a one-sided tetrahedron: the lone inside (n_in=1) or lone outside (n_in=3)
    lone_in = inside.long().argmax(1)
    lone_out = (~inside).long().argmax(1)
    lone = torch.where(n_in == 1, lone_in, lone_out)
    tri = []  # each entry: (tet index, pair [T,3,2] of tet-local vertex indices)
    one = (n_in == 1) | (n_in == 3)
    if one.any():
        tid = torch.nonzero(one)[:, 0]
        v = lone[tid]
        others = torch.stack([(v + 1) % 4, (v + 2) % 4, (v + 3) % 4], 1)
        tri.append((tid, torch.stack([v[:, None].expand(-1, 3), others], 2)))
    two = n_in == 2
    if two.any():
        tid = torch.nonzero(two)[:, 0]
        order = torch.argsort(inside[tid].long(), dim=1, descending=True)  # inside first
        a, b, c, d = (order[:, k] for k in range(4))
        q = torch.stack(
            [
                torch.stack([a, c], 1),
                torch.stack([a, d], 1),
                torch.stack([b, d], 1),
                torch.stack([b, c], 1),
            ],
            1,
        )
        tri.append((tid, q[:, [0, 1, 2]]))
        tri.append((tid, q[:, [0, 2, 3]]))
    verts, ids, orient = [], [], []
    for tid, pair in tri:
        i0, i1 = pair[..., 0], pair[..., 1]
        rows = tid[:, None].expand_as(i0)
        f0, f1 = fv[rows, i0], fv[rows, i1]
        t = (f0 / (f0 - f1)).clamp(0.0, 1.0)
        p0, p1 = pv[rows, i0], pv[rows, i1]
        verts.append(p0 + (p1 - p0) * t[..., None])
        k0, k1 = kv[rows, i0], kv[rows, i1]
        ids.append(torch.stack([torch.minimum(k0, k1), torch.maximum(k0, k1)], -1))
        w_in = inside[tid].float()
        p_in = (pv[tid] * w_in[..., None]).sum(1) / w_in.sum(1, keepdim=True)
        p_out = (pv[tid] * (1 - w_in)[..., None]).sum(1) / (1 - w_in).sum(1, keepdim=True)
        orient.append(p_out - p_in)
    verts, ids, orient = torch.cat(verts), torch.cat(ids), torch.cat(orient)
    normal = torch.cross(verts[:, 1] - verts[:, 0], verts[:, 2] - verts[:, 0], dim=1)
    flip = (normal * orient).sum(1) < 0
    verts[flip] = verts[flip][:, [0, 2, 1]]
    ids[flip] = ids[flip][:, [0, 2, 1]]
    return verts, ids


def extract_surface(
    graph: VesselGraph, system, level="lumen", spacing_mm=0.5, *, device="cuda:0", project_steps=2
) -> SurfaceMesh:
    """Closed mesh of the ``level`` ('lumen' or 'wall') surface of ``system`` at lattice spacing."""
    if level not in LEVELS:
        raise ValueError(f"level must be one of {LEVELS}")
    dev = torch.device(device)
    sdf = system_sdf(graph, system, spacing_mm, dev)
    field = level_field(sdf, system, level)
    return extract_field_surface(graph, system, field, spacing_mm, device, project_steps)


def extract_field_surface(
    graph: VesselGraph, system, field, spacing_mm=0.5, device="cuda:0", project_steps=2
) -> SurfaceMesh:
    """Closed mesh of the zero level set of ``field`` (points [P,3] -> values [P], negative
    inside) near the segments of ``system`` of ``graph``; blocks are chosen from the segment
    extent, so the radii of ``graph`` must cover the whole shape of the field."""
    dev = torch.device(device)
    lo, blocks = _active_blocks(graph, system, field, spacing_mm, 3.0 * spacing_mm, dev)
    if lo is None or len(blocks) == 0:
        z = torch.zeros((0, 3), device=dev)
        return SurfaceMesh(z, torch.zeros((0, 3), dtype=torch.int32, device=dev))
    n = BLOCK + 1
    grid = np.stack(np.meshgrid(*[np.arange(n)] * 3, indexing="ij"), -1).reshape(-1, 3)
    cube = np.stack(np.meshgrid(*[np.arange(BLOCK)] * 3, indexing="ij"), -1).reshape(-1, 3)
    lattice = (int(blocks.max()) + 2) * BLOCK
    g_tensor = torch.as_tensor(grid, device=dev)
    c_tensor = torch.as_tensor(cube, device=dev)
    corner = torch.as_tensor(_CORNER, device=dev)
    all_verts, all_keys = [], []
    origin = torch.as_tensor(lo, dtype=torch.float64, device=dev)
    per_chunk = max(2_000_000 // len(grid), 1)
    for s0 in range(0, len(blocks), per_chunk):
        bl = torch.as_tensor(blocks[s0 : s0 + per_chunk], device=dev)
        node = bl[:, None, :] * BLOCK + g_tensor[None]  # [B, n^3, 3] lattice coordinates
        pts = (origin + node.double() * spacing_mm).float()
        f = field(pts.reshape(-1, 3)).reshape(len(bl), n, n, n)
        f = torch.where(f == 0, torch.full_like(f, 1e-7), f)
        cell = bl[:, None, :] * BLOCK + c_tensor[None]  # [B, BLOCK^3, 3]
        local = c_tensor
        idx = local[:, None, :] + corner[None]  # [BLOCK^3, 8, 3]
        vals = f[:, idx[..., 0], idx[..., 1], idx[..., 2]]  # [B, BLOCK^3, 8]
        any_in, any_out = (vals < 0).any(2), (vals >= 0).any(2)
        mixed = any_in & any_out
        if not mixed.any():
            continue
        b_i, c_i = torch.nonzero(mixed, as_tuple=True)
        v8 = vals[b_i, c_i]
        corner_node = cell[b_i, c_i][:, None, :] + corner[None]
        corner_pos = (origin + corner_node.double() * spacing_mm).float()
        key = (corner_node[..., 0] * lattice + corner_node[..., 1]) * lattice + corner_node[..., 2]
        out = _march(v8, corner_pos, key)
        if out is None:
            continue
        all_verts.append(out[0])
        all_keys.append(out[1])
    if not all_verts:
        z = torch.zeros((0, 3), device=dev)
        return SurfaceMesh(z, torch.zeros((0, 3), dtype=torch.int32, device=dev))
    verts, keys = torch.cat(all_verts), torch.cat(all_keys)  # [T,3,3], [T,3,2]
    flat_key = (keys[..., 0] * (2 * lattice**2) + (keys[..., 1] - keys[..., 0])).reshape(-1)
    unique, inverse = torch.unique(flat_key, return_inverse=True)
    position = torch.zeros((len(unique), 3), device=dev)
    position[inverse] = verts.reshape(-1, 3)
    triangles = inverse.reshape(-1, 3).to(torch.int32)
    for _ in range(project_steps):
        position = _project(position, field, spacing_mm)
    return SurfaceMesh(position, triangles)


def _project(points, field, spacing):
    step = 0.25 * spacing
    value = field(points)
    grad = torch.stack(
        [
            (field(points + e) - field(points - e)) / (2 * step)
            for e in (torch.eye(3, device=points.device) * step)
        ],
        1,
    )
    norm2 = (grad * grad).sum(1)
    shift = (value / norm2.clamp_min(1e-6))[:, None] * grad
    ok = (norm2 > 0.25) & (value.abs() < 2 * spacing)
    return points - torch.where(ok[:, None], shift, 0.0)


def surface_error(
    mesh: SurfaceMesh, graph: VesselGraph, system, level="lumen", samples=4, device="cuda:0"
):
    """Distance of the mesh from the analytic level set (field values at vertices and faces)."""
    dev = torch.device(device)
    sdf = system_sdf(graph, system, 0.5, dev)
    field = level_field(sdf, system, level)
    v, t = mesh.vertices, mesh.triangles.long()
    gen = torch.Generator(device=dev).manual_seed(0)
    w = torch.rand((len(t), samples, 3), generator=gen, device=dev)
    w = w / w.sum(2, keepdim=True)
    pts = (v[t][:, None] * w[..., None]).sum(2).reshape(-1, 3)
    face = field(pts).abs()
    vert = field(v).abs()
    q = lambda x, p: float(torch.quantile(x[:: max(len(x) // 4_000_000, 1)], p))  # noqa: E731
    return {
        "vertex_max_mm": float(vert.max()),
        "vertex_rms_mm": float(vert.square().mean().sqrt()),
        "face_mean_mm": float(face.mean()),
        "face_p99_mm": q(face, 0.99),
        "face_max_mm": float(face.max()),
    }
