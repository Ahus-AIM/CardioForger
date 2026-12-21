"""The heart over the beat as the pose step has it: sampled frames and, on demand, a lattice field.

``SweptEnvelope`` is what the pose step reads once from the case (the outer-surface and epicardial
nodes of the sampled frames, native metres) and what the accommodation of the mediastinum needs:
the same frames in chest millimetres for any placement (``nodes_mm``) and the union of the heart
over those frames as a field on the model lattice (``field``): occupancy and a truncated signed
distance. The field is computed once per placement and cached; it is not part of the fit unless a
consumer asks for it.

Occupancy: the outer-surface nodes of every frame are splatted into voxels, closed by a few voxels
(the node spacing is about 2 mm), and the interior is filled by flood fill from the outside. The
mesh surface is open at its ports (the rims where the vessel stubs begin); the rim polygons of
every frame (``rims_m``) are filled by radial lines to their centroid, so the fill cannot enter
the chamber cavities through them: the swept heart is solid, cavities and mouths included, and
ends at the rim planes (the stubs beyond are the openings, not heart). It is
an envelope, not a tetrahedral rasterization: the union over the frames may exceed the true swept
volume by about one voxel (a node is rounded to the nearest voxel center; 7 percent of the volume
of a 20 mm sphere on a 1 mm lattice) and never falls short of a node.
Signed distance: 26-neighbor chamfer (weights ``h``, ``h sqrt 2``, ``h sqrt 3``) truncated at
``band_mm``, negative inside, zero half a voxel from the voxel centers on either side, up to about
8 percent too large along oblique directions.
"""

from dataclasses import dataclass, field

import numpy as np
import torch
import torch.nn.functional as tnf

_OFFSETS = [
    (i, j, k) for i in (-1, 0, 1) for j in (-1, 0, 1) for k in (-1, 0, 1) if (i, j, k) != (0, 0, 0)
]


@dataclass
class SweptField:
    """Union of the swept heart on a window of the model lattice (chest millimetres)."""

    origin_mm: np.ndarray
    """Centre of voxel [0, 0, 0]."""
    spacing_mm: float
    occupied: np.ndarray
    """bool [nx, ny, nz]: inside the union of the sampled frames."""
    sdf_mm: np.ndarray
    """float16 [nx, ny, nz]: signed distance to the union, negative inside, clipped at +-band."""
    band_mm: float
    seconds: float = 0.0

    def lattice(self):
        return {
            "origin_mm": [float(v) for v in self.origin_mm],
            "spacing_mm": float(self.spacing_mm),
            "shape": [int(n) for n in self.occupied.shape],
        }


@dataclass
class SweptEnvelope:
    times_s: np.ndarray
    """[F] sampled times of the beat (s)."""
    surface_m: np.ndarray
    """[F, N, 3] outer-surface nodes of the rigid-transport cells, native metres."""
    epicardium_m: np.ndarray
    """[F, M, 3] epicardial nodes, native metres."""
    rims_m: tuple = ()
    """Per port, the ordered rim polygon of every frame: [F, K, 3] arrays, native metres."""
    cavities_m: tuple = ()
    """Per chamber ``(nodes [F, K, 3] native metres, triangles [T, 3] indices into the K nodes)``:
    its cavity surface, closed, at every frame."""
    _fields: dict = field(default_factory=dict, repr=False)

    def nodes_mm(self, placement, which="surface"):
        """The nodes of every frame in chest millimetres under a ``Placement``: [F, N, 3]."""
        nodes = self.surface_m if which == "surface" else self.epicardium_m
        return placement.forward(nodes.reshape(-1, 3)).reshape(nodes.shape)

    def cavity_surfaces_mm(self, placement):
        """The closed cavity surface of every chamber in chest millimetres under a ``Placement``:
        a list of ``(nodes [F, K, 3], triangles [T, 3])``; ``_swept_field`` samples the triangles
        on the device (about 1 mm between points)."""
        return [
            (
                placement.forward(np.asarray(nodes).reshape(-1, 3)).reshape(np.shape(nodes)),
                np.asarray(triangles),
            )
            for nodes, triangles in self.cavities_m
        ]

    def caps_mm(self, placement, step_mm=0.5):
        """Points that fill the rim polygons of every frame (radial lines to the centroid) in chest
        millimetres under a ``Placement``: [P, 3]; empty without rims."""
        parts = []
        for rim in self.rims_m:
            polygon = placement.forward(np.asarray(rim).reshape(-1, 3)).reshape(np.shape(rim))
            centre = polygon.mean(1, keepdims=True)
            length = float(np.linalg.norm(polygon - centre, axis=2).max())
            t = np.linspace(0.0, 1.0, max(int(np.ceil(length / step_mm)) + 1, 2))
            line = centre[:, :, None] + t[None, None, :, None] * (polygon - centre)[:, :, None]
            parts.append(line.reshape(-1, 3))
        return np.concatenate(parts) if parts else np.zeros((0, 3))

    def field(self, placement, grid, device="cuda:0", margin_mm=25.0, band_mm=12.0, close_voxels=2):
        """The ``SweptField`` of a placement on the lattice of ``grid`` (cached per placement)."""
        key = (  # everything the field depends on: the whole placement, the lattice, the device
            tuple(np.round(np.asarray(placement.matrix, float).ravel(), 9)),
            tuple(np.round(np.asarray(placement.offset, float), 6)),
            tuple(np.round(np.asarray(placement.pivot, float), 6)),
            tuple(np.round(placement.rotation.ravel(), 9)),
            tuple(np.round(placement.translation, 6)),
            tuple(np.round(np.asarray(grid["origin_mm"], float), 6)),
            float(grid["spacing_mm"]),
            tuple(int(n) for n in grid["shape"]),
            str(device),
            float(margin_mm),
            float(band_mm),
            int(close_voxels),
        )
        if key not in self._fields:
            self._fields[key] = _swept_field(
                self.nodes_mm(placement),
                grid,
                device,
                margin_mm,
                band_mm,
                close_voxels,
                self.caps_mm(placement),
                self.cavity_surfaces_mm(placement),
            )
        return self._fields[key]


def _triangle_chunks(nodes, triangles, step_mm, device, frames_per_chunk=4):
    """Points on the triangles of every frame as float32 CUDA chunks [P, 3]: ``nodes`` [F, K, 3],
    ``triangles`` [T, 3]; the barycentric lattice of each triangle has about ``step_mm`` between
    its points (the 99th percentile of the edge lengths sets the lattice). Float32 throughout, the
    points are the weighted sums of the corners in the order of the corner index."""
    corners = torch.as_tensor(np.asarray(nodes, np.float32), device=device)[
        :, torch.as_tensor(np.asarray(triangles), device=device)
    ]  # [F, T, 3, 3]
    edges = torch.linalg.vector_norm(corners - corners.roll(1, dims=2), dim=-1).reshape(-1)
    edges, _ = torch.sort(edges.double())
    virtual = 0.99 * (len(edges) - 1)  # 'linear' percentile
    low = int(np.floor(virtual))
    high = min(low + 1, len(edges) - 1)
    edge = float(edges[low] + (edges[high] - edges[low]) * (virtual - low))
    n = max(int(np.ceil(edge / step_mm)), 1)
    u, v = np.meshgrid(np.arange(n + 1), np.arange(n + 1), indexing="ij")
    keep = (u + v) <= n
    w = np.stack([1.0 - (u + v)[keep] / n, u[keep] / n, v[keep] / n], 1).astype(np.float32)
    w = torch.as_tensor(w, device=device)  # [S, 3]
    for f0 in range(0, corners.shape[0], frames_per_chunk):
        c = corners[f0 : f0 + frames_per_chunk, :, None]  # [f, T, 1, 3, 3]
        points = (
            c[:, :, :, 0] * w[:, 0, None]
            + c[:, :, :, 1] * w[:, 1, None]
            + c[:, :, :, 2] * w[:, 2, None]
        )
        yield points.reshape(-1, 3)


def _chamfer(source, h, steps):
    """Distance (same unit as ``h``) from every voxel to the nearest voxel of ``source``,
    26-neighbor chamfer, exact up to ``steps`` voxels, ``inf`` beyond."""
    d = torch.where(source, 0.0, torch.inf).to(torch.float32)
    for _ in range(steps):
        padded = tnf.pad(d[None, None], (1, 1, 1, 1, 1, 1), value=torch.inf)[0, 0]
        n = d.shape
        best = d
        for i, j, k in _OFFSETS:
            shifted = padded[1 + i : 1 + i + n[0], 1 + j : 1 + j + n[1], 1 + k : 1 + k + n[2]]
            best = torch.minimum(best, shifted + h * float(np.sqrt(abs(i) + abs(j) + abs(k))))
        d = best
    return d


def _fill(shell, device):
    """Voxels not reachable from the window border without crossing ``shell`` (6-connected)."""
    free = ~shell
    outside = torch.zeros_like(shell)
    outside[0], outside[-1] = free[0], free[-1]
    outside[:, 0], outside[:, -1] = free[:, 0], free[:, -1]
    outside[:, :, 0], outside[:, :, -1] = free[:, :, 0], free[:, :, -1]
    for round_ in range(4096):
        grown = tnf.max_pool3d(outside[None, None].float(), 3, 1, 1)[0, 0] > 0
        grown = grown & free
        if round_ % 16 == 15 and bool((grown == outside).all()):
            break
        outside = grown
    return ~outside


def _swept_field(
    nodes_mm, grid, device, margin_mm, band_mm, close_voxels, caps_mm=None, cavities_mm=()
):
    """``cavities_mm``: ``(nodes, triangles)`` of every closed cavity surface, as
    ``SweptEnvelope.cavity_surfaces_mm`` gives them. The points are indexed and splatted on the
    device; only the nodes and the rim caps (small) are made on the host."""
    import time

    t0 = time.time()
    h = float(grid["spacing_mm"])
    lattice = np.asarray(grid["origin_mm"], np.float64)
    shape = np.asarray(grid["shape"], int)
    pts = nodes_mm.reshape(-1, 3)
    if caps_mm is not None and len(caps_mm):
        pts = np.concatenate([pts, caps_mm])
    lo = np.floor((pts.min(0) - margin_mm - lattice) / h).astype(int).clip(0, shape - 1)
    hi = np.ceil((pts.max(0) + margin_mm - lattice) / h).astype(int).clip(0, shape - 1)
    origin = lattice + lo * h
    size = tuple(int(n) for n in hi - lo + 1)
    with torch.no_grad():
        k = 2 * close_voxels + 1

        extent = torch.tensor(size, device=device)

        def solid(chunks):
            """Fill of the closed shell of the splatted points, the closing's growth undone."""
            shell = torch.zeros(size, dtype=torch.bool, device=device)
            for index in chunks:
                index = index[((index >= 0) & (index < extent)).all(1)]
                shell[index[:, 0], index[:, 1], index[:, 2]] = True
            # surface nodes within close_voxels of each other join into a shell
            closed = tnf.max_pool3d(shell[None, None].float(), k, 1, close_voxels)[0, 0] > 0
            filled = _fill(closed, device)
            eroded = tnf.max_pool3d((~filled)[None, None].float(), k, 1, close_voxels)[0, 0] > 0
            return ~eroded

        origin_t = torch.as_tensor(origin, device=device)

        def to_index(points):
            """Voxel index of float points (any device and float type), float64 arithmetic."""
            p = torch.as_tensor(points, device=device).double()
            return torch.round((p - origin_t) / h).to(torch.int64)

        occupied = solid([to_index(pts)])
        for chamber_nodes, triangles in cavities_mm:  # each cavity surface is closed: heart too
            occupied |= solid(
                to_index(chunk) for chunk in _triangle_chunks(chamber_nodes, triangles, 1.0, device)
            )
        steps = int(np.ceil(band_mm / h)) + 1
        outside = _chamfer(occupied, h, steps)
        inside = _chamfer(~occupied, h, steps)
        # the surface lies half a voxel from the voxel centers on either side
        sdf = torch.where(occupied, -(inside - 0.5 * h), outside - 0.5 * h).clamp(-band_mm, band_mm)
        result = SweptField(
            origin_mm=origin,
            spacing_mm=h,
            occupied=occupied.cpu().numpy(),
            sdf_mm=sdf.to(torch.float16).cpu().numpy(),
            band_mm=float(band_mm),
        )
    result.seconds = time.time() - t0
    return result
