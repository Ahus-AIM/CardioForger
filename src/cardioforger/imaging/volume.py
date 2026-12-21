"""CUDA (or any torch device) rasterization of the deformed tetrahedral mesh.

Voxel centers at ``origin + R (i + 0.5) * spacing``; tensors are indexed ``[x, y, z]`` where
``x, y, z`` are the grid axes: the columns of the orthonormal ``rotation`` R (identity for an
axis-aligned grid, then the centers are ``origin + (i + 0.5) * spacing``). Grid coordinates of
a world point are ``R^T (p - origin)``; the rasterizer moves the frame into them once and
runs on the axis-aligned lattice.
A voxel belongs to a tetrahedron when all barycentric coordinates are at least
``-BARYCENTRIC_TOLERANCE`` (float32 test; a center within that fraction of a
tetrahedron's size of a face may be claimed by both neighbors). Where
tetrahedra of different labels share a face the larger label wins
(deterministic ``amax``); this is a documented tie rule, not anatomy.
Candidate voxels are generated per tetrahedron bounding box; tetrahedra are
grouped by power-of-two box extents so the candidate count follows each
group's own box rather than the largest box in the mesh.
Chamber cavities are voxels outside every tetrahedron whose center has odd
crossing parity with the closed cavity surface along +x (centers are sampled
off the exact lattice by a fixed sub-micro-voxel offset to avoid edge ties).
Work is chunked so that no more than ``chunk_elements`` candidate voxels exist at once.
With ``element_labels`` the rasterizer also keeps, sparsely, one containing element per voxel
inside an element of those labels (the largest index among them), for material-coordinate
texture; the part ids are the same as without it.
"""

from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as F

from cardioforger.imaging import parts as mesh_parts
from cardioforger.imaging.frames import ImagingFrame
from cardioforger.imaging.linear import rows_matmul

BARYCENTRIC_TOLERANCE = 1e-5  # dimensionless barycentric slack for the float32 test
IDENTITY_ROTATION = ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0))
ROTATION_TOLERANCE = 1e-9  # orthonormality of the rotation (max |R^T R - I|)
_OFFSET_CACHE = {}
COLUMN_OFFSET = (3.1e-7, 1.7e-7)  # fractions of a voxel, fixed


@dataclass(frozen=True)
class VoxelGrid:
    origin_m: tuple
    spacing_m: float
    shape: tuple
    rotation: tuple = IDENTITY_ROTATION  # row-major 3x3; columns are the grid axes in world

    def __post_init__(self):
        matrix = np.asarray(self.rotation, dtype=float)
        if matrix.shape != (3, 3) or not np.isfinite(matrix).all():
            raise ValueError("rotation must be a finite 3x3 matrix")
        if np.abs(matrix.T @ matrix - np.eye(3)).max() > ROTATION_TOLERANCE:
            raise ValueError("rotation must be orthonormal (R^T R = I)")
        object.__setattr__(self, "rotation", tuple(tuple(float(v) for v in row) for row in matrix))

    @classmethod
    def from_bounds(cls, bounds_m, spacing_m):
        low, high = (np.asarray(b, dtype=float) for b in bounds_m)
        if low.shape != (3,) or high.shape != (3,) or not (high > low).all():
            raise ValueError("bounds_m must be ((x0, y0, z0), (x1, y1, z1)) with x1 > x0 ...")
        if not np.isfinite(spacing_m) or spacing_m <= 0:
            raise ValueError("spacing_m must be finite positive metres")
        shape = tuple(int(n) for n in np.ceil((high - low) / spacing_m - 1e-9))
        return cls(tuple(low.tolist()), float(spacing_m), shape)

    @property
    def axis_aligned(self):
        return self.rotation == IDENTITY_ROTATION

    @property
    def kind(self):
        return "axis-aligned box" if self.axis_aligned else "oriented slab"

    def require_axis_aligned(self, user):
        if not self.axis_aligned:
            raise ValueError(f"{user} needs an axis-aligned grid; got a rotated {self.kind}")

    def _matrix(self, like):
        return torch.tensor(self.rotation, dtype=torch.float64, device=like.device)

    def to_grid(self, points):
        """Grid coordinates ``R^T (p - origin)`` (metres) of world ``points`` (..., 3) float64."""
        origin = torch.tensor(self.origin_m, dtype=torch.float64, device=points.device)
        relative = points - origin
        if self.axis_aligned:
            return relative  # exact: no matrix product, bit-identical to the pre-rotation code
        return rows_matmul(relative, self._matrix(points))  # row vectors: (R^T v)^T = v^T R

    def to_world(self, points):
        """World coordinates ``origin + R g`` of grid coordinates ``points`` (..., 3)."""
        origin = torch.tensor(self.origin_m, dtype=torch.float64, device=points.device)
        if self.axis_aligned:
            return points + origin
        return rows_matmul(points, self._matrix(points).T) + origin

    def centres_1d(self, axis, device):
        """Grid-frame centers (m, along grid axis ``axis``) offset by the origin if axis-aligned.

        For a rotated grid use :meth:`world_centres`; this is only a world coordinate when
        ``axis_aligned``.
        """
        n = self.shape[axis]
        index = torch.arange(n, device=device, dtype=torch.float64)
        return self.origin_m[axis] + (index + 0.5) * self.spacing_m

    def world_centres(self, device):
        """World positions of all voxel centers, float64 (nx, ny, nz, 3)."""
        axes = [
            (torch.arange(n, device=device, dtype=torch.float64) + 0.5) * self.spacing_m
            for n in self.shape
        ]
        local = torch.stack(torch.meshgrid(*axes, indexing="ij"), dim=-1)
        return self.to_world(local)

    def indexed_centres(self, indices):
        """World coordinates at selected flattened voxel indices."""
        ny, nz = self.shape[1:]
        idx = torch.stack((indices // (ny * nz), (indices // nz) % ny, indices % nz), -1)
        return self.to_world((idx.to(torch.float64) + 0.5) * self.spacing_m)


@dataclass
class RasterVolume:
    part_id: torch.Tensor  # int32 (nx, ny, nz)
    grid: VoxelGrid
    time_s: float
    frame_source_identity: str
    counts: dict
    # Optional: (linear voxel index (K,) int64, element index (K,) int64) for voxels inside an
    # element of the requested labels, and the texture of a bound ``scene.texture`` (or None).
    elements: tuple | None = None
    texture: object = None
    native_replacement_labels: tuple = ()
    # Native myocardial voxels of the painted volume that no raster owner tracks: the atrial muscle
    # a scene layer owns outside the native mesh (a layered model's vein sleeves and stub caps).
    layer_owned_myocardium: bool = False

    def property_volume(self, value_by_part_id, background_value):
        """Float volume from a part-id -> value table; a present id without a value is an error."""
        table = {mesh_parts.BACKGROUND_ID: background_value, **value_by_part_id}
        size = max(max(table), int(self.part_id.max())) + 1
        lut = torch.full((size,), float("nan"), dtype=torch.float32, device=self.part_id.device)
        for key, value in table.items():
            lut[key] = value
        # Embedding accepts the raster's int32 indices directly. Advanced indexing
        # otherwise creates an avoidable full-volume int64 copy for every property.
        volume = F.embedding(self.part_id, lut[:, None]).squeeze(-1)
        if torch.isnan(volume).any():
            present = torch.unique(self.part_id).tolist()
            missing = [p for p in present if np.isnan(lut[p].item())]
            raise ValueError(f"Voxels with parts lacking values: {missing}")
        return volume


def _chunks(count, per_item, budget):
    step = max(1, budget // max(per_item, 1))
    for start in range(0, count, step):
        yield slice(start, min(start + step, count))


def _index_range(low, high, grid, axis):
    """Voxel indices whose centers lie in [low, high], clamped to the grid; may be empty."""
    first = torch.ceil((low - grid.origin_m[axis]) / grid.spacing_m - 0.5).long()
    last = torch.floor((high - grid.origin_m[axis]) / grid.spacing_m - 0.5).long()
    return first.clamp(0, grid.shape[axis]), last.clamp(-1, grid.shape[axis] - 1)


def _offsets(size, device):
    """Integer offsets filling a box, cached per (box, device): topology-free data."""
    key = (tuple(int(s) for s in size), str(device))
    cached = _OFFSET_CACHE.get(key)
    if cached is None:
        axes = [torch.arange(int(s), device=device) for s in size]
        cached = torch.stack(torch.meshgrid(*axes, indexing="ij"), dim=-1).reshape(-1, len(size))
        _OFFSET_CACHE[key] = cached
    return cached


def _box_groups(extent):
    """Group tetrahedra by per-axis extents rounded up to powers of two.

    Returns (key per element, sorted unique keys, box per key as (G, 3) int64).
    Within a group the candidate box is the group's per-axis maximum, at most
    twice each tetrahedron's own extent per axis.
    """
    level = torch.ceil(torch.log2(extent.clamp(min=1).double())).long()  # 0.. per axis
    key = (level[:, 0] * 64 + level[:, 1]) * 64 + level[:, 2]
    return key


def _rasterize_tets(
    points,
    cells,
    labels,
    grid,
    budget,
    element_labels=None,
    *,
    backend="auto",
    batch_hits=True,
    guard_tets=False,
    batch_metadata=True,
):
    """Label voxels inside tetrahedra; ``points`` are float64 grid coordinates (origin 0).

    Tetrahedra whose bounding box misses the grid are dropped before any inverse is formed.
    The per-tetrahedron inverse edge matrix is built in float32 from edge vectors that are
    differenced in float64 (positions are already relative to the grid origin, so the edges
    are small numbers): the float32 relative error of the inverse is about
    ``cond(E) * 6e-8``, so barycentric coordinates of a voxel center (|b| <= ~1 for candidates)
    carry an absolute error of that size; for the Karlsruhe mesh (cond(E) at most 20, see
    ``docs/imaging.md``) it stays below BARYCENTRIC_TOLERANCE = 1e-5, and a sliver with a
    larger condition number may flip a voxel center lying within that distance of a face.
    Degenerate tetrahedra are reported only when they touch the grid.
    With ``element_labels`` a third value is ``(linear index, element)`` of the voxels inside
    elements of those labels (one element per voxel), else ``None``. CUDA batches
    tracked hit compaction once per frame; ``batch_hits=False`` retains immediate
    compaction with the same native scatter and original Torch barycentric math.
    ``guard_tets=True`` permits conservative classification with original-shaped
    Torch fallback; it requires bounded tracked hit collection and full FP32 math.
    ``batch_metadata=False`` retains the original per-group metadata gathers.
    """
    device = points.device
    fused = backend != "torch" and points.is_cuda and not points.requires_grad
    if fused:
        from cardioforger.imaging.volume_cuda import tet_relative, tet_scatter

    part = torch.zeros(int(np.prod(grid.shape)), dtype=torch.int32, device=device)
    corners = points[cells]  # (E, 4, 3) float64
    lo, hi = corners.min(1).values, corners.max(1).values
    first, last = [], []
    for axis in range(3):
        f, l_ = _index_range(lo[:, axis], hi[:, axis], grid, axis)
        first.append(f)
        last.append(l_)
    first, last = torch.stack(first, 1), torch.stack(last, 1)
    extent = (last - first + 1).clamp(min=0)
    keep = (extent > 0).all(1)
    track = element_labels is not None
    pairs = ([], [])
    if not bool(keep.any()):
        return part.reshape(grid.shape), 0, _element_pairs(pairs, device) if track else None
    element_ids = torch.nonzero(keep).flatten()
    first, last, extent, corners, labels_k = (
        x[keep] for x in (first, last, extent, corners, labels)
    )
    if track:
        tracked = torch.isin(labels_k, torch.tensor(element_labels, device=device))
    corner0 = corners[:, 0, :]
    edges = (corners[:, 1:] - corner0[:, None]).transpose(1, 2).to(torch.float32)
    inverse32, info = torch.linalg.inv_ex(edges)
    if bool((info != 0).any()):
        raise ValueError("Degenerate tetrahedron in frame")
    labels_k = labels_k.to(torch.int32)
    # float32 inside test relative to each tetrahedron's first corner (metres from
    # a nearby origin); consumer GPUs run float64 at a small fraction of speed.
    origin = torch.zeros(3, dtype=torch.float64, device=device)
    spacing = grid.spacing_m
    ny, nz = grid.shape[1], grid.shape[2]
    key = _box_groups(extent)
    order = torch.argsort(key)
    key_sorted = key[order]
    if fused:
        _, group_index, group_sizes = torch.unique_consecutive(
            key_sorted, return_inverse=True, return_counts=True
        )
        starts = torch.cumsum(group_sizes, 0) - group_sizes
        boxes = torch.zeros((len(group_sizes), 3), dtype=extent.dtype, device=device)
        boxes.scatter_reduce_(
            0, group_index[:, None].expand(-1, 3), extent[order], "amax", include_self=True
        )
        # The same per-group maxima as the reference, transferred in one table.
        rows = torch.cat((starts[:, None], group_sizes[:, None], boxes), 1).tolist()
        table = [(row[0], row[1], row[2:]) for row in rows]
    else:
        _, group_sizes = torch.unique_consecutive(key_sorted, return_counts=True)
        starts = torch.cumsum(group_sizes, 0) - group_sizes
        table = [
            (start, size, None)
            for start, size in zip(starts.tolist(), group_sizes.tolist(), strict=True)
        ]
    collector = None
    if fused and track and batch_hits:
        from cardioforger.imaging.tet_hits import TetHitCollector

        candidates = [
            (chunk.stop - chunk.start) * int(np.prod(box))
            for _, size, box in table
            for chunk in _chunks(size, int(np.prod(box)), budget)
        ]
        if max(candidates, default=0) <= np.iinfo(np.int32).max:
            collector = TetHitCollector(grid.shape, device, candidates)
    guarded = False
    jobs = []
    if collector is not None and guard_tets:
        from cardioforger.imaging.tet_guarded import (
            TetChunk,
            scatter_chunks,
            supported,
        )

        guarded = supported()
        if guarded:
            condition = edges.abs().sum(2).amax(1) * inverse32.abs().sum(2).amax(1)
            safe = torch.isfinite(condition) & (condition <= 1024)
    ordered_metadata = collector is not None and batch_metadata
    if ordered_metadata:
        # Replace each source before gathering the next, avoiding two live copies
        # of all frame metadata. Inverses keep their original per-group gather:
        # views would change their alignment even with identical matrix strides.
        first = first[order]
        last = last[order]
        corner0 = corner0[order]
        del corners  # corner0 does not retain the unused (E,4,3) backing tensor
        labels_k = labels_k[order]
        tracked = tracked[order]
        element_ids = element_ids[order]
        if guarded:
            safe = safe[order]
    for start, size, box in table:
        members = order[start : start + size]
        if box is None:
            box = extent[members].max(0).values.tolist()
        per_box = int(np.prod(box))
        offsets = None if fused else _offsets(box, device)
        if ordered_metadata:
            g_inverse = inverse32[members]
            section = slice(start, start + size)
            g_first, g_last = first[section], last[section]
            g_corner0, g_labels = corner0[section], labels_k[section]
            g_tracked, g_elements = tracked[section], element_ids[section]
        else:
            g_first, g_last = first[members], last[members]
            g_inverse, g_corner0, g_labels = (
                inverse32[members],
                corner0[members],
                labels_k[members],
            )
        if guarded:
            if ordered_metadata:
                g_safe = safe[section]
            else:
                g_tracked, g_elements, g_safe = (
                    tracked[members],
                    element_ids[members],
                    safe[members],
                )
            jobs.extend(
                TetChunk(
                    g_first[chunk],
                    g_last[chunk],
                    g_corner0[chunk],
                    g_inverse[chunk],
                    g_labels[chunk],
                    g_tracked[chunk],
                    g_elements[chunk],
                    tuple(box),
                    g_safe[chunk],
                )
                for chunk in _chunks(size, per_box, budget)
            )
            continue
        for chunk in _chunks(size, per_box, budget):
            if fused:
                relative = tet_relative(g_first[chunk], g_corner0[chunk], box, spacing)
                # Keep the original shapes, strides, einsum and sum: K=3 reduction
                # order can vary with shape, so it is not replaced by a native dot.
                bary = torch.einsum("eij,ebj->ebi", g_inverse[chunk], relative)
                lam0 = 1 - bary.sum(-1)
                if ordered_metadata:
                    tracked_chunk, element_chunk = g_tracked[chunk], g_elements[chunk]
                else:
                    tracked_chunk = tracked[members][chunk] if track else None
                    element_chunk = element_ids[members][chunk] if track else None
                outputs = {}
                if collector is not None:
                    mask, count = collector.reserve(g_first[chunk], element_chunk, box)
                    outputs = {"bitmask": mask, "hit_count": count}
                hits = tet_scatter(
                    part.reshape(grid.shape),
                    g_first[chunk],
                    g_last[chunk],
                    bary,
                    lam0,
                    g_labels[chunk],
                    box,
                    BARYCENTRIC_TOLERANCE,
                    tracked_chunk,
                    element_chunk,
                    **outputs,
                )
                if track and collector is None:
                    pairs[0].append(hits[0])
                    pairs[1].append(hits[1])
                if collector is not None:
                    # These candidate arrays never participate in hit compaction.
                    # Release them before preparing the following original-shaped chunk.
                    del relative, bary, lam0
                continue
            index = g_first[chunk, None, :] + offsets[None]
            valid = (index <= g_last[chunk, None, :]).all(-1)
            centre = origin + (index.to(torch.float64) + 0.5) * spacing
            relative = (centre - g_corner0[chunk, None, :]).to(torch.float32)
            bary = torch.einsum("eij,ebj->ebi", g_inverse[chunk], relative)
            lam0 = 1 - bary.sum(-1)
            inside = (
                valid & (bary >= -BARYCENTRIC_TOLERANCE).all(-1) & (lam0 >= -BARYCENTRIC_TOLERANCE)
            )
            linear = (index[..., 0] * ny + index[..., 1]) * nz + index[..., 2]
            element_label = g_labels[chunk, None].expand_as(linear)
            part.scatter_reduce_(
                0, linear[inside], element_label[inside], "amax", include_self=True
            )
            if track:
                hit = inside & tracked[members][chunk, None]
                pairs[0].append(linear[hit])
                pairs[1].append(element_ids[members][chunk, None].expand_as(linear)[hit])
    if guarded:
        scatter_chunks(part, jobs, grid, spacing, BARYCENTRIC_TOLERANCE, collector)
    if collector is not None:
        hit, element = collector.finish()
        pairs[0].append(hit)
        pairs[1].append(element)
    elements = _element_pairs(pairs, device) if track else None
    return part.reshape(grid.shape), int(keep.sum()), elements


def _element_pairs(pairs, device):
    """One (largest-index) element per voxel from the collected (voxel, element) pairs."""
    if not pairs[0]:
        empty = torch.zeros(0, dtype=torch.int64, device=device)
        return empty, empty
    linear, element = torch.cat(pairs[0]), torch.cat(pairs[1])
    voxel, slot = torch.unique(linear, return_inverse=True)
    chosen = torch.full((len(voxel),), -1, dtype=torch.int64, device=device)
    chosen.scatter_reduce_(0, slot, element, "amax", include_self=True)
    return voxel, chosen


def cavity_counts(triangles_xyz, grid, budget, *, backend="auto"):
    """Raw int32 crossing events; ``backend="torch"`` retains the original arithmetic."""
    if backend in ("auto", "fused") and triangles_xyz.is_cuda:
        from cardioforger.imaging.cavity_cuda import try_counts

        count = try_counts(triangles_xyz, grid, budget, COLUMN_OFFSET)
        if count is not None:
            return count
    return _cavity_torch(triangles_xyz, grid, budget, backend=backend, return_counts=True)


def cavity_parity(triangles_xyz, grid, budget, *, backend="auto"):
    """Boolean volume: original +x crossing parity, with an explicit Torch reference."""
    if backend in ("auto", "fused") and triangles_xyz.is_cuda:
        from cardioforger.imaging.cavity_cuda import try_parity

        parity = try_parity(triangles_xyz, grid, budget, COLUMN_OFFSET)
        if parity is not None:
            return parity
    return _cavity_torch(triangles_xyz, grid, budget, backend=backend)


def _cavity_torch(triangles_xyz, grid, budget, *, backend="auto", return_counts=False):
    """Original Torch arithmetic, optionally returning raw int32 crossing events."""
    device = triangles_xyz.device
    if backend not in ("auto", "torch", "fused"):
        raise ValueError("raster backend must be auto, torch or fused")
    if backend == "fused" and device.type != "cuda":
        raise ValueError("fused raster execution requires CUDA")
    nx, ny, nz = grid.shape
    count = torch.zeros(nx * ny * nz, dtype=torch.int32, device=device)
    y0, z0 = triangles_xyz[:, 0, 1], triangles_xyz[:, 0, 2]
    dy1, dz1 = triangles_xyz[:, 1, 1] - y0, triangles_xyz[:, 1, 2] - z0
    dy2, dz2 = triangles_xyz[:, 2, 1] - y0, triangles_xyz[:, 2, 2] - z0
    det = dy1 * dz2 - dy2 * dz1
    live = det.abs() > 0
    triangles_xyz, det = triangles_xyz[live], det[live]
    y0, z0, dy1, dz1, dy2, dz2 = (v[live] for v in (y0, z0, dy1, dz1, dy2, dz2))
    first, last = [], []
    for axis in (1, 2):
        values = triangles_xyz[:, :, axis]
        f, l_ = _index_range(values.min(1).values, values.max(1).values, grid, axis)
        first.append(f)
        last.append(l_)
    first, last = torch.stack(first, 1), torch.stack(last, 1)
    extent = (last - first + 1).clamp(min=0)
    keep = (extent > 0).all(1)
    if not bool(keep.any()):
        if return_counts:
            return count.reshape(grid.shape)
        return torch.zeros(grid.shape, dtype=torch.bool, device=device)
    box = extent[keep].max(0).values.tolist()
    offsets = _offsets(box, device)
    spacing = grid.spacing_m
    origin = torch.tensor(grid.origin_m, dtype=torch.float64, device=device)
    arrays = [v[keep] for v in (triangles_xyz, det, y0, z0, dy1, dz1, dy2, dz2)]
    tri, det, y0, z0, dy1, dz1, dy2, dz2 = arrays
    first, last = first[keep], last[keep]
    for chunk in _chunks(len(first), len(offsets), budget):
        column = first[chunk, None, :] + offsets[None]
        valid = (column <= last[chunk, None, :]).all(-1)
        qy = (
            origin[1]
            + (column[..., 0].double() + 0.5 + COLUMN_OFFSET[0]) * spacing
            - y0[chunk, None]
        )
        qz = (
            origin[2]
            + (column[..., 1].double() + 0.5 + COLUMN_OFFSET[1]) * spacing
            - z0[chunk, None]
        )
        d = det[chunk, None]
        a = (qy * dz2[chunk, None] - dy2[chunk, None] * qz) / d
        b = (dy1[chunk, None] * qz - qy * dz1[chunk, None]) / d
        inside = valid & (a >= 0) & (b >= 0) & (a + b <= 1)
        x = tri[chunk, None, 0, 0] + a * (tri[chunk, None, 1, 0] - tri[chunk, None, 0, 0])
        x = x + b * (tri[chunk, None, 2, 0] - tri[chunk, None, 0, 0])
        start = torch.floor((x - origin[0]) / spacing - 0.5).long() + 1
        inside &= start < nx
        start = start.clamp(min=0)
        linear = (start * ny + column[..., 0]) * nz + column[..., 1]
        count.index_add_(0, linear[inside], torch.ones_like(linear[inside], dtype=torch.int32))
    if return_counts:
        return count.reshape(grid.shape)
    if backend != "torch" and count.is_cuda:
        from cardioforger.imaging.volume_cuda import cavity_prefix

        return cavity_prefix(count.reshape(grid.shape))
    return (count.reshape(grid.shape).cumsum(0) % 2).bool()


def _erode(mask, radius):
    """Box erosion; voxels outside the grid count as outside the region."""
    if radius == 0:
        return mask
    outside = F.pad((~mask).float()[None, None], (radius,) * 6, value=1.0)
    grown = F.max_pool3d(outside, 2 * radius + 1, stride=1)
    return grown[0, 0] == 0


BLOOD_PASSAGES = mesh_parts.NATIVE_BLOOD_PASSAGE_LABELS


def _convert_passage(part, label, band, parts, points, frame, spacing_m):
    """Blood passages are lumen; label39's wall is the geometric band inside its lateral
    surface (``native_outlets``), painted over the stub, background and surround only."""
    part[part == label] = mesh_parts.PROXY_ID_OFFSET + label
    if label != mesh_parts.NATIVE_VESSEL_PROXY_LABEL or band == 0:
        return
    from cardioforger.imaging.scene import native_outlets

    stub = native_outlets.native_stub_faces(parts, points.device, frame.positions_m)
    writable = torch.tensor((0, 60, 61, mesh_parts.PROXY_ID_OFFSET + label), device=part.device)
    rows = native_outlets.lateral_wall_voxels(
        part, points, stub, band, spacing_m, parts.node_count, writable
    )
    part.reshape(-1)[rows] = label


def rasterize(
    frame: ImagingFrame,
    parts: mesh_parts.MeshParts,
    spacing_m,
    bounds_m,
    device,
    *,
    chunk_elements=1 << 22,
    backend="auto",
):
    """Labeled int32 voxel grid for one frame on an axis-aligned box; background is 0."""
    grid = VoxelGrid.from_bounds(bounds_m, spacing_m)
    return rasterize_grid(
        frame, parts, grid, device, chunk_elements=chunk_elements, backend=backend
    )


def rasterize_grid(
    frame: ImagingFrame,
    parts: mesh_parts.MeshParts,
    grid: VoxelGrid,
    device,
    *,
    chunk_elements=1 << 22,
    element_labels=None,
    backend="auto",
    guard_tets=False,
    batch_metadata=True,
):
    """Labeled int32 voxel volume of ``grid`` (possibly oriented) for one frame.

    The frame positions and cavity triangles are moved once into grid coordinates
    ``R^T (p - origin)`` and everything below runs on the axis-aligned lattice at origin 0;
    the cavity rays therefore run along the grid x axis. The returned ``RasterVolume.grid``
    is ``grid``. ``guard_tets`` permits conservative CUDA classification only
    with bounded tracked hits; unsupported precision policies use the original
    Torch calculation. It changes execution only, with the same inclusion tolerance.
    """
    if frame.mesh_identity != parts.mesh_identity:
        raise ValueError("Frame and mesh parts come from different meshes")
    if len(frame.positions_m) != parts.node_count:
        raise ValueError("Frame vertex count differs from the mesh")
    spacing_m = grid.spacing_m
    local = VoxelGrid((0.0, 0.0, 0.0), spacing_m, grid.shape)
    points = grid.to_grid(torch.tensor(frame.positions_m, dtype=torch.float64, device=device))
    cells = parts.cells.to(device)
    part, intersecting, elements = _rasterize_tets(
        points,
        cells,
        parts.labels.to(device).long(),
        local,
        chunk_elements,
        element_labels,
        backend=backend,
        guard_tets=guard_tets,
        batch_metadata=batch_metadata,
    )
    counts = {"tetrahedra_intersecting_grid": intersecting}
    painted = False
    cavities = None
    if (
        backend in ("auto", "fused")
        and points.is_cuda
        and points.dtype == torch.float64
        and not points.requires_grad
        and not torch.is_inference_mode_enabled()
    ):
        from cardioforger.imaging.cavity_cuda import try_paint

        cavities = [
            (label, points[parts.cavity_triangles[name].to(device)])
            for name, label in mesh_parts.CHAMBER_SURFACES.items()
        ]
        painted = try_paint(part, cavities, local, chunk_elements, COLUMN_OFFSET)
    if not painted:
        empty = part == 0
        for k, (name, surface_id) in enumerate(mesh_parts.CHAMBER_SURFACES.items()):
            triangles = (
                points[parts.cavity_triangles[name].to(device)]
                if cavities is None
                else cavities[k][1]
            )
            inside = _cavity_torch(triangles, local, chunk_elements, backend=backend) & empty
            part[inside] = surface_id
            empty &= ~inside
    if parts.native_arterial_lumens:
        empty = part == 0
        for root in parts.native_arterial_lumens.values():
            inside = (
                cavity_parity(
                    points[root.triangles.to(device)], local, chunk_elements, backend=backend
                )
                & empty
            )
            part[inside] = mesh_parts.CHAMBER_SURFACES[root.chamber]
            empty &= ~inside
    for chamber, triangles in getattr(parts, "vein_lumen_triangles", {}).items():
        # native vein roots: the lumens of an atrium's roots are its blood (no tetrahedra)
        empty = part == 0
        inside = cavity_parity(points[triangles.to(device)], local, chunk_elements, backend=backend)
        part[inside & empty] = mesh_parts.CHAMBER_SURFACES[chamber]
    proxy = torch.isin(part, torch.tensor(mesh_parts.LUMEN_PROXY_LABELS, device=device))
    bands = sorted(parts.wall_band_m.items())
    if parts.native_arterial_lumens:
        bands = [
            (label, band) for label, band in bands if label not in mesh_parts.NATIVE_RING_LABELS
        ]
    passages = [(label, band) for label, band in bands if label in BLOOD_PASSAGES]
    bands = [(label, band) for label, band in bands if label not in BLOOD_PASSAGES]
    if backend != "torch" and part.is_cuda:
        from cardioforger.imaging.volume_cuda import convert_proxy_labels

        convert_proxy_labels(part, proxy, bands, spacing_m, mesh_parts.PROXY_ID_OFFSET)
    else:
        for label, band in bands:
            radius = int(np.ceil(band / spacing_m))
            interior = _erode(proxy, radius) & (part == label)
            part[interior] = mesh_parts.PROXY_ID_OFFSET + label
    for label, band in passages:
        _convert_passage(part, label, band, parts, points, frame, spacing_m)
    from cardioforger.imaging.volume_counts import count_parts

    counts["voxels_by_part_id"] = count_parts(
        part, backend="torch" if backend == "torch" else "auto"
    )
    return RasterVolume(part, grid, frame.time_s, frame.source_identity, counts, elements)
