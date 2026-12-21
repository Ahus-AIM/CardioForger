"""The smooth chest field (``chest-field-v1``): the static bottom layer of the anatomy.

The chest outside the simulated heart is stored as the two largest smoothed class weights per
voxel, not as a categorical volume. A query accumulates the weights of the eight neighbors
per class (trilinear) and takes the largest, so every class boundary is a level set of the
interpolated weights and not a voxel face. Class codes are the existing volume codes
(``anatomy/labels.py``, the model class table); the class table lists the codes present.

Layout of a field directory: ``manifest.json``, ``class.npy`` (uint8 ``[nx, ny, nz, 2]``,
index into the class table), ``weight.npy`` (uint8 ``[nx, ny, nz, 2]``, weight times 255;
the weights are the raw smoothed class weights of the two leading classes, not renormalized,
so they sum to at most 255) and optionally ``provenance.npy`` (uint8 ``[nx, ny, nz]``). A
voxel without coverage has weight 0 in both slots; the second slot of a one-class voxel
repeats its class with weight 0. Grid: C order (z fastest), voxel centers at
``origin_mm + index * spacing_mm``.

Queries run on the GPU in FP32. ``classify`` returns ``labels.UNKNOWN`` where less than half
of the trilinear support has coverage, so unknown space is never reported as tissue.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch

from cardioforger.anatomy import labels as label_codes
from cardioforger.core.hashing import file_sha256

FORMAT = "chest-field-v1"
MANIFEST, CLASS_FILE, WEIGHT_FILE, PROVENANCE_FILE = (
    "manifest.json",
    "class.npy",
    "weight.npy",
    "provenance.npy",
)
UNKNOWN = label_codes.UNKNOWN
WEIGHT_SCALE = 255.0
COVERAGE_MIN = 0.5
"""A query is known when at least this trilinear share of its support has coverage."""
QUERY_CHUNK = 1 << 18

_CORNERS = torch.tensor([[(c >> 2) & 1, (c >> 1) & 1, c & 1] for c in range(8)], dtype=torch.int64)


def _digest(*arrays):
    h = hashlib.sha256()
    for array in arrays:
        h.update(np.ascontiguousarray(array).tobytes())
    return h.hexdigest()


@dataclass
class ChestField:
    """Two leading class weights per voxel on a regular grid, plus its class table."""

    class_index: np.ndarray
    weight: np.ndarray
    codes: np.ndarray
    origin_mm: np.ndarray
    spacing_mm: float
    provenance: np.ndarray | None = None
    manifest: dict = field(default_factory=dict)
    _device: dict = field(default_factory=dict, repr=False)

    def __post_init__(self):
        self.codes = np.asarray(self.codes, dtype=np.uint16)
        self.origin_mm = np.asarray(self.origin_mm, dtype=np.float64)
        if self.class_index.shape != self.weight.shape or self.class_index.shape[-1] != 2:
            raise ValueError("class and weight arrays must both be [nx, ny, nz, 2]")
        if self.class_index.dtype != np.uint8 or self.weight.dtype != np.uint8:
            raise ValueError("class and weight arrays are uint8")
        if len(self.codes) > 255 or len(set(self.codes.tolist())) != len(self.codes):
            raise ValueError("the class table holds at most 255 distinct codes")
        if UNKNOWN in self.codes:
            raise ValueError("the unknown code is not a class")

    @property
    def shape(self):
        return tuple(int(n) for n in self.class_index.shape[:3])

    def sha256(self):
        """Digest of the decoded content: class codes, weights, grid and provenance."""
        grid = np.array([*self.origin_mm, self.spacing_mm, *self.shape], dtype="<f8")
        parts = [self.codes.astype("<u2"), self.class_index, self.weight, grid]
        if self.provenance is not None:
            parts.append(self.provenance)
        return _digest(*parts)

    def code_volume(self):
        """Dominant code per voxel (``UNKNOWN`` without coverage), for audits and older use."""
        table = np.append(self.codes, np.uint16(UNKNOWN))
        out = np.empty(self.class_index.shape[:-1], table.dtype)
        step = (
            16  # slabs along the first axis: the index temporaries stay a small part of the volume
        )
        for start in range(0, out.shape[0], step):
            sl = slice(start, start + step)
            index = np.where(
                self.weight[sl, ..., 0] > 0, self.class_index[sl, ..., 0], len(self.codes)
            )
            out[sl] = table[index]
        return out

    # ------------------------------------------------------------------ device side
    def _tensors(self, device):
        key = str(device)
        if key not in self._device:
            # packed on the device: the host arrays upload as they are
            c = torch.from_numpy(np.ascontiguousarray(self.class_index)).to(device)
            w = torch.from_numpy(np.ascontiguousarray(self.weight)).to(device)
            c, w = c.reshape(-1, 2).to(torch.int32), w.reshape(-1, 2).to(torch.int32)
            packed = c[:, 0] | (w[:, 0] << 8) | (c[:, 1] << 16) | (w[:, 1] << 24)
            del c, w
            self._device[key] = {
                "packed": packed,
                "codes": torch.from_numpy(self.codes.astype(np.int32)).to(device),
                "shape": torch.tensor(self.shape, device=device, dtype=torch.int64),
                "origin": torch.tensor(self.origin_mm, device=device, dtype=torch.float32),
                "corners": _CORNERS.to(device),
            }
        return self._device[key]

    def release(self):
        """Free the device copies."""
        self._device.clear()

    def _support(self, points, device):
        """Eight corner voxels of every point: flat index, trilinear weight, coverage mask."""
        t = self._tensors(device)
        u = (points - t["origin"]) / np.float32(self.spacing_mm)
        base = torch.floor(u)
        frac = u - base
        corner = base.to(torch.int64)[:, None, :] + t["corners"][None]
        shape = t["shape"]
        valid = ((corner >= 0) & (corner < shape)).all(-1)
        offset = t["corners"][None].to(frac.dtype)
        coeff = (frac[:, None, :] * offset + (1 - frac[:, None, :]) * (1 - offset)).prod(-1)
        nx, ny, nz = (int(n) for n in self.shape)
        flat = (corner[..., 0].clamp(0, nx - 1) * ny + corner[..., 1].clamp(0, ny - 1)) * nz
        flat = flat + corner[..., 2].clamp(0, nz - 1)
        return t, flat, coeff, valid

    def _accumulate(self, points, device):
        """Per point and slot: class index, interpolated weight of that class, and coverage."""
        t, flat, coeff, valid = self._support(points, device)
        packed = t["packed"][flat]  # [n, 8]
        cls = torch.stack([packed & 255, (packed >> 16) & 255], -1)  # [n, 8, 2]
        wgt = torch.stack([(packed >> 8) & 255, (packed >> 24) & 255], -1).to(torch.float32)
        known = valid & (wgt[..., 0] > 0)
        coverage = (coeff * known).sum(-1)
        w = (coeff[..., None] * wgt / WEIGHT_SCALE * known[..., None]).reshape(len(points), 16)
        c = cls.reshape(len(points), 16)
        same = (c[:, :, None] == c[:, None, :]).to(torch.float32)
        total = torch.bmm(same, w[:, :, None])[..., 0]  # weight of slot j's class, all slots
        return t, c, total, coverage

    def _leading(self, points, device):
        t, c, total, coverage = self._accumulate(points, device)
        best = total.argmax(-1, keepdim=True)
        c1 = c.gather(1, best)
        w1 = total.gather(1, best)
        other = torch.where(c == c1, torch.full_like(total, -1.0), total)
        second = other.argmax(-1, keepdim=True)
        c2 = c.gather(1, second)
        w2 = other.gather(1, second).clamp(min=0)
        known = coverage >= COVERAGE_MIN
        code1 = torch.where(known, t["codes"][c1[:, 0]], UNKNOWN)
        has2 = known & (w2[:, 0] > 0)
        code2 = torch.where(has2, t["codes"][c2[:, 0]], UNKNOWN)
        w1 = torch.where(known, w1[:, 0], torch.zeros_like(w1[:, 0]))
        w2 = torch.where(has2, w2[:, 0], torch.zeros_like(w2[:, 0]))
        return code1, code2, w1, w2, coverage

    def _run(self, points, device, function):
        was_numpy = not isinstance(points, torch.Tensor)
        device = torch.device(device if device is not None else "cuda")
        pts = torch.as_tensor(points).to(device=device, dtype=torch.float32).reshape(-1, 3)
        outputs = []
        with torch.no_grad():
            outputs.extend(  # one (empty) pass for no points: the outputs keep their shapes
                function(pts[start : start + QUERY_CHUNK], device)
                for start in range(0, max(len(pts), 1), QUERY_CHUNK)
            )
        merged = tuple(torch.cat(parts) for parts in zip(*outputs, strict=True))
        if was_numpy:
            return tuple(m.cpu().numpy() for m in merged)
        return merged

    def classify(self, points_mm, device=None):
        """Class code at arbitrary points (mm): largest trilinear-accumulated class weight,
        ``UNKNOWN`` (65535) where coverage is missing. numpy in gives uint16 out; torch in
        gives an int32 tensor on the device used."""
        is_array = not isinstance(points_mm, torch.Tensor)
        (code,) = self._run(points_mm, device, lambda p, d: (self._leading(p, d)[0],))
        return code.astype(np.uint16) if is_array else code

    def leading(self, points_mm, device=None):
        """The two leading classes at the points with their interpolated weights.

        Returns ``(codes [n, 2], weights [n, 2])``: weights are interpolated stored weights
        (0 to 1); the share of the first class for partial-volume painting is
        ``w1 / (w1 + w2)``. The second code is ``UNKNOWN`` with weight 0 when a single
        class occupies the whole support; both are unknown without coverage."""
        is_array = not isinstance(points_mm, torch.Tensor)

        def step(p, d):
            c1, c2, w1, w2, _ = self._leading(p, d)
            return torch.stack([c1, c2], -1), torch.stack([w1, w2], -1)

        codes, weights = self._run(points_mm, device, step)
        return (codes.astype(np.uint16), weights) if is_array else (codes, weights)

    # ------------------------------------------------------------------ surfaces
    def _group_scalars(self, lo, hi, group_a, group_b, device):
        """Per-voxel group weights ``gA``, ``gB`` (0..1) and a coverage flag on a crop."""
        t = self._tensors(device)
        codes = t["codes"]
        in_a = torch.isin(codes, torch.as_tensor(sorted(group_a), device=device, dtype=torch.int32))
        if group_b is None:
            in_b = ~in_a
        else:
            in_b = torch.isin(
                codes, torch.as_tensor(sorted(group_b), device=device, dtype=torch.int32)
            )
        ny, nz = (int(n) for n in self.shape[1:])
        lo, hi = np.asarray(lo), np.asarray(hi)
        ix = [torch.arange(lo[a], hi[a] + 1, device=device) for a in range(3)]
        flat = (
            (ix[0][:, None, None] * ny + ix[1][None, :, None]) * nz + ix[2][None, None, :]
        ).ravel()
        packed = t["packed"][flat]
        c = torch.stack([packed & 255, (packed >> 16) & 255], -1)
        w = torch.stack([(packed >> 8) & 255, (packed >> 24) & 255], -1).to(torch.float32)
        w = w / WEIGHT_SCALE
        ga = (w * in_a[c]).sum(-1)
        gb = (w * in_b[c]).sum(-1)
        known = w[..., 0] > 0
        shape = tuple(int(h - a + 1) for a, h in zip(lo, hi, strict=True))
        return ga.reshape(shape), gb.reshape(shape), known.reshape(shape)

    def surface(self, group_a, group_b=None, *, lo_mm, hi_mm, step_mm=0.5, device=None):
        """Triangles on the interpolated boundary between two class groups in a region.

        The surface is the zero level of ``(gA - gB) / (gA + gB)`` where ``gA``/``gB`` are the
        trilinear-interpolated weights of the classes in ``group_a`` / ``group_b`` (default:
        every other class), sampled on a lattice of ``step_mm`` over the box ``lo_mm``..
        ``hi_mm`` and triangulated by marching tetrahedra with linear edge interpolation.
        Lattice cells without coverage give no triangles. Returns ``(vertices_mm [v, 3]
        float32, triangles [t, 3] int32)``; normals point from group A to group B."""
        device = torch.device(device if device is not None else "cuda")
        lo_mm, hi_mm = np.asarray(lo_mm, dtype=np.float64), np.asarray(hi_mm, dtype=np.float64)
        count = np.maximum(np.ceil((hi_mm - lo_mm) / step_mm).astype(int) + 1, 2)
        lo_idx = np.maximum(np.floor((lo_mm - self.origin_mm) / self.spacing_mm).astype(int) - 1, 0)
        hi_idx = np.minimum(
            np.ceil((hi_mm - self.origin_mm) / self.spacing_mm).astype(int) + 1,
            np.array(self.shape) - 1,
        )
        if np.any(hi_idx < lo_idx):
            return np.zeros((0, 3), np.float32), np.zeros((0, 3), np.int32)
        with torch.no_grad():
            ga, gb, known = self._group_scalars(lo_idx, hi_idx, set(group_a), group_b, device)
            axes = [
                torch.as_tensor(
                    (lo_mm[a] + np.arange(count[a]) * step_mm - self.origin_mm[a]) / self.spacing_mm
                    - lo_idx[a],
                    device=device,
                    dtype=torch.float32,
                )
                for a in range(3)
            ]
            phi = _lattice_phi(ga, gb, known, axes)
            vertices, triangles = _marching_tetrahedra(phi, device)
        vertices = vertices * np.float32(step_mm) + torch.as_tensor(
            lo_mm, device=device, dtype=torch.float32
        )
        return vertices.cpu().numpy(), triangles.cpu().numpy().astype(np.int32)


def _lerp_axis(volume, positions, axis):
    """Linear interpolation of ``volume`` along ``axis`` at fractional index ``positions``."""
    n = volume.shape[axis]
    p = positions.clamp(0, n - 1)
    i0 = p.floor().to(torch.int64).clamp(max=n - 2) if n > 1 else p.to(torch.int64)
    t = (p - i0).reshape([-1 if a == axis else 1 for a in range(3)])
    i1 = (i0 + 1).clamp(max=n - 1)
    return volume.index_select(axis, i0) * (1 - t) + volume.index_select(axis, i1) * t


def _lattice_phi(ga, gb, known, axes):
    """Signed group indicator ``(gA - gB)/(gA + gB)`` on a lattice; NaN without coverage."""
    inside = [(a >= 0) & (a <= n - 1) for a, n in zip(axes, ga.shape, strict=True)]
    out = {}
    for name, vol in (("a", ga), ("b", gb), ("k", known.to(torch.float32))):
        for axis in range(3):
            vol = _lerp_axis(vol, axes[axis], axis)
        out[name] = vol
    phi = (out["a"] - out["b"]) / (out["a"] + out["b"]).clamp(min=1e-6)
    ok = out["k"] > 0.999
    ok &= inside[0][:, None, None] & inside[1][None, :, None] & inside[2][None, None, :]
    return torch.where(ok, phi, torch.full_like(phi, float("nan")))


# Kuhn subdivision of a cube (corner bit order x, y, z) into six tetrahedra sharing the
# main diagonal; neighboring cubes split their shared faces identically.
_TETS = ((0, 4, 6, 7), (0, 4, 5, 7), (0, 2, 6, 7), (0, 2, 3, 7), (0, 1, 5, 7), (0, 1, 3, 7))
_TET_EDGES = ((0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3))


def _tet_table():
    """Per sign mask (bit k: vertex k has phi > 0): up to two triangles as edge-index triples."""
    edge = {pair: i for i, pair in enumerate(_TET_EDGES)}

    def e(a, b):
        return edge[(min(a, b), max(a, b))]

    table = np.full((16, 2, 3), -1, dtype=np.int64)
    for mask in range(1, 15):
        inside = [k for k in range(4) if mask >> k & 1]
        outside = [k for k in range(4) if not mask >> k & 1]
        if len(inside) == 1:
            table[mask, 0] = [e(inside[0], o) for o in outside]
        elif len(inside) == 3:
            table[mask, 0] = [e(outside[0], i) for i in inside]
        else:
            a, b = inside
            c, d = outside
            quad = [e(a, c), e(a, d), e(b, d), e(b, c)]
            table[mask, 0] = quad[:3]
            table[mask, 1] = [quad[0], quad[2], quad[3]]
    return table


_TABLE = _tet_table()


def _marching_tetrahedra(phi, device, chunk=1 << 20):
    """Triangulate the zero level of a lattice scalar (NaN = no data) by marching
    tetrahedra. Vertices (lattice index units) are shared along lattice edges; normals point
    toward decreasing phi (away from the positive side)."""
    nx, ny, nz = phi.shape
    empty = (
        torch.zeros((0, 3), device=device),
        torch.zeros((0, 3), dtype=torch.int64, device=device),
    )
    if min(nx, ny, nz) < 2:
        return empty
    table = torch.as_tensor(_TABLE, device=device)
    tets = torch.as_tensor(_TETS, device=device)
    edges = torch.as_tensor(_TET_EDGES, device=device)
    corners = _CORNERS.to(device)
    shifted = torch.stack(
        [phi[a : nx - 1 + a, b : ny - 1 + b, c : nz - 1 + c] for a, b, c in _CORNERS.tolist()]
    )
    low, high = shifted.amin(0), shifted.amax(0)
    del shifted
    cells = torch.nonzero((low <= 0) & (high > 0))
    if not len(cells):
        return empty
    parts = []
    for start in range(0, len(cells), chunk):
        corner = cells[start : start + chunk, None, :] + corners[None]  # [m, 8, 3]
        value = phi[corner[..., 0], corner[..., 1], corner[..., 2]]  # [m, 8]
        flat = (corner[..., 0] * ny + corner[..., 1]) * nz + corner[..., 2]
        tv, tf = value[:, tets], flat[:, tets]  # [m, 6, 4]
        mask = ((tv > 0).to(torch.int64) << torch.arange(4, device=device)).sum(-1)
        triangle = table[mask]  # [m, 6, 2, 3] edge indices, -1 = none
        m_idx, t_idx, s_idx = torch.nonzero(triangle[..., 0] >= 0, as_tuple=True)
        local = triangle[m_idx, t_idx, s_idx]  # [k, 3]
        tvk, tfk = tv[m_idx, t_idx], tf[m_idx, t_idx]  # [k, 4]
        ea, eb = edges[local][..., 0], edges[local][..., 1]  # [k, 3] tetrahedron vertices
        parts.append(
            (tfk.gather(1, ea), tfk.gather(1, eb), tvk.gather(1, ea), tvk.gather(1, eb), tvk, tfk)
        )
    fa, fb, va, vb, tvk, tfk = (torch.cat([p[i] for p in parts]) for i in range(6))
    swap = fa > fb
    lo_f, hi_f = torch.where(swap, fb, fa), torch.where(swap, fa, fb)
    lo_v, hi_v = torch.where(swap, vb, va), torch.where(swap, va, vb)
    key = (lo_f * (nx * ny * nz) + hi_f).reshape(-1)
    unique, inverse = torch.unique(key, return_inverse=True)
    first = torch.zeros(len(unique), dtype=torch.int64, device=device)
    first[inverse] = torch.arange(len(inverse), device=device)

    def position(f):
        return torch.stack([f // (ny * nz), (f // nz) % ny, f % nz], -1).to(torch.float32)

    a_v, b_v = lo_v.reshape(-1)[first], hi_v.reshape(-1)[first]
    pa, pb = position(lo_f.reshape(-1)[first]), position(hi_f.reshape(-1)[first])
    share = (a_v / (a_v - b_v)).clamp(0, 1)[:, None]
    vertices = pa + (pb - pa) * share
    tri = inverse.reshape(-1, 3)
    p0, p1, p2 = vertices[tri[:, 0]], vertices[tri[:, 1]], vertices[tri[:, 2]]
    normal = torch.cross(p1 - p0, p2 - p0, dim=-1)
    positive = (tvk > 0).to(torch.float32)[..., None]
    corner_position = position(tfk.reshape(-1)).reshape(-1, 4, 3)
    centre = (corner_position * positive).sum(1) / positive.sum(1).clamp(min=1)
    flip = ((centre - p0) * normal).sum(-1) > 0
    tri = torch.where(flip[:, None], tri[:, [0, 2, 1]], tri)
    return vertices, tri


# ---------------------------------------------------------------------- build / io
def _lerp_tables(
    grid_shape, grid_origin_mm, grid_spacing_mm, label_shape, label_origin_mm, label_spacing_mm
):
    """Per axis: label-index position of every target index and whether it lies inside."""
    positions, inside = [], []
    for a in range(3):
        p = (
            grid_origin_mm[a] + np.arange(grid_shape[a]) * grid_spacing_mm - label_origin_mm[a]
        ) / label_spacing_mm
        inside.append((p >= -0.5) & (p <= label_shape[a] - 0.5))
        positions.append(np.clip(p, 0, label_shape[a] - 1))  # the edge half voxel replicates
    return positions, inside


def smoothed_top_two(
    labels,
    *,
    label_origin_mm,
    label_spacing_mm,
    grid_shape,
    grid_origin_mm,
    grid_spacing_mm,
    sigma_mm,
    device,
    outside_code=None,
):
    """Smooth class indicators of an integer label volume and keep the two largest weights.

    ``labels`` is a code volume on its own regular grid (centers at
    ``label_origin_mm + index * label_spacing_mm``). Each present code's indicator is smoothed
    by a Gaussian of ``sigma_mm`` (edges replicate) and interpolated trilinearly onto the
    target grid (axis-aligned, hence separable); the two largest weights per target voxel are
    kept. Target points more than half a label voxel outside the labels take ``outside_code``
    at full weight, or no coverage when it is None. Returns ``(codes, class_index, weight)``:
    the sorted code table, uint8 ``[..., 2]`` indices into it, and uint8 weights."""
    device = torch.device(device)
    labels = np.asarray(labels)
    present = np.unique(labels)
    if outside_code is not None and int(outside_code) not in present:
        present = np.sort(np.append(present, outside_code))
    if len(present) > 255:
        raise ValueError("more than 255 classes")
    shape = tuple(int(n) for n in grid_shape)
    n_label = np.array(labels.shape)
    positions, inside = _lerp_tables(
        shape, grid_origin_mm, grid_spacing_mm, n_label, label_origin_mm, label_spacing_mm
    )
    radius = int(np.ceil(3 * sigma_mm / label_spacing_mm)) if sigma_mm > 0 else 0
    kernel = None
    if radius:
        x = torch.arange(-radius, radius + 1, device=device, dtype=torch.float32)
        kernel = torch.exp(-0.5 * (x * label_spacing_mm / sigma_mm) ** 2)
        kernel = kernel / kernel.sum()
    lead = torch.zeros((2, *shape), dtype=torch.float32, device=device)
    lead_class = torch.zeros((2, *shape), dtype=torch.uint8, device=device)
    labels_t = torch.as_tensor(labels, device=device)
    for k, code in enumerate(present):
        mask = labels_t == int(code)
        found = torch.nonzero(mask)
        if not len(found):
            continue
        lo = (found.amin(0).cpu().numpy() - radius - 1).clip(min=0)
        hi = (found.amax(0).cpu().numpy() + radius + 2).clip(max=n_label)
        crop = mask[tuple(slice(int(a), int(b)) for a, b in zip(lo, hi, strict=True))].float()
        for axis in range(3 if radius else 0):
            crop = _convolve_axis(crop, kernel, radius, axis)
        ranges, block = [], crop
        for a in range(3):
            selected = np.nonzero((positions[a] >= lo[a]) & (positions[a] <= hi[a] - 1))[0]
            if not len(selected):
                break
            ranges.append(slice(int(selected[0]), int(selected[-1]) + 1))
            local = np.clip(positions[a][ranges[-1]] - lo[a], 0, crop.shape[a] - 1)
            i0 = np.minimum(np.floor(local).astype(np.int64), max(crop.shape[a] - 2, 0))
            i1 = np.minimum(i0 + 1, crop.shape[a] - 1)
            t = torch.as_tensor(local - i0, device=device, dtype=torch.float32)
            t = t.reshape([-1 if b == a else 1 for b in range(3)])
            block = (
                block.index_select(a, torch.as_tensor(i0, device=device)) * (1 - t)
                + block.index_select(a, torch.as_tensor(i1, device=device)) * t
            )
        else:
            _insert(lead, lead_class, tuple(ranges), block, k)
    del labels_t
    inside_mask = (
        torch.as_tensor(inside[0], device=device)[:, None, None]
        & torch.as_tensor(inside[1], device=device)[None, :, None]
        & torch.as_tensor(inside[2], device=device)[None, None, :]
    )
    scaled = (lead.clamp(0, 1) * WEIGHT_SCALE).round() * inside_mask
    weight = scaled.permute(1, 2, 3, 0).to(torch.uint8)
    class_index = lead_class.permute(1, 2, 3, 0).clone()
    class_index[..., 1] = torch.where(weight[..., 1] > 0, class_index[..., 1], class_index[..., 0])
    if outside_code is not None:
        k_out = int(np.nonzero(present == outside_code)[0][0])
        outside = ~inside_mask
        class_index[outside] = k_out
        weight[outside] = torch.tensor([255, 0], dtype=torch.uint8, device=device)
    return present.astype(np.uint16), class_index.cpu().numpy(), weight.cpu().numpy()


def _insert(lead, lead_class, ranges, w, k):
    """Insert class ``k`` with weight ``w`` into the running two-largest tables (in place)."""
    sel = (slice(None), *ranges)
    w0, w1 = lead[0][ranges], lead[1][ranges]
    c0, c1 = lead_class[0][ranges], lead_class[1][ranges]
    kk = torch.full_like(c0, k)
    first = w > w0
    second = (w > w1) & ~first
    lead[1][ranges] = torch.where(first, w0, torch.where(second, w, w1))
    lead_class[1][ranges] = torch.where(first, c0, torch.where(second, kk, c1))
    lead[0][ranges] = torch.where(first, w, w0)
    lead_class[0][ranges] = torch.where(first, kk, c0)
    del sel


def _convolve_axis(volume, kernel, radius, axis):
    """1-D convolution along ``axis`` with replicated edges."""
    moved = volume.movedim(axis, -1)
    shape = moved.shape
    flat = moved.reshape(-1, 1, shape[-1])
    padded = torch.nn.functional.pad(flat, (radius, radius), mode="replicate")
    out = torch.nn.functional.conv1d(padded, kernel.view(1, 1, -1))
    return out.reshape(shape).movedim(-1, axis)


def save(chest_field, directory, *, provenance=None, class_names=None):
    """Write the field directory and its manifest; returns the manifest."""
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    arrays = {CLASS_FILE: chest_field.class_index, WEIGHT_FILE: chest_field.weight}
    if chest_field.provenance is not None:
        arrays[PROVENANCE_FILE] = chest_field.provenance
    for name, array in arrays.items():
        np.save(directory / name, np.ascontiguousarray(array))
    manifest = {
        "format": FORMAT,
        "grid": {
            "shape": list(chest_field.shape),
            "spacing_mm": float(chest_field.spacing_mm),
            "origin_mm": [float(v) for v in chest_field.origin_mm],
            "order": "C; z fastest; origin = centre of voxel 0",
        },
        "classes": [int(c) for c in chest_field.codes],
        "weight_scale": int(WEIGHT_SCALE),
        "unknown_code": int(UNKNOWN),
        "files": {name: file_sha256(directory / name) for name in arrays},
        "decoded_sha256": chest_field.sha256(),
    }
    if class_names:
        manifest["class_names"] = {str(k): v for k, v in class_names.items()}
    if provenance:
        manifest["provenance"] = provenance
    (directory / MANIFEST).write_text(json.dumps(manifest, indent=1) + "\n")
    chest_field.manifest = manifest
    return manifest


def load(directory, *, mmap=True, verify=False):
    """Open a field directory (arrays memory-mapped); ``verify`` re-hashes files and content."""
    directory = Path(directory)
    manifest = json.loads((directory / MANIFEST).read_text())
    if manifest.get("format") != FORMAT:
        raise ValueError(f"{directory}: format {manifest.get('format')!r}, expected {FORMAT!r}")
    mode = "r" if mmap else None
    provenance_path = directory / PROVENANCE_FILE
    grid = manifest["grid"]
    loaded = ChestField(
        np.load(directory / CLASS_FILE, mmap_mode=mode),
        np.load(directory / WEIGHT_FILE, mmap_mode=mode),
        np.asarray(manifest["classes"], dtype=np.uint16),
        np.asarray(grid["origin_mm"], dtype=np.float64),
        float(grid["spacing_mm"]),
        np.load(provenance_path, mmap_mode=mode) if provenance_path.is_file() else None,
        manifest,
    )
    if list(loaded.shape) != grid["shape"]:
        raise ValueError(f"{directory}: array shape differs from the manifest")
    if verify:
        for name, digest in manifest["files"].items():
            if file_sha256(directory / name) != digest:
                raise ValueError(f"{directory / name}: checksum differs from the manifest")
        if loaded.sha256() != manifest["decoded_sha256"]:
            raise ValueError(f"{directory}: decoded content differs from the manifest")
    return loaded
