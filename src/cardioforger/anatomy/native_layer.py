"""The native heart as a continuous GPU query: class code at arbitrary points of one saved frame.

Priority one of the layered scene. For the positions of a saved frame (native metres) it answers
what ``anatomy_volume_review.compose_volume`` paints into a voxel volume, but exactly at any point:

1. blood cavities 130..133 (inside the closed cavity surface, ``2000 + surface id``), then the two
   closed native root lumens (2175 aortic, 2178 pulmonary), both by ray parity on the GPU;
2. native tissue tetrahedra of labels 30..42 (``1000 + label``) and the simulated epicardial fat
   (label 2001: class 2001) win over both; the map is ``labels.NATIVE_TET_LABEL_CODES`` and any
   other label is refused (60/61 numerical padding are not anatomy and are dropped first);
3. the saved finite-thickness leaflet prisms 3000..3003 (mitral, aortic, tricuspid, pulmonary) win
   over everything except the protected solid walls (``labels.LEAFLET_PROTECTED``).
"""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import torch

from cardioforger.anatomy import labels as label_codes

SURROUND_LABELS = (60, 61)
CHAMBER_SURFACES = {"LV": 131, "RA": 132, "RV": 130, "LA": 133}
ROOT_CODES = label_codes.NATIVE_ROOT_LUMEN_CODES
LEAFLET_ORDER = ("aortic", "mitral", "tricuspid", "pulmonary")
CELL_M = 0.0015
XY_CELL_M = 0.002
CHUNK = 1 << 20
PAIR_BUDGET = 1 << 22
"""Most (point, candidate) pairs evaluated in one batch."""
_PERTURB = np.array([1.13e-7, 0.71e-7], np.float64)
"""Ray origin shift (m) that keeps a +z ray off exactly shared triangle edges."""


class _Grid:
    """Uniform grid of items (boxes in ``dims`` dimensions) with CSR lists on the device."""

    def __init__(self, lo, hi, origin, cell, shape, device):
        dims = lo.shape[1]
        self.origin = torch.as_tensor(origin, dtype=torch.float32, device=device)
        self.cell = float(cell)
        self.shape = torch.as_tensor(shape, dtype=torch.int64, device=device)
        lo_c = torch.floor((lo - self.origin) / cell).long().clamp_min(0)
        hi_c = torch.floor((hi - self.origin) / cell).long()
        hi_c = torch.minimum(hi_c, self.shape - 1)
        span = (hi_c - lo_c + 1).clamp_min(1)
        item = torch.arange(len(lo), device=device)
        items, cells = [], []
        spans = [range(int(span[:, d].max())) for d in range(dims)]
        for offset in torch.cartesian_prod(*[torch.arange(len(s)) for s in spans]).reshape(
            -1, dims
        ):
            off = offset.to(device)
            ok = (off < span).all(1)
            c = lo_c[ok] + off
            flat = c[:, 0]
            for d in range(1, dims):
                flat = flat * self.shape[d] + c[:, d]
            items.append(item[ok])
            cells.append(flat)
        items, cells = torch.cat(items), torch.cat(cells)
        order = torch.argsort(cells, stable=True)
        self.entries = items[order].int()
        n_cells = int(self.shape.prod())
        counts = torch.bincount(cells, minlength=n_cells)
        self.start = torch.zeros(n_cells + 1, dtype=torch.int64, device=device)
        self.start[1:] = torch.cumsum(counts, 0)
        self.max_count = int(counts.max())
        self.dims = dims

    def locate(self, p):
        """Flat cell of points (``dims`` leading coordinates), -1 outside the grid."""
        c = torch.floor((p[:, : self.dims] - self.origin) / self.cell).long()
        ok = ((c >= 0) & (c < self.shape)).all(1)
        flat = c[:, 0].clamp(0, int(self.shape[0]) - 1)
        for d in range(1, self.dims):
            flat = flat * self.shape[d] + c[:, d].clamp(0, int(self.shape[d]) - 1)
        return torch.where(ok, flat, torch.full_like(flat, -1))

    def candidates(self, cell, j):
        """Item index at position ``j`` of each point's cell list and a validity mask."""
        safe = cell.clamp_min(0)
        idx = self.start[safe] + j
        ok = (cell >= 0) & (idx < self.start[safe + 1])
        item = self.entries[idx.clamp_max(len(self.entries) - 1)].long()
        return item, ok


def _tet_table(x, cells):
    v = x[cells]
    t = torch.stack([v[:, 1] - v[:, 0], v[:, 2] - v[:, 0], v[:, 3] - v[:, 0]], 2)
    det = torch.linalg.det(t.double())
    good = det.abs() > 1e-30
    inverse = torch.zeros_like(t)
    inverse[good] = torch.linalg.inv(t[good].double()).float()
    return v[:, 0], inverse, good


class NativeLayer:
    """Class code of the native heart of one frame at arbitrary native-metre points."""

    def __init__(self, parts, positions_m, shells, *, excluded=None, device="cuda:0"):
        """``parts``: imaging mesh parts (cells, labels, cavity/lumen triangles);
        ``positions_m``: node positions of the frame [N,3]; ``shells``: the frame's saved valve
        arrays as ``{name: (vertices_m, triangles, thickness_m)}`` for ``LEAFLET_ORDER``;
        ``excluded``: a ``native_exclusion.NativeExclusion`` (a model v2's left-out venous stubs):
        its tetrahedra are not part of the layer, so what they occupied is background."""
        self.device = torch.device(device)
        d = self.device
        x = torch.as_tensor(np.asarray(positions_m), dtype=torch.float32, device=d)
        self.positions = x
        cells = torch.as_tensor(parts.cells.detach().cpu().numpy(), dtype=torch.int64, device=d)
        labels = torch.as_tensor(parts.labels.detach().cpu().numpy(), dtype=torch.int64, device=d)
        keep = ~torch.isin(labels, torch.tensor(SURROUND_LABELS, device=d))
        if excluded is not None:
            keep &= torch.as_tensor(excluded.keep_mask(len(keep)), device=d)
        cells, labels = cells[keep], labels[keep]
        self.tet_code = torch.as_tensor(
            label_codes.native_tet_codes(labels.cpu().numpy()), device=d
        ).int()
        self.tet_origin, self.tet_inverse, self.tet_good = _tet_table(x, cells)
        v = x[cells]
        self.tet_grid = _Grid(v.amin(1), v.amax(1), *self._frame(v.reshape(-1, 3), CELL_M, 3), d)
        # closed surfaces: four chambers and the two root lumens, ray parity per surface
        surfaces = {sid: parts.cavity_triangles[name] for name, sid in CHAMBER_SURFACES.items()}
        soup, owner = [], []
        self.surface_code = []
        for sid, tri in surfaces.items():
            soup.append(torch.as_tensor(tri.detach().cpu().numpy(), dtype=torch.int64, device=d))
            owner.append(torch.full((len(soup[-1]),), len(self.surface_code), device=d))
            self.surface_code.append(label_codes.CAVITY_OFFSET + sid)
        for name, code in ROOT_CODES.items():
            lumen = parts.native_arterial_lumens.get(name)
            if lumen is None:
                continue
            soup.append(torch.as_tensor(lumen.triangles.cpu().numpy(), dtype=torch.int64, device=d))
            owner.append(torch.full((len(soup[-1]),), len(self.surface_code), device=d))
            self.surface_code.append(code)
        for chamber, tri in getattr(parts, "vein_lumen_triangles", {}).items():
            # native vein roots: the lumens of an atrium's roots are that atrium's blood
            soup.append(torch.as_tensor(tri.detach().cpu().numpy(), dtype=torch.int64, device=d))
            owner.append(torch.full((len(soup[-1]),), len(self.surface_code), device=d))
            self.surface_code.append(label_codes.CAVITY_OFFSET + CHAMBER_SURFACES[chamber])
        soup, self.tri_owner = torch.cat(soup), torch.cat(owner)
        tri = x[soup]
        self.tri = tri
        self.tri_grid = _Grid(
            tri[..., :2].amin(1),
            tri[..., :2].amax(1),
            *self._frame(tri[..., :2].reshape(-1, 2), XY_CELL_M, 2),
            d,
        )
        self.surface_code = torch.tensor(self.surface_code, dtype=torch.int32, device=d)
        # leaflet prisms as three tetrahedra each
        self.leaflet = self._leaflets(shells)

    def _frame(self, points, cell, dims):
        lo = points.amin(0) - cell
        hi = points.amax(0) + cell
        shape = torch.ceil((hi - lo) / cell).long() + 1
        return lo.cpu().numpy(), cell, shape.cpu().numpy()

    def _leaflets(self, shells):
        from cardioforger.imaging.scene.shell_leaflets import (
            DEFAULT_IMAGING_LEAFLET_THICKNESS_M,
            imaging_shell_surface,
        )
        from cardioforger.valves.shell_frames import ShellSurface

        d = self.device
        tets, codes = [], []
        for i, name in enumerate(LEAFLET_ORDER):
            vertices, triangles, thickness = shells[name]
            surface = imaging_shell_surface(
                ShellSurface(
                    name, 0.0, np.asarray(vertices), np.asarray(triangles), np.asarray(thickness),
                    np.empty((0, 3)), np.empty((0, 2), int), {"source": "saved accepted frame"},
                ),
                DEFAULT_IMAGING_LEAFLET_THICKNESS_M,
            )  # fmt: skip
            xyz = surface.vertices_m[surface.triangles]
            normal = np.cross(xyz[:, 1] - xyz[:, 0], xyz[:, 2] - xyz[:, 0])
            normal /= np.maximum(np.linalg.norm(normal, axis=1)[:, None], 1e-30)
            offset = normal * surface.triangle_thickness_m[:, None] / 2
            a, b = xyz - offset[:, None], xyz + offset[:, None]
            for k in ((a[:, 0], a[:, 1], a[:, 2], b[:, 0]), (a[:, 1], a[:, 2], b[:, 0], b[:, 1]),
                      (a[:, 2], b[:, 0], b[:, 1], b[:, 2])):  # fmt: skip
                tets.append(np.stack(k, 1))
                codes.append(np.full(len(a), 3000 + i, np.int32))
        v = torch.as_tensor(np.concatenate(tets), dtype=torch.float32, device=d)
        t = torch.stack([v[:, 1] - v[:, 0], v[:, 2] - v[:, 0], v[:, 3] - v[:, 0]], 2)
        good = torch.linalg.det(t.double()).abs() > 1e-30
        inverse = torch.zeros_like(t)
        inverse[good] = torch.linalg.inv(t[good].double()).float()
        grid = _Grid(v.amin(1), v.amax(1), *self._frame(v.reshape(-1, 3), CELL_M, 3), d)
        return SimpleNamespace(
            origin=v[:, 0], inverse=inverse, good=good, grid=grid,
            code=torch.as_tensor(np.concatenate(codes), device=d),
        )  # fmt: skip

    # ------------------------------------------------------------------- queries
    @staticmethod
    def _inside(p, origin, inverse, item, ok, good):
        b = (inverse[item] @ (p - origin[item])[:, :, None])[:, :, 0]
        eps = 1e-5
        inside = (b >= -eps).all(1) & (b.sum(1) <= 1 + eps) & good[item]
        return inside & ok

    @staticmethod
    def _pairs(grid, cell, budget=PAIR_BUDGET):
        """Blocks ``(points, positions, items)`` of the (point, candidate) pairs of the points'
        cell lists: every candidate of every point in one flat batch instead of one launch group
        per list position. ``positions`` is the index of the candidate in its point's list."""
        safe = cell.clamp_min(0)
        count = torch.where(cell >= 0, grid.start[safe + 1] - grid.start[safe], 0)
        ends = torch.cumsum(count, 0)
        total = int(ends[-1]) if len(ends) else 0
        first = 0
        while first < len(count) and total > 0:
            base = int(ends[first - 1]) if first else 0
            last = max(int(torch.searchsorted(ends, base + budget, right=True)), first + 1)
            last = min(last, len(count))
            c = count[first:last]
            n = int(c.sum())
            if n:
                local = torch.arange(first, last, device=cell.device)
                point = torch.repeat_interleave(local, c)
                before = torch.cumsum(c, 0) - c
                position = torch.arange(n, device=cell.device) - torch.repeat_interleave(before, c)
                item = grid.entries[grid.start[safe[point]] + position].long()
                yield point, position, item
            first = last

    def _tets(self, p, grid, origin, inverse, good, codes):
        cell = grid.locate(p)
        out = torch.zeros(len(p), dtype=torch.int32, device=p.device)
        big = torch.iinfo(torch.int64).max
        first = torch.full((len(p),), big, dtype=torch.int64, device=p.device)
        winner = torch.zeros(len(p), dtype=torch.int64, device=p.device)
        for point, position, item in self._pairs(grid, cell):
            ok = torch.ones(len(point), dtype=torch.bool, device=p.device)
            hit = self._inside(p[point], origin, inverse, item, ok, good)
            at = torch.where(hit, position, torch.full_like(position, big))
            first.scatter_reduce_(0, point, at, "amin")
            better = hit & (position == first[point])
            winner[point[better]] = item[better]
        found = first < big
        out[found] = codes[winner[found]]
        return out

    def _cavity(self, p):
        shifted = p.clone()
        shifted[:, 0] += float(_PERTURB[0])
        shifted[:, 1] += float(_PERTURB[1])
        cell = self.tri_grid.locate(shifted)
        n = len(self.surface_code)
        parity = torch.zeros(len(p) * n, dtype=torch.int32, device=p.device)
        for point, _, item in self._pairs(self.tri_grid, cell):
            t = self.tri[item]
            q = shifted[point, :2]
            e0, e1, e2 = t[:, 0, :2] - q, t[:, 1, :2] - q, t[:, 2, :2] - q
            c0 = e0[:, 0] * e1[:, 1] - e0[:, 1] * e1[:, 0]
            c1 = e1[:, 0] * e2[:, 1] - e1[:, 1] * e2[:, 0]
            c2 = e2[:, 0] * e0[:, 1] - e2[:, 1] * e0[:, 0]
            inside = ((c0 >= 0) & (c1 >= 0) & (c2 >= 0)) | ((c0 <= 0) & (c1 <= 0) & (c2 <= 0))
            area = c0 + c1 + c2
            inside &= area.abs() > 1e-20
            w0, w1, w2 = c1 / area, c2 / area, c0 / area
            z = w0 * t[:, 0, 2] + w1 * t[:, 1, 2] + w2 * t[:, 2, 2]
            hit = inside & (z > p[point, 2])
            parity.scatter_add_(0, point * n + self.tri_owner[item].long(), hit.int())
        inside = (parity.reshape(len(p), n) % 2) == 1
        out = torch.zeros(len(p), dtype=torch.int32, device=p.device)
        for k in range(n):  # later surfaces (root lumens) win over the chambers
            out = torch.where(inside[:, k], self.surface_code[k], out)
        return out

    def classify(self, points_m):
        """Class code of native-metre points (0 where outside the native footprint); numpy in
        gives uint16 out, a CUDA tensor in gives an int32 tensor."""
        as_array = not isinstance(points_m, torch.Tensor)
        pts = torch.as_tensor(points_m).to(device=self.device, dtype=torch.float32).reshape(-1, 3)
        parts = []
        protected = torch.tensor(
            label_codes.LEAFLET_PROTECTED, dtype=torch.int32, device=self.device
        )
        lo, hi = self._box()
        near = torch.nonzero(((pts >= lo) & (pts <= hi)).all(1))[:, 0]
        full, pts = len(pts), pts[near]
        with torch.no_grad():
            for s in range(0, len(pts), CHUNK):
                p = pts[s : s + CHUNK]
                code = self._cavity(p)
                tissue = self._tets(
                    p,
                    self.tet_grid,
                    self.tet_origin,
                    self.tet_inverse,
                    self.tet_good,
                    self.tet_code,
                )
                code = torch.where(tissue > 0, tissue, code)
                lf = self.leaflet
                leaf = self._tets(p, lf.grid, lf.origin, lf.inverse, lf.good, lf.code)
                code = torch.where((leaf > 0) & ~torch.isin(code, protected), leaf, code)
                parts.append(code)
        inner = torch.cat(parts) if parts else torch.zeros(0, dtype=torch.int32, device=self.device)
        out = torch.zeros(full, dtype=torch.int32, device=self.device)
        out[near] = inner
        return out.cpu().numpy().astype(np.uint16) if as_array else out

    def _box(self):
        """CUDA AABB of every grid of the layer (points outside classify as 0)."""
        if getattr(self, "_aabb", None) is None:
            grids = (self.tet_grid, self.leaflet.grid)
            lo = torch.stack([g.origin for g in grids]).amin(0)
            hi = torch.stack([g.origin + g.shape * g.cell for g in grids]).amax(0)
            t = self.tri_grid  # xy columns: the cavity and root surfaces refine x and y only
            lo[:2] = torch.minimum(lo[:2], t.origin)
            hi[:2] = torch.maximum(hi[:2], t.origin + t.shape * t.cell)
            self._aabb = (lo.float(), hi.float())
        return self._aabb

    def rigid_occupied(self, points_m):
        """Boolean per native-metre CUDA point: a class that moves rigidly with the heart
        (``label_codes.RIGID_TRANSPORT``: ventricular and atrial walls, valve blocks, curtain,
        cavities, leaflets). The native root walls and root lumens (labels 40 and 2175/2178) and
        the vein stubs are not in it: a layered model replaces each beyond its collar by a tube
        that keeps its own hard clearance to bone, so a bone voxel inside the unreplaced root
        stub is no collision of the pose (``pose_fit.raster_overlap_voxels`` judges the same set).
        Points outside the native footprint are False."""
        rigid = torch.tensor(label_codes.RIGID_TRANSPORT, dtype=torch.int32, device=self.device)
        return torch.isin(self.classify(points_m), rigid)

    def box_m(self):
        lo = self.tet_grid.origin
        return lo.cpu().numpy(), (lo + self.tet_grid.shape * self.tet_grid.cell).cpu().numpy()


def declared_wall(layer_parts, positions_reference_m, positions_m, points_m):
    """Boolean per native-metre point: inside the declared 3039 lateral wall of the label 39 stub
    (``NativeOutletLayer.solid_occupancy``, evaluated on the CPU for the few stub points)."""
    from cardioforger.imaging.scene.native_outlets import NativeOutletLayer

    layer = NativeOutletLayer(
        layer_parts, SimpleNamespace(positions_m=positions_reference_m), "cpu"
    )
    pts = torch.as_tensor(np.asarray(points_m), dtype=torch.float64)
    return layer.solid_occupancy(pts, SimpleNamespace(positions_m=positions_m)).numpy()
