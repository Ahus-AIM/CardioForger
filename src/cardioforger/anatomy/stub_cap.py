"""Atrial wall over the openings that the left-out venous stubs leave (``stub-cap-v1``).

The native mesh opens the atrial wall where a venous stub stands: the wall ends at a ring and the
cavity blood of the atrium meets nothing there until the stub's blood and plug fill the opening. A
layered model v2 leaves the six stubs out and enters the veins elsewhere, by tubes, so every
opening that no tube covers would show atrial blood against fat (round 6: 0.2-0.7 thousand mm2 per
frame). The wall over such an opening is atrial myocardium: ``StubCaps.code`` gives the atrial
wall code at native points that lie over the opening of a stub (inside the cylinder of its ring,
within ``CAP_WALL_MM`` of the cavity surface of its atrium). Like the flare of a vein sleeve it
fills only voxels that nothing else owns: native tissue and blood, and any tube lumen, keep their
place.
"""

from __future__ import annotations

import numpy as np
import torch

CAP_WALL_MM = 3.0
"""Thickness of the atrial wall drawn over an opening (the local atrial wall is at most this
thick where a sleeve meets it, ``vessel_tubes.FLARE_MM``)."""
RING_MARGIN_MM = 1.0
"""The opening is the disc of the ring nodes in their plane plus this."""
HALF_HEIGHT_MM = 8.0
"""Half height of the cylinder about the ring plane that holds the cap (the atrial wall bends
across the opening)."""
SAMPLES = 8
"""The cavity surface near an opening is sampled at the barycentric lattice of this many divisions
of every triangle (a triangle across an opening can be as wide as the opening)."""
RIGHT_ATRIUM_CODE, LEFT_ATRIUM_CODE = 1032, 1033
CHAMBER = {"svc": "RA", "ivc": "RA", "pv_rs": "LA", "pv_ri": "LA", "pv_ls": "LA", "pv_li": "LA"}


DISTANCE_BUDGET_BYTES = 1 << 30
"""Largest point-to-vertex distance matrix of one block of the cap query."""


class StubCaps:
    """The caps of the openings of the left-out stubs: ``exclusion`` (a
    ``native_exclusion.NativeExclusion``) and ``cavity_triangles`` (``{"RA": (T,3), "LA": (T,3)}``
    of node ids), on ``device``. ``code(points_m, positions_m)`` is the atrial wall code at native
    metre points of the frame ``positions_m`` (N, 3) where a cap lies, 0 elsewhere."""

    def __init__(self, exclusion, cavity_triangles, device="cuda:0"):
        self.device = torch.device(device)
        self.rings = {n: torch.as_tensor(s.ring_nodes, device=self.device)
                      for n, s in exclusion.ports.items()}  # fmt: skip
        self.cavity = {
            ch: torch.as_tensor(cavity_triangles[ch]).to(self.device) for ch in ("RA", "LA")
        }
        k = np.arange(SAMPLES + 1)
        a, b = np.meshgrid(k, k, indexing="ij")
        keep = a + b <= SAMPLES
        self._bary = torch.as_tensor(
            np.stack([a[keep], b[keep], SAMPLES - a[keep] - b[keep]], 1) / SAMPLES,
            dtype=torch.float64, device=self.device,
        )  # fmt: skip
        self._held = None

    def _frame(self, positions_m):
        key = id(positions_m)
        if self._held is not None and self._held[0] == key:
            return self._held[1]
        pos = torch.as_tensor(positions_m, dtype=torch.float64, device=self.device)
        out = {}
        for name, ring in self.rings.items():
            r = pos[ring]
            c = r.mean(0)
            normal = torch.linalg.svd(r - c, full_matrices=False).Vh[-1]
            radial = (r - c) - ((r - c) @ normal)[:, None] * normal
            radius = float(radial.norm(dim=1).max()) + RING_MARGIN_MM * 1e-3
            tri = self.cavity[CHAMBER[name]]
            corners = pos[tri]  # [T,3,3]
            reach = radius + (HALF_HEIGHT_MM + CAP_WALL_MM) * 1e-3
            near = (corners.mean(1) - c).norm(dim=1) <= reach + 0.5 * (
                (corners - corners.mean(1, keepdim=True)).norm(dim=2).max(1).values
            )
            samples = torch.einsum("sk,tkx->tsx", self._bary, corners[near]).reshape(-1, 3)
            out[name] = (c, normal, radius, samples.float())
        self._held = (key, out, positions_m)  # keep the array: its id is the key
        return out

    def code(self, points_m, positions_m):
        points = torch.as_tensor(points_m, device=self.device).reshape(-1, 3)
        out = torch.zeros(len(points), dtype=torch.int32, device=self.device)
        if positions_m is None:
            return out
        for name, (c, normal, radius, vertices) in self._frame(positions_m).items():
            rel = points.double() - c
            along = rel @ normal
            inplane = (rel - along[:, None] * normal).norm(dim=1)
            cand = torch.nonzero((along.abs() <= HALF_HEIGHT_MM * 1e-3) & (inplane <= radius))[:, 0]
            if not len(cand) or not len(vertices):
                continue
            near = torch.zeros(len(cand), dtype=torch.bool, device=self.device)
            # 20 000 rows at a time; fewer when that distance matrix would pass the budget (a
            # fine raster puts many more points into the cap's reach). Same distances either way.
            block = min(20_000, max(256, DISTANCE_BUDGET_BYTES // (4 * len(vertices))))
            for a in range(0, len(cand), block):
                d = torch.cdist(points[cand[a : a + block]].float(), vertices).min(1).values
                near[a : a + block] = d <= CAP_WALL_MM * 1e-3
            code = RIGHT_ATRIUM_CODE if CHAMBER[name] == "RA" else LEFT_ATRIUM_CODE
            out[cand[near]] = code
        return out
