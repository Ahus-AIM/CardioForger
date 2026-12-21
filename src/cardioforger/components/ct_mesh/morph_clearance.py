"""Penetration penalty between two non-adjacent wall materials of the template mesh.

The target asks for walls that cannot all exist: where two blood pools lie 2.5 mm apart and the
synthesised walls are 3.5 mm each, the fit may squeeze the walls together, but one wall may not
pass through the other (the cells then interpenetrate, which no later repair removes). For a pair of
materials (A, B) the surface of A is the boundary of the A cells (outward oriented), likewise B.
The clearance of a surface node of A is its signed distance to the closest face of B along that
face's outward normal (negative: inside B), and the same for the nodes of B against A. A node
keeps at least ``g = min(g0, its clearance on the template)``: the penalty is
``(relu(g - s) / g0)**2``, summed, so it is exactly zero on the template and at shared nodes (which
are left out), and acts only where the fit would put a node closer to the other wall than the
template had it (never deeper than 0 where the template had it inside). The closest face is looked
up again every ``every`` evaluations (tangential sliding changes the pair); the clearance itself is
differentiable in the node and the three vertices of the face.

``probes="nodes"`` samples the surface nodes only. A face larger than the clearance lets an edge
of one wall pass through a face of the other between its two node samples (heart 281: faces of
several mm against a template gap of 0.4 mm), so ``probes="edges"`` adds the midpoint of every
surface edge and ``"faces"`` also the centroid of every surface face. A probe is a fixed linear
combination of the nodes of its edge or face (the gradient goes to those nodes), gets its own signed
clearance by the same containing-tetrahedron test, and its own floor ``min(g0, template clearance)``
at the template's probe position (never the values of its nodes). The nodes shared with the other
wall are left out; an edge or face is probed when at least one of its nodes is not shared. The
candidate faces and cells of a probe are ranked by the distance to their bounding sphere (a large
face is near a probe long before its centroid is), only in the edge and face modes: the node-only
term is unchanged.
"""

from __future__ import annotations

import numpy as np
import torch

from .joint_remesh import boundary_faces


def _closest_on_triangles(p, tri):
    """Closest point of each triangle ``tri`` (m, 3, 3) to the point ``p`` (m, 3) (Ericson)."""
    a, b, c = tri[:, 0], tri[:, 1], tri[:, 2]
    ab, ac, ap = b - a, c - a, p - a
    d1, d2 = (ab * ap).sum(1), (ac * ap).sum(1)
    bp = p - b
    d3, d4 = (ab * bp).sum(1), (ac * bp).sum(1)
    cp = p - c
    d5, d6 = (ab * cp).sum(1), (ac * cp).sum(1)
    vc, vb, va = d1 * d4 - d3 * d2, d5 * d2 - d1 * d6, d3 * d6 - d5 * d4

    def safe(x):
        return torch.where(x.abs() < 1e-20, torch.full_like(x, 1e-20), x)

    inner = a + (vb / safe(va + vb + vc))[:, None] * ab + (vc / safe(va + vb + vc))[:, None] * ac
    out = inner
    for cond, value in (
        (
            (va <= 0) & (d4 - d3 >= 0) & (d5 - d6 >= 0),
            b + ((d4 - d3) / safe((d4 - d3) + (d5 - d6)))[:, None] * (c - b),
        ),
        ((vb <= 0) & (d2 >= 0) & (d6 <= 0), a + (d2 / safe(d2 - d6))[:, None] * ac),
        ((vc <= 0) & (d1 >= 0) & (d3 <= 0), a + (d1 / safe(d1 - d3))[:, None] * ab),
        ((d6 >= 0) & (d5 <= d6), c),
        ((d3 >= 0) & (d4 <= d3), b),
        ((d1 <= 0) & (d2 <= 0), a),
    ):
        out = torch.where(cond[:, None], value, out)
    return out


def _inside(points, cells, y, candidates):
    """Whether each point lies in one of its candidate tetrahedra (rows of ``candidates``)."""
    n, k = candidates.shape
    t = y[cells[candidates.reshape(-1)]]
    p = points[:, None, :].expand(n, k, 3).reshape(-1, 3)
    m = torch.stack([t[:, 1] - t[:, 0], t[:, 2] - t[:, 0], t[:, 3] - t[:, 0]], dim=2)
    det = torch.linalg.det(m)
    w = torch.linalg.solve(m, (p - t[:, 0])[:, :, None])[:, :, 0]
    w0 = 1.0 - w.sum(1)
    inside = (w >= -1e-6).all(1) & (w0 >= -1e-6) & (det.abs() >= 1e-12)
    return inside.reshape(n, k).any(1)


def _signed_clearance(points, faces, y, candidates, cells, cell_candidates):
    """Signed distance of ``points`` (n, 3) to the surface ``faces``: the distance to the closest
    point of the closest candidate face, negative for a point inside one of the candidate
    tetrahedra ``cells`` of the other wall (the sign of a closest face is not a side at its edges
    and corners)."""
    n, k = candidates.shape
    tri = y[faces[candidates.reshape(-1)]]
    p = points[:, None, :].expand(n, k, 3).reshape(-1, 3)
    q = _closest_on_triangles(p, tri)
    dist = torch.sqrt(((p - q) ** 2).sum(1) + 1e-12).reshape(n, k).min(1).values
    return torch.where(_inside(points.detach(), cells, y.detach(), cell_candidates), -dist, dist)


def _candidates(points, centres, k, chunk=2000, radii=None):
    """The ``k`` nearest centers of each point (with ``radii``: nearest bounding spheres)."""
    k = min(k, centres.shape[0])
    out = []
    for i in range(0, len(points), chunk):
        d = torch.cdist(points[i : i + chunk], centres)
        if radii is not None:
            d = d - radii[None, :]
        out.append(d.topk(k, largest=False).indices)
    return torch.cat(out)


def _bounding_radius(y, simplices):
    """Radius about the centroid that holds every vertex of each simplex."""
    v = y[simplices]
    return (v - v.mean(1, keepdim=True)).norm(dim=2).max(1).values


PROBES = ("nodes", "edges", "faces")


def surface_probes(faces, shared, mode):
    """Probes of the surface ``faces`` (f, 3) as rows of three node ids and three weights.

    Nodes first (never a shared node), then the edge midpoints, then the face centroids; an edge or
    face with a shared node is probed (at a point not coinciding with that node), one made only of
    shared nodes is not. Returns (ids (m, 3) long, weights (m, 3), kinds (m,): 0 node, 1 edge,
    2 face)."""
    if mode not in PROBES:
        raise ValueError(f"unknown wall clearance probes {mode!r}; one of {PROBES}")
    faces = np.asarray(faces)
    free = ~np.isin(faces, shared)
    nodes = np.setdiff1d(np.unique(faces), shared)
    ids = [np.repeat(nodes[:, None], 3, 1)]
    w = [np.tile([1.0, 0.0, 0.0], (len(nodes), 1))]
    kinds = [np.zeros(len(nodes), int)]
    if mode in ("edges", "faces"):
        e = np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]])
        e_free = np.concatenate(
            [free[:, 0] | free[:, 1], free[:, 1] | free[:, 2], free[:, 2] | free[:, 0]]
        )
        e = np.unique(np.sort(e[e_free], 1), axis=0)
        ids.append(np.stack([e[:, 0], e[:, 1], e[:, 1]], 1))
        w.append(np.tile([0.5, 0.5, 0.0], (len(e), 1)))
        kinds.append(np.ones(len(e), int))
    if mode == "faces":
        f = faces[free.any(1)]
        ids.append(f)
        w.append(np.full((len(f), 3), 1.0 / 3.0))
        kinds.append(np.full(len(f), 2))
    return np.concatenate(ids), np.concatenate(w), np.concatenate(kinds)


class WallClearance:
    """Clearance of the probes on the surface of one material to the surface of another (one
    direction). ``probes`` is ``None`` (the surface nodes ``nodes``, the node-only term) or the
    rows ``(ids, weights, kinds)`` of :func:`surface_probes`."""

    def __init__(
        self,
        nodes,
        faces,
        cells,
        template,
        g0_mm,
        reach_mm,
        device,
        k=8,
        inside_mm=1.0,
        probes=None,
    ):
        self.k = k
        self.faces = torch.as_tensor(faces, dtype=torch.long, device=device)
        self.cells = torch.as_tensor(cells, dtype=torch.long, device=device)
        y0 = torch.as_tensor(template, dtype=torch.float32, device=device)
        nodes = torch.as_tensor(nodes, dtype=torch.long, device=device)
        self.nodes = nodes
        self.ids = self.weights = self.kinds = None
        if probes is not None:
            ids, weights, kinds = probes
            self.ids = torch.as_tensor(ids, dtype=torch.long, device=device)
            self.weights = torch.as_tensor(weights, dtype=torch.float32, device=device)
            self.kinds = torch.as_tensor(kinds, dtype=torch.long, device=device)
        self.refresh(y0)
        s0 = self.clearance(y0)
        # a probe the template has deeper than ``inside_mm`` inside the other wall is a template
        # overlap (or lies across an open edge of the other surface), not a clearance to keep: left
        # out
        keep = (s0 < reach_mm) & (s0 > -inside_mm)
        if self.ids is None:
            self.nodes = nodes[keep]
        else:
            self.ids, self.weights, self.kinds = (
                self.ids[keep],
                self.weights[keep],
                self.kinds[keep],
            )
        self.g = torch.clamp(s0[keep], max=g0_mm)
        self.template_clearance = s0[keep]
        self.near = self.near_cells = None

    def positions(self, y):
        if self.ids is None:
            return y[self.nodes]
        return (self.weights[:, :, None] * y[self.ids]).sum(1)

    def refresh(self, y):
        with torch.no_grad():
            pts = self.positions(y)
            fc, cc = y[self.faces].mean(1), y[self.cells].mean(1)
            if self.ids is None:
                self.near = _candidates(pts, fc, self.k)
                self.near_cells = _candidates(pts, cc, 3 * self.k)
            else:
                self.near = _candidates(pts, fc, self.k, radii=_bounding_radius(y, self.faces))
                self.near_cells = _candidates(
                    pts, cc, 3 * self.k, radii=_bounding_radius(y, self.cells)
                )

    def clearance(self, y):
        """Signed clearance of every probe (mm) to the surface of the other material."""
        return _signed_clearance(
            self.positions(y), self.faces, y, self.near, self.cells, self.near_cells
        )

    def counts(self):
        if self.kinds is None:
            return {"nodes": len(self.g)}
        return {
            name: int((self.kinds == i).sum()) for i, name in enumerate(("nodes", "edges", "faces"))
        }


class PairClearance:
    """Both directions of one material pair; one penalty, refreshed closest faces."""

    def __init__(
        self,
        cells,
        labels,
        pair,
        template_nodes,
        device,
        g0_mm=0.5,
        reach_mm=10.0,
        every=20,
        probes="nodes",
    ):
        a, b = (int(v) for v in pair)
        cells = np.asarray(cells)
        labels = np.asarray(labels)
        in_a, in_b = labels == a, labels == b
        if not in_a.any() or not in_b.any():
            raise ValueError(f"material pair {pair} is not in the template")
        shared = np.intersect1d(np.unique(cells[in_a]), np.unique(cells[in_b]))
        surf_a = boundary_faces(cells[in_a])[0]
        surf_b = boundary_faces(cells[in_b])[0]
        self.g0 = float(g0_mm)
        self.every = int(every)
        self.calls = 0
        self.pair = (a, b)
        self.directions = []
        for src, dst, in_dst in ((surf_a, surf_b, in_b), (surf_b, surf_a, in_a)):
            nodes = np.setdiff1d(np.unique(src), shared)
            rows = None if probes == "nodes" else surface_probes(src, shared, probes)
            self.directions.append(
                WallClearance(
                    nodes,
                    dst,
                    cells[in_dst],
                    template_nodes,
                    self.g0,
                    reach_mm,
                    device,
                    probes=rows,
                )
            )

    def penalty(self, y):
        if self.calls % self.every == 0 or any(
            d.near is None or d.near_cells is None for d in self.directions
        ):
            for d in self.directions:
                d.refresh(y)
        self.calls += 1
        total = y.sum() * 0.0
        for d in self.directions:
            s = d.clearance(y)
            total = total + (torch.relu(d.g - s) / self.g0).pow(2).sum()
        return total

    def report(self, y):
        """Nodes inside the other wall (clearance < 0) and the lowest clearance, per direction."""
        out = []
        with torch.no_grad():
            for d in self.directions:
                d.refresh(y)
                s = d.clearance(y)
                out.append(
                    {
                        "nodes": len(d.g),
                        "probes": d.counts(),
                        "inside": int((s < 0).sum()),
                        "violating": int((s < d.g - 1e-6).sum()),
                        "min_clearance_mm": float(s.min()) if len(s) else None,
                        "template_min_clearance_mm": float(d.template_clearance.min())
                        if len(s)
                        else None,
                    }
                )
        return out
