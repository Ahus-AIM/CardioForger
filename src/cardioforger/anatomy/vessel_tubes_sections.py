"""Lumen cross sections of the patient's vessel bodies at the nodes of the graph (once per asset).

The radius of a graph node is the inscribed radius of the thresholded mask at the node: where the
centerline runs off the axis or along a flat vessel it is far too small (the main pulmonary veins
read 1 to 5 mm at 10 to 30 mm from the atrium, where the mask section is a circle of 6.5 to 8.5 mm
radius). A tube that takes its calibre from the graph would then hand over to a body of twice its
size. ``section_radii`` measures the body itself: at every node of a vessel with a body, the
plane normal to the node's tangent is sampled from the body's signed distance, the connected
lumen section around the node is taken and its equivalent radius ``sqrt(area / pi)`` returned
(NaN where the node has no body or lies outside it). A section is one branch: pixels of the plane
whose nearest graph node belongs to another vessel than the node's own, its parent or its children
(the other branch of a confluence, a neighboring vein) are not counted. The result is computed
once per vessel graph and body set and stored beside the asset (``<asset>.cache/``) under the
checksums of both.
"""

from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as tnf
from scipy import ndimage
from scipy.spatial import cKDTree

from cardioforger.anatomy.vessel_body import graph_identity
from cardioforger.anatomy.vessel_graph import SYSTEMS

SECTION_RADIUS_MM = 22.0
"""Half width of the sampled section (larger than any vessel of the chest)."""
SECTION_STEP_MM = 0.5
FORMAT = "vessel-tube-sections-v2"
_STRUCTURE = np.zeros((3, 3, 3), bool)
_STRUCTURE[1] = [[0, 1, 0], [1, 1, 1], [0, 1, 0]]  # connectivity inside each section only


def _tangents(graph):
    from cardioforger.anatomy.vessel_layer import reference_tangents

    return reference_tangents(graph)


def _families(graph):
    """Per vessel index: the set of vessel indices that count as the same branch (itself, its
    parent vessel and its child vessels)."""
    names = [v.name for v in graph.vessels]
    fam = [{i} for i in range(len(names))]
    for i, v in enumerate(graph.vessels):
        if v.parent_vessel in names:
            j = names.index(v.parent_vessel)
            fam[i].add(j)
            fam[j].add(i)
    return fam


def _sample(body, points, device):
    """Trilinear signed distance of ``body`` at ``points`` [P, 3] (mm)."""
    values = torch.as_tensor(body.sdf, device=device).float()[None, None]
    lo = torch.as_tensor(body.origin_mm, device=device, dtype=torch.float32)
    span = torch.as_tensor(
        (np.array(body.shape) - 1) * body.spacing_mm, device=device, dtype=torch.float32
    )
    p = (
        points - lo
    ) / span * 2.0 - 1.0  # grid_sample takes x, y, z as the last, middle, first axis
    grid = p[..., [2, 1, 0]].reshape(1, 1, 1, -1, 3)
    out = tnf.grid_sample(values, grid, mode="bilinear", padding_mode="border", align_corners=True)
    return out.reshape(-1)


def section_radii(graph, bodies, device="cuda:0", chunk=400):
    """Equivalent section radius (mm) of the body lumen at every node of ``graph`` [N], NaN where
    the node's vessel has no body or the node lies outside the lumen."""
    n = graph.n_nodes
    out = np.full(n, np.nan, np.float32)
    t = _tangents(graph)
    step = SECTION_STEP_MM
    s = np.arange(-SECTION_RADIUS_MM, SECTION_RADIUS_MM + 1e-9, step)
    u, v = np.meshgrid(s, s, indexing="ij")
    flat = torch.as_tensor(np.stack([u.ravel(), v.ravel()], 1), device=device, dtype=torch.float32)
    centre = len(s) // 2
    fam = _families(graph)
    for body in bodies.bodies.values():
        names = set(body.vessels)
        ids = np.nonzero(np.isin(graph.vessel, [i for i, nm in enumerate(graph.vessel_names)
                                                if nm in names]))[0]  # fmt: skip
        tree = cKDTree(graph.position_mm[ids])
        for a in range(0, len(ids), chunk):
            sel = ids[a : a + chunk]
            tt = t[sel]
            ref = np.where(np.abs(tt[:, :1]) < 0.9, [[1.0, 0.0, 0.0]], [[0.0, 1.0, 0.0]])
            e1 = np.cross(tt, ref)
            e1 /= np.linalg.norm(e1, axis=1, keepdims=True)
            e2 = np.cross(tt, e1)
            e1f, e2f = e1, e2
            c = torch.as_tensor(graph.position_mm[sel].astype(np.float32), device=device)
            e1t, e2t = (torch.as_tensor(x.astype(np.float32), device=device) for x in (e1, e2))
            pts = c[:, None] + flat[None, :, :1] * e1t[:, None] + flat[None, :, 1:] * e2t[:, None]
            d = _sample(body, pts.reshape(-1, 3), device).reshape(len(sel), len(s), len(s))
            mask = (d < 0).cpu().numpy()
            labels, _ = ndimage.label(mask, structure=_STRUCTURE)
            for k, node in enumerate(sel):
                m = mask[k]
                ys, xs = np.nonzero(m)
                if len(ys):  # only this branch's pixels
                    pts = graph.position_mm[node] + s[ys, None] * e1f[k] + s[xs, None] * e2f[k]
                    owner = graph.vessel[ids[tree.query(pts)[1]]]
                    foreign = ~np.isin(owner, list(fam[int(graph.vessel[node])]))
                    m[ys[foreign], xs[foreign]] = False
                    labels[k] = ndimage.label(m, structure=_STRUCTURE[1])[0]
                lab = labels[k]
                c0 = lab[centre, centre]
                if c0 == 0:  # the centerline just outside the lumen: the section nearest to it
                    if not lab.any():
                        continue
                    near = ndimage.distance_transform_edt(lab == 0, return_indices=True)[1]
                    c0 = lab[near[0][centre, centre], near[1][centre, centre]]
                    if (
                        np.hypot(near[0][centre, centre] - centre, near[1][centre, centre] - centre)
                        * step
                        > 3.0
                    ):
                        continue
                out[node] = np.sqrt((lab == c0).sum() * step * step / np.pi)
    return out


def checksum(graph, bodies):
    """Key of a section result: the whole graph (nodes, tree, vessel table) and every body with its
    frame and the vessels it represents; the result depends on all of them."""
    h = hashlib.sha256(graph_identity(graph).encode())
    for system in sorted(bodies.bodies):
        h.update(system.encode())
        h.update(bodies.bodies[system].identity().encode())
    return h.hexdigest()


def cached_section_radii(asset_directory, graph, bodies, device="cuda:0"):
    """``section_radii`` read from ``<asset>.cache/tube-sections-<checksum>.npz`` beside the asset,
    or computed and written there (a read-only location is not an error: the result is just not
    kept). Returns ``(radius [N], record)``."""
    digest = checksum(graph, bodies)
    directory = Path(asset_directory)
    cache = directory.parent / (directory.name + ".cache")
    path = cache / f"tube-sections-{digest[:16]}.npz"
    if path.exists():
        with np.load(path) as z:
            if str(z["format"]) == FORMAT and str(z["checksum"]) == digest:
                return z["radius_mm"], {"cache": str(path), "computed": False}
    radius = section_radii(graph, bodies, device)
    record = {"cache": None, "computed": True}
    try:
        cache.mkdir(parents=True, exist_ok=True)
        np.savez(path, radius_mm=radius, checksum=digest, format=FORMAT, systems=list(SYSTEMS))
        record["cache"] = str(path)
    except OSError:
        pass
    return radius, record
