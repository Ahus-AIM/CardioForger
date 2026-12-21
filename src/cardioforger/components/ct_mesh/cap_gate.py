"""Triangulation gate of the cell-less cap disks (loaded closure surfaces).

Per connected disk of each cap surface id (closure copies excluded): triangle quality
q = 4 sqrt(3) area / sum of squared edges (1 = equilateral), triangles whose projection onto the
best-fit plane of the rim is reversed against the disk's orientation, and the rim-to-plane
deviation as a fraction of the mean rim radius. A disk with any triangle under ``min_quality``,
any reversed triangle or a deviation over ``max_rim_deviation_fraction`` fails the build with a
named ``CapGateError``; the cap construction is not changed here.

Remedy when a heart fails (not implemented): rebuild the disk from its rim loop alone as a
constrained Delaunay triangulation of the rim projected onto its best-fit plane, falling back
to a fan from one center node when the rim is not star-shaped from its centroid or the Delaunay
disk has q under 0.2.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components


@dataclass
class CapGateParameters:
    cap_ids: tuple = (176, 177, 181, 182, 183, 184, 185, 186, 187, 188)
    min_quality: float = 0.1
    # largest measured on v3/v4: 0.207 (a 1.49 mm venous aperture of v4); 0.35 leaves 1.7x
    max_rim_deviation_fraction: float = 0.35
    rim_only_ids: tuple = ()  # disks built only from their rim (see the module docstring)
    valve_ids: tuple = (171, 172, 173, 174)  # saddle annuli: no planarity limit
    optimum_tolerance: float = 1e-6  # attained q min vs the recomputed rim optimum
    zero_area_fraction: float = 1e-3  # of the disk's mean triangle area


class CapGateError(ValueError):
    def __init__(self, message, numbers):
        super().__init__(f"cap gate: {message}")
        self.numbers = numbers


def _disks(t):
    e = np.sort(np.r_[t[:, [0, 1]], t[:, [1, 2]], t[:, [2, 0]]], 1)
    fi = np.tile(np.arange(len(t)), 3)
    _, inv = np.unique(e, axis=0, return_inverse=True)
    inv = inv.ravel()
    o = np.argsort(inv, kind="stable")
    same = inv[o][1:] == inv[o][:-1]
    a, b = fi[o][:-1][same], fi[o][1:][same]
    adj = coo_matrix((np.ones(len(a)), (a, b)), shape=(len(t), len(t)))
    return connected_components(adj, directed=False)[1]


def disk_numbers(x, t):
    """Gate numbers of one disk (``x`` mm, ``t`` triangles)."""
    e = np.sort(np.r_[t[:, [0, 1]], t[:, [1, 2]], t[:, [2, 0]]], 1)
    u, c = np.unique(e, axis=0, return_counts=True)
    rim = np.unique(u[c == 1])
    cen = x[rim].mean(0)
    n = np.linalg.eigh(np.cov((x[rim] - cen).T))[1][:, 0]
    nrm = np.cross(x[t[:, 1]] - x[t[:, 0]], x[t[:, 2]] - x[t[:, 0]])
    n = n * np.sign(nrm.sum(0) @ n)
    d = x[rim] - cen
    radius = float(np.linalg.norm(d - np.outer(d @ n, n), axis=1).mean())
    dev = float(np.abs(d @ n).max())
    area2 = np.linalg.norm(nrm, axis=1)
    s2 = sum(np.linalg.norm(x[t[:, (k + 1) % 3]] - x[t[:, k]], axis=1) ** 2 for k in range(3))
    q = 2 * np.sqrt(3) * area2 / s2
    return dict(
        triangles=len(t), quality_min=float(q.min()), quality_median=float(np.median(q)),
        under_min_quality=None, area_min_mm2=float(area2.min() / 2),
        reversed=int((nrm @ n <= 0).sum()), rim_radius_mm=radius, rim_deviation_mm=dev,
        rim_deviation_fraction=dev / radius if radius > 0 else float("inf"), _q=q,
    )  # fmt: skip


def check_caps(mesh, prm: CapGateParameters | None = None, raise_on_fail=True):
    """Numbers per disk ``"<id>.<k>"``; raises ``CapGateError`` on the first failing disk."""
    prm = prm or CapGateParameters()
    x = mesh["nodes"] * 1e3
    tri, sid = mesh["triangles"], mesh["surface_ids"]
    copy = np.asarray(mesh.get("closure_copy", np.zeros(len(sid), bool)), bool)
    out, bad = {}, []
    from . import cap_triangulation as CT

    ids = tuple(prm.cap_ids) + tuple(c for c in prm.rim_only_ids if c not in prm.cap_ids)
    for cap in ids:
        t = tri[(sid == cap) & ~copy]
        if not len(t):
            continue
        lab = _disks(t)
        for k in range(lab.max() + 1):
            tk = t[lab == k]
            r = disk_numbers(x, tk)
            q = r.pop("_q")
            r["under_min_quality"] = int((q < prm.min_quality).sum())
            hint = np.cross(x[tk[:, 1]] - x[tk[:, 0]], x[tk[:, 2]] - x[tk[:, 0]]).sum(0)
            try:
                fb = CT.occupied(mesh, tk) if cap in prm.rim_only_ids else frozenset()
                r["rim_optimum_q"] = CT.best_triangulation(x, CT.rim_loop(tk), hint, fb)[1]
            except CT.CapRepairError as err:
                r["rim_optimum_q"] = None
                r["rim_optimum_error"] = str(err)
            warped = r["rim_deviation_fraction"] > prm.max_rim_deviation_fraction
            if cap in prm.rim_only_ids:
                interior = len(np.unique(tk)) - len(CT.rim_loop(tk))
                a = np.linalg.norm(
                    np.cross(x[tk[:, 1]] - x[tk[:, 0]], x[tk[:, 2]] - x[tk[:, 0]]), axis=1
                )
                r["zero_area"] = int((a < prm.zero_area_fraction * a.mean()).sum())
                opt = r["rim_optimum_q"]
                r["criterion"] = "rim-only: rim optimum, no reversed, no zero-area" + (
                    "; valve: deviation reported" if cap in prm.valve_ids else "; planarity"
                )
                fails = [
                    *(["interior_nodes"] if interior else []),
                    *(["not_rim_optimum"] if opt is None
                      or r["quality_min"] < opt - prm.optimum_tolerance else []),
                    *(["reversed"] if r["reversed"] else []),
                    *(["zero_area"] if r["zero_area"] else []),
                    *(["rim_deviation"] if warped and cap not in prm.valve_ids else []),
                ]  # fmt: skip
            else:
                r["criterion"] = f"pipeline-built: q >= {prm.min_quality}, no reversed, planarity"
                fails = [
                    *(["quality"] if r["under_min_quality"] else []),
                    *(["reversed"] if r["reversed"] else []),
                    *(["rim_deviation"] if warped else []),
                ]  # fmt: skip
            r["fails"] = fails
            out[f"{cap}.{k}"] = r
            if fails:
                bad.append(f"{cap}.{k}: {', '.join(fails)}")
    if bad and raise_on_fail:
        raise CapGateError("; ".join(bad), out)
    return out
