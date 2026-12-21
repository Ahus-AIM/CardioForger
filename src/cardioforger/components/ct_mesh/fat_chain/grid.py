"""Voxel region of the epicardial fat on a remeshed heart (the grid stage of the fat chain).

Port of the case 250 driver ``fat_grid.py``: the same operations in the same order. The heart is
rasterized on a grid of ``spacing_mm`` (tissue, cell-less barrier faces, vessel-end discs, solid
heart), the coronary tube surfaces are voxelised, and ``joint_fat.fat_region`` returns the fat
region with the pericardial reflection cut and the junction seeds. The result is the guide of
the shell stage (``shell``).
"""

from __future__ import annotations

import json
import time

import numpy as np
import pyvista as pv
from scipy import sparse

from .. import edt_cuda as EC
from .. import fat_surface as FS
from .. import joint_fat as F
from .. import joint_remesh as J

CHAMBER_LABELS = (30, 31, 32, 33, 34, 35, 36, 37)
VALVE_LABELS = (34, 35, 36, 37)
WALL_LABEL = 40


def build_grid(heart, trees_dir, reflection_json, params, ids, out_base, log=print):
    """Fat grid of ``heart`` (dict of its npz) written to ``out_base``-grid.npz and .json.

    ``params``: ``FatParameters`` fields plus ``end_exclusion_mm``, ``seeds`` and
    ``coronary_groups`` (mesh groups that are a coronary vessel's first stretch: host tissue, not
    passive wall). ``ids``: the config's ids block (``exterior_surface_refs``: the surface
    references of the heart exterior, epicardium, exterior vessel wall and closure).
    ``trees_dir`` holds ``arterial.vtp`` and ``venous.vtp``. Returns the report."""
    kw = dict(params)
    excl = kw.pop("end_exclusion_mm", 8.0)
    use_seeds = kw.pop("seeds", False)
    cgroups = tuple(kw.pop("coronary_groups", ()))
    p = F.FatParameters(**kw)
    t0 = time.time()

    def stamp(s):
        log(f"{s} {time.time() - t0:.1f} s")

    m = heart
    x = m["nodes"] * 1e3
    g = F.Grid(x.min(0) - 12, x.max(0) + 12, p.spacing_mm)
    cons = J.constraints(m)
    tissue = F.voxelize_surface(g, x, cons["btri"])
    cellless = m["triangles"][~cons["on_face"]]
    barrier = F.rasterise_triangles(g, x, cellless)
    # discs over vessel-end rings
    ends = np.asarray(m["vessel_end_nodes"])
    is_end = np.zeros(len(x), bool)
    is_end[ends] = True
    e = np.unique(
        np.sort(np.concatenate([cons["btri"][:, [a, b]] for a, b in ((0, 1), (1, 2), (2, 0))]), 1),
        axis=0,
    )
    e = e[is_end[e].all(1)]
    A = sparse.coo_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), shape=(len(x), len(x)))
    _, lab = sparse.csgraph.connected_components(A + A.T)
    discs = []
    for c in np.unique(lab[ends]):
        ring = e[(lab[e[:, 0]] == c)]
        if not len(ring):
            continue
        cen = x[np.unique(ring)].mean(0)
        xx = np.vstack([x, cen])
        discs.append(np.c_[ring, np.full(len(ring), len(x))])
        F.rasterise_triangles(g, xx, discs[-1], barrier)
    stamp("raster")
    filled = F.filled_heart(tissue, barrier)
    solid = F.solid_heart(g, x, m["triangles"], m["surface_ids"])
    rep_leak = float((solid & ~filled).sum() * g.h**3 / 1000)
    filled |= solid
    stamp(f"filled (cavity leak fixed {rep_leak:.2f} mL)")
    vessels = np.zeros(g.shape, bool)
    for f in ("arterial.vtp", "venous.vtp"):
        s = pv.read(f"{trees_dir}/{f}").triangulate().extract_surface()
        vessels |= F.voxelize_surface(g, np.asarray(s.points), s.faces.reshape(-1, 4)[:, 1:])
    # thin branches: voxels whose distance to the vessel boundary never exceeds thin_radius
    core = EC.distance_transform_edt(vessels, g.h) > p.thin_radius_mm
    thick = (
        F.ndimage.binary_dilation(core, iterations=int(np.ceil(p.thin_radius_mm / g.h)) + 1)
        & vessels
    )
    stamp("vessels")
    stub = FS.coronary_group_cells(m, cgroups)
    ch = np.isin(m["labels"], CHAMBER_LABELS) | stub
    bc, _ = J.boundary_faces(m["cells"][ch])
    chamber = F.voxelize_surface(g, x, bc)
    wl = (m["labels"] == WALL_LABEL) & ~stub
    bw, _ = J.boundary_faces(m["cells"][wl])
    wall = F.voxelize_surface(g, x, bw)
    bf, own = J.boundary_faces(m["cells"])
    rk = {tuple(k): r for k, r in zip(np.sort(cons["btri"], 1), cons["bref"], strict=True)}
    exterior_refs = tuple(ids["exterior_surface_refs"])
    ext = np.array([rk.get(tuple(k), 0) in exterior_refs for k in np.sort(bf, 1)])
    seeds = F.junction_points(x, m["cells"], m["labels"], bf[ext], own[ext]) if use_seeds else None
    rings = F.load_reflection(reflection_json, m)
    bn = np.zeros(len(x), bool)
    for r in rings:
        bn[r["beyond_nodes"]] = True
    bc_, _ = J.boundary_faces(m["cells"][bn[m["cells"]].any(1)])
    beyond = F.rasterise_triangles(g, x, bc_)
    cut = F.reflection_cut(g, rings, x, p)
    valve_pts = x[np.unique(m["cells"][np.isin(m["labels"], VALVE_LABELS)])]
    res = F.fat_region(
        g, filled, thick, p, chamber, wall, seeds, beyond=beyond, cut=cut, valve_points=valve_pts
    )
    fat, depth = res[0], res[1]
    fat = F.end_ring_exclusion(g, fat, x[np.concatenate(J.vessel_end_rings(m))], excl)
    stamp("fat")
    vox = g.h**3 / 1000
    rep = {
        "params": p.__dict__,
        "grid": g.shape,
        "s": time.time() - t0,
        "tissue_ml": float(tissue.sum() * vox),
        "filled_ml": float(filled.sum() * vox),
        "vessel_ml": float(vessels.sum() * vox),
        "fat_ml": float(fat.sum() * vox),
        "fat_ml_outside_vessels": float((fat & ~vessels).sum() * vox),
        "max_depth_mm": float(depth[fat].max()),
        "end_rings": len(discs),
        "cavity_leak_ml_filled": rep_leak,
        "reflection": str(reflection_json),
        "coronary_groups": list(cgroups),
    }
    if seeds:
        # volume per region: each fat voxel to the first seed region holding it, else coronary term
        left = fat & ~vessels
        for name, r in res[2].items():
            rep[f"region_ml_{name}"] = float((left & r).sum() * vox)
            left &= ~r
        rep["region_ml_coronary_only"] = float(left.sum() * vox)
    np.savez_compressed(
        f"{out_base}-grid.npz", lo=g.lo, h=g.h, filled=filled, fat=fat, vessels=vessels
    )
    with open(f"{out_base}-grid.json", "w") as fh:
        json.dump(rep, fh, indent=1, default=int)
    return rep
