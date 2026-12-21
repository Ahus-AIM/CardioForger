"""Report-only gate additions for the epicardial fat: the named ``stub_cap`` check and the coverage
block that states what the cover and wall-above gates actually judged.

    python -m cardioforger.components.ct_mesh.fat_gate_report \\
        --heart HEART.npz --fat FAT.npz --trees TREE_DIR --out OUT.json

TREE_DIR holds ``arterial-graph.npz`` and ``venous-graph.npz`` (points, radius, edges) and,
optionally, the tube surfaces ``arterial.vtp`` / ``venous.vtp`` for the wall-above numbers.
Definitions (lengths in mm, centers with radius >= ``min_radius_mm`` only):

* surface gap = distance of a center to the heart boundary minus its radius; *floating* when the
  gap exceeds the radius;
* *inside* = center strictly inside a heart tet (tolerance ``fat_volume.INSIDE_TOL_MM``); such
  centers are reported on their own and are never counted as covered;
* *judged* (seated) = neither floating nor inside; the cover and wall-above results are given for
  the judged stretches and for all stretches side by side;
* the result of a tree is "not assessable" (never "pass") when the judged share is below its
  minimum.
Limits are config values (``CoverageLimits``); the block is report-only.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict, dataclass

import numpy as np
from scipy.spatial import cKDTree

from . import fat_surface as FS
from . import fat_volume as FV
from . import joint_remesh as J


@dataclass
class CoverageLimits:
    min_radius_mm: float = 0.5
    judged_share_min: float = 0.85  # per tree
    floating_share_max_arterial: float = 0.01
    floating_share_max_venous: float = 0.12
    inside_centres_max: int = 0  # centers strictly inside heart tets (no openings declared)
    cover_seated_min: float = 0.90  # seated centers inside fat
    wall_above_p95_max_mm: float = 0.3  # seated tube vertices above the heart + fat envelope


def stub_cap_check(m, P, FT, groups=("CS",), clearance_mm=None):
    """Fat against a coronary stub's cap. Criteria (pass): 0 fat tets on cap nodes and 0 fat tet
    faces on cap triangles. Reported only: the minimum distance of any fat node to the ring, and
    the fat nodes in the continuation of the lumen beyond the cap plane (best-fit plane of the cap
    ring, normal pointing away from the stub; the continuation is the cylinder of the ring's radius
    in front of it) with their minimum axial distance, and those closer to the plane than
    ``clearance_mm`` (default ``FS.stub_end_clearance``).

    A criterion "no fat nodes in the continuation closer than the clearance" was withdrawn by the
    coordinator ("main"): the fat encloses every vessel (tubes are not carved out of it), so fat in
    the continuing vein's cylinder beyond the ring is the designed state. On the v5 stub heart the
    withdrawn count was 52 nodes (attempt 4 of the seated-tree rebuild, 2.38 mm minimum axial
    distance). The numbers stay in the output as information so this is not read as a relaxed
    gate."""
    cap = FS.coronary_stub_cap_triangles(m, groups)
    ring = FS.coronary_stub_end_nodes(m, groups)
    if not len(cap) or not len(ring):
        return {"present": False}
    x = m["nodes"] * 1e3
    nodes = np.unique(FT)
    ck = {tuple(k) for k in np.sort(cap, 1)}
    faces = np.sort(
        np.concatenate([FT[:, [0, 1, 2]], FT[:, [0, 1, 3]], FT[:, [0, 2, 3]], FT[:, [1, 2, 3]]]), 1
    )
    stub_cells = FS.coronary_group_cells(m, groups)
    if clearance_mm is None:
        b, own = J.boundary_faces(m["cells"])
        clearance_mm = FS.stub_end_clearance(x, b[stub_cells[own]])
    c0 = x[ring].mean(0)
    inner = x[np.setdiff1d(np.unique(m["cells"][stub_cells]), ring)].mean(0)
    normal = np.linalg.svd(x[ring] - c0)[2][2]
    if normal @ (c0 - inner) < 0:
        normal = -normal
    q = P[nodes] - c0
    ax = q @ normal
    lat = np.linalg.norm(q - ax[:, None] * normal, axis=1)
    radius = float(np.linalg.norm(x[ring] - c0, axis=1).max())
    behind = (ax > FV.INSIDE_TOL_MM) & (lat <= radius)
    out = {
        "present": True,
        "cap_ring_nodes": len(ring),
        "cap_triangles": len(cap),
        "clearance_mm": float(clearance_mm),
        "fat_tets_on_cap_nodes": int(np.isin(FT, ring).any(1).sum()),
        "fat_tet_faces_on_cap_triangles": int(sum(tuple(k) in ck for k in faces)),
        "fat_nodes_beyond_cap_plane_in_continuation": int(behind.sum()),
        "fat_nodes_in_continuation_closer_than_clearance": int(
            (behind & (ax < clearance_mm)).sum()
        ),
        "min_axial_distance_fat_node_in_continuation_mm": float(ax[behind].min())
        if behind.any()
        else None,
        "min_distance_fat_node_to_ring_mm": float(cKDTree(x[ring]).query(P[nodes])[0].min()),
    }
    out["pass"] = bool(
        out["fat_tets_on_cap_nodes"] == 0 and out["fat_tet_faces_on_cap_triangles"] == 0
    )
    return out


def _envelope(m, P, FT, void_cells=None):
    import pyvista as pv

    b, _ = J.boundary_faces(np.vstack([m["cells"], FT]))
    if void_cells is not None and len(void_cells):
        vk = {tuple(k) for k in np.sort(J.boundary_faces(void_cells)[0], 1)}
        b = b[[tuple(k) not in vk for k in np.sort(b, 1)]]
    return pv.PolyData(P, np.c_[np.full(len(b), 3), b].ravel()).clean()


def _pct(a, q=95):
    return float(np.percentile(a, q)) if len(a) else None


def tree_coverage(m, P, FT, trees_dir, limits=None, void_cells=None):
    """The coverage block for both trees (see the module docstring)."""
    import pyvista as pv

    lim = limits or CoverageLimits()
    xh = m["nodes"] * 1e3
    hb, _ = J.boundary_faces(m["cells"])
    heart = FV.HeartLocator(xh, m["cells"])
    fat = FV.HeartLocator(P, FT)
    env = None
    block = {"limits": asdict(lim), "report_only": True, "trees": {}}
    for nm in ("arterial", "venous"):
        g = np.load(f"{trees_dir}/{nm}-graph.npz")
        c, r = g["points"], g["radius"]
        big = r >= lim.min_radius_mm
        cb, rb = c[big], r[big]
        gap = FS.triangle_distance(cb, xh, hb) - rb
        inside = heart.inside(cb)
        floating = (gap > rb) & ~inside
        in_fat = fat.inside(cb)
        judged = ~floating & ~inside
        n = max(len(cb), 1)
        t = {
            "centres": len(cb),
            "judged": int(judged.sum()),
            "judged_share": float(judged.sum() / n),
            "floating": int(floating.sum()),
            "floating_share": float(floating.sum() / n),
            "gap_mm_p50_p95_max": [
                _pct(gap, 50),
                _pct(gap, 95),
                float(gap.max()) if len(gap) else None,
            ],
            "inside_heart_tets": int(inside.sum()),
            "inside_share": float(inside.sum() / n),
            "in_fat_all": float(in_fat.sum() / n),
            "in_fat_seated": float(in_fat[judged].mean()) if judged.any() else None,
            "in_tissue_all": float(inside.sum() / n),
            "wall_above_mm_p95_seated": None,
            "wall_above_mm_p95_all": None,
            "tube_vertices_in_heart_tissue_share": None,
        }
        try:
            s = pv.read(f"{trees_dir}/{nm}.vtp").triangulate()
        except (FileNotFoundError, OSError):
            s = None
        if s is not None:
            if env is None:
                env = _envelope(m, P, FT, void_cells)
            X = np.asarray(s.points)
            gi = cKDTree(c).query(X)[1]
            keep = big[gi]
            Xk = X[keep]
            gk = gi[keep]
            sd = np.maximum(
                np.asarray(pv.PolyData(Xk).compute_implicit_distance(env)["implicit_distance"]), 0
            )
            gap_c = FS.triangle_distance(c[gk], xh, hb) - r[gk]
            seated_v = (gap_c <= r[gk]) & ~heart.inside(c[gk])
            t["wall_above_mm_p95_all"] = _pct(sd)
            t["wall_above_mm_p95_seated"] = _pct(sd[seated_v])
            t["tube_vertices_in_heart_tissue_share"] = float(heart.inside(X).mean())
        fl_max = (
            lim.floating_share_max_arterial if nm == "arterial" else lim.floating_share_max_venous
        )
        checks = {
            "judged_share": t["judged_share"] >= lim.judged_share_min,
            "floating_share": t["floating_share"] <= fl_max,
            "inside_heart_tets": t["inside_heart_tets"] <= lim.inside_centres_max,
            "cover_seated": t["in_fat_seated"] is not None
            and t["in_fat_seated"] >= lim.cover_seated_min,
            "wall_above_p95_seated": t["wall_above_mm_p95_seated"] is None
            or t["wall_above_mm_p95_seated"] <= lim.wall_above_p95_max_mm,
        }
        t["checks"] = {k: bool(v) for k, v in checks.items()}
        t["result"] = (
            "not assessable"
            if not checks["judged_share"]
            else ("pass" if all(checks.values()) else "fail")
        )

        def fmt(v):
            return "n/a" if v is None else f"{100 * v:.1f}%"

        t["verdict"] = (
            f"{nm}: JUDGED {fmt(t['judged_share'])} of {t['centres']} centres, floating "
            f"{fmt(t['floating_share'])}, in tissue {t['inside_heart_tets']}; cover seated "
            f"{fmt(t['in_fat_seated'])}, all {fmt(t['in_fat_all'])} "
            f"(in tissue {fmt(t['in_tissue_all'])} reported apart); wall above p95 "
            f"seated/all {t['wall_above_mm_p95_seated']}/{t['wall_above_mm_p95_all']} mm "
            f"-> {t['result']}"
        )
        block["trees"][nm] = t
    results = [t["result"] for t in block["trees"].values()]
    block["result"] = (
        "not assessable"
        if "not assessable" in results
        else ("pass" if all(x == "pass" for x in results) else "fail")
    )
    return block


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--heart", required=True)
    ap.add_argument("--fat", required=True)
    ap.add_argument("--trees", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--limits", default="{}", help="JSON overrides of CoverageLimits")
    ap.add_argument("--groups", default="CS")
    a = ap.parse_args(argv)
    m = dict(np.load(a.heart, allow_pickle=True))
    d = np.load(a.fat)
    P, FT = d["points"], d["fat_cells"]
    void = d["void_cells"] if "void_cells" in d.files else None
    groups = tuple(a.groups.split(",")) if a.groups else ()
    rep = {
        "stub_cap": stub_cap_check(m, P, FT, groups),
        "coverage": tree_coverage(m, P, FT, a.trees, CoverageLimits(**json.loads(a.limits)), void),
    }
    for t in rep["coverage"]["trees"].values():
        print(t["verdict"])
    print("coverage result:", rep["coverage"]["result"], "| stub_cap:", rep["stub_cap"])
    with open(a.out, "w") as fh:
        json.dump(rep, fh, indent=1, default=float)


if __name__ == "__main__":
    main()
