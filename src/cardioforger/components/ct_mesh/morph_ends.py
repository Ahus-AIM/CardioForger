"""Post-fit polish of the open ends of a morphed mesh.

The fitted vessel ends (vein, cava, aortic and pulmonary stubs) end in a cap disk whose rim is the
boundary loop of the vessel's lumen surface. After the fit that loop is slightly off its best-fit
plane and unevenly spaced; ``polish_ends`` moves the rim nodes (and the nodes of the next rings,
fading out) into the plane and onto an even ellipse, node by node, each move guarded by the cells
of the node's star (``tetmesh.planarize_cut_rims``): no inverted cell, no fall of the mesh minimum
dihedral angle or mean ratio.
"""

from __future__ import annotations

import numpy as np

from . import tetmesh as T

CAP_NAMES = {
    181: "superior_vena_cava",
    182: "inferior_vena_cava",
    183: "pulmonary_vein",
    184: "pulmonary_vein",
    185: "pulmonary_vein",
    186: "pulmonary_vein",
    176: "aorta",
    177: "pulmonary_artery",
}
LUMEN_IDS = (130, 131, 132, 133, 175, 178)


def end_cuts(nodes_mm, tris, ids):
    """One pseudo cut (best-fit plane of the cap disk) per cap surface: name, center, normal and
    rms radius of the cap nodes."""
    cuts = []
    for sid, name in CAP_NAMES.items():
        rows = tris[ids == sid]
        if not len(rows):
            continue
        pts = nodes_mm[np.unique(rows)]
        c = pts.mean(0)
        _u, _s, vt = np.linalg.svd(pts - c)
        r = float(np.sqrt((((pts - c) @ vt[:2].T) ** 2).sum(1).mean()))
        cuts.append(
            {
                "name": name,
                "cap_id": sid,
                "centre_mm": c.tolist(),
                "normal": vt[2].tolist(),
                "lumen_radius_mm": r,
            }
        )
    return cuts


def polish_ends(tpl, nodes_mm, rings=5, passes=3):
    """Planarise and even out the rim of every end; returns (nodes, record)."""
    ids, tris, closure = tpl.ids, tpl.tris, tpl.closure
    sel = (np.isin(ids, LUMEN_IDS) & ~closure) | (ids == 160)
    s_tris = tris[sel]
    s_cls = np.where(np.isin(ids[sel], LUMEN_IDS), 1, 0)
    cuts = end_cuts(nodes_mm, tris, ids)
    nodes = np.array(nodes_mm, float)
    rec = {"passes": []}
    for mode in ("project", "ellipse"):
        for _ in range(passes):
            nodes, rep = T.planarize_cut_rims(
                nodes, tpl.cells, s_tris, s_cls, cuts, rings=rings, mode=mode
            )
            rep["mode"] = mode
            rec["passes"].append(rep)
    rec["rim_rms_before_after_max_after_mm"] = {
        k: [rec["passes"][0]["rim_rms_before_after_max_after_mm"][k][0], *v[1:]]
        for k, v in rec["passes"][-1]["rim_rms_before_after_max_after_mm"].items()
    }
    return nodes, rec
