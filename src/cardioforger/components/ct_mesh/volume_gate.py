"""Element-volume gate of a heart mesh (experimental).

Per label: median tet volume and the counts below ``small`` and ``micro`` times that median.
Small tets (below ``small`` x their label median) are clustered by centroid linkage
(``link_mm``). The gate fails on any tet below ``micro`` x its label median, or on a cluster of
more than ``max_cluster`` small tets. Defaults: 1e-2 / 1e-3 / 2 mm / 50. The old reference
heart scores 0 micro-tets and a largest cluster of 3; case 250 v2 has 166 right atrial
micro-tets and clusters of 857, 327 and 275. A thin coronary bore (radius about 0.8 mm) meshed
at its natural size leaves about 20-35 small but well-shaped tets, hence 50.
"""

from __future__ import annotations

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree


def tet_volumes_mm3(mesh):
    p = mesh["nodes"][mesh["cells"]] * 1e3
    return (
        np.abs(
            np.einsum("ij,ij->i", p[:, 1] - p[:, 0], np.cross(p[:, 2] - p[:, 0], p[:, 3] - p[:, 0]))
        )
        / 6
    )


def volume_gate(mesh, small=1e-2, micro=1e-3, link_mm=2.0, max_cluster=50, top=6):
    """Report (dict, JSON-ready) with ``passed``; see the module docstring."""
    v = tet_volumes_mm3(mesh)
    lab = np.asarray(mesh["labels"])
    med = {int(k): float(np.median(v[lab == k])) for k in np.unique(lab)}
    ref = np.array([med[int(k)] for k in lab])
    is_small, is_micro = v < small * ref, v < micro * ref
    per_label = {
        k: dict(
            tets=int((lab == k).sum()),
            median_mm3=m,
            under_small=int((is_small & (lab == k)).sum()),
            under_micro=int((is_micro & (lab == k)).sum()),
        )
        for k, m in med.items()
    }
    idx = np.flatnonzero(is_small)
    clusters = []
    if len(idx):
        cen = (mesh["nodes"][mesh["cells"][idx]] * 1e3).mean(1)
        pairs = cKDTree(cen).query_pairs(link_mm, output_type="ndarray").reshape(-1, 2)
        g = coo_matrix((np.ones(len(pairs)), (pairs[:, 0], pairs[:, 1])), shape=(len(idx),) * 2)
        _, comp = connected_components(g, directed=False)
        sizes = np.bincount(comp)
        for k in np.argsort(sizes)[::-1][:top]:
            sel = comp == k
            u, n = np.unique(lab[idx[sel]], return_counts=True)
            clusters.append(
                dict(
                    tets=int(sizes[k]),
                    centre_mm=cen[sel].mean(0).round(1).tolist(),
                    labels={int(a): int(b) for a, b in zip(u, n, strict=True)},
                    min_volume_mm3=float(v[idx[sel]].min()),
                )
            )
    largest = clusters[0]["tets"] if clusters else 0
    fails = []
    if is_micro.any():
        fails.append(f"{int(is_micro.sum())} tets below {micro:g} x their label median volume")
    if largest > max_cluster:
        fails.append(f"cluster of {largest} tets below {small:g} x median (limit {max_cluster})")
    return dict(
        thresholds=dict(small=small, micro=micro, link_mm=link_mm, max_cluster=max_cluster),
        tets=len(v),
        median_mm3=float(np.median(v)),
        per_label=per_label,
        under_small=int(is_small.sum()),
        under_micro=int(is_micro.sum()),
        largest_clusters=clusters,
        failures=fails,
        passed=not fails,
    )


def repair_clusters(
    mesh, workdir, remesh, small=1e-2, micro=1e-3, link_mm=2.0, max_cluster=50,
    radius_mm=3.0, shell_mm=(3.0, 8.0), hausd_mm=0.1, fixed_refs=(2401,),
):  # fmt: skip
    """Local re-mesh of every gate-failing cluster (more than ``max_cluster`` small tets, or any
    micro-tet): the tissue within ``radius_mm`` of the cluster is re-meshed by MMG at the local
    target (median tet edge in ``shell_mm`` around it). Boundary faces near the cluster keep
    their surface ids within ``hausd_mm``; faces of ``fixed_refs`` (the polygonal bore walls)
    and all required entities stay exactly. Returns (mesh, report)."""
    from dataclasses import replace

    from . import joint_remesh as J

    v = tet_volumes_mm3(mesh)
    lab = np.asarray(mesh["labels"])
    med = {int(k): float(np.median(v[lab == k])) for k in np.unique(lab)}
    ref = np.array([med[int(k)] for k in lab])
    idx = np.flatnonzero(v < small * ref)
    if not len(idx):
        return mesh, dict(repaired=[])
    x = mesh["nodes"] * 1e3
    c = mesh["cells"]
    cen_all = x[c].mean(1)
    cen = cen_all[idx]
    pairs = cKDTree(cen).query_pairs(link_mm, output_type="ndarray").reshape(-1, 2)
    g = coo_matrix((np.ones(len(pairs)), (pairs[:, 0], pairs[:, 1])), shape=(len(idx),) * 2)
    _, comp = connected_components(g, directed=False)
    sizes = np.bincount(comp)
    micro_set = v < micro * ref
    bad = [
        k for k in range(len(sizes)) if sizes[k] > max_cluster or micro_set[idx[comp == k]].any()
    ]
    if not bad:
        return mesh, dict(repaired=[])
    el = np.mean(
        [
            np.linalg.norm(x[c][:, a] - x[c][:, b], axis=1)
            for a in range(4)
            for b in range(a + 1, 4)
        ],
        0,
    )
    cons = J.constraints(mesh)
    free = np.zeros(len(x), bool)
    size = np.full(len(x), np.inf)
    refs = set()
    rep = []
    for k in bad:
        pts = cen[comp == k]
        d = cKDTree(pts).query(cen_all)[0]
        target = float(np.median(el[(d > shell_mm[0]) & (d < shell_mm[1])]))
        z = cKDTree(pts).query(x)[0] < radius_mm
        free |= z
        size[z] = np.minimum(size[z], target)
        near = np.isin(cons["btri"], np.flatnonzero(z)).any(1)
        refs |= set(np.unique(cons["bref"][near]).tolist())
        rep.append(
            dict(tets=int(sizes[k]), centre_mm=pts.mean(0).round(1).tolist(), target_mm=target)
        )
    refs -= set(fixed_refs)
    p = replace(
        remesh, exterior_refs=tuple(sorted(refs)), hausd_mm=hausd_mm, role_surface=None,
        fine_surface_labels=(), coarsen_surface_refs=(), ridge_angle_deg=None,
    )  # fmt: skip
    from pathlib import Path

    Path(workdir).mkdir(parents=True, exist_ok=True)
    out = J._band_pass(mesh, workdir, p, free, "volume-repair", size_override=size)
    return out, dict(
        repaired=rep,
        below_floor=int(J.below_floor(out["nodes"] * 1e3, out["cells"]).sum()),
        tets_before=len(c),
        tets_after=len(out["cells"]),
    )
