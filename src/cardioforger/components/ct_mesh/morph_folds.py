"""Fold repair of a fitted mesh: adjacent cavity-surface triangles whose normals differ by more than
90 degrees (``morph_audit.fold_report``), left at the vein-stub mouths and the appendage root.

The folds are present in the fit output, are multiplied by the quality guard and re-created by its
second pass, because the guard has no surface term. ``repair_folds`` frees the
nodes around every folded pair (rings of the cell graph; the nodes of vessel ends, disks and caps
stay), minimizes a smooth penalty of the folded cosines, the dihedral and mean-ratio margins, the
lumped volumes and the displacement, and keeps a patch only if no incident cell falls below the
floor it started with (or the guard floor), no cell inverts, no node falls below the smallest
lumped volume of the mesh and the folded pairs of the patch do not get worse. It runs as the last
step of ``morph._repair``, after the guard, so that nothing re-creates the folds.
"""

from __future__ import annotations

from collections import defaultdict

import numpy as np

from cardioforger.diagnostics.mesh_quality import repair_measures, signed_tet_volumes

from . import _guard_star
from . import morph_clean as MC
from ._fold_star import FoldStars

CAVITY_SURFACES = (130, 131, 132, 133)


def _measures(x, cells):
    return repair_measures(x[cells])


def _lumped(x, cells, n):
    vol = signed_tet_volumes(x, cells)
    out = np.zeros(n)
    for k in range(4):
        np.add.at(out, cells[:, k], vol / 4.0)
    return out


def _pair_cos(x, tris, pairs):
    return MC.fold_cosines(x, tris, pairs)


def count_folds(nodes_mm, tris, ids, closure, sids=CAVITY_SURFACES):
    """Number of folded pairs (cosine < 0) per surface id and the pairs' cosines."""
    out = {}
    for sid in sids:
        pr = MC.surface_pairs(tris, ids, closure, sids=(sid,))
        cs = MC.fold_cosines(np.asarray(nodes_mm, float), tris, pr)
        out[int(sid)] = int((cs < 0).sum())
    return out


def repair_folds(
    nodes_mm,
    cells,
    tris,
    ids,
    closure,
    ends,
    cos_seed: float = 0.15,
    cos_target: float = 0.35,
    ratio_floor: float = 0.06,
    dihedral_floor: float = 7.0,
    schedule=((1, 1.0), (2, 1.5), (3, 2.0), (4, 2.5)),
    sids=CAVITY_SURFACES,
    move_penalty: float = 0.02,
    log=print,
    *,
    backtrack=False,
):
    """Raise the cosine of folded cavity-surface pairs by local node moves.

    A pair is seeded when its cosine is below ``cos_seed``; the patch optimization drives it to
    ``cos_target``. Each round of ``schedule`` (cell-graph rings, maximal displacement from the
    input in mm) retries the clusters that are still folded. Cells keep ``min(floor, their own
    value)`` of the minimum dihedral and the mean ratio; nodes keep their lumped volume floor.
    For backtracking on cut meshes, aim slightly above the hard lumped volume floor
    and retry rejected moves at shorter lengths only for actual folds.
    A shorter move must also remove at least one fold. Returns (nodes_mm, report)."""
    from scipy.optimize import minimize

    batched = MC._guard_mode == "batched"  # the guard's finite-difference mode, see morph_clean
    x0 = np.array(nodes_mm, float)
    x = x0.copy()
    n = len(x)
    cells = np.asarray(cells, np.int64)
    fixed = MC.repair_fixed_mask(len(x), cells, tris, ends)
    pairs = MC.surface_pairs(tris, ids, closure, sids=sids)
    rep = {"folds_before": 0, "folds_after": 0, "rounds": [], "patches_kept": 0}
    if not len(pairs):
        return x, rep
    cos = _pair_cos(x, tris, pairs)
    rep["folds_before"] = int((cos < 0).sum())
    rep["min_cosine_before"] = float(cos.min())
    if not (cos < cos_seed).any():
        rep["folds_after"] = rep["folds_before"]
        rep["min_cosine_after"] = rep["min_cosine_before"]
        return x, rep

    inc_order = np.argsort(cells.ravel(), kind="stable")
    ptr = np.searchsorted(cells.ravel()[inc_order], np.arange(n + 1))

    def star(v):
        return inc_order[ptr[v] : ptr[v + 1]] // 4

    def nbrs(v):
        return set(cells[star(v)].ravel().tolist()) - {v}

    pair_nodes = np.concatenate([tris[pairs[:, 0]], tris[pairs[:, 1]]], axis=1)  # (P, 6)
    node_pairs = defaultdict(list)
    for k, nn in enumerate(pair_nodes):
        for v in set(nn.tolist()):
            node_pairs[v].append(k)

    vol, q, dmin = _measures(x, cells)
    lump0 = _lumped(x, cells, n)
    used = np.zeros(n, bool)
    used[cells.ravel()] = True
    med = float(np.median(lump0[used]))
    lump_min = float(lump0[used].min())

    for rings, max_move in schedule:
        cos = _pair_cos(x, tris, pairs)
        seeds = set(np.unique(pair_nodes[cos < cos_seed]).tolist())
        if not seeds:
            break
        # clusters of seed nodes joined through shared cells
        groups = MC._clusters(seeds, nbrs)
        n_try = n_ok = 0
        why = {}
        for g in groups.values():
            free = set(g)
            front = set(g)
            for _ in range(rings):
                nxt = set()
                for v in front:
                    nxt |= nbrs(v)
                front = nxt - free
                free |= nxt
            free = np.asarray(sorted(v for v in free if not fixed[v]))
            if not len(free):
                continue
            prs_idx = np.asarray(
                sorted({k for v in free for k in node_pairs.get(int(v), ())}), np.int64
            )
            if not len(prs_idx):
                continue
            prs = pairs[prs_idx]
            cos_old = _pair_cos(x, tris, prs)
            if not (cos_old < cos_seed).any():
                continue
            n_try += 1
            cs = np.unique(np.concatenate([star(v) for v in free]))
            cp = cells[cs]
            q_old, d_old = q[cs], dmin[cs]
            q_floor = np.minimum(q_old, ratio_floor)
            d_floor = np.minimum(d_old, dihedral_floor)
            lump_old = _lumped(x, cells[cs], n)  # free nodes have their whole star in cs
            # a node may fall to the smallest lumped volume of the mesh (never below the floor
            # it started with), so the mesh minimum does not drop
            lump_floor_nodes = np.minimum(lump_old[free], max(lump_min, 0.05 * med))
            # Like the dihedral and ratio objectives, attract the proposal to the
            # feasible side. At the hard floor itself the squared penalty has zero
            # slope. Never lower the acceptance floor when backtracking.
            lump_goal = lump_floor_nodes + 0.01 * med if backtrack else lump_floor_nodes
            if backtrack:
                # Immobile neighbors still share changing cells. Account for
                # the rest of their star when checking the mesh minimum.
                touched = np.unique(cp)
                outside = lump0[touched] - lump_old[touched]
            x_ref = x.copy()

            stars = None
            if batched:
                stars = FoldStars(
                    x,
                    cp,
                    free,
                    tris,
                    prs,
                    cos_target=cos_target,
                    q_floor=q_floor,
                    d_floor=d_floor,
                    lump_floor_nodes=lump_goal,
                    median=med,
                    reference=x_ref[free],
                    move_penalty=move_penalty,
                )

            def fun(
                flat,
                cp=cp,
                free=free,
                prs=prs,
                q_floor=q_floor,
                d_floor=d_floor,
                lump_goal=lump_goal,
                x_ref=x_ref,
                stars=stars,
            ):
                x[free] = flat.reshape(-1, 3)
                vol_, q_, d_ = _measures(x, cp)
                c_ = _pair_cos(x, tris, prs)
                t_cos = np.maximum(cos_target - c_, 0.0) ** 2
                t_dih = np.maximum(d_floor + 1.0 - d_, 0.0) ** 2
                t_ratio = np.maximum(q_floor + 0.01 - q_, 0.0) ** 2
                t_vol = np.maximum(1e-3 - vol_, 0.0) ** 2
                pen = 100.0 * t_cos.sum()
                pen += 0.1 * t_dih.sum()
                pen += 1e3 * t_ratio.sum()
                pen += 1e6 * t_vol.sum()
                lump = np.zeros(n)
                for k in range(4):
                    np.add.at(lump, cp[:, k], vol_ / 4.0)
                deficit = (np.maximum(lump_goal - lump[free], 0.0) / med) ** 2
                pen += 1e3 * deficit.sum()
                moved = (flat.reshape(-1, 3) - x_ref[free]) ** 2
                pen += move_penalty * moved.sum()
                if stars is not None:
                    stars.cache(
                        flat, (t_cos, t_dih, t_ratio, t_vol), vol_ / 4.0, deficit, moved, pen
                    )
                return pen

            start = x_ref[free].ravel()
            lo = (x0[free] - max_move).ravel()
            hi = (x0[free] + max_move).ravel()
            if batched:
                res = _guard_star.minimise_batched(
                    fun,
                    np.clip(start, lo, hi),
                    lo,
                    hi,
                    stars,
                    eps=2e-3,
                    maxiter=80,
                )
            else:
                res = minimize(
                    fun,
                    np.clip(start, lo, hi),
                    method="L-BFGS-B",
                    bounds=list(zip(lo, hi, strict=True)),
                    options={"maxiter": 80, "eps": 2e-3},
                )
            proposal = res.x.reshape(-1, 3)
            before = int((cos_old < 0).sum())
            fractions = (1.0, 0.75, 0.5, 0.25) if backtrack and before else (1.0,)
            for fraction in fractions:
                x[free] = (
                    proposal if fraction == 1 else x_ref[free] + fraction * (proposal - x_ref[free])
                )
                vol2, q2, d2 = _measures(x, cp)
                cos_new = _pair_cos(x, tris, prs)
                lump_new = _lumped(x, cp, n)
                remaining = int((cos_new < 0).sum())
                checks = {
                    "inverted": not bool((vol2 > 1e-9).all()),
                    "ratio": not bool((q2 >= q_floor - 1e-12).all()),
                    "dihedral": not bool((d2 >= d_floor - 1e-9).all()),
                    "lumped": not bool((lump_new[free] >= lump_floor_nodes - 1e-12).all()),
                    "more_folds": remaining > before,
                    "no_gain": not float(cos_new.min()) > float(cos_old.min()) + 1e-6,
                }
                if backtrack:
                    checks["lumped"] |= bool(np.any(outside + lump_new[touched] < lump_min - 1e-12))
                if fraction == 1:
                    for key, failed in checks.items():
                        why[key] = why.get(key, 0) + int(failed)
                if any(checks.values()) or (fraction < 1 and remaining >= before):
                    continue
                if fraction < 1:
                    rep.setdefault("backtracks", []).append(
                        dict(
                            rings=rings,
                            fraction=fraction,
                            folds_before=before,
                            folds_after=remaining,
                        )
                    )
                q[cs], dmin[cs], vol[cs] = q2, d2, vol2
                if backtrack:
                    lump0[touched] = outside + lump_new[touched]
                n_ok += 1
                break
            else:
                x[free] = x_ref[free]
        cos = _pair_cos(x, tris, pairs)
        rep["rounds"].append(
            {
                "rings": rings,
                "max_move_mm": max_move,
                "clusters": n_try,
                "kept": n_ok,
                "folds": int((cos < 0).sum()),
                "rejected_by": why,
            }
        )
        rep["patches_kept"] += n_ok
        if not (cos < cos_seed).any():
            break
    cos = _pair_cos(x, tris, pairs)
    rep["folds_after"] = int((cos < 0).sum())
    rep["min_cosine_after"] = float(cos.min())
    rep["max_node_move_mm"] = float(np.linalg.norm(x - x0, axis=1).max())
    log(
        f"fold repair: {rep['folds_before']} -> {rep['folds_after']} folded pairs, "
        f"{rep['patches_kept']} patches, max move {rep['max_node_move_mm']:.2f} mm"
    )
    return x, rep
