"""Deliver a pipeline heart: OUT_DIR/NAME.npz (no source_node), NAME-node-map.npz (reference ids by identical
coordinates; the remesh renumbers every node, so ids survive only as positions) and NAME.json (hash, status,
parameters, timings, gates, surface regions moved > 0.3 mm against the reference)."""

# ruff: noqa: E731, SIM115
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

from cardioforger.components.ct_mesh import hull_sac as H
from cardioforger.components.ct_mesh import joint_remesh as J


def deliver(run_dir, name, out_dir, ref, status):
    run = Path(run_dir)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    ref = Path(ref)
    m = dict(np.load(run / "work/tagged.npz", allow_pickle=True))
    m.pop("source_node", None)
    m.pop("input_node", None)
    f = out / f"{name}.npz"
    np.savez(f, **m)
    b = np.load(ref, allow_pickle=True)
    xb = b["nodes"] * 1e3
    x = m["nodes"] * 1e3
    d, j = cKDTree(xb).query(x)
    new_to_r2 = np.where(d < 1e-6, j, -1)
    r2_to_new = -np.ones(len(xb), np.int64)
    r2_to_new[new_to_r2[new_to_r2 >= 0]] = np.flatnonzero(new_to_r2 >= 0)
    np.savez(out / f"{name}-node-map.npz", new_to_r2=new_to_r2, r2_to_new=r2_to_new)
    bb, own_b = J.boundary_faces(b["cells"])
    bn, _ = J.boundary_faces(m["cells"])
    tk = {
        tuple(t): s
        for t, s in zip(
            np.sort(b["triangles"], 1).tolist(), b["surface_ids"].tolist(), strict=False
        )
    }
    v = np.unique(bb)
    dist = H.closest_distance(xb[v], x, bn)[0]
    mv = v[dist > 0.3]
    # label each moved r2 node with the surfaces (ids, owner labels) it lies on
    node_sid = {}
    for t, o in zip(bb.tolist(), own_b.tolist(), strict=False):
        s = tk.get(tuple(sorted(t)), 1)
        for k in t:
            node_sid.setdefault(k, set()).add((s, int(b["labels"][o])))
    regions = []
    if len(mv):
        pr = cKDTree(xb[mv]).query_pairs(4.0, output_type="ndarray")
        k, lab = connected_components(
            coo_matrix((np.ones(len(pr)), (pr[:, 0], pr[:, 1])), shape=(len(mv), len(mv))),
            directed=False,
        )
        dm = dist[dist > 0.3]
        for i in range(k):
            s = lab == i
            sur = set().union(*(node_sid.get(int(q), set()) for q in mv[s]))
            regions.append(
                dict(
                    centre_mm=xb[mv[s]].mean(0).round(1).tolist(),
                    radius_mm=round(
                        float(np.linalg.norm(xb[mv[s]] - xb[mv[s]].mean(0), axis=1).max()), 1
                    ),
                    r2_nodes=int(s.sum()),
                    max_move_mm=round(float(dm[s].max()), 2),
                    surfaces=sorted({a for a, _ in sur}),
                    owner_labels=sorted({c for _, c in sur}),
                )
            )
    h = lambda p: hashlib.sha256(open(p, "rb").read()).hexdigest()
    rec = dict(
        file=str(f),
        sha256=h(f),
        status=status,
        params=json.load(open(run / "params.json")) if (run / "params.json").exists() else None,
        base_r2=str(ref),
        base_r2_sha256=h(ref),
        nodes=len(x),
        tets=len(m["cells"]),
        node_map=str(out / f"{name}-node-map.npz"),
        node_map_note="new_to_r2[j] = r2 id at the identical position or -1; r2_to_new inverse",
        r2_nodes_kept_at_identical_position=int((new_to_r2 >= 0).sum()),
        timings=json.load(open(run / "timings.json")),
        gates=json.load(open(run / "gates.json")),
        area=open(run / "work/area.log").read(),
        sac_path_coverage=open(run / "work/sac_cover.log").read(),
        surface_moved_over_0p3mm_vs_r2=sorted(regions, key=lambda r: -r["r2_nodes"]),
    )
    json.dump(rec, open(out / f"{name}.json", "w"), indent=1, default=str)
    print(
        rec["sha256"],
        len(x),
        len(m["cells"]),
        "kept r2 positions",
        rec["r2_nodes_kept_at_identical_position"],
        "moved regions",
        len(regions),
    )

    return rec
