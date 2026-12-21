"""Vessel groups by rule for an input heart that carries none (preparation stage of the build).

The heart build names its passive vessels by the per-cell ``groups`` array (AO, PA, SVC, IVC,
PV1-4, everything else ``heart``). Case 250's pinned input carries groups from its hand-run
chain; other cohort hearts do not. The rule here:

- a venous stub is the face-connected component of label-40 cells that carries all nodes of
  its cap surface (the vessel table, ``vessel_table``); a cap on atrial tissue gives no group;
- AO is ``aorta_root.aortic_wall_cells`` (label-40 cells nearer lumen 175 than 178) within the
  arterial component (the one carrying the aortic cap 176);
- PA is the remaining label-40 cells of the arterial component (nearer 178 than 175) whose
  centroid lies within ``pa_stub_cap_radii`` times the PA cap radius (largest cap-177 node
  distance from its centroid) of a cap-177 node. Default 1.5 cap radii: a short trunk stub
  scaled by the heart's own pulmonary calibre (case 250's stored PA reaches 1.63 cap radii,
  17.1 mm at radius 10.5 mm; on fused hearts the rule only names cells, nothing is rebuilt).

Inputs that already carry ``groups`` are not touched (``load_original`` never calls this)."""

from dataclasses import dataclass

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

from cardioforger.components.ct_mesh import aorta_root as R
from cardioforger.components.ct_mesh import vessel_table as VT

_FACES = ((0, 1, 2), (0, 1, 3), (0, 2, 3), (1, 2, 3))


@dataclass(frozen=True)
class GroupRule:
    pa_stub_cap_radii: float = 1.5
    label: int = 40


def _components(cells):
    """Face-connected components of ``cells``."""
    n = len(cells)
    f = np.concatenate([np.sort(cells[:, list(k)], 1) for k in _FACES])
    own = np.tile(np.arange(n), 4)
    _, inv = np.unique(f, axis=0, return_inverse=True)
    inv = inv.ravel()
    o = np.argsort(inv, kind="stable")
    p = np.flatnonzero(inv[o][1:] == inv[o][:-1])
    a, b = own[o[p]], own[o[p + 1]]
    adj = coo_matrix((np.ones(len(a)), (a, b)), shape=(n, n))
    return connected_components(adj, directed=False)[1]


def assign_groups(mesh, rule=None, table=None):
    """Per-cell group names by rule, and a report (cells per group, caps without a stub). ``table``
    is the vessel table (default: ``vessel_table.DEFAULT``)."""
    rule = rule or GroupRule()
    table = table or VT.DEFAULT
    aorta = table.single("aorta")
    artery = table.of_kind("pulmonary_artery")
    x = np.asarray(mesh["nodes"], float) * 1e3
    cells = np.asarray(mesh["cells"])
    tri = np.asarray(mesh["triangles"])
    ids = np.asarray(mesh["surface_ids"])
    groups = np.full(len(cells), "heart", dtype="<U8")
    i40 = np.flatnonzero(np.asarray(mesh["labels"]) == rule.label)
    comp = _components(cells[i40])
    rep = {"no_stub": []}

    def carrier(cap):
        cn = np.unique(tri[ids == cap])
        hit = [k for k in np.unique(comp) if len(cn) and np.isin(cn, cells[i40[comp == k]]).all()]
        return hit[0] if hit else None

    for v in table.of_kind("vein"):
        k = carrier(v.cap)
        if k is None:
            rep["no_stub"].append(v.name)
        else:
            groups[i40[comp == k]] = v.name
    art = np.zeros(len(cells), bool)  # the arterial component: carries the aortic cap
    k = carrier(aorta.cap)
    if k is None:
        raise ValueError(f"no label-40 component carries the aortic cap {aorta.cap}")
    art[i40[comp == k]] = True
    ao = R.aortic_wall_cells(mesh)
    groups[ao[art[ao]]] = aorta.name
    r177 = 0.0
    if artery:
        pa_v = artery[0]
        cen = x[cells[i40]].mean(1)
        d178 = cKDTree(x[np.unique(tri[ids == pa_v.lumen])]).query(cen)[0]
        d175 = cKDTree(x[np.unique(tri[ids == aorta.lumen])]).query(cen)[0]
        p177 = x[np.unique(tri[ids == pa_v.cap])]
        r177 = float(np.linalg.norm(p177 - p177.mean(0), axis=1).max()) if len(p177) else 0.0
        d177 = cKDTree(p177).query(cen)[0] if len(p177) else np.full(len(cen), np.inf)
        pa = (d178 < d175) & (d177 <= rule.pa_stub_cap_radii * r177) & art[i40]
        groups[i40[pa]] = pa_v.name
    names, counts = np.unique(groups, return_counts=True)
    rep["cells"] = {str(k): int(v) for k, v in zip(names, counts, strict=True)}
    rep["rule"] = {"pa_stub_cap_radii": rule.pa_stub_cap_radii, "label": rule.label}
    rep["pa_cap_radius_mm"] = round(r177, 2)
    rep["pa_stub_mm"] = round(rule.pa_stub_cap_radii * r177, 2)
    return groups, rep
