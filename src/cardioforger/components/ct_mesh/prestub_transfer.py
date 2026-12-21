"""Move a fit of the finished case 250 template onto the template's pre-stub connectivity.

The heart build writes ``work/tagged_before_cs_stub.npz`` before the coronary-sinus stub stage,
and the stage (``cs_stub.build_cs_stub``) appends the stub's nodes and edits a few atrial cells
under its junction. A fit of the finished template therefore carries positions for every node of
the pre-stub mesh except the few the stage moved or re-indexed. ``transfer`` gives the pre-stub
mesh the fitted positions: a node whose coordinates are identical in the pre-stub mesh and in
the template takes the fit's position of that template node; any other pre-stub node takes its own
position plus the inverse-distance weighted fitted displacement of its nearest shared nodes.
Nothing is refitted and nothing is moved by quality repair; the report counts each case so a
caller can judge the transfer (inverted cells and the quality floor are checked by
``mesh_checks``)."""

from __future__ import annotations

import numpy as np
from scipy.spatial import cKDTree


def transfer(prestub_nodes, template_nodes, fitted_nodes, *, tol=1e-9, neighbours=8):
    """Positions (same unit as the inputs) of the pre-stub mesh under the fit.

    ``template_nodes`` and ``fitted_nodes`` share the template's connectivity (same row order);
    ``prestub_nodes`` is the pre-stub mesh. Returns (positions, report)."""
    pre = np.asarray(prestub_nodes, float)
    tpl = np.asarray(template_nodes, float)
    fit = np.asarray(fitted_nodes, float)
    if tpl.shape != fit.shape:
        raise ValueError("the fit and the template must have the same nodes")
    dist, owner = cKDTree(tpl).query(pre)
    shared = dist <= tol
    if not shared.any():
        raise ValueError("no pre-stub node is a template node")
    # a template node may answer for one pre-stub node only
    candidates = np.flatnonzero(shared)
    _, first = np.unique(owner[candidates], return_index=True)
    shared = np.zeros(len(pre), bool)
    shared[candidates[first]] = True
    out = pre.copy()
    out[shared] = fit[owner[shared]]
    displacement = out[shared] - pre[shared]
    rest = np.flatnonzero(~shared)
    spread = 0.0
    if len(rest):
        k = min(neighbours, int(shared.sum()))
        d, j = cKDTree(pre[shared]).query(pre[rest], k=k)
        d, j = d.reshape(len(rest), k), j.reshape(len(rest), k)
        w = 1.0 / np.maximum(d, 1e-12)
        w /= w.sum(1, keepdims=True)
        move = np.einsum("ik,ikc->ic", w, displacement[j])
        out[rest] = pre[rest] + move
        spread = float(np.linalg.norm(displacement[j] - move[:, None], axis=2).max())
    return out, dict(
        prestub_nodes=len(pre),
        shared_nodes=int(shared.sum()),
        interpolated_nodes=len(rest),
        interpolated=rest.tolist(),
        max_neighbour_displacement_spread=spread,
    )


def _exact_nodes(parent, subset):
    """Unambiguous parent indices. A nearby point does not establish identity."""
    distance, index = cKDTree(parent).query(subset, k=2)
    ids = index[:, 0]
    if (
        (distance[:, 0] != 0).any()
        or (distance[:, 1] == 0).any()
        or len(np.unique(ids)) != len(ids)
    ):
        raise ValueError("missing or ambiguous parent node in stub transfer")
    return ids


def _row_keys(mesh, kind, node_ids):
    """Unordered mesh simplices with their markers, in parent node numbering."""
    rows = np.sort(node_ids[mesh[kind]], axis=1)
    if kind == "cells":
        rows = np.c_[rows, mesh["labels"]]
    else:
        rows = np.c_[rows, mesh["surface_ids"], mesh["closure_copy"]]
    return np.ascontiguousarray(rows, np.int64).view(f"V{8 * rows.shape[1]}").ravel()


def excised_prestub(pre, template, reference, fitted):
    """Reverse the stub operation on an excised fit, retaining every unrelated row.

    Compare the two full, repaired templates first. Only the complete junction
    difference may be replaced. Cut caps have no counterpart in either template
    and stay in fitted order, including their orientation and closure copies.
    """
    parent = np.arange(len(template["nodes"]))
    pre_ids = _exact_nodes(template["nodes"], pre["nodes"])
    fit_ids = _exact_nodes(template["nodes"], reference["nodes"])
    stub_nodes = np.unique(template["cells"][template["groups"] == "CS"])
    removed = np.setdiff1d(parent, pre_ids)
    if not len(removed) or not np.isin(removed, stub_nodes).all():
        raise ValueError("pre-stub node difference outside the sinus")
    keep = np.isin(fit_ids, pre_ids)
    local = np.full(len(parent), -1, int)
    local[fit_ids[keep]] = np.arange(keep.sum())
    result = {"nodes": fitted["nodes"][keep]}
    report = {
        "prestub_nodes": int(keep.sum()),
        "shared_nodes": int(keep.sum()),
        "interpolated_nodes": 0,
    }
    for kind, attributes in (
        ("cells", ("labels", "groups")),
        ("triangles", ("surface_ids", "closure_copy")),
    ):
        old = _row_keys(template, kind, parent)
        new = _row_keys(pre, kind, pre_ids)
        current = _row_keys(fitted, kind, fit_ids)
        drop = ~np.isin(old, new)
        add = ~np.isin(new, old)
        replace = np.isin(current, old[drop])
        if not np.array_equal(np.sort(current[replace]), np.sort(old[drop])):
            raise ValueError(f"cut intersects the sinus patch ({kind})")
        patch = pre_ids[pre[kind][add]]
        if kind == "cells":
            for cells in (template[kind][drop], patch):
                if not np.isin(cells, stub_nodes).any(1).all():
                    raise ValueError("cell difference outside the sinus junction")
            if not np.array_equal(replace & (fitted["groups"] == "CS"), fitted["groups"] == "CS"):
                raise ValueError("unmapped sinus cells")
        elif not (
            np.isin(template["surface_ids"][drop], (132, 187)).all()
            and np.isin(pre["surface_ids"][add], (132, 160, 187, 2401)).all()
        ):
            raise ValueError("face difference outside the sinus junction")
        result[kind] = local[np.vstack((fit_ids[fitted[kind][~replace]], patch))]
        if (result[kind] < 0).any():
            raise ValueError(f"missing junction nodes in {kind}")
        for key in attributes:
            result[key] = np.concatenate((fitted[key][~replace], pre[key][add]))
        report[kind] = {"removed": int(drop.sum()), "restored": int(add.sum())}
    ends = local[fit_ids[fitted["vessel_end_nodes"]]]
    if (ends < 0).any():
        raise ValueError("stub excision would remove a vessel end")
    result["vessel_end_nodes"] = ends
    return result, report
