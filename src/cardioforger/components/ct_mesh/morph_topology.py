"""Topological variants of the target against the template: matching and recorded substitutions.

The template has four pulmonary vein mouths (caps 183-186), SVC and IVC stubs (181/182), one
left atrial appendage, an aortic and a pulmonary outlet. For each target the vein/cava cuts of
the wall model (``Target.meta['cuts']``) are matched to the template caps by an optimal
assignment of their centers after the landmark similarity of the fit. Template stubs without a
target cut are *substituted*: they carry no data term and are stiffened so that they move with
the atrium they are attached to (a near-rigid transform). Target cuts without a template stub
cannot be represented and are recorded. Every substitution is listed by name per case.
"""

from __future__ import annotations

import numpy as np
from scipy.optimize import linear_sum_assignment

from . import walls as W
from .morph_target import LPS, Target, mm_to_mesh
from .morph_template import CAPS_LA, Template, triangle_area_normal

MAX_MATCH_MM = (
    25.0  # a cut farther than this from the template stub (after the similarity) is no match
)
RADIUS_RATIO = (0.35, 2.8)  # target / template stub radius admitted for a match
# A caval cut is a candidate for the stub when its center is within this distance of the stub's
# mouth after the similarity: 30 mm for a scan-margin ("border") cut, which would stretch the atrium
# to reach it (case 147: a margin cut 44 mm away, RA p95 0.8 -> 5.7); 45 mm for the cava's own
# named cut, which carries the label-supported length of the vessel. The template's mouth is the
# cut of case 250, whose cava is cut further out than a typical scan's: the named inferior cut lies
# 9.5-29.9 mm inside it in the 20 hearts that matched and 31.3-38.3 mm in the five that did not
# (143, 298, 301, 424, 427, 715 under the old limit of 30 mm).
CAVA_BORDER_GATE_MM = 30.0
CAVA_NAMED_GATE_MM = 45.0
MIN_LAA_ML = 1.0
NATIVE_CUFF_POOL = {
    "aorta": "AO",
    "pulmonary_artery": "PA",
    "pulmonary_vein": "LA",
    "superior_vena_cava": "RA",
    "inferior_vena_cava": "RA",
}


def _blood_name(tgt: Target, centre_mm_grid) -> str:
    """Chamber id name of the blood nearest to a cut center (grid frame, mm)."""
    idx = np.rint(np.asarray(centre_mm_grid) / tgt.h).astype(int)
    shape = np.array(tgt.blood.shape)
    idx = np.clip(idx, 0, shape - 1)
    r = 4
    lo = np.maximum(idx - r, 0)
    hi = np.minimum(idx + r + 1, shape)
    sub = tgt.blood[lo[0] : hi[0], lo[1] : hi[1], lo[2] : hi[2]]
    ids = sub[sub > 0]
    if len(ids) == 0:
        return "none"
    return W.CHAMBER_NAMES[int(np.bincount(ids).argmax())]


def target_cuts(tgt: Target) -> list[dict]:
    """The wall model's cuts as mesh-frame planes with the chamber they belong to."""
    out = []
    native = tgt.meta.get("native_cuff_anchors")
    for k, c in enumerate(tgt.meta["cuts"]):
        centre = np.asarray(c["centre_mm"], float)
        pool = _blood_name(tgt, centre)
        if native is not None and k in native:
            anchor = native[k]
            pool = NATIVE_CUFF_POOL[c["name"]]
            centre_ras = np.asarray(anchor["centre_ras_mm"], float)
            normal = np.asarray(anchor["normal_ras"], float)
            radius = float(np.sqrt(anchor["area_mm2"] / np.pi))
        else:
            centre_ras = centre + tgt.origin
            normal = np.asarray(c["normal"], float)
            radius = float(c.get("lumen_radius_mm", np.nan))
            if native is not None and c["name"].startswith("border"):
                # Preserve stock indices for callers, but leave unnamed border planes
                # unassigned when the run has eight explicit source-native anchors.
                pool = "none"
        out.append(
            {
                "index": k,
                "name": c["name"],
                "pool": pool,
                "centre_mm": mm_to_mesh(centre_ras) * 1e3,
                "normal": normal * LPS,
                "radius_mm": radius,
            }
        )
    return out


def laa_nodes_of_template(tpl: Template, tpl_target: Target, margin_mm: float = 1.5):
    """LA wall nodes of the template inside the appendage label of its own target."""
    vox = tpl_target.mesh_to_voxel(tpl.nodes * 1e-3)
    ij = np.rint(vox).astype(int)
    shape = np.array(tpl_target.canon.shape)
    ok = ((ij >= 0) & (ij < shape)).all(1)
    inside = np.zeros(len(tpl.nodes), bool)
    from . import labels as L

    lab = tpl_target.canon[tuple(np.clip(ij, 0, shape - 1).T)]
    inside[ok] = lab[ok] == int(L.Canon.LAA)
    wall = tpl.node_sets["wall_LA"]
    sel = np.zeros(len(tpl.nodes), bool)
    sel[wall] = inside[wall]
    return np.flatnonzero(sel)


def attach_laa(tpl: Template, tpl_target: Target):
    """Register the appendage as a pseudo stub 'LAA' (wall plus nodes within 3.5 mm)."""
    from scipy.spatial import cKDTree

    wall_nodes = laa_nodes_of_template(tpl, tpl_target)
    if len(wall_nodes) == 0:
        return
    tree = cKDTree(tpl.nodes[wall_nodes])
    d, _ = tree.query(tpl.nodes)
    nodes = np.flatnonzero(d <= 3.5)
    from .morph_template import Stub

    c = tpl.nodes[wall_nodes].mean(0)
    s = Stub("LAA", -1, "LA", c, np.array([0.0, 0, 1]), float(np.cbrt(len(wall_nodes))))
    s.nodes = nodes
    s.cap_nodes = np.zeros(0, int)
    tpl.stubs["LAA"] = s


def match(tpl: Template, tgt: Target, pos: np.ndarray) -> dict:
    """Match template stubs to target cuts. ``pos``: template node positions (mm) after the coarse
    pre-fit (affine and the 24 mm velocity level), in the target's mesh frame."""
    cuts = target_cuts(tgt)
    rec: dict = {"matches": {}, "substitutions": [], "unrepresented_target": [], "notes": []}
    matched_planes: dict = {}
    unmatched: list[str] = []

    def stub_centre(name):
        return pos[tpl.stubs[name].cap_nodes].mean(0)

    def assign(
        names,
        cand,
        label,
        gate_mm=MAX_MATCH_MM,
        ratio_range=None,
        border_penalty_mm=0.0,
        named_gate_mm=None,
    ):
        """Hungarian assignment of template stubs ``names`` to candidate cuts. ``named_gate_mm``:
        the gate of a cut that is not a scan-margin ("border") cut, where it differs from
        ``gate_mm``."""
        if not cand:
            for n in names:
                unmatched.append(n)
                rec["substitutions"].append(
                    f"{n}: no {label} cut in the target; template stub kept (stiff, transformed "
                    "with its chamber)"
                )
            return
        cost = np.array(
            [[np.linalg.norm(stub_centre(n) - c["centre_mm"]) for c in cand] for n in names]
        )
        ratio = np.array([[c["radius_mm"] / tpl.stubs[n].radius for c in cand] for n in names])
        lo, hi = ratio_range or RADIUS_RATIO
        gates = np.array(
            [
                gate_mm
                if named_gate_mm is None or c["name"].startswith("border")
                else named_gate_mm
                for c in cand
            ]
        )
        allowed = (cost <= gates[None, :]) & (ratio >= lo) & (ratio <= hi)
        # a scan-margin cut of a cava is only taken when the named cut is not a candidate that
        # fits the stub: the named cut carries the label-supported length of the vessel
        pen = np.array(
            [[border_penalty_mm * c["name"].startswith("border") for c in cand]] * len(names)
        )
        r, c_ = linear_sum_assignment(
            np.where(allowed, cost + pen + 10.0 * np.abs(np.log(ratio)), 1e4)
        )
        used = set()
        for i, j in zip(r, c_, strict=True):
            n = names[i]
            if not allowed[i, j]:
                continue
            used.add(i)
            cut = cand[j]
            rec["matches"][n] = {
                "cut_index": cut["index"],
                "cut_name": cut["name"],
                "distance_after_similarity_mm": float(cost[i, j]),
                "gate_mm": float(gates[j]),
                "template_radius_mm": tpl.stubs[n].radius,
                "target_radius_mm": cut["radius_mm"],
            }
            matched_planes[n] = (cut["centre_mm"], cut["normal"])
        for i, n in enumerate(names):
            if i not in used:
                unmatched.append(n)
                rec["substitutions"].append(
                    f"{n}: {len(cand)} target {label} cut(s) for {len(names)} template stubs; no "
                    "partner within the gate, template stub kept (stiff, transformed with its "
                    "chamber)"
                )
        matched = {rec["matches"][n]["cut_index"] for n in rec["matches"]}
        for c in cand:
            if c["index"] not in matched:
                rec["unrepresented_target"].append(
                    {
                        "label": label,
                        "cut": c["name"],
                        "radius_mm": c["radius_mm"],
                        "index": c["index"],
                    }
                )

    pv = [
        c
        for c in cuts
        if (c["pool"] == "LA" and c["name"] in ("pulmonary_vein",))
        or (c["pool"] == "LA" and c["name"].startswith("border"))
    ]
    assign(list(CAPS_LA), pv, "pulmonary vein")
    svc = [c for c in cuts if c["name"] == "superior_vena_cava"]
    ivc = [c for c in cuts if c["name"] == "inferior_vena_cava"]
    # border cuts inside the right atrium pool belong to a cava as well (kept as candidates)
    ra_border = [c for c in cuts if c["pool"] == "RA" and c["name"].startswith("border")]
    for c in ra_border:
        (svc if c["centre_mm"][2] * 1.0 >= tpl.centroid["RA"][2] else ivc).append(c)
    cava_ratio = None  # the stub radius gate of the other stubs
    # the cava is identified by its label, but a margin cut much further away than the stub is
    # long would stretch the atrium to reach it (``CAVA_BORDER_GATE_MM``); the named cut has the
    # wider ``CAVA_NAMED_GATE_MM``
    assign(
        ["SVC"],
        svc,
        "superior vena cava",
        gate_mm=CAVA_BORDER_GATE_MM,
        ratio_range=cava_ratio,
        border_penalty_mm=40.0,
        named_gate_mm=CAVA_NAMED_GATE_MM,
    )
    assign(
        ["IVC"],
        ivc,
        "inferior vena cava",
        gate_mm=CAVA_BORDER_GATE_MM,
        ratio_range=cava_ratio,
        border_penalty_mm=40.0,
        named_gate_mm=CAVA_NAMED_GATE_MM,
    )
    # a caval stub the match left on the template (its named cut is beyond the gate or outside the
    # radius ratio) is still sized from that recorded cut by the fit, as a matched stub is
    rec["unmatched_sized"] = {}
    for stub_name, cut_name, label in (
        ("SVC", "superior_vena_cava", "superior vena cava"),
        ("IVC", "inferior_vena_cava", "inferior vena cava"),
    ):
        named = [
            u
            for u in rec["unrepresented_target"]
            if u["label"] == label and u["cut"] == cut_name and np.isfinite(u["radius_mm"])
        ]
        if stub_name in unmatched and named:
            cut = cuts[named[0]["index"]]
            distance = float(np.linalg.norm(stub_centre(stub_name) - cut["centre_mm"]))
            ratio = cut["radius_mm"] / tpl.stubs[stub_name].radius
            if RADIUS_RATIO[0] <= ratio <= RADIUS_RATIO[1]:
                rec["unmatched_sized"][stub_name] = {
                    "cut_index": cut["index"],
                    "cut_name": cut["name"],
                    "target_radius_mm": float(cut["radius_mm"]),
                    "distance_after_similarity_mm": distance,
                    "reason": (
                        f"the named {label} cut is {distance:.1f} mm from the template mouth "
                        f"(gate {CAVA_NAMED_GATE_MM:g} mm) or outside the radius ratio: the stub "
                        "stays on the template position and takes its calibre from the cut"
                    ),
                }
    rec["target_missing_classes"] = list(tgt.meta.get("missing_classes", []))

    # arterial outlets: the cut of the artery nearest to the template outlet
    for art, pool, tname in (("AO", "AO", "aorta"), ("PA", "PA", "pulmonary_artery")):
        cand = [
            c
            for c in cuts
            if (c["name"] == tname or c["name"].startswith("border")) and c["pool"] == pool
        ]
        out_nodes = tpl.node_sets[f"outlet_{art}"]
        tri = tpl.rows({"AO": 176, "PA": 177}[art])
        area, _nrm = triangle_area_normal(tpl.nodes, tri)
        if not cand:
            rec["substitutions"].append(f"{art} outlet: no cut found in the target; free end")
            continue
        cs = pos[out_nodes].mean(0)
        # a margin cut within a few mm of the named arterial cut is the same lumen cut by the
        # scan edge: the named cut wins the tie, so it is not left as an unrepresented opening
        best = min(
            cand,
            key=lambda c: np.linalg.norm(c["centre_mm"] - cs) - (3.0 * (c["name"] == tname)),
        )
        rec["matches"][f"{art}_outlet"] = {
            "cut_index": best["index"],
            "cut_name": best["name"],
            "distance_after_similarity_mm": float(np.linalg.norm(best["centre_mm"] - cs)),
            "template_radius_mm": float(np.sqrt(area.sum() / np.pi)),
            "target_radius_mm": best["radius_mm"],
            "target_cuts_of_artery": len(cand),
        }
        if len(cand) > 1:
            rec["notes"].append(
                f"{art}: {len(cand)} cuts in the target ({[c['name'] for c in cand]}); outlet "
                "fitted to the nearest, the others unrepresented"
            )
        # the cut normal points out of the lumen as the template outlet normal does
        nrm_t = best["normal"]
        matched_planes[art] = (best["centre_mm"], nrm_t / np.linalg.norm(nrm_t))

    # appendage
    laa_ml = float(tgt.meta["canonical_ml"].get("LAA", 0.0))
    rec["target_laa_ml"] = laa_ml
    clip = tgt.meta.get("laa_clip")
    rec["laa_clip"] = clip
    if "LAA" in tpl.stubs and laa_ml < MIN_LAA_ML:
        unmatched.append("LAA")
        rec["substitutions"].append(
            f"LAA: target appendage {laa_ml:.2f} ml (< {MIN_LAA_ML} ml): template appendage kept "
            "(stiff, no data term)"
        )
    if clip is not None:
        rec["notes"].append(
            f"LAA tip clipped on the scan margin: {clip['removed_ml']:.2f} of "
            f"{clip['laa_ml']:.2f} ml ({100 * clip['removed_fraction']:.0f} %); template "
            "appendage fitted to the clipped pool"
        )
    rec["excluded_cylinders"] = [
        {
            "pool": cuts[u["index"]]["pool"],
            "centre_mm": cuts[u["index"]]["centre_mm"],
            "normal": cuts[u["index"]]["normal"],
            "radius_mm": u["radius_mm"],
        }
        for u in rec["unrepresented_target"]
    ]
    rec["unmatched_template_stubs"] = unmatched
    rec["matched_planes"] = matched_planes
    rec["target_vein_mouths_found"] = len(
        tgt.meta.get("walls_report", {}).get("pulmonary_vein_cuts_found", [])
    )
    rec["target_pv_cuts_used"] = len(pv)
    return rec
