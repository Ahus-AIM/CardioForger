"""Vessel adaptation of the template morph: mouths of the four pulmonary-vein stubs (experimental).

The template has four pulmonary-vein stubs (caps 183-186 = PV1..PV4: right inferior, right
superior, left inferior, left superior in the template frame) and the downstream stages accept
exactly four single-disk LA caps (``coarse_flow_geometry._vein_cap_masks`` and ``_rim`` refuse a
partial set or a port with two rims). The wall model lists as many mouths as the patient has
ostial trunks (3-4, plus scan-margin sections). This module decides, per patient and on measured
geometry, how those mouths use the four slots, without any change of mesh topology:

* ``single``  one mouth, one slot; the slot cap is an ellipse of the mouth's lumen section;
* ``merged``  two or more mouths of one side whose edge-to-edge gap is at most ``merge_gap_mm``
  share a slot (the cap is the bounding ellipse of their lumen sections; blood and septum area
  are accounted in the plan);
* ``split``   one wide mouth (a common trunk) on a side with two slots is shared by both slots:
  the section is cut in two by 2-means, each half gets a slot;
* mouths farther than the gap from any group, or thinner than ``min_radius_mm`` and isolated, are
  *unrepresented* and listed (they keep an exclusion cylinder, as before).

``plan_veins`` returns the plan, ``apply_plan`` writes it into the topology record the fit
consumes (``matches``, ``matched_planes``, ``unmatched_template_stubs``, ``unrepresented_target``,
``excluded_cylinders``), ``condition_stubs`` rescales the template's stub tubes (nodes only) to the
planned ellipses before the main fit, so that the stubs start at the patient's calibre, and
``collapse_unmatched`` shrinks the stubs of slots without a mouth. ``prepare`` does all of it for
``morph.run_case(vessel_plan=True)``.
"""

from __future__ import annotations

import itertools
from dataclasses import dataclass, field

import numpy as np
import scipy.ndimage as ndi

from .morph_target import Target
from .morph_template import CAPS_LA, Template
from .morph_topology import target_cuts


@dataclass(frozen=True)
class PlanConfig:
    merge_gap_mm: float = 8.0  # edge-to-edge gap up to which two mouths of a side share a slot
    min_radius_mm: float = 2.5  # an isolated mouth thinner than this is left to the wall
    border_roof_mm: float = 14.0  # margin sections of the LA pool wider than this are the atrium
    split_min_radius_mm: float = 10.0  # a single mouth this wide is split between the two slots
    section_half_mm: float = 1.0  # half thickness of the slab that samples a lumen section
    isotropic: bool = True  # one calibre factor per stub (ellipticity is left to the fit)
    volume_floor: float = 0.5  # a cell keeps this fraction of its volume through the conditioning
    scale_clip: tuple = (0.7, 1.5)  # allowed calibre change of a stub (target / pre-fit cap)
    taper_mm: tuple = (4.0, 12.0)  # stub weight: 1 up to 4 mm behind the cap, 0 at 12 mm
    ellipse_samples: int = 24
    wall_mm: float = 3.5  # tube wall thickness (the lateral weight is 1 up to the outer wall)
    reach_mm: float = 12.0  # distance beyond the outer wall over which the scaling fades out
    cap_margin_mm: float = 3.0  # nodes farther than this beyond the cap plane do not move


# --------------------------------------------------------------------------------------
# geometry helpers
# --------------------------------------------------------------------------------------


def plane_basis(normal: np.ndarray, hint: np.ndarray | None = None):
    n = np.asarray(normal, float)
    n = n / np.linalg.norm(n)
    h = np.array([0.0, 0.0, 1.0]) if hint is None else np.asarray(hint, float)
    u = h - (h @ n) * n
    if np.linalg.norm(u) < 1e-6:
        u = np.cross(n, [1.0, 0.0, 0.0])
    u = u / np.linalg.norm(u)
    return u, np.cross(n, u)


def section_points(tgt: Target, centre_mm, normal, radius_mm, half_mm=1.0):
    """Mesh-frame points (mm) of the lumen section of the LA pool at a cut: voxels of the pool in
    a slab around the cut plane, in the connected piece nearest to the cut center."""
    c = np.asarray(centre_mm, float)
    n = np.asarray(normal, float) / np.linalg.norm(normal)
    pool = tgt.mask("LA")
    reach = 1.5 * radius_mm + 4.0
    v0 = tgt.mesh_to_voxel(c * 1e-3)
    r_vox = int(np.ceil(reach / tgt.h))
    lo = np.maximum(np.floor(v0).astype(int) - r_vox, 0)
    hi = np.minimum(np.floor(v0).astype(int) + r_vox + 1, pool.shape)
    sub = pool[lo[0] : hi[0], lo[1] : hi[1], lo[2] : hi[2]]
    ii = np.argwhere(sub) + lo
    if len(ii) == 0:
        return np.zeros((0, 3))
    pm = tgt.voxel_to_mesh(ii) * 1e3
    rel = pm - c
    ax = rel @ n
    lat = np.linalg.norm(rel - ax[:, None] * n, axis=1)
    keep = (np.abs(ax) <= half_mm) & (lat <= 1.5 * radius_mm + 1.0)
    ii, pm = ii[keep], pm[keep]
    if len(ii) == 0:
        return np.zeros((0, 3))
    box = np.zeros(tuple(hi - lo), bool)
    box[tuple((ii - lo).T)] = True
    lab, _k = ndi.label(box, structure=np.ones((3, 3, 3)))
    ids = lab[tuple((ii - lo).T)]
    near = ids[np.argmin(np.linalg.norm(pm - c, axis=1))]
    return pm[ids == near]


def extent_ellipse(points: np.ndarray, normal, hint=None):
    """Bounding ellipse of points projected onto the plane of ``normal``: center, semi-axes
    (a >= b), in-plane axes (u, v). Axes are the principal directions; semi-axes the largest
    projection on each, so the ellipse reaches the extent of the section along both."""
    n = np.asarray(normal, float) / np.linalg.norm(normal)
    p = np.asarray(points, float)
    mu = p.mean(0)
    q = p - mu
    q = q - np.outer(q @ n, n)
    u0, v0 = plane_basis(n, hint)
    xy = np.stack([q @ u0, q @ v0], 1)
    if len(xy) < 3:
        return mu, 0.0, 0.0, u0, v0
    _w, vec = np.linalg.eigh(np.cov(xy.T))
    ax = vec[:, 1]
    u = ax[0] * u0 + ax[1] * v0
    u = u / np.linalg.norm(u)
    v = np.cross(n, u)
    pu, pv = q @ u, q @ v
    # the extremes are not symmetric: move the center to the middle of the extent
    cu, cv = 0.5 * (pu.max() + pu.min()), 0.5 * (pv.max() + pv.min())
    a, b = 0.5 * (pu.max() - pu.min()), 0.5 * (pv.max() - pv.min())
    return mu + cu * u + cv * v, float(a), float(b), u, v


def disc_points(centre, normal, radius, count=24):
    n = np.asarray(normal, float) / np.linalg.norm(normal)
    u, v = plane_basis(n)
    th = np.linspace(0, 2 * np.pi, count, endpoint=False)
    ring = np.asarray(centre, float) + radius * (np.cos(th)[:, None] * u + np.sin(th)[:, None] * v)
    return np.vstack([ring, np.asarray(centre, float)[None]])


def ellipse_cover_fraction(points_union: np.ndarray, centre, u, v, a, b) -> float:
    """Fraction of sample points of the target lumen inside an ellipse."""
    if len(points_union) == 0 or a <= 0 or b <= 0:
        return float("nan")
    rel = points_union - centre
    return float((((rel @ u) / a) ** 2 + ((rel @ v) / b) ** 2 <= 1.05).mean())


# --------------------------------------------------------------------------------------
# the plan
# --------------------------------------------------------------------------------------


@dataclass
class Mouth:
    index: int
    name: str
    centre: np.ndarray
    normal: np.ndarray
    radius: float  # equivalent radius (mm)
    kind: str  # 'vein' | 'margin_duplicate' | 'roof' | 'margin_vein'
    points: np.ndarray = field(default_factory=lambda: np.zeros((0, 3)))

    @property
    def area(self):
        return float(np.pi * self.radius**2)


def _eq_radius(meta_cut: dict, fallback: float) -> float:
    return float(meta_cut.get("equivalent_radius_mm", meta_cut.get("lumen_radius_mm", fallback)))


def list_mouths(tgt: Target, cfg: PlanConfig) -> tuple[list[Mouth], list[Mouth], dict]:
    """Mouths to place in slots and the margin sections that are not mouths."""
    cuts = target_cuts(tgt)
    meta = tgt.meta["cuts"]
    native = tgt.meta.get("native_cuff_anchors", {})
    named: list[Mouth] = []
    dup = 0
    for c in cuts:
        if c["pool"] == "LA" and c["name"] == "pulmonary_vein":
            m = Mouth(
                c["index"],
                c["name"],
                c["centre_mm"],
                c["normal"] / np.linalg.norm(c["normal"]),
                c["radius_mm"]
                if c["index"] in native
                else _eq_radius(meta[c["index"]], c["radius_mm"]),
                "vein",
            )
            if any(np.linalg.norm(m.centre - o.centre) < 2.0 for o in named):
                dup += 1
                continue
            named.append(m)
    mouths = list(named)
    others: list[Mouth] = []
    for c in cuts:
        if c["pool"] == "LA" and c["name"].startswith("border"):
            m = Mouth(
                c["index"],
                c["name"],
                c["centre_mm"],
                c["normal"] / np.linalg.norm(c["normal"]),
                _eq_radius(meta[c["index"]], c["radius_mm"]),
                "margin",
            )
            if any(np.linalg.norm(m.centre - n.centre) < m.radius + n.radius for n in named):
                m.kind = "margin_duplicate"
                others.append(m)
            elif m.radius > cfg.border_roof_mm:
                m.kind = "roof"
                others.append(m)
            else:
                m.kind = "margin_vein"
                mouths.append(m)
    for m in mouths:
        m.points = section_points(tgt, m.centre, m.normal, m.radius, cfg.section_half_mm)
    return mouths, others, {"duplicate_named_cuts": dup}


def _group_geometry(members: list[Mouth], cfg: PlanConfig):
    """Cap ellipse of a group of mouths: plane normal (area-weighted), center, semi-axes, axes,
    the sampled target lumen (section voxels or disc samples) and the area bookkeeping."""
    ref = members[0].normal
    n = sum(m.normal * np.sign(m.normal @ ref) * m.area for m in members)
    n = n / np.linalg.norm(n)
    pts = []
    for m in members:
        if len(m.points) >= 12:
            pts.append(m.points)
        else:
            pts.append(disc_points(m.centre, m.normal, m.radius, cfg.ellipse_samples))
    pts = np.vstack(pts)
    c, a, b, u, v = extent_ellipse(pts, n)
    return {
        "normal": n,
        "centre": c,
        "a": a,
        "b": b,
        "u": u,
        "v": v,
        "points": pts,
        "sum_area_mm2": float(sum(m.area for m in members)),
        "cover": ellipse_cover_fraction(pts, c, u, v, a, b),
    }


def _slot_table(tpl: Template, pos: np.ndarray):
    la = pos[tpl.node_sets["wall_LA"]].mean(0)
    slots = {}
    for name in CAPS_LA:
        if name not in tpl.stubs:
            continue
        cen = pos[tpl.stubs[name].cap_nodes].mean(0)
        slots[name] = {"centre": cen, "side": "L" if cen[0] > la[0] else "R"}
    return la, slots


def _partitions(k: int, s: int):
    """Contiguous partitions of k ordered items into s non-empty groups."""
    for cut in itertools.combinations(range(1, k), s - 1):
        edges = (0, *cut, k)
        yield [list(range(edges[i], edges[i + 1])) for i in range(s)]


def plan_veins(tpl: Template, tgt: Target, pos: np.ndarray, cfg: PlanConfig | None = None) -> dict:
    cfg = cfg or PlanConfig()
    mouths, others, info = list_mouths(tgt, cfg)
    _la, slots = _slot_table(tpl, pos)
    la_t = tgt.centroid_m("LA") * 1e3
    plan = {
        "slots": {},
        "unrepresented": [],
        "margin_not_mouth": [
            {"cut_index": m.index, "kind": m.kind, "radius_mm": m.radius} for m in others
        ],
        "config": cfg.__dict__.copy(),
        **info,
    }
    for side in ("R", "L"):
        names = sorted(
            [n for n, s in slots.items() if s["side"] == side],
            key=lambda n: -slots[n]["centre"][2],
        )
        side_m = sorted(
            [m for m in mouths if (m.centre[0] > la_t[0]) == (side == "L")],
            key=lambda m: -m.centre[2],
        )
        if not names:
            plan["unrepresented"] += [_unrep(m, "no template slot on this side") for m in side_m]
            continue
        # isolated thin mouths are left to the wall
        thin = [m for m in side_m if m.radius < cfg.min_radius_mm]
        keep = []
        for m in side_m:
            if m in thin and all(
                np.linalg.norm(m.centre - o.centre) - m.radius - o.radius > cfg.merge_gap_mm
                for o in side_m
                if o is not m
            ):
                plan["unrepresented"].append(
                    _unrep(m, f"isolated, radius below {cfg.min_radius_mm} mm")
                )
            else:
                keep.append(m)
        side_m = keep
        k, s = len(side_m), len(names)
        if k == 0:
            continue
        if k < s:
            groups = [[m] for m in side_m]
            use = names[:k] if k < s else names
            if (
                k == 1
                and side_m[0].radius >= cfg.split_min_radius_mm
                and len(side_m[0].points) > 40
            ):
                _split(plan, side_m[0], names, slots, cfg)
            else:
                # the slots nearest to the mouth keep it; the others are substituted
                best = (
                    min(names, key=lambda n: np.linalg.norm(slots[n]["centre"] - side_m[0].centre))
                    if k == 1
                    else None
                )
                use = [best] if best else names[:k]
                for nme, g in zip(use, groups, strict=False):
                    _place(plan, nme, g, cfg, "single")
            continue
        best_cost, best_part = np.inf, None
        for part in _partitions(k, s):
            cost = 0.0
            for nme, idxs in zip(names, part, strict=True):
                g = [side_m[i] for i in idxs]
                wc = sum(m.centre * m.area for m in g) / sum(m.area for m in g)
                cost += np.sum((wc - slots[nme]["centre"]) ** 2)
                cost += sum(m.area * np.sum((m.centre - wc) ** 2) for m in g) / sum(
                    m.area for m in g
                )
            if cost < best_cost:
                best_cost, best_part = cost, part
        for nme, idxs in zip(names, best_part, strict=True):
            g = [side_m[i] for i in idxs]
            lead = max(g, key=lambda m: m.area)
            ok = [lead]
            for m in g:
                if m is lead:
                    continue
                gap = np.linalg.norm(m.centre - lead.centre) - m.radius - lead.radius
                if gap <= cfg.merge_gap_mm:
                    ok.append(m)
                else:
                    plan["unrepresented"].append(
                        _unrep(
                            m,
                            f"gap {gap:.1f} mm to the mouth of {nme} exceeds {cfg.merge_gap_mm} mm",
                        )
                    )
            _place(plan, nme, ok, cfg, "single" if len(ok) == 1 else "merged")
    plan["unmatched_slots"] = [n for n in slots if n not in plan["slots"]]
    plan["represented_cut_indices"] = sorted(
        {i for s in plan["slots"].values() for i in s["members"]}
    )
    return plan


def _unrep(m: Mouth, why: str) -> dict:
    return {
        "cut_index": m.index,
        "radius_mm": m.radius,
        "area_mm2": m.area,
        "centre_mm": [float(x) for x in m.centre],
        "normal": [float(x) for x in m.normal],
        "why": why,
    }


def _place(plan, name, members: list[Mouth], cfg, kind):
    g = _group_geometry(members, cfg)
    a_sec, b_sec = g["a"], g["b"]
    if kind == "single":  # the calibre is the wall model's own equivalent radius of the mouth
        g["a"] = g["b"] = members[0].radius
    plan["slots"][name] = {
        "section_semi_axes_mm": [a_sec, b_sec],
        "kind": kind,
        "members": [m.index for m in members],
        "member_radii_mm": [m.radius for m in members],
        "centre_mm": g["centre"],
        "normal": g["normal"],
        "a_mm": g["a"],
        "b_mm": g["b"],
        "u": g["u"],
        "equivalent_radius_mm": float(np.sqrt(max(g["a"] * g["b"], 1e-9))),
        "sum_member_area_mm2": g["sum_area_mm2"],
        "ellipse_area_mm2": float(np.pi * g["a"] * g["b"]),
        "ellipse_cover_of_lumen": g["cover"],
    }


def _split(plan, mouth: Mouth, names: list[str], slots: dict, cfg):
    """One wide mouth shared by two slots: two ellipses of half the area each, side by side along
    the in-plane direction closest to vertical (the slots differ in height), centered at +-r/2."""
    n = mouth.normal
    u, v = plane_basis(n, np.array([0.0, 0.0, 1.0]))
    r = mouth.radius
    names = sorted(names, key=lambda nm: -slots[nm]["centre"][2])
    for nme, sgn in zip(names, (1.0, -1.0), strict=True):
        c = mouth.centre + sgn * 0.5 * r * u
        a, b = 0.5 * r, r
        pts = mouth.points
        cover = (
            ellipse_cover_fraction(
                pts[np.linalg.norm(pts - mouth.centre, axis=1) <= 1.2 * r] if len(pts) else pts,
                c,
                u,
                v,
                a,
                b,
            )
            if len(pts)
            else float("nan")
        )
        plan["slots"][nme] = {
            "kind": "split",
            "members": [mouth.index],
            "member_radii_mm": [mouth.radius],
            "centre_mm": c,
            "normal": n,
            "a_mm": a,
            "b_mm": b,
            "u": u,
            "equivalent_radius_mm": float(np.sqrt(a * b)),
            "sum_member_area_mm2": mouth.area / 2.0,
            "ellipse_area_mm2": float(np.pi * a * b),
            "ellipse_cover_of_lumen": cover,
        }


# --------------------------------------------------------------------------------------
# topology record and stub conditioning
# --------------------------------------------------------------------------------------


def apply_plan(topo: dict, plan: dict, tgt: Target, tpl: Template) -> dict:
    """Write the vein plan into a ``morph_topology.match`` record (a new record is returned)."""
    topo = dict(topo)
    matches = {k: v for k, v in topo["matches"].items() if not k.startswith("PV")}
    planes = {k: v for k, v in topo["matched_planes"].items() if not k.startswith("PV")}
    unmatched = [n for n in topo["unmatched_template_stubs"] if not n.startswith("PV")]
    subs = [s for s in topo["substitutions"] if not s.startswith("PV")]
    unrep = [u for u in topo["unrepresented_target"] if u["label"] != "pulmonary vein"]
    cuts = target_cuts(tgt)
    for name, s in plan["slots"].items():
        matches[name] = {
            "cut_index": s["members"][0],
            "cut_name": "pulmonary_vein",
            "distance_after_similarity_mm": 0.0,
            "template_radius_mm": tpl.stubs[name].radius,
            "target_radius_mm": s["equivalent_radius_mm"],
            "plan": s["kind"],
            "merged_cut_indices": s["members"],
        }
        for j, idx in enumerate(s["members"][1:], start=1):
            matches[f"{name}~{j}"] = {  # extra members count as represented (audit)
                "cut_index": idx,
                "cut_name": "pulmonary_vein",
                "distance_after_similarity_mm": 0.0,
                "template_radius_mm": tpl.stubs[name].radius,
                "target_radius_mm": s["member_radii_mm"][j],
                "plan": "member_of_" + name,
            }
        planes[name] = (np.asarray(s["centre_mm"], float), np.asarray(s["normal"], float))
    for name in plan["unmatched_slots"]:
        unmatched.append(name)
        subs.append(f"{name}: no mouth planned; template stub kept (stiff, moves with its chamber)")
    unrep.extend(
        {
            "label": "pulmonary vein",
            "cut": cuts[u["cut_index"]]["name"],
            "radius_mm": u["radius_mm"],
            "index": u["cut_index"],
        }
        for u in plan["unrepresented"]
    )
    # exclusion cylinders: unrepresented mouths, margin sections that are not mouths
    excl = [e for e in topo.get("excluded_cylinders", []) if e.get("pool") != "LA"]
    for u in plan["unrepresented"] + plan["margin_not_mouth"]:
        c = cuts[u["cut_index"]]
        excl.append(
            {
                "pool": "LA",
                "centre_mm": c["centre_mm"],
                "normal": c["normal"],
                "radius_mm": u["radius_mm"],
            }
        )
    topo.update(
        matches=matches,
        matched_planes=planes,
        unmatched_template_stubs=unmatched,
        substitutions=subs,
        unrepresented_target=unrep,
        excluded_cylinders=excl,
    )
    topo["vein_plan"] = {
        k: (
            {kk: (vv.tolist() if isinstance(vv, np.ndarray) else vv) for kk, vv in v.items()}
            if k == "slots"
            else v
        )
        for k, v in plan.items()
        if k != "slots"
    }
    topo["vein_plan"]["slots"] = {
        n: {kk: (vv.tolist() if isinstance(vv, np.ndarray) else vv) for kk, vv in s.items()}
        for n, s in plan["slots"].items()
    }
    topo["target_pv_cuts_used"] = len(plan["represented_cut_indices"]) + len(plan["unrepresented"])
    return topo


def _tet_volumes(x, cells):
    q = x[cells]
    return np.einsum("ij,ij->i", np.cross(q[:, 1] - q[:, 0], q[:, 2] - q[:, 0]), q[:, 3] - q[:, 0])


def _backtrack(tpl: Template, x_orig: np.ndarray, floor: float) -> int:
    """Scale the displacement of the nodes of cells that fall below ``floor`` of their original
    volume (or invert) back by halves until none does; returns the number of nodes reduced."""
    disp = tpl.nodes - x_orig
    moved = np.flatnonzero(np.abs(disp).max(1) > 0)
    cells = tpl.cells
    sel = np.isin(cells, moved).any(1)
    c = cells[sel]
    v0 = _tet_volumes(x_orig, c)
    scale = np.ones(len(x_orig))
    for it in range(60):
        v1 = _tet_volumes(x_orig + scale[:, None] * disp, c)
        bad = v1 * np.sign(v0) <= floor * np.abs(v0)
        if not bad.any():
            break
        nodes = np.unique(c[bad])
        if it < 12:
            scale[nodes] *= 0.5
        else:  # neighbors that keep a larger share keep re-inverting them: hold the nodes still
            scale[nodes] = 0.0
    tpl.nodes = x_orig + scale[:, None] * disp
    return int((scale < 1.0).sum())


def cap_extent(pos_nodes: np.ndarray, centre, u, v):
    """Half extents of a set of cap nodes along two in-plane axes."""
    rel = pos_nodes - centre
    return float(np.abs(rel @ u).max()), float(np.abs(rel @ v).max())


def _scale_stub(tpl: Template, st, cap, ut, vt, fu: float, fv: float, cfg: PlanConfig) -> None:
    """Scale the tube of stub ``st`` in place by (fu, fv) along the template-frame axes (ut, vt)."""
    n_t = st.normal / np.linalg.norm(st.normal)
    # every node of the template within the tube's reach moves (the stub node set ends
    # abruptly in the atrial wall): lateral weight 1 up to the outer wall, 0 at 12 mm further
    rel_all = tpl.nodes - st.centre
    ax = rel_all @ n_t
    p, q = rel_all @ ut, rel_all @ vt
    cap_rel = tpl.nodes[cap] - st.centre
    ru, rv = float(np.abs(cap_rel @ ut).max()), float(np.abs(cap_rel @ vt).max())
    t0, t1 = cfg.taper_mm
    w = np.clip((ax + t1) / (t1 - t0), 0.0, 1.0)
    w = w * w * (3 - 2 * w)
    rho = np.hypot(p, q)
    r_out = 0.5 * (ru + rv) + cfg.wall_mm
    wl = np.clip((r_out + cfg.reach_mm - rho) / cfg.reach_mm, 0.0, 1.0)
    wl = wl * wl * (3 - 2 * wl)
    wc = np.clip((cfg.cap_margin_mm + 4.0 - ax) / 4.0, 0.0, 1.0)
    w = w * wl * wc * wc * (3 - 2 * wc)
    dp = (fu - 1.0) * np.clip(p, -ru, ru) * w
    dq = (fv - 1.0) * np.clip(q, -rv, rv) * w
    tpl.nodes = tpl.nodes + dp[:, None] * ut + dq[:, None] * vt


def condition_stubs(
    tpl: Template, pos: np.ndarray, plan: dict, cfg: PlanConfig | None = None
) -> dict:
    """Rescale the matched stub tubes of ``tpl`` (nodes only, in place) to the planned ellipses.

    ``pos``: template node positions after the coarse pre-fit (mesh frame, mm). Per slot the cap's
    half extents along the planned axes (u, v) are measured on ``pos``; the stub's nodes are
    scaled in the template frame about the stub axis along the template images of u and v, with
    the map ``p -> p + (f - 1) clip(p, -r, r)`` (lumen nodes scale, wall nodes shift: the wall
    thickness is kept) and an axial weight (1 near the cap, 0 at the junction with the atrium).
    Returns the factors applied per slot."""
    cfg = cfg or PlanConfig()
    done = {}
    x_orig = tpl.nodes.copy()
    for name, s in plan["slots"].items():
        st = tpl.stubs[name]
        cap = st.cap_nodes
        u, v = np.asarray(s["u"], float), np.cross(s["normal"], s["u"])
        centre = pos[cap].mean(0)
        eu, ev = cap_extent(pos[cap], centre, u, v)
        if cfg.isotropic:  # the equivalent radius of the planned ellipse, one factor
            f_iso = float(np.sqrt(s["a_mm"] * s["b_mm"] / max(eu * ev, 1e-9)))
            fu = fv = float(np.clip(f_iso, *cfg.scale_clip))
        else:
            fu = float(np.clip(s["a_mm"] / max(eu, 1e-6), *cfg.scale_clip))
            fv = float(np.clip(s["b_mm"] / max(ev, 1e-6), *cfg.scale_clip))
        # template-frame directions of u and v: local linear map pre-fit <- template (stub nodes)
        x = tpl.nodes[st.nodes]
        y = pos[st.nodes]
        xm, ym = x.mean(0), y.mean(0)
        m, *_ = np.linalg.lstsq(x - xm, y - ym, rcond=None)  # y ~ x @ m
        minv = np.linalg.inv(m)
        n_t = st.normal / np.linalg.norm(st.normal)
        ut = u @ minv
        ut = ut - (ut @ n_t) * n_t
        ut = ut / max(np.linalg.norm(ut), 1e-9)
        vt = np.cross(n_t, ut)
        _scale_stub(tpl, st, cap, ut, vt, fu, fv, cfg)
        done[name] = {
            "factor_u": fu,
            "factor_v": fv,
            "prefit_extent_mm": [eu, ev],
            "planned_mm": [s["a_mm"], s["b_mm"]],
        }
    done["_backtracked_nodes"] = _backtrack(tpl, x_orig, cfg.volume_floor)
    return done


def collapse_unmatched(tpl: Template, plan: dict, factor: float, cfg: PlanConfig | None = None):
    """Shrink the stub tubes of slots without a planned mouth (a patient with fewer than four
    pulmonary-vein mouths) by ``factor`` about their axis, so that they do not remain full-size
    blind pockets. The downstream stages need all four caps, so the stub stays as a small cap on
    the atrial wall. Returns {name: {"factor", "pocket_ml_before", "pocket_ml_after"}} with the
    lumen volume estimated as a cylinder of the template radius and the stub length."""
    cfg = cfg or PlanConfig()
    x_orig = tpl.nodes.copy()
    out = {}
    for name in plan["unmatched_slots"]:
        st = tpl.stubs[name]
        n_t = st.normal / np.linalg.norm(st.normal)
        ut = np.cross(n_t, [0.0, 0.0, 1.0])
        if np.linalg.norm(ut) < 1e-6:
            ut = np.cross(n_t, [1.0, 0.0, 0.0])
        ut = ut / np.linalg.norm(ut)
        vt = np.cross(n_t, ut)
        length = float(np.ptp((tpl.nodes[st.nodes] - st.centre) @ n_t))
        before = np.pi * st.radius**2 * length * 1e-3
        _scale_stub(tpl, st, st.cap_nodes, ut, vt, factor, factor, cfg)
        out[name] = {
            "factor": factor,
            "pocket_ml_before": float(before),
            "pocket_ml_after": float(before * factor**2),
        }
    if out:
        out["_backtracked_nodes"] = _backtrack(tpl, x_orig, cfg.volume_floor)
    return out


def prepare_lite(
    tpl: Template,
    tgt: Target,
    pos: np.ndarray,
    topo: dict,
    cfg: PlanConfig | None = None,
    collapse: float = 0.5,
) -> tuple[dict, dict]:
    """Vein plan without any geometric conditioning of the template before the fit.

    The plan decides which mouth uses which of the four slots (single, merged, split) and writes
    it into the topology record; the fit then sizes the stubs itself: ``stub_calibre_mm`` gives
    the planned lumen radius of every placed slot (a calibre term on the cap nodes), the stubs of
    slots without a mouth are *compliant* (``compliant_unmatched``: not stiffened, no data term)
    and shrink by ``collapse`` through the same term. No template node is moved here, so the fit
    starts from the template's own quality."""
    cfg = cfg or PlanConfig()
    plan = plan_veins(tpl, tgt, pos, cfg)
    topo = apply_plan(topo, plan, tgt, tpl)
    topo["stub_calibre_mm"] = {
        n: float(s["equivalent_radius_mm"]) for n, s in plan["slots"].items()
    }
    topo["compliant_unmatched"] = [n for n in plan["unmatched_slots"] if n in tpl.stubs]
    topo["collapse_factor"] = collapse
    rec = {
        "mode": "lite",
        "slots": {
            n: {
                "kind": s["kind"],
                "members": s["members"],
                "equivalent_radius_mm": s["equivalent_radius_mm"],
            }
            for n, s in plan["slots"].items()
        },
        "unrepresented": [
            {"cut_index": u["cut_index"], "radius_mm": u["radius_mm"], "why": u.get("why")}
            for u in plan["unrepresented"]
        ],
        "unmatched_slots": plan["unmatched_slots"],
        "collapse_factor": collapse,
    }
    return topo, rec


def prepare(
    tpl: Template,
    tgt: Target,
    pos: np.ndarray,
    topo: dict,
    cfg: PlanConfig | None = None,
    collapse: float = 0.6,
) -> tuple[dict, dict]:
    """Vein plan and pre-fit conditioning for ``morph.run_case``.

    Replaces the pulmonary-vein part of the topology record by the plan, rescales the matched
    stubs of ``tpl`` (nodes only, in place: the caller restores ``tpl.nodes`` after the fit) and
    shrinks the stubs of unplanned slots. Returns (topology record, record of the step)."""
    cfg = cfg or PlanConfig()
    plan = plan_veins(tpl, tgt, pos, cfg)
    topo = apply_plan(topo, plan, tgt, tpl)
    factors = condition_stubs(tpl, pos, plan, cfg)
    pockets = collapse_unmatched(tpl, plan, collapse, cfg)
    topo["stub_conditioning"] = factors
    rec = {
        "slots": {
            n: {
                "kind": s["kind"],
                "members": s["members"],
                "equivalent_radius_mm": s["equivalent_radius_mm"],
            }
            for n, s in plan["slots"].items()
        },
        "unrepresented": [
            {"cut_index": u["cut_index"], "radius_mm": u["radius_mm"], "why": u.get("why")}
            for u in plan["unrepresented"]
        ],
        "unmatched_slots": plan["unmatched_slots"],
        "conditioning": factors,
        "collapsed_stubs": pockets,
    }
    return topo, rec
