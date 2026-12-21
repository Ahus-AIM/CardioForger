"""Vessel openings of a heart placed by rule (experimental).

Openings are properties of the heart: placed on its own geometry, listed in its recipe and
written to one record (``openings.json``) that the coronary generator, evaluator, viewer, fat
stage and pad-contact rule read. Three kinds:

* ``ostium``: a coronary artery ostium through the aortic root wall (bore wall 2404, closed on
  the lumen side by the cell-less port disk 188 that joins the aortic lumen 175 + 173 + 176);
* ``cs``: the coronary sinus entry through the right atrial wall (bore wall 2401, cavity-rim
  cap 187 with its closure copy in 132); the passive coronary sinus stub continues it;
* ``ra_vein``: small right atrial vein entries (anterior cardiac veins), same ids as ``cs``.

Placement rules (parameters in ``OpeningRules``; frame: ``aorta_root.root_frame`` annulus center
and normal, azimuth 0 = the atlas frame's 'right' (``coronary_atlas.landmarks``), 90 = its
'anterior'):

* ostia: the sinus sectors are the lobes of the lumen radius around the root axis at mid-sinus
  height (commissure proxies at the radius minima; the tet mesh carries no leaflets). Candidates
  in the sinus that holds the default azimuth (donor means: right 19 deg, left 111 deg), heights
  ``heights`` x d_eq, axes tilted ``tilts`` from the radial direction in 12 directions. A
  candidate is clear when the axial ray and four rays offset by the outer radius cross only
  aortic wall, then run free of tissue for ``exit_radii`` x outer radius without re-entering the
  aortic wall or lumen. The clear candidate with the least cost (azimuth offset / 10 deg +
  height offset / 0.1 d_eq + tilt / 30 deg + 0.5 x (1 - tilt direction . groove direction))
  is taken; groove targets: tricuspid ring (label 36) centroid for the right, mitral ring (37)
  for the left. No clear candidate: ``OpeningError`` with the candidate table.
* cs: on the right atrial wall, from the tricuspid ring node nearest the inferior caval cap
  (182) centroid, toward that centroid, axis = the wall's outward normal at the cavity node
  nearest the target (snapped to the RA cavity surface);
* ra_vein: ``ra_vein_count`` entries in the anterior half of the tricuspid groove (azimuth in the
  ring plane, 0 = atlas anterior). Candidates are the RA cavity nodes ``ra_vein_height_mm`` to
  ``ra_vein_max_ring_mm`` from the ring tissue (label 36); the wall's outward normal there must
  face away from the ring center (normal . direction >= ``ra_vein_facing``). The axis is the
  normal tilted by ``ra_vein_tilt_deg`` toward the ring: the in-wall direction from the entry to
  the nearest ring-36 node (the direction the vein arrives from, along the epicardium across the
  groove), so a vein bent into the bore turns by 90 deg minus the tilt, not a quarter turn.
  Candidates that pass the tests below are ranked by the distance from the outer rim (circle of the
  outer radius about the exit point, perpendicular to the axis) to the groove line (epicardial nodes nearest
  to the ring-36 nodes that lie within 8 mm of the epicardium): those at least ``ra_vein_groove_clear_mm`` from it first
  (room for a vein to ramp over the right coronary artery in the groove), then nearest the ring
  first; each entry is the first of that order that passes the constructability probe and lies at
  least ``ra_vein_separation_mm`` from the earlier entries.
  The coronary sinus target starts at ``cs_height_mm`` from the ring and moves away from it in
  ``ra_height_step_mm`` steps (at most ``ra_height_search_mm``). A candidate passes where the axial ray and four rays offset by the outer radius cross right atrial wall
  (label 32) only, run free to the epicardium for ``exit_radii`` x outer radius, and the bores
  stage's host-web and valve-clearance gates pass (largest polygon). Near the tricuspid annulus
  the wall behind the cavity is ring tissue (36) and ventricle (30), not atrial wall, so the
  nominal height can fail. No candidate: ``OpeningError`` with the table of heights.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.spatial import cKDTree

from . import aorta_root as R
from . import cap_rims as CR
from . import joint_remesh as J

OSTIUM_WALL, OSTIUM_CAP = 2404, 188
VEIN_WALL, VEIN_CAP = 2401, 187
AORTIC_LUMEN, RA_CAVITY, EPICARDIUM = 175, 132, 160
FACES = ((1, 2, 3), (0, 3, 2), (0, 1, 3), (0, 2, 1))


class OpeningError(ValueError):
    """An opening cannot be placed or cut by rule; carries the numbers."""

    def __init__(self, message, numbers):
        super().__init__(f"opening: {message}")
        self.numbers = numbers


@dataclass(frozen=True)
class OpeningRules:
    ostia: tuple = ("right", "left")
    azimuth_deg: dict = field(default_factory=lambda: {"right": 19.0, "left": 111.0})
    lumen_radius_mm: dict = field(default_factory=lambda: {"right": 1.86, "left": 1.37})
    vessel_wall_mm: float = 0.3  # vascular_template_v1 wall_m
    heights: tuple = (0.35, 0.425, 0.5, 0.575, 0.65, 0.725, 0.8)  # x d_eq above the annulus
    height_default: float = 0.5
    tilts: tuple = (0.0, 15.0, 30.0, 45.0, 60.0)  # deg from the radial direction
    azimuth_step_deg: float = 5.0
    sector_margin_deg: float = 10.0  # kept from each commissure proxy
    exit_radii: float = 2.0  # free run beyond the outer wall, in outer radii
    max_bore_mm: float = 12.0
    probe_mm: float = 1.2  # a sample is in tissue when a cell centroid is this close
    exterior_refs: tuple = (1, 160)  # a free sample's nearest boundary face is outer surface
    # the bores stage's gates, applied in placement (bores.BoreParameters defaults)
    margin_mm: float = 0.15
    host_web_mm: float = 2.0
    valve_clearance_mm: float = 2.0
    cs: bool = True
    cs_height_mm: float = 6.0
    cs_outer_radius_mm: float = 4.0
    ra_vein_count: int = 2
    ra_vein_height_mm: float = 5.0
    ra_vein_outer_radius_mm: float = 0.92
    ra_vein_sector_deg: float = (
        90.0  # anterior half of the groove (ring-plane azimuth, 0 = atlas anterior)
    )
    ra_vein_separation_mm: float = 10.0  # between entries (carved v5 pair: 15 mm)
    ra_vein_max_ring_mm: float = 25.0  # candidate nodes up to this far from the ring tissue
    ra_vein_facing: float = (
        0.5  # axis . in-plane direction away from the ring center (carved v5: 0.74-0.91)
    )
    ra_vein_tilt_deg: float = 35.0  # axis tilt from the wall normal toward the ring (0 = along the normal); the bores stage builds up to 42 on case 375, 38 on case 250 v6 (40 leaves 6 tets below the floor), 45 not on 375
    ra_vein_tilt_ladder_deg: tuple = (
        30.0,
        25.0,
        20.0,
        15.0,
        10.0,
        0.0,
    )  # build retries below the rule tilt
    ra_vein_groove_clear_mm: float = 12.0  # preferred: outer rim this far from the groove line
    ra_height_step_mm: float = 1.0  # the nominal height first, then this much farther from the ring
    ra_height_search_mm: float = 14.0  # ... up to this much beyond the nominal height


def _unit(v):
    return v / np.linalg.norm(v)


class _Tissue:
    def __init__(self, mesh):
        self.x = np.asarray(mesh["nodes"], float) * 1e3
        self.cells = np.asarray(mesh["cells"])
        self.labels = np.asarray(mesh["labels"])
        g = mesh.get("groups")
        self.groups = np.asarray(g) if g is not None else np.full(len(self.cells), "heart")
        self.cen = self.x[self.cells].mean(1)
        self.kd = cKDTree(self.cen)
        cons = J.constraints(mesh)
        self.bref = cons["bref"]
        self.bkd = cKDTree(self.x[cons["btri"]].mean(1))

    def sample(self, P, probe):
        d, i = self.kd.query(P)
        return d < probe, i

    def groove_tree(self, mesh, depth_mm=8.0):
        """The groove line on the epicardium: ring tissue (36) lies under the epicardium and never
        reaches it, so the line is the set of epicardial nodes nearest to a ring node that is at
        most ``depth_mm`` below the epicardium (the part of the ring under the free wall)."""
        if getattr(self, "_groove", None) is None:
            T, S = mesh["triangles"], mesh["surface_ids"]
            epi = np.unique(T[(S == EPICARDIUM) & ~np.asarray(mesh["closure_copy"], bool)])
            ring = np.unique(self.cells[self.labels == 36])
            d, i = cKDTree(self.x[epi]).query(self.x[ring])
            self._groove = cKDTree(self.x[np.unique(epi[i[d <= depth_mm]])])
        return self._groove


GROOVE_LINE = (
    "epicardial (surface 160) nodes nearest to the ring-36 nodes that lie at most 8 mm below the "
    "epicardium; rim_to_groove_mm = least distance from the outer rim (circle of the outer radius "
    "about the exit centre, perpendicular to the axis) to those nodes"
)


def rim_to_groove_mm(groove, centre, axis, radius_mm, n=72):
    """Distance (mm) from the outer rim (circle of ``radius_mm`` about ``centre`` perpendicular to
    ``axis``) to the nearest groove node."""
    b1 = _unit(np.cross(axis, [1.0, 0, 0] if abs(axis[0]) < 0.9 else [0, 1.0, 0]))
    b2 = np.cross(axis, b1)
    th = np.linspace(0, 2 * np.pi, n, endpoint=False)
    rim = centre + radius_mm * (np.cos(th)[:, None] * b1 + np.sin(th)[:, None] * b2)
    return float(groove.query(rim)[0].min())


def root_frame(mesh):
    from . import coronary_atlas as CA

    f = R.root_frame(mesh)
    _, frame, scale, _ = CA.landmarks(mesh)
    n = f["normal"]
    e1 = _unit(frame[:, 0] - (frame[:, 0] @ n) * n)
    e2 = np.cross(n, e1)
    if e2 @ frame[:, 1] < 0:
        e2 = -e2
    return dict(centre=f["centre"], normal=n, d_eq=f["d_eq_mm"], e1=e1, e2=e2, scale=scale)


def _radial(fr, az):
    return np.cos(np.radians(az)) * fr["e1"] + np.sin(np.radians(az)) * fr["e2"]


def _aortic_wall(t, i):
    return (t.labels[i] == 40) & np.isin(t.groups[i], ("AO", "heart"))


def _ra_wall(t, i):
    return t.labels[i] == 32


def sinus_lobes(mesh, t, fr, rules):
    """Lumen radius around the root axis at mid-sinus height; lobe maxima and minima (deg)."""
    p = fr["centre"] + rules.height_default * fr["d_eq"] * fr["normal"]
    az = np.arange(0, 360, 2.0)
    s = np.arange(0, 40, 0.2)
    r = []
    for a in az:
        inside, _ = t.sample(p + s[:, None] * _radial(fr, a), rules.probe_mm)
        r.append(s[np.argmax(inside)] if inside.any() else np.nan)
    r = np.asarray(r)
    ok = np.isfinite(r)
    th = np.radians(az[ok])
    # third harmonic of the radius: three sinus lobes 120 deg apart, commissures between them
    c3, s3 = (r[ok] * np.cos(3 * th)).mean() * 2, (r[ok] * np.sin(3 * th)).mean() * 2
    phase = np.degrees(np.arctan2(s3, c3)) / 3
    lobes = sorted(float((phase + 120 * j) % 360) for j in range(3))
    return dict(
        azimuth_deg=az.tolist(), radius_mm=np.round(r, 2).tolist(), lobes_deg=lobes,
        commissures_deg=sorted(float((v + 60) % 360) for v in lobes),
        harmonic3_mm=float(np.hypot(c3, s3)), mean_radius_mm=float(r[ok].mean()),
    )  # fmt: skip


def _sector(az0, commissures, margin):
    c = sorted(commissures)
    for j in range(len(c)):
        lo, hi = c[j], c[(j + 1) % len(c)]
        span = (hi - lo) % 360 or 360
        if (az0 - lo) % 360 <= span:
            return lo + margin, lo + span - margin
    return az0 - 30, az0 + 30


def _ray(t, p0, a, rules, probe, host=None):
    """Wall crossing (mm) along ``a`` from ``p0`` and the free run after it; None if the ray
    meets tissue other than the host wall first (``host(t, i)``, default the aortic wall) or
    never leaves the wall."""
    ss = np.arange(0, rules.max_bore_mm + 30, 0.25)
    inside, i = t.sample(p0 + ss[:, None] * a, probe)
    wall = inside & (host or _aortic_wall)(t, i)
    j = 0
    while j < len(ss) and (wall[j] or (j < 4 and not inside[j])):
        j += 1  # the first samples may sit in the lumen just short of the wall
    if j == 0 or j >= len(ss) or inside[j]:
        return None  # did not cross aortic wall only
    _, bf = t.bkd.query(p0 + ss[:, None] * a)
    outer = np.isin(t.bref[bf], rules.exterior_refs)
    if not outer[j]:
        return None  # left the wall into a cavity or lumen, not to the outside
    q = j
    while q < len(ss) and not inside[q] and outer[q]:
        q += 1
    nxt = None if q >= len(ss) else (int(t.labels[i[q]]), str(t.groups[i[q]]))
    return float(ss[j]), float(ss[q] - ss[j]) if q < len(ss) else 99.0, nxt


def place_ostium(mesh, t, fr, lobes, side, rules):
    az0 = rules.azimuth_deg[side]
    r_out = rules.lumen_radius_mm[side] + rules.vessel_wall_mm
    lo, hi = _sector(az0, lobes["commissures_deg"], rules.sector_margin_deg)
    groove_label = 36 if side == "right" else 37
    gnodes = np.unique(t.cells[t.labels == groove_label])
    groove = t.x[gnodes].mean(0)
    lumen = cKDTree(t.x[np.unique(mesh["triangles"][mesh["surface_ids"] == AORTIC_LUMEN])])
    from . import bores as B

    gate = B.BoreParameters(wall_id=OSTIUM_WALL, cap_id=OSTIUM_CAP, cavity_id=AORTIC_LUMEN,
                            exterior_id=1)  # fmt: skip
    border = B.wall_border_nodes(mesh, 40, gate)
    valve = np.unique(t.cells[np.isin(t.labels, gate.valve_labels)])
    R8 = (r_out + rules.margin_mm) / np.cos(np.pi / 8)  # largest polygon (N = 8)
    rows, best = [], None
    for k in rules.heights:
        for az in np.arange(lo, hi + 1e-6, rules.azimuth_step_deg):
            u = _radial(fr, az)
            pc = fr["centre"] + k * fr["d_eq"] * fr["normal"]
            s = np.arange(0, 40, 0.2)
            inside, _ = t.sample(pc + s[:, None] * u, rules.probe_mm)
            if not inside.any():
                continue
            p0 = pc + s[np.argmax(inside)] * u - 0.5 * u  # just inside the lumen
            w = np.cross(fr["normal"], u)
            gdir = groove - p0
            gdir = _unit(gdir - (gdir @ u) * u)
            for tilt in rules.tilts:
                for phi in range(0, 360, 30) if tilt else (0,):
                    td = np.cos(np.radians(phi)) * fr["normal"] + np.sin(np.radians(phi)) * w
                    a = _unit(np.cos(np.radians(tilt)) * u + np.sin(np.radians(tilt)) * td)
                    c = _ray(t, p0, a, rules, rules.probe_mm)
                    row = dict(k=k, az=round(float(az) % 360, 1), tilt=tilt, phi=phi)
                    if c is None:
                        rows.append(
                            dict(row, clear=False, why="non-aortic tissue or a cavity on the axis")
                        )
                        continue
                    bore, free, nxt = c
                    ok = bore <= rules.max_bore_mm and free >= rules.exit_radii * r_out
                    why = None if ok else "short free run"
                    if ok:  # four rays offset by the outer radius: same test, free >= r_out
                        b1, b2 = (_unit(np.cross(a, w if abs(a @ w) < 0.9 else u)),)[0], None
                        b2 = np.cross(a, b1)
                        for off in (b1, -b1, b2, -b2):
                            co = _ray(t, p0 + r_out * off, a, rules, rules.probe_mm)
                            if co is None or co[1] < r_out:
                                ok, why = False, "offset ray blocked"
                                break
                    if ok:  # the bores stage's host-web and valve-clearance gates
                        hw, _, vc, _ = B._webs(t.x, border, valve, p0, p0 + bore * a, R8)
                        row.update(host_web_mm=round(hw, 2), valve_clearance_mm=round(vc, 2))
                        if hw < rules.host_web_mm:
                            ok, why = False, "host web"
                        elif vc < rules.valve_clearance_mm:
                            ok, why = False, "valve clearance"
                    if ok:  # the exit must not run back into the aortic lumen or wall
                        ex = p0 + (bore + np.arange(0, rules.exit_radii * r_out, 0.25))[:, None] * a
                        if lumen.query(ex)[0].min() < 1.0:
                            ok, why = False, "exit grazes the lumen"
                        elif (
                            nxt is not None
                            and nxt[0] == 40
                            and nxt[1] in ("AO", "heart")
                            and (free < rules.exit_radii * r_out + 1.0)
                        ):
                            ok, why = False, "exit grazes the aortic wall"
                    cost = (
                        abs(((az - az0) + 180) % 360 - 180) / 10
                        + abs(k - rules.height_default) / 0.1
                        + tilt / 30
                        + (0.5 * (1 - float(td @ gdir)) if tilt else 0.5)
                    )
                    row.update(bore_mm=round(bore, 2), free_mm=round(free, 1),
                               next=None if nxt is None else f"{nxt[0]}/{nxt[1]}", clear=ok,
                               why=why, cost=round(cost, 3))  # fmt: skip
                    rows.append(row)
                    if ok and (best is None or (cost, bore) < (best[0], best[1])):
                        best = (cost, bore, p0, a, row)
    if best is None:
        raise OpeningError(
            f"{side} ostium: no clear candidate in the sinus sector {lo:.0f}-{hi:.0f} deg",
            dict(side=side, sector_deg=[lo, hi], candidates=rows),
        )
    cost, bore, p0, a, row = best
    return dict(
        kind="ostium", vessel=f"{side} coronary artery", side=side, wall_id=OSTIUM_WALL,
        cap_id=OSTIUM_CAP, cavity_id=AORTIC_LUMEN, host_labels=[40], host_groups=["AO", "heart"],
        p_in=p0.tolist(), axis=a.tolist(), length_mm=bore + 1.5, lumen_radius_mm=rules.lumen_radius_mm[side],
        outer_radius_mm=r_out, choice=row, sector_deg=[lo, hi],
        candidates=dict(total=len(rows), clear=sum(r["clear"] for r in rows)),
    )  # fmt: skip


def _ra_point(mesh, t, target, outer_r):
    """Nearest RA cavity node to ``target`` on RA wall, with the outward wall normal."""
    T, S = mesh["triangles"], mesh["surface_ids"]
    ra = T[(S == RA_CAVITY) & ~np.asarray(mesh["closure_copy"], bool)]
    owner = np.isin(ra, np.unique(t.cells[t.labels == 32])).all(1)
    ra = ra[owner]
    nodes = np.unique(ra)
    v = nodes[cKDTree(t.x[nodes]).query(target)[1]]
    near = ra[np.linalg.norm(t.x[ra].mean(1) - t.x[v], axis=1) < max(2.0, 1.5 * outer_r)]
    nrm = np.cross(t.x[near[:, 1]] - t.x[near[:, 0]], t.x[near[:, 2]] - t.x[near[:, 0]]).sum(0)
    return t.x[v], _unit(nrm)  # 132 is wound out of the cavity, into the wall


def _ra_candidate(
    mesh, t, target, outer_r, rules, gate, border, valve, facing=None, tilt=None, probe=True
):
    """The RA wall opening at ``target`` (snapped to the cavity surface): axis, wall crossing and
    free run through the right atrial wall only to the epicardium, four rays offset by the outer
    radius likewise, and the bores stage's host-web and valve-clearance gates (the largest
    polygon, N = 8). ``tilt`` = (ring node tree, ring nodes, tilt_deg) tilts the axis from the wall
    normal toward the nearest ring node. ``probe=False`` leaves the constructability probe to the
    caller (``_drill_probe``). Returns (record or None, why)."""
    from . import bores as B

    p, n = _ra_point(mesh, t, target, outer_r)
    if facing is not None and n @ facing < rules.ra_vein_facing:
        return None, "axis not facing away from the ring centre"
    a = n
    if tilt is not None and tilt[2]:
        w = tilt[1][tilt[0].query(p)[1]] - p
        w = w - (w @ n) * n
        if np.linalg.norm(w) < 0.5:
            return None, "no in-wall direction to the ring"
        th = np.radians(tilt[2])
        a = np.cos(th) * n + np.sin(th) * _unit(w)
    p0 = p - 0.5 * a  # just inside the cavity
    c = _ray(t, p0, a, rules, rules.probe_mm, host=_ra_wall)
    if c is None:
        return None, "the axis does not cross right atrial wall only to the outside"
    bore, free, _ = c
    if bore > rules.max_bore_mm:
        return None, "wall crossing longer than max_bore_mm"
    if free < rules.exit_radii * outer_r:
        return None, "short free run"
    b1 = _unit(np.cross(a, [1.0, 0, 0] if abs(a[0]) < 0.9 else [0, 1.0, 0]))
    for off in (b1, -b1, np.cross(a, b1), -np.cross(a, b1)):
        co = _ray(t, p0 + outer_r * off, a, rules, rules.probe_mm, host=_ra_wall)
        if co is None or co[1] < outer_r:
            return None, "offset ray blocked"
    R8 = (outer_r + rules.margin_mm) / np.cos(np.pi / 8)
    hw, _, vc, _ = B._webs(t.x, border, valve, p0, p0 + bore * a, R8)
    if hw < rules.host_web_mm:
        return None, f"host web {hw:.2f} mm"
    if vc < rules.valve_clearance_mm:
        return None, f"valve clearance {vc:.2f} mm"
    if probe:
        why = _drill_probe(mesh, p0, a, bore + 1.0, outer_r, rules, gate)
        if why:
            return None, why
    rec = dict(p_in=p0, axis=a, length_mm=bore + 1.0, host_web_mm=round(hw, 2),
               valve_clearance_mm=round(vc, 2), free_mm=round(free, 1),
               wall_normal=n, tilt_deg=float(tilt[2]) if tilt is not None else 0.0)  # fmt: skip
    if tilt is not None:
        rec["rim_to_groove_mm"] = round(
            rim_to_groove_mm(t.groove_tree(mesh), p0 + bore * a, a, outer_r), 2
        )
    return rec, None


def _drill_probe(mesh, p0, a, length_mm, outer_r, rules, gate):
    """None when the bores stage can construct this opening (the construction of
    ``bores.rebuild_bore``, without the re-mesh, on the mesh as it is), else why not: a wall that
    bends or thins at the site gives a zone whose loft patches meet the interface."""
    from dataclasses import replace

    from . import bores as B

    prm = replace(gate, margin_mm=rules.margin_mm, host_web_mm=rules.host_web_mm,
                  valve_clearance_mm=rules.valve_clearance_mm)  # fmt: skip
    try:
        vb = B.virtual_bore(dict(c=p0, axis=a, length_mm=length_mm, outer_radius_mm=outer_r),
                            host_label=32, host_groups=None, twin_ids=(RA_CAVITY,))  # fmt: skip
        _, plans = B.plan_bores(mesh, None, prm, [dict(c=p0, outer_radius_mm=outer_r)], bores=[vb])
        B.rebuild_bore(mesh, vb, prm, plans[0]["target_mm"], plans[0])
    except (ValueError, RuntimeError, np.linalg.LinAlgError) as err:
        return f"construction: {type(err).__name__}: {str(err)[:80]}"
    return None


def _ra_place(mesh, t, base, direction, height_mm, outer_r, rules, gate, border, valve):
    """First candidate along ``direction`` from the ring node ``base`` at ``height_mm``,
    ``height_mm`` + step, ... that passes ``_ra_candidate``; the table of the tried heights."""
    rows = []
    h = height_mm
    while h <= height_mm + rules.ra_height_search_mm + 1e-9:
        got, why = _ra_candidate(mesh, t, base + h * direction, outer_r, rules, gate, border, valve)
        rows.append(dict(height_mm=round(h, 2), clear=got is not None, why=why))
        if got is not None:
            return got, h, rows
        h += rules.ra_height_step_mm
    raise OpeningError("no right atrial wall candidate at any height",
                       dict(base=base.tolist(), outer_radius_mm=outer_r, candidates=rows))  # fmt: skip


def _ra_vein_places(
    mesh, t, nodes, d_ring, ang, outer_r, rules, gate, border, valve, out_dir, ring
):
    """The vein entries: candidates are the RA cavity nodes in the anterior half of the groove
    (azimuth within ``ra_vein_sector_deg`` of anterior) that are ``ra_vein_height_mm`` to
    ``ra_vein_max_ring_mm`` from the ring tissue. Those that pass ``_ra_candidate`` (tilted axis)
    are ranked: outer rim at least ``ra_vein_groove_clear_mm`` from the groove line first, then
    nearest the ring; each entry is the first of that order that passes the constructability
    probe and lies at least ``ra_vein_separation_mm`` from the earlier entries.
    Returns [(candidate, distance to ring, search record)]."""
    ok = (np.abs(np.degrees(ang)) <= rules.ra_vein_sector_deg) & (
        (d_ring >= rules.ra_vein_height_mm) & (d_ring <= rules.ra_vein_max_ring_mm)
    )
    order = np.flatnonzero(ok)
    order = order[np.argsort(d_ring[order], kind="stable")]
    tilt = (cKDTree(ring), ring, rules.ra_vein_tilt_deg)
    why_count, cand = {}, []
    for k in order:
        got, why = _ra_candidate(mesh, t, t.x[nodes[k]], outer_r, rules, gate, border, valve,
                                 facing=out_dir(t.x[nodes[k]]), tilt=tilt, probe=False)  # fmt: skip
        if got is None:
            key = " ".join(why.split(" ")[:2]) if why.startswith(("host", "valve")) else why
            why_count[key] = why_count.get(key, 0) + 1
        else:
            cand.append(
                (got["rim_to_groove_mm"] < rules.ra_vein_groove_clear_mm, float(d_ring[k]), got)
            )
    cand.sort(key=lambda c: (c[0], c[1]))
    taken = []
    for _far, dr, got in cand:
        if len(taken) == rules.ra_vein_count:
            break
        if any(np.linalg.norm(got["p_in"] - g[0]["p_in"]) < rules.ra_vein_separation_mm
               for g in taken):  # fmt: skip
            continue
        why = _drill_probe(mesh, got["p_in"], got["axis"], got["length_mm"], outer_r, rules, gate)
        if why:
            why_count[why] = why_count.get(why, 0) + 1
            continue
        taken.append((got, dr, dict(in_range=len(order), passing_before_probe=len(cand),
                                    at_groove_clearance=int(sum(not c[0] for c in cand)),
                                    failed=dict(why_count))))  # fmt: skip
    if len(taken) < rules.ra_vein_count:
        raise OpeningError(
            f"only {len(taken)} of {rules.ra_vein_count} right atrial vein entries have a "
            "candidate", dict(in_range=len(order), failed=why_count))  # fmt: skip
    return taken


def place_ra(mesh, t, fr, rules):
    from . import bores as B

    gate = B.BoreParameters(wall_id=VEIN_WALL, cap_id=VEIN_CAP, cavity_id=RA_CAVITY,
                            exterior_id=EPICARDIUM)  # fmt: skip
    border = B.wall_border_nodes(mesh, 32, gate)
    valve = np.unique(t.cells[np.isin(t.labels, gate.valve_labels)])
    out = []
    ring = t.x[np.unique(t.cells[t.labels == 36])]
    T, S = mesh["triangles"], mesh["surface_ids"]
    ra_faces = T[(S == RA_CAVITY) & ~np.asarray(mesh["closure_copy"], bool)]
    ra_faces = ra_faces[np.isin(ra_faces, np.unique(t.cells[t.labels == 32])).all(1)]
    if rules.cs:
        ivc = t.x[np.unique(T[S == 182])].mean(0)
        q = ring[cKDTree(ring).query(ivc)[1]]
        d = _unit(ivc - q)
        try:
            got, h, rows = _ra_place(mesh, t, q, d, rules.cs_height_mm, rules.cs_outer_radius_mm,
                                     rules, gate, border, valve)  # fmt: skip
        except OpeningError as e:
            raise OpeningError(f"Coronary sinus: {e.args[0].removeprefix('opening: ')}",
                               dict(opening="Coronary sinus", **e.numbers)) from None  # fmt: skip
        out.append(dict(kind="cs", vessel="Coronary sinus", ring_point=q.tolist(),
                        p_in=got["p_in"].tolist(), axis=got["axis"].tolist(),
                        outer_radius_mm=rules.cs_outer_radius_mm, length_mm=got["length_mm"],
                        wall_id=VEIN_WALL, cap_id=VEIN_CAP, cavity_id=RA_CAVITY, host_labels=[32],
                        host_groups=None, height_mm=round(h, 2), nominal_height_mm=rules.cs_height_mm,
                        choice=dict(host_web_mm=got["host_web_mm"],
                                    valve_clearance_mm=got["valve_clearance_mm"],
                                    free_mm=got["free_mm"]), candidates=rows))  # fmt: skip
    if rules.ra_vein_count:
        nodes = np.unique(ra_faces)
        d_ring = cKDTree(ring).query(t.x[nodes])[0]
        rc = ring.mean(0)
        rn = np.linalg.svd(ring - rc)[2][2]
        ant = _unit(fr["e2"] - (fr["e2"] @ rn) * rn)  # atlas anterior in the ring plane
        b2 = np.cross(rn, ant)

        def out_dir(p):  # in the ring plane, from the ring center toward the node
            w = (p - rc) - ((p - rc) @ rn) * rn
            return w / np.linalg.norm(w)

        pts = t.x[nodes]
        ang = np.arctan2((pts - rc) @ b2, (pts - rc) @ ant)  # 0 = anterior
        places = _ra_vein_places(mesh, t, nodes, d_ring, ang, rules.ra_vein_outer_radius_mm,
                                 rules, gate, border, valve, out_dir, ring)  # fmt: skip
        for j, (got, dr, info) in enumerate(places):
            az = float(np.degrees(np.arctan2((got["p_in"] - rc) @ b2, (got["p_in"] - rc) @ ant)))
            out.append(dict(kind="ra_vein", vessel=f"Anterior cardiac vein {j + 1}",
                            ring_azimuth_deg=round(az, 1), p_in=got["p_in"].tolist(),
                            axis=got["axis"].tolist(), outer_radius_mm=rules.ra_vein_outer_radius_mm,
                            length_mm=got["length_mm"], wall_id=VEIN_WALL, cap_id=VEIN_CAP,
                            cavity_id=RA_CAVITY, host_labels=[32], host_groups=None,
                            distance_to_ring_mm=round(dr, 2), tilt_deg=got["tilt_deg"],
                            wall_normal=got["wall_normal"].tolist(),
                            rim_to_groove_mm=got["rim_to_groove_mm"],
                            choice=dict(host_web_mm=got["host_web_mm"],
                                        valve_clearance_mm=got["valve_clearance_mm"],
                                        free_mm=got["free_mm"]), search=info))  # fmt: skip
    return out


def place(mesh, rules: OpeningRules | None = None):
    """All openings of ``mesh`` by rule; returns (openings, report)."""
    rules = rules or OpeningRules()
    t = _Tissue(mesh)
    fr = root_frame(mesh)
    lobes = sinus_lobes(mesh, t, fr, rules)
    ops = [place_ostium(mesh, t, fr, lobes, s, rules) for s in rules.ostia]
    ops += place_ra(mesh, t, fr, rules)
    for o in ops:
        if o["kind"] == "ostium":
            p = np.asarray(o["p_in"]) - fr["centre"]
            o["height_over_d_eq"] = round(float(p @ fr["normal"]) / fr["d_eq"], 3)
            o["azimuth_deg"] = round(
                float(np.degrees(np.arctan2(p @ fr["e2"], p @ fr["e1"]))) % 360, 1
            )
    rep = dict(
        frame={k: (np.round(v, 4).tolist() if isinstance(v, np.ndarray) else v) for k, v in fr.items()},
        sinus_lobes_deg=lobes["lobes_deg"], commissure_proxies_deg=lobes["commissures_deg"],
        lobe_harmonic3_mm=round(lobes["harmonic3_mm"], 3), mean_radius_mm=round(lobes["mean_radius_mm"], 2),
        sectors_deg={o["side"]: o["sector_deg"] for o in ops if o["kind"] == "ostium"},
    )  # fmt: skip
    return ops, rep


# ----------------------------------------------------------------------------- input bores


def fill_input_bores(mesh, wall_id=VEIN_WALL, cap_id=VEIN_CAP, cavity_id=RA_CAVITY):
    """Close every carved vein passage of an input heart (wall ``wall_id``, cavity-rim cap
    ``cap_id``): the shell wall + cap + a disk on the outer mouth is filled by TetGen (boundary
    kept) as tissue of the wall's host label; the cap's closure copies become ordinary cavity
    wall, the mouth disk epicardium. Returns (mesh, report per passage)."""
    import tetgen

    from . import bores as B

    rep = []
    prm = B.BoreParameters(wall_id=wall_id, cap_id=cap_id, cavity_id=cavity_id)
    while True:
        found = B.find_bores(mesh, prm)
        if not found:
            break
        b = found[0]
        x = np.asarray(mesh["nodes"], float) * 1e3
        C, L, T, S = mesh["cells"], mesh["labels"], mesh["triangles"], mesh["surface_ids"]
        CC = np.asarray(mesh["closure_copy"], bool)
        wall = b["wall_faces"]
        capt = T[b["cap"]["triangles"]]
        mouth = CR.disk_from_loop(x, list(b["outer"]), b["axis"])
        shell = np.vstack([wall, capt, mouth])
        used, loc = np.unique(shell, return_inverse=True)
        nodes_t, elems = tetgen.TetGen(x[used], loc.reshape(-1, 3).astype(np.int32)).tetrahedralize(
            switches="pYq1.4Q"
        )[:2]
        nodes_t, elems = np.asarray(nodes_t), np.asarray(elems, np.int64)
        if not np.allclose(nodes_t[: len(used)], x[used]):
            raise OpeningError("fill moved boundary nodes of the passage", {})
        gid = np.r_[used, len(x) + np.arange(len(nodes_t) - len(used))]  # interior points
        x = np.vstack([x, nodes_t[len(used) :]])
        new = gid[elems]
        p = x[new]
        vol = np.einsum(
            "ij,ij->i", np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0]), p[:, 3] - p[:, 0]
        )
        new[vol < 0] = new[vol < 0][:, [0, 2, 1, 3]]
        wn = np.unique(wall)
        host = int(np.bincount(L[np.isin(C, wn).sum(1) >= 3]).argmax())
        from cardioforger.diagnostics.mesh_quality import tet_quality

        q = tet_quality(x[new])
        keys = {tuple(k) for k in np.sort(wall, 1).tolist()}
        capk = {tuple(k) for k in np.sort(capt, 1).tolist()}
        tk = [tuple(k) for k in np.sort(T, 1).tolist()]
        drop = np.array(
            [
                (k in keys and S[i] == wall_id) or (k in capk and S[i] == cap_id)
                for i, k in enumerate(tk)
            ]
        )
        CC2 = CC.copy()
        for i, k in enumerate(tk):  # the cap's closure copy becomes ordinary cavity wall
            if CC[i] and k in capk and S[i] == cavity_id:
                CC2[i] = False
        # mouth disk: epicardium, wound outward of its new owner tet
        owner = {}
        for cell in new:
            for fc in FACES:
                owner[tuple(sorted(cell[list(fc)]))] = cell[list(fc)]
        mouth_o = np.array([owner[tuple(sorted(m))] for m in mouth], np.int64)
        if EPICARDIUM in J.INTO_TISSUE:
            mouth_o = mouth_o[:, [0, 2, 1]]
        g = mesh.get("groups")
        out = dict(mesh)
        out.update(
            nodes=x * 1e-3, cells=np.vstack([C, new]), labels=np.r_[L, np.full(len(new), host)],
            triangles=np.vstack([T[~drop], mouth_o]),
            surface_ids=np.r_[S[~drop], np.full(len(mouth_o), EPICARDIUM)],
            closure_copy=np.r_[CC2[~drop], np.zeros(len(mouth_o), bool)],
        )  # fmt: skip
        if g is not None:
            out["groups"] = np.r_[g, np.full(len(new), "heart", dtype=np.asarray(g).dtype)]
        rep.append(dict(wall_faces=len(wall), cap_faces=len(capt), mouth_faces=len(mouth),
                        tets=len(new), added_nodes=len(nodes_t) - len(used), filled_ml=round(float(np.abs(vol).sum()) / 6000, 4),
                        host_label=host, min_dihedral_deg=round(float(q["min_dihedral_deg"].min()), 2),
                        min_ratio=round(float(q["mean_ratio"].min()), 4),
                        centre_in_mm=np.round(b["c_in"], 2).tolist(), axis=np.round(b["axis"], 4).tolist()))  # fmt: skip
        mesh = out
    return mesh, rep


# ----------------------------------------------------------------------------- record


def _normals(x, f):
    n = np.cross(x[f[:, 1]] - x[f[:, 0]], x[f[:, 2]] - x[f[:, 0]])
    return n / np.linalg.norm(n, axis=1, keepdims=True)


def mouth_tilt(mesh, bore, exterior_id, near_mm=(0.0, 1.5), far_mm=(2.5, 5.0)):
    """Tilt (deg) of the outer surface faces next to the outer mouth against the mean normal
    of the surrounding surface (faces ``far_mm`` from the mouth): percentiles 50/90/max."""
    x = np.asarray(mesh["nodes"], float) * 1e3
    cons = J.constraints(mesh)
    ext = cons["btri"][cons["bref"] == exterior_id]
    d = cKDTree(x[bore["outer"]]).query(x[ext].mean(1))[0]
    near, far = ext[(d >= near_mm[0]) & (d < near_mm[1])], ext[(d >= far_mm[0]) & (d < far_mm[1])]
    if not len(near) or not len(far):
        return None
    ref = _unit(_normals(x, far).sum(0))
    t = np.degrees(np.arccos(np.clip(np.abs(_normals(x, near) @ ref), -1, 1)))
    return dict(faces=len(near), p50_deg=round(float(np.percentile(t, 50)), 1),
                p90_deg=round(float(np.percentile(t, 90)), 1), max_deg=round(float(t.max()), 1))  # fmt: skip


def record(mesh, placed, margin_mm, cs_ring=None):
    """The openings record of the built mesh (see the module doc and docs/layered-anatomy.md)."""
    from . import bores as B

    kinds = {
        "ostium": B.BoreParameters(wall_id=OSTIUM_WALL, cap_id=OSTIUM_CAP, cavity_id=AORTIC_LUMEN,
                                   exterior_id=1),
        "vein": B.BoreParameters(wall_id=VEIN_WALL, cap_id=VEIN_CAP, cavity_id=RA_CAVITY,
                                 exterior_id=EPICARDIUM),
    }  # fmt: skip
    groove = (
        _Tissue(mesh).groove_tree(mesh)
        if any(o["kind"] == "ra_vein" for o in placed["openings"])
        else None
    )
    found = {k: (B.find_bores(mesh, p) if (mesh["surface_ids"] == p.wall_id).any() else [])
             for k, p in kinds.items()}  # fmt: skip
    out = []
    for o in placed["openings"]:
        k = "ostium" if o["kind"] == "ostium" else "vein"
        r = dict(kind=o["kind"], vessel=o["vessel"], side=o.get("side"),
                 wall_id=kinds[k].wall_id, cap_id=kinds[k].cap_id, cavity_id=kinds[k].cavity_id,
                 r_in_mm=o["outer_radius_mm"] + margin_mm, margin_mm=margin_mm,
                 vessel_outer_radius_mm=o["outer_radius_mm"],
                 lumen_radius_mm=o.get("lumen_radius_mm"), placement=o)  # fmt: skip
        cands = found[k]
        if o["kind"] == "cs" and cs_ring is not None:  # the stub continues the CS bore
            r.update(c_in=o["p_in"], c_out=cs_ring["c"], axis=cs_ring["axis"],
                     stub_end_ring=cs_ring, venous_root=True, bore_on_mesh=False)  # fmt: skip
        elif cands:
            b = min(cands, key=lambda b: np.linalg.norm(b["c_in"] - np.asarray(o["p_in"])))
            r.update(c_in=b["c_in"].tolist(), c_out=b["c_out"].tolist(), axis=b["axis"].tolist(),
                     inner_loop=[int(i) for i in b["inner"]], outer_loop=[int(i) for i in b["outer"]],
                     length_mm=b["length_mm"], bore_on_mesh=True,
                     placement_offset_mm=float(np.linalg.norm(b["c_in"] - np.asarray(o["p_in"]))),
                     mouth_tilt=mouth_tilt(mesh, b, kinds[k].exterior_id))  # fmt: skip
            if (
                o["kind"] == "ra_vein"
            ):  # on the built bore: tilt from the wall normal, rim to groove
                ax = np.asarray(b["axis"], float)
                r["tilt_from_wall_normal_deg"] = round(
                    float(np.degrees(np.arccos(np.clip(ax @ np.asarray(o["wall_normal"]), -1, 1)))),
                    1,
                )
                r["rim_to_groove_mm"] = round(rim_to_groove_mm(
                    groove, b["c_out"], ax, o["outer_radius_mm"]), 2)  # fmt: skip
        else:
            raise OpeningError(f"{o['vessel']}: no bore on the built mesh", dict(opening=o))
        out.append(r)
    return dict(
        schema=1,
        placement=placed["placement"],
        rules=placed["rules"],
        groove_line=GROOVE_LINE,
        vein_tilt_attempts=placed.get("tilt_attempts"),
        openings=out,
    )
