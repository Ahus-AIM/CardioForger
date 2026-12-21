"""Clearances of finished tube curves, and the repairs that leave the curve minimal.

The clearances are checked on the finished curves at every frame (never solved by penalties):

* the swept heart, except where the tube leaves it through its own mouth or root (``exempt``);
* bone and airway (``CLEARANCE_MM`` between the outer walls);
* the patient's other vessels (spheres of the graph nodes outside the replaced zones);
* the other tubes: ``CLEARANCE_MM`` between outer walls of different systems, none between the aorta
  and the pulmonary trunk (they lie side by side inside one pericardial sleeve: wall to wall), no
  overlap between two tubes of one system.

A curve that fails is replaced by the next best candidate (``vessel_tubes_build``); if all fail,
``repair_bump`` adds the displaced interior control point of least size (``vessel_curves.bump``)
and, where two venous lumens still touch, ``yield_lumen`` reduces the lumen locally.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from cardioforger.anatomy import vessel_tubes as vt

CLEARANCE_MM = 1.0
HEART_TOLERANCE_MM = 0.25
"""A tube outside its own mouth may lie this far inside the swept heart (the swept field is a
0.5 mm lattice of the union over the beat)."""
RESIDUAL_TOLERANCE_MM = 0.25
"""A clearance short by no more than this (the lattice of the fields is 0.5 mm) is met."""
BUMP_STEP_MM = 1.0
BUMP_MAX_MM = 14.0
MIN_LUMEN_FRACTION = 0.6
"""A venous lumen yields to at most this fraction of its radius (the lumen stays open)."""
YIELD_SPAN_MM = 10.0


def required_gap(system_a, system_b):
    """Gap (mm) between the outer walls of two tubes."""
    if system_a == system_b:
        return 0.0
    if {system_a, system_b} == {"aorta", "pulmonary_artery"}:
        return 0.0
    return CLEARANCE_MM


INHERITED_MM = 0.25
"""A contact that the patient's own vessels already have at the hand-over (the tube's last node is
the patient's centreline) is not charged to the tube: the requirement of a pair is lowered to that
contact less this margin."""


def required_pair(system_a, system_b, xa, outer_a, xb, outer_b):
    """Gap (mm) required between two tubes (nodes [F,N,3], outer radius [F,N]): ``required_gap``,
    lowered to the gap their hand-over nodes (the last nodes) already have less ``INHERITED_MM``."""
    need = required_gap(system_a, system_b)
    last = float(np.linalg.norm(xa[0, -1] - xb[0, -1]) - outer_a[0, -1] - outer_b[0, -1])
    return min(need, last - INHERITED_MM)


RANK = {"aorta": 0, "pulmonary_artery": 1, "svc": 2, "ivc": 2, "pulmonary_vein": 3}
"""Precedence of the systems (low first): a tube keeps clear of the whole of every system before it,
including the patient's vessels beyond the hand-overs, and the systems after it yield to it."""


@dataclass
class Fields:
    """Obstacles of the position: callables from chest-mm numpy points [P,3] to signed distances
    (negative inside) of the swept heart, rigid tissue and airway; far vessels as spheres (center
    [M,3], outer radius [M], system name [M], owner port index [M])."""

    heart: object
    rigid: object
    airway: object
    far_centre: np.ndarray
    far_radius: np.ndarray
    far_system: np.ndarray
    far_owner: np.ndarray
    device: str = "cpu"
    gates: dict | None = None
    """Optional ``{artery: SurfaceGate}`` (``vessel_tubes_surface``): the clearance of an artery on
    its actual surface, which ``vessel_tubes_build.hard_violation`` and the figures use."""
    neighbours: dict | None = None
    """Optional ``{name: callable}`` of the clearance of an artery from its neighbours
    (``vessel_tubes_build.neighbour_clearance``), by ``HeartEnd.heart_field``."""

    def higher_far(self, owner, system):
        """(center [M,3], outer radius [M]) of the far vessel spheres of the systems that come
        before ``system`` in ``RANK`` and are not owned by port ``owner``."""
        rank = RANK[system]
        use = (self.far_owner != owner) & np.array(
            [RANK.get(s, 99) < rank for s in self.far_system], bool
        )
        return self.far_centre[use], self.far_radius[use]

    def far_gap(self, x, owner, system):
        """Gap (mm, positive = clear) of points ``x`` [..., 3] to the far vessels of higher
        precedence (``inf`` where there are none), on the device of the fields."""
        import torch

        c, r = self.higher_far(owner, system)
        shape = x.shape[:-1]
        if not len(c) or not x.size:
            return np.full(shape, np.inf)
        pts = x.reshape(-1, 3)
        lo, hi = pts.min(0) - float(r.max()) - 40.0, pts.max(0) + float(r.max()) + 40.0
        near = ((c >= lo) & (c <= hi)).all(1)
        c, r = c[near], r[near]
        if not len(c):
            return np.full(shape, np.inf)
        dev = torch.device(self.device)
        cc = torch.as_tensor(c, dtype=torch.float32, device=dev)
        rr = torch.as_tensor(r, dtype=torch.float32, device=dev)
        out = np.empty(len(pts))
        step = max(1, int(3e7 // len(c)))
        for a in range(0, len(pts), step):
            pp = torch.as_tensor(pts[a : a + step], dtype=torch.float32, device=dev)
            out[a : a + step] = (torch.cdist(pp, cc) - rr[None]).min(1).values.cpu().numpy()
        return out.reshape(shape)

    def field_distance(self, name, x):
        shape = x.shape[:-1]
        field = self.neighbours[name] if self.neighbours and name in self.neighbours else None
        d = (field or getattr(self, name))(np.ascontiguousarray(x.reshape(-1, 3)))
        return np.asarray(d, np.float64).reshape(shape)


def heart_need(fields, heart, x, outer, inherit):
    """What is asked of a tube against the heart: ``-HEART_TOLERANCE_MM``, lowered
    (``inherit="hand_over"``) to the contact the patient's own vessel already has at the hand-over
    (the last node) less ``INHERITED_MM``; ``"none"``: not lowered."""
    if inherit == "none":
        return -HEART_TOLERANCE_MM
    last = float(fields.field_distance(heart, x[:1, -1:])[0, 0] - outer[0, -1])
    return min(-HEART_TOLERANCE_MM, last - INHERITED_MM)


def own_gaps(fields, owner, system, x, outer, exempt, heart="heart", inherit="hand_over"):
    """Gaps (mm, positive = clear) of nodes ``x`` [F,N,3] with outer radius ``outer`` [F,N] to the
    swept heart (nodes with ``exempt`` [N] True are the tube's own mouth or root and are skipped,
    value +inf), bone, airway and the far vessels not owned by port ``owner``."""
    out = {}
    d = fields.field_distance(heart, x) - outer
    out["heart"] = np.where(exempt[None], np.inf, d)
    out["rigid"] = fields.field_distance("rigid", x) - outer
    out["airway"] = fields.field_distance("airway", x) - outer
    # what is asked: the heart tolerance, a millimetre to bone and airway (lowered to the gap the
    # patient's own vessel has at the hand-over, the last node), none to the far vessels
    out["need"] = {
        "heart": heart_need(fields, heart, x, outer, inherit),
        "rigid": min(CLEARANCE_MM, float(out["rigid"][0, -1]) - INHERITED_MM),
        "airway": min(CLEARANCE_MM, float(out["airway"][0, -1]) - INHERITED_MM),
        "far": 0.0,
    }
    if len(fields.far_centre):
        use = fields.far_owner != owner
        c, r, sy = fields.far_centre[use], fields.far_radius[use], fields.far_system[use]
        need = np.array([required_gap(system, s) for s in sy])
        last = np.linalg.norm(x[0, -1] - c, axis=-1) - r - outer[0, -1]
        need = np.minimum(need, last - INHERITED_MM)  # contacts of the patient at the hand-over
        gap = np.full(x.shape[:2], np.inf)
        for a in range(0, len(c), 512):
            dd = np.linalg.norm(x[:, :, None, :] - c[None, None, a : a + 512], axis=-1)
            g = dd - r[None, None, a : a + 512] - outer[:, :, None] - need[None, None, a : a + 512]
            gap = np.minimum(gap, g.min(-1))
        out["far"] = gap
    else:
        out["far"] = np.full(x.shape[:2], np.inf)
    if system in vt.SURFACE_SYSTEMS:  # the whole of every system of higher precedence
        out["far_higher"] = fields.far_gap(x, owner, system) - outer
        out["need"]["far_higher"] = min(
            CLEARANCE_MM, float(out["far_higher"][0, -1]) - INHERITED_MM
        )
    return out


def hard_gaps(
    fields, x, outer, exempt, owner=None, system=None, heart="heart", inherit="hand_over"
):
    """Gaps (mm, positive = clear) of nodes ``x`` [F,N,3] with outer radius ``outer`` [F,N] to the
    swept heart (``exempt`` [N] nodes skipped) and to bone, the two obstacles that no tube may
    penetrate and that do not yield (the patient's soft structures and vessels are displaced by the
    tubes), and what is asked of them. With ``owner`` and ``system`` of a vein, also ``far``: the
    gap to the whole of every system of higher precedence (the arteries and caval veins with their
    patient's vessels beyond the hand-overs); no tube passes through them."""
    heart_gap = np.where(exempt[None], np.inf, fields.field_distance(heart, x) - outer)
    rigid = fields.field_distance("rigid", x) - outer
    need = {
        "heart": heart_need(fields, heart, x, outer, inherit),
        "rigid": min(CLEARANCE_MM, float(rigid[0, -1]) - INHERITED_MM),
    }  # the contact of the patient's own vessel at the hand-over is not charged to the tube
    out = {"heart": heart_gap, "rigid": rigid, "need": need}
    if system is not None and system in vt.SURFACE_SYSTEMS:
        far = fields.far_gap(x, owner, system) - outer
        out["far"] = far
        need["far"] = min(CLEARANCE_MM, float(far[0, -1]) - INHERITED_MM)
    return out


def violations(gaps):
    """Largest violation (mm, positive) of every own gap against its requirement."""
    out = {}
    for key, need in gaps["need"].items():
        g = gaps[key]
        out[key] = float(max(need - g.min(), 0.0)) if np.isfinite(g.min()) else 0.0
    return out


def yield_lumen(radius, arc, centre_arc, deficit_mm):
    """Radius [F,N] with a smooth local reduction of up to ``deficit_mm`` (limited to the radius
    times ``1 - MIN_LUMEN_FRACTION``) centered at ``centre_arc`` over ``YIELD_SPAN_MM``; returns
    the new radius and the reduction applied (mm)."""
    w = vt.smoothstep(1.0 - np.abs(arc - centre_arc) / YIELD_SPAN_MM)
    cut = np.minimum(deficit_mm, (1.0 - MIN_LUMEN_FRACTION) * radius.min())
    return np.maximum(radius - cut * w[None], MIN_LUMEN_FRACTION * radius), float(cut)
