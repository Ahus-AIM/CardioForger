"""Vessel tubes: the great vessels near the heart as minimum-bending curves, in closed form.

A *tube* is the free segment of one vessel: one smooth curve from the heart end (position and
direction of the heart at every cardiac frame) to the hand-over on the patient's own vessel
(position and tangent of the patient's centerline at a station). The curve is a cubic Hermite
curve whose two end-tangent magnitudes minimize the bending energy at a fixed vessel length
(``vessel_curves``); the choice of the hand-over station, of a vein's entry point and direction,
and of the aortic collar is a deterministic scan of the same energy (``vessel_tubes_build``). The
curve is re-evaluated at each frame from the moving heart end. Beyond the hand-over the vessel is
the patient's, untouched.

This module holds the plain-array parts: the patient's centerline as a ``Chain`` (resampled,
smoothed, with its calibre), the heart end, the radius profile along the free segment, the nodes
of a tube per frame and the graph of the nodes for the signed-distance machinery. It reads no
model.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import torch

from cardioforger.anatomy import vessel_curves as vc

FORMAT = "vessel-tubes-v1"
CONSTRUCTION = "minimum-bending-hermite-v1"
SPACING_MM = 2.0
EXTENSION_NODES = 3
"""Nodes of the patient's own centreline carried beyond the hand-over: the tube is united with the
old body, which the replaced zone removes up to ``REPLACED_BEYOND_MM`` past the hand-over."""
REPLACED_BEYOND_MM = 5.0
CENTRELINE_SIGMA_MM = 3.0
"""Gaussian smoothing (along arc length) of the patient's resampled centreline: the CT centreline
jitters by a few tenths of a millimetre, which at 2 mm spacing is a curvature far above any
vessel's own."""
RADIUS_SIGMA_MM = 2.0
SURFACE_SYSTEMS = ("pulmonary_vein", "svc", "ivc")
"""Systems whose wall is a zero-thickness surface (flag); lung branches follow their system."""
VOLUMETRIC_SYSTEMS = ("aorta", "pulmonary_artery")
FOLLOW_MM = 25.0
"""Length over which a branch rooted inside a tube follows the tube's displacement."""


# ------------------------------------------------------------------------------ the patient
def resample_polyline(points, spacing_mm, length_mm=None):
    """Points at equal arc spacing along a polyline (first point kept); returns (points, arc)."""
    p = np.asarray(points, np.float64)
    seg = np.linalg.norm(np.diff(p, axis=0), axis=1)
    s = np.concatenate([[0.0], np.cumsum(seg)])
    end = s[-1] if length_mm is None else min(length_mm, s[-1])
    t = np.arange(0.0, end + 1e-9, spacing_mm)
    return np.stack([np.interp(t, s, p[:, d]) for d in range(3)], 1), t


def _gaussian_weights(sigma_mm, spacing_mm, limit=None):
    g = max(int(np.ceil(3 * sigma_mm / spacing_mm)), 1)
    if limit is not None:
        g = min(g, limit)
    w = np.exp(-0.5 * (np.arange(-g, g + 1) * spacing_mm / sigma_mm) ** 2)
    return g, w / w.sum()


def smooth_centreline(points, spacing_mm, sigma_mm=CENTRELINE_SIGMA_MM):
    """Gaussian smoothing of equally spaced points [K,3] (ends reflected through themselves, so
    a straight end stays straight; the positions move by a few tenths of a millimetre)."""
    p = np.asarray(points, np.float64)
    if len(p) < 5:
        return p.copy()
    g, w = _gaussian_weights(sigma_mm, spacing_mm, len(p) - 1)
    pad = np.concatenate([2 * p[:1] - p[1 : g + 1][::-1], p, 2 * p[-1:] - p[-g - 1 : -1][::-1]])
    return np.stack([np.convolve(pad[:, d], w, mode="valid") for d in range(3)], 1)


def smooth_values(values, spacing_mm, sigma_mm=RADIUS_SIGMA_MM):
    """Gaussian smoothing of equally spaced scalars (ends replicated)."""
    v = np.asarray(values, np.float64)
    if len(v) < 3:
        return v.copy()
    g, w = _gaussian_weights(sigma_mm, spacing_mm)
    return np.convolve(np.pad(v, g, mode="edge"), w, mode="valid")


def fill_gaps(values):
    """Linear interpolation across NaN entries (the nearest value beyond the ends)."""
    v = np.asarray(values, np.float64).copy()
    ok = np.isfinite(v)
    if not ok.any():
        return v
    idx = np.arange(len(v))
    return np.interp(idx, idx[ok], v[ok])


@dataclass(frozen=True, eq=False)
class Chain:
    """The patient's centerline of one vessel, resampled every ``SPACING_MM`` of arc length from
    its first node, smoothed, with the lumen radius (the body's own section where it is known) and
    the wall thickness. ``arc_mm`` is the distance from the first node along the vessel."""

    name: str
    system: str
    arc_mm: np.ndarray
    position_mm: np.ndarray
    tangent: np.ndarray
    curvature: np.ndarray
    """Curvature vector [K,3] (1/mm) of the smoothed centreline."""
    radius_mm: np.ndarray
    wall_mm: np.ndarray

    @property
    def n(self):
        return len(self.arc_mm)

    @property
    def length_mm(self):
        return float(self.arc_mm[-1])

    def at(self, name, s):
        """Interpolated attribute ``name`` at arc ``s`` (scalar or array); tangents renormalized."""
        a = getattr(self, name)
        s = np.clip(np.asarray(s, np.float64), 0.0, self.arc_mm[-1])
        if a.ndim == 1:
            return np.interp(s, self.arc_mm, a)
        out = np.stack([np.interp(s, self.arc_mm, a[:, d]) for d in range(a.shape[1])], -1)
        return out / np.linalg.norm(out, axis=-1, keepdims=True) if name == "tangent" else out


def make_chain(name, system, points, radius_mm, wall_mm, *, length_mm=None, section_mm=None):
    """A ``Chain`` of the polyline ``points`` [K,3] with per-point ``radius_mm``, ``wall_mm`` (and
    the section radius where known, NaN elsewhere: it then falls back on ``radius_mm``)."""
    p = np.asarray(points, np.float64)
    seg = np.linalg.norm(np.diff(p, axis=0), axis=1)
    s_in = np.concatenate([[0.0], np.cumsum(seg)])
    q, arc = resample_polyline(p, SPACING_MM, length_mm)
    if len(arc) < 2:
        raise ValueError(
            f"vessel {name!r}: a centreline of {s_in[-1]:.2f} mm (to {length_mm} mm) holds fewer "
            f"than two samples at {SPACING_MM} mm; it cannot be a chain"
        )
    r_in = np.broadcast_to(np.asarray(radius_mm, np.float64), (len(p),)).copy()
    if section_mm is not None:
        sec = np.asarray(section_mm, np.float64)
        r_in = np.where(np.isfinite(sec), sec, r_in)
    r = smooth_values(np.interp(arc, s_in, fill_gaps(r_in)), SPACING_MM)
    w = np.interp(arc, s_in, np.broadcast_to(np.asarray(wall_mm, np.float64), (len(p),)))
    q = smooth_centreline(q, SPACING_MM)
    t = np.gradient(q, arc, axis=0)
    t /= np.maximum(np.linalg.norm(t, axis=1, keepdims=True), 1e-12)
    dt = np.gradient(t, arc, axis=0)
    return Chain(name, system, arc, q, t, dt, r, w)


def graph_chain(graph, vessel_name, *, arclength, root_node=None, length_mm=None, section_mm=None):
    """The ``Chain`` of graph vessel ``vessel_name``: its nodes in order of ``arclength`` (the
    distance of every node from the port, ``graph.arclength_from``); a branch starts at its parent
    node ``root_node``. ``section_mm``: the body's section radius per graph node (NaN where
    unknown)."""
    names = [v.name for v in graph.vessels]
    u = names.index(vessel_name)
    ids = np.nonzero((graph.vessel == u) & np.isfinite(arclength))[0]
    ids = ids[np.argsort(arclength[ids])]
    pts = graph.position_mm[ids].astype(np.float64)
    rad = graph.radius_mm[ids].astype(np.float64)
    wall = graph.wall_mm[ids].astype(np.float64)
    sec = None if section_mm is None else np.asarray(section_mm, np.float64)[ids]
    if root_node is not None:
        pts = np.vstack([graph.position_mm[root_node].astype(np.float64)[None], pts])
        rad = np.concatenate([[rad[0]], rad])
        wall = np.concatenate([[wall[0]], wall])
        if sec is not None:
            sec = np.concatenate([[sec[0]], sec])
    return make_chain(
        vessel_name, graph.vessels[u].system, pts, rad, wall, length_mm=length_mm, section_mm=sec
    )


# ------------------------------------------------------------------------------ the heart end
@dataclass(frozen=True)
class HeartEnd:
    """The heart side of one tube for ``F`` frames (chest millimetres)."""

    centre_mm: np.ndarray
    """[F,3] position where the tube leaves the heart."""
    direction: np.ndarray
    """[F,3] unit direction, pointing away from the heart."""
    radius_mm: np.ndarray
    """[F] lumen radius at the heart end."""
    wall_mm: np.ndarray
    """[F] wall thickness at the heart end."""
    transition_mm: float
    """Arc length over which radius and wall run to the patient's values."""
    exempt_mm: float = 0.0
    """The tube may lie inside the swept heart for this arc length (its own root or mouth)."""
    kind: str = "ring"
    """``ring`` of an artery or ``entry`` of a vein."""
    heart_field: str = "heart"
    """Name of the heart field the tube is checked against (``vessel_tubes_clear.Fields``):
    ``heart``, the swept envelope, or the distance to the points of the tube's neighbours
    (``Fields.neighbours``, an artery's)."""
    inherit: str = "hand_over"
    """What the heart clearance asked of the tube is lowered to: ``hand_over``, the contact the
    patient's own vessel has at the last node (``vessel_tubes_clear.INHERITED_MM``), or ``none``."""

    def __post_init__(self):
        d = np.asarray(self.direction, np.float64)
        object.__setattr__(self, "centre_mm", np.asarray(self.centre_mm, np.float64))
        object.__setattr__(self, "direction", d / np.linalg.norm(d, axis=-1, keepdims=True))
        object.__setattr__(self, "radius_mm", np.asarray(self.radius_mm, np.float64))
        object.__setattr__(self, "wall_mm", np.asarray(self.wall_mm, np.float64))


# ------------------------------------------------------------------------------ the profile
def smoothstep(u):
    u = np.clip(u, 0.0, 1.0)
    return 3 * u**2 - 2 * u**3


def radius_profile(arc_mm, r_start, r_end, transition_mm):
    """Radius (or wall) along the free segment: ``r_start`` [...] at the heart end, ``r_end`` from
    ``transition_mm`` on, a smoothstep between (flat slope at both ends, so monotone). Returns
    [..., len(arc)]."""
    w = smoothstep(np.asarray(arc_mm, np.float64) / max(transition_mm, 1e-9))
    return np.asarray(r_start, np.float64)[..., None] * (1 - w) + r_end * w


VEIN_WALL_MM = 0.9
"""Thickness drawn for the vein wall proper (media and adventitia of a pulmonary or caval vein are
a few tenths of a millimetre; a shell of the 0.5 mm raster of the audits is closed only from about
0.9 mm, two voxels, so the drawn wall is that thick along the whole free segment)."""
MUSCLE_ABOVE_MM = 1.2
"""A vein wall thicker than this is atrial muscle (the sleeve): ``vessel_sdf.classify``."""
SLEEVE_MM = {"pulmonary_vein": 8.0, "svc": 14.0, "ivc": 14.0}
"""Length of the atrial muscle sleeve of a vein from the mouth. Human pulmonary-vein sleeves
average 6.3 mm and reach beyond 10 mm, thinning from about 2.6 mm at the venoatrial junction to
0.1-0.2 mm (Anat Sci Int / Surg Radiol Anat 2020, doi 10.1007/s00276-020-02473-z); atrial muscle
extends into the caval veins 13.7 mm (superior) and 14.6 mm (inferior) on average, 1.2 mm thick
(Heart 2004, PMC1729909)."""


FLARE_MM = 3.0
"""Atrial muscle added to the wall at the mouth of a vein, tapering to nothing over the sleeve: the
wedge between the tube's wall and the atrial wall that the carve of the mouth leaves (fat against
atrial blood in ``model-r10-c``) is closed by atrial wall, so that the chamber blood borders muscle
only. It fills only empty voxels: native tissue and blood keep their place."""


def vein_wall_profile(arc_mm, wall_mouth_mm, system, length_mm, flare_mm=FLARE_MM):
    """Wall thickness [..., N] along a vein tube: the atrial wall at the mouth (``wall_mouth_mm``
    [...]) tapering to ``VEIN_WALL_MM`` over the sleeve (atrial muscle where it is thicker than
    ``MUSCLE_ABOVE_MM``), and the vein wall at that thickness from there to the hand-over: the wall
    is continuous along the whole free segment and runs out only over the extension nodes beyond
    the hand-over (``EXTENSION_NODES``), where the patient's own vein has a surface wall."""
    arc = np.asarray(arc_mm, np.float64)
    sleeve = min(SLEEVE_MM[system], 0.6 * length_mm)
    w0 = np.maximum(np.asarray(wall_mouth_mm, np.float64), VEIN_WALL_MM)[..., None] + flare_mm
    return VEIN_WALL_MM + (w0 - VEIN_WALL_MM) * (1.0 - smoothstep(arc / max(sleeve, 1e-9)))


NATIVE_ROOT_TAPER_MIN_MM = 4.0
"""Shortest run over which the wall of a vein tube that continues a native root thins from the
root's wall to the vein wall."""


def native_root_wall_profile(arc_mm, wall_port_mm, system, root_length_mm):
    """Wall thickness [..., N] along a vein tube that continues a native root (a mesh whose vein
    leaves the atrium as a tube of its own): the root's wall at the port (``wall_port_mm`` [...],
    atrial muscle of the mesh, thicker than ``MUSCLE_ABOVE_MM``) thinning to ``VEIN_WALL_MM`` with
    no step at the port, over what is left of the muscle sleeve of the system after the root
    (``SLEEVE_MM`` less the root's length from its lid), at least ``NATIVE_ROOT_TAPER_MIN_MM``."""
    arc = np.asarray(arc_mm, np.float64)
    taper = max(SLEEVE_MM[system] - float(root_length_mm), NATIVE_ROOT_TAPER_MIN_MM)
    w0 = np.maximum(np.asarray(wall_port_mm, np.float64), VEIN_WALL_MM)[..., None]
    return VEIN_WALL_MM + (w0 - VEIN_WALL_MM) * (1.0 - smoothstep(arc / taper))


def extension_wall(vein_wall_mm, n):
    """Wall [n] of the ``n`` extension nodes of a vein beyond its hand-over: the vein wall running
    out to nothing at the end (the patient's own vein has a surface wall)."""
    k = np.arange(1, n + 1) / (n + 1)
    return vein_wall_mm * (1.0 - smoothstep(k))


# ------------------------------------------------------------------------------ nodes
@dataclass
class Tube:
    """One solved tube: nodes of every frame, the structure and the figures of the solution.

    Node order: the free segment from the heart end to the hand-over (``n_free`` nodes, the last
    one on the patient's centerline), ``EXTENSION_NODES`` nodes of the patient's own centerline
    beyond it, then the nodes of the followers (branches of the patient that are rooted inside the
    replaced zone, shifted by the tube's displacement and returning to their own course)."""

    name: str
    system: str
    surface_wall: bool
    vessel_names: tuple
    position_mm: np.ndarray  # [F,N,3]
    radius_mm: np.ndarray  # [F,N]
    wall_mm: np.ndarray  # [F,N]
    parent: np.ndarray  # [N] (-1 for the root)
    vessel: np.ndarray  # [N]
    arc_mm: np.ndarray  # [N] arc from the heart end at the first frame
    n_free: int
    figures: dict = field(default_factory=dict)

    @property
    def n(self):
        return self.position_mm.shape[1]


# ------------------------------------------------------------------------------ the curve
def _t(a, device, dtype=torch.float64):
    return torch.as_tensor(np.asarray(a), device=device, dtype=dtype)


def solve_frames(p0, t0, p1, t1, l_ref, device="cpu", a_first=None):
    """Tangent magnitudes of the tube for every frame. Frame 0 (end diastole) is the rest shape: the
    scan of ``vessel_curves`` at the vessel's own length ``l_ref`` (or ``a_first``, the magnitudes
    ``(a0, a1)`` already found for it). The other frames minimize the same objective about the
    length of the rest shape with the axial stiffness ``DYNAMIC_STIFFNESS``, starting from the
    magnitudes of frame 0. ``p0``, ``t0`` [F,3]; the hand-over ``p1``, ``t1`` [3]. Returns ``a0,
    a1`` [F] (numpy)."""
    p0, t0 = _t(p0, device), _t(t0, device)
    f = len(p0)
    p1, t1, lr = _t(p1, device), _t(t1, device), _t(l_ref, device)
    if a_first is None:
        first = vc.solve_rest(p0[:1], t0[:1], p1[None], t1[None], lr[None])
        a0, a1 = first["a0"], first["a1"]
    else:
        a0, a1 = _t([a_first[0]], device), _t([a_first[1]], device)
    if f > 1:
        b1, b2 = vc.controls(p0[:1], t0[:1], a0, p1[None], t1[None], a1)
        rest_length, _, _ = vc.length_energy(p0[:1], b1, b2, p1[None])
        rest = vc.solve_magnitudes(
            p0[1:], t0[1:], p1.expand(f - 1, 3), t1.expand(f - 1, 3), rest_length.expand(f - 1),
            start=torch.stack([a0, a1], -1).expand(f - 1, 2), k_s=vc.DYNAMIC_STIFFNESS,
        )  # fmt: skip
        a0, a1 = torch.cat([a0, rest["a0"]]), torch.cat([a1, rest["a1"]])
    return a0.cpu().numpy(), a1.cpu().numpy()


def curve_nodes(p0, t0, a0, p1, t1, a1, n, device="cpu", bump_dir=None, bump_mm=0.0,
                bump_centre=0.5, bump_half_width=0.5):  # fmt: skip
    """Nodes [F,n,3] at equal arc-length fractions of each frame's curve, the lengths [F] and the
    curve parameters [F,n]. ``bump_dir`` [3] and ``bump_mm`` add a local offset of the curve (the
    displaced interior control point of ``vessel_curves.bump_at``, centered at the parameter
    ``bump_centre`` over ``bump_half_width``) that a neighbor of higher precedence asks for."""
    p0, t0, p1, t1 = _t(p0, device), _t(t0, device), _t(p1, device), _t(t1, device)
    f = len(p0)
    p1, t1 = p1.expand(f, 3), t1.expand(f, 3)
    a0, a1 = _t(a0, device), _t(a1, device)
    frac = torch.linspace(0.0, 1.0, n, device=device, dtype=torch.float64)
    u, total = vc.arc_parameters(p0, t0, a0, p1, t1, a1, frac)
    x = vc.points(p0, t0, a0, p1, t1, a1, u)
    if bump_dir is not None and bump_mm:
        x = x + bump_mm * vc.bump_at(u, bump_centre, bump_half_width)[..., None] * _t(
            bump_dir, device
        )
    return x.cpu().numpy(), total.cpu().numpy(), u.cpu().numpy()


def curvature_along(p0, t0, a0, p1, t1, a1, u, device="cpu", bump_dir=None, bump_mm=0.0,
                    bump_centre=0.5, bump_half_width=0.5):  # fmt: skip
    """Curvature magnitude [F,Q] (1/mm) of the curves at parameters ``u`` [F,Q], with the local
    offset of ``curve_nodes`` when there is one."""
    p0, t0, p1, t1 = _t(p0, device), _t(t0, device), _t(p1, device), _t(t1, device)
    f = len(p0)
    args = (p0, t0, _t(a0, device), p1.expand(f, 3), t1.expand(f, 3), _t(a1, device), _t(u, device))
    if bump_dir is not None and bump_mm:
        k = vc.curvature_vector_offset(*args, bump_dir, bump_mm, bump_centre, bump_half_width)
    else:
        k = vc.curvature_vector(*args)
    return k.norm(dim=-1).cpu().numpy()


def _node_to_segments(xa, xb, rb):
    """Distance [F,A,B-1] of nodes ``xa`` [F,A,3] to the segments of ``xb`` [F,B,3] and the radius
    ``rb`` [F,B] interpolated at the nearest point of each segment."""
    a = xb[:, :-1]
    ab = xb[:, 1:] - a
    den = np.maximum((ab**2).sum(-1), 1e-9)
    ap = xa[:, :, None] - a[:, None]
    t = np.clip((ap * ab[:, None]).sum(-1) / den[:, None], 0, 1)
    d = np.linalg.norm(ap - t[..., None] * ab[:, None], axis=-1)
    r = rb[:, None, :-1] * (1 - t) + rb[:, None, 1:] * t
    return d, r


def pair_gap(xa, ra, xb, rb):
    """Smallest gap between two chains of nodes with radii (outer radii), per frame [F]: distance
    of the nodes of each chain to the segments of the other minus the radii."""
    d1, r1 = _node_to_segments(xa, xb, rb)
    d2, r2 = _node_to_segments(xb, xa, ra)
    g1 = (d1 - r1 - ra[:, :, None]).reshape(len(xa), -1).min(1)
    g2 = (d2 - r2 - rb[:, :, None]).reshape(len(xa), -1).min(1)
    return np.minimum(g1, g2)
