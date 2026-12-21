"""The length rule of a tube: how far out the free segment has to run, before anything else.

A tube turns from the direction of the heart end to the direction of the patient's own vessel. A
smooth curve that turns by ``theta`` with a radius of curvature of at least ``BEND_LIMIT`` lumen
radii needs a length of about ``BEND_LIMIT * r * theta`` plus what the lateral offset between the
two ends needs, so the hand-over station is not a free choice among stations of least energy: it is
the nearest station at which the plain minimum-bending curve (``vessel_curves``, the length held to
the chord of the ends by a weak stretch term, never to the patient's own length) keeps its radius of
curvature over the local lumen radius at the limit in every frame of the beat, and its length within
``LENGTH_CHANGE_LIMIT`` of end diastole. There is no search over neighbors and no penalty: every
function here is a closed-form evaluation of one curve, batched, deterministic and independent of
the order of the batch.

The radius that the curvature is compared with is the radius profile of the tube
(``vessel_tubes.radius_profile``: the end radius at the heart end running to the patient's calibre
over the transition length).
"""

from __future__ import annotations

import numpy as np
import torch

from cardioforger.anatomy import vessel_curves as vc

BEND_LIMIT = 2.0
"""Least radius of curvature over lumen radius along a free segment."""
LIMIT_MARGIN = 1.03
"""The scans look for a ratio of the limit times this: the figure of the finished tube is read at
its nodes, a few per cent off the sampled curve of the scan."""
LENGTH_CHANGE_LIMIT = 0.20
"""Largest length change of a tube over the beat against end diastole."""
REST_STIFFNESS = 100.0
"""``k_s`` of the rest curve about the chord of its ends: a straight tube keeps its length, a bend
lengthens the curve only as far as ``J`` says (a turn of 90 degrees over the chord costs 2.5 of
bending against 1 for an extension of 10 per cent)."""
DYNAMIC_STIFFNESS = 100.0
"""``k_s`` of the frames of the beat, about the rest length scaled by the chord of the frame."""
CURVE_SAMPLES = 41
STATION_STEP_MM = 1.0


def _t(a, device="cpu"):
    return torch.as_tensor(np.asarray(a), device=device, dtype=torch.float64)


def smoothstep_t(u):
    u = u.clamp(0.0, 1.0)
    return 3 * u**2 - 2 * u**3


def curve_figures(p0, t0, a0, p1, t1, a1, r0, r1, transition_mm, n=CURVE_SAMPLES):
    """Length ``L`` [...] of the Bezier curve and its least radius of curvature over lumen radius
    ``Rc / r`` [...], with the radius running from ``r0`` to ``r1`` by a smoothstep over
    ``min(transition_mm, L)`` of arc (the radius profile of the tube, at least 0.3 mm)."""
    u = torch.linspace(0.0, 1.0, n, device=p0.device, dtype=p0.dtype).expand(*p0.shape[:-1], n)
    x = vc.points(p0, t0, a0, p1, t1, a1, u)
    kap = vc.curvature_vector(p0, t0, a0, p1, t1, a1, u).norm(dim=-1)
    seg = (x[..., 1:, :] - x[..., :-1, :]).norm(dim=-1)
    arc = torch.cat([torch.zeros_like(seg[..., :1]), seg.cumsum(-1)], -1)
    length = arc[..., -1]
    trans = torch.minimum(torch.as_tensor(transition_mm, dtype=p0.dtype, device=p0.device), length)
    w = smoothstep_t(arc / trans.clamp(min=1e-9)[..., None])
    r = r0[..., None] * (1 - w) + r1[..., None] * w
    ratio = 1.0 / (kap.clamp(min=1e-9) * r.clamp(min=0.3))
    return length, ratio.amin(-1)


def _profile(r0, r1, transition_mm, shape, weighted):
    """``(r0, r1, transition)`` tensors of the given batch shape for ``vessel_curves``, or None."""
    if not weighted:
        return None
    device = r0.device if isinstance(r0, torch.Tensor) else "cpu"

    def f(v):
        return torch.as_tensor(v, dtype=torch.float64, device=device).expand(shape)

    return f(r0), f(r1), f(transition_mm)


def solve_rest(p0, t0, p1, t1, k_s=REST_STIFFNESS, profile=None):
    """Tangent magnitudes of the minimum-bending curves [...] with the length held to the chord of
    the ends by the stretch term of stiffness ``k_s``."""
    chord = (p1 - p0).norm(dim=-1)
    return vc.solve_magnitudes(p0, t0, p1, t1, chord, k_s=k_s, scan_stiffness=k_s, profile=profile)


def solve_frames(p0, t0, p1, t1, a_rest, l_rest, k_s=DYNAMIC_STIFFNESS, profile=None):
    """Magnitudes [F,2] of the frames 1.. (``p0``, ``t0`` [F,3] the heart end of every frame,
    frame 0 the rest shape; ``p1``, ``t1`` [3]), each about the rest length scaled by the chord of
    its frame, starting from the rest magnitudes ``a_rest`` [2]."""
    f = len(p0)
    p1f, t1f = p1.expand(f - 1, 3), t1.expand(f - 1, 3)
    chord = (p1f - p0[1:]).norm(dim=-1)
    chord0 = (p1 - p0[0]).norm()
    l_ref = l_rest * chord / chord0
    out = vc.solve_magnitudes(
        p0[1:], t0[1:], p1f, t1f, l_ref, start=a_rest.expand(f - 1, 2), k_s=k_s,
        scan_stiffness=k_s, profile=profile,
    )  # fmt: skip
    return out["a0"], out["a1"]


def beat_curves(p0, t0, p1, t1, k_rest=REST_STIFFNESS, k_dyn=DYNAMIC_STIFFNESS, radii=None):
    """Magnitudes ``a0``, ``a1`` [F] of the tube for every frame (frame 0 the rest curve). ``p0``,
    ``t0`` [F,3], ``p1``, ``t1`` [3] (torch, float64); ``radii = (r0 [F], r1, transition_mm)``
    gives the bending energy in units of the lumen radius."""
    f = len(p0)

    def pr(n, sl):
        return None if radii is None else _profile(radii[0][sl], radii[1], radii[2], (n,), True)

    rest = solve_rest(p0[:1], t0[:1], p1[None], t1[None], k_rest, pr(1, slice(0, 1)))
    a0, a1 = rest["a0"], rest["a1"]
    if len(p0) > 1:
        a_rest = torch.stack([a0[0], a1[0]])
        b1, b2 = vc.controls(p0[:1], t0[:1], a0, p1[None], t1[None], a1)
        length0, _, _ = vc.length_energy(p0[:1], b1, b2, p1[None])
        d0, d1 = solve_frames(p0, t0, p1, t1, a_rest, length0[0], k_dyn, pr(f - 1, slice(1, None)))
        a0, a1 = torch.cat([a0, d0]), torch.cat([a1, d1])
    return a0, a1


def station_figures(p0, t0, p1, t1, r0, r1, transition_mm, k_rest=REST_STIFFNESS,
                    k_dyn=DYNAMIC_STIFFNESS, weighted=True):  # fmt: skip
    """The figures of the tube from the heart end of the beat (``p0``, ``t0``, ``r0`` [F,...]) to
    the hand-over ``p1``, ``t1``, ``r1`` (scalars/vectors): minimum ``Rc / r`` over all frames,
    the length of every frame [F] and the magnitudes. One station."""
    a0, a1 = beat_curves(
        p0, t0, p1, t1, k_rest, k_dyn, (r0, r1, transition_mm) if weighted else None
    )
    f = len(p0)
    length, ratio = curve_figures(
        p0, t0, a0, p1.expand(f, 3), t1.expand(f, 3), a1, r0, r1.expand(f), transition_mm
    )
    return {"a0": a0, "a1": a1, "length": length, "ratio": ratio}


def station_scan(p0, t0, r0, stations_p, stations_t, stations_r, transition_mm,
                 k_rest=REST_STIFFNESS, k_dyn=DYNAMIC_STIFFNESS, weighted=True):  # fmt: skip
    """``station_figures`` for every station of a list: returns ``ratio_min`` [S] (all frames),
    ``ratio_rest`` [S], ``length_change`` [S] (largest |L_f / L_0 - 1|) and the rest magnitudes."""
    out = {"ratio_min": [], "ratio_rest": [], "length_change": [], "length_rest": [], "a": []}
    for p1, t1, r1 in zip(stations_p, stations_t, stations_r, strict=True):
        dev = p0.device
        s = station_figures(
            p0,
            t0,
            _t(p1, dev),
            _t(t1, dev),
            r0,
            _t(r1, dev),
            transition_mm,
            k_rest,
            k_dyn,
            weighted,
        )
        out["ratio_min"].append(float(s["ratio"].min()))
        out["ratio_rest"].append(float(s["ratio"][0]))
        out["length_change"].append(float((s["length"] / s["length"][0] - 1.0).abs().max()))
        out["length_rest"].append(float(s["length"][0]))
        out["a"].append((float(s["a0"][0]), float(s["a1"][0])))
    return {k: np.asarray(v) for k, v in out.items()}
