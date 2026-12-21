"""Minimum-bending curves between two oriented ends in closed form (cubic Hermite / Bezier).

A free vessel segment is one smooth curve from the heart end (position ``p0``, unit direction
``t0`` pointing away from the heart) to the hand-over on the patient's vessel (position ``p1``,
unit tangent ``t1`` of the patient's centerline). The curve is the cubic Bezier

    B0 = p0,  B1 = p0 + a0 t0 / 3,  B2 = p1 - a1 t1 / 3,  B3 = p1,

so that position and direction are continuous at both ends and ``a0``, ``a1`` are the speeds of
the parameterisation there (the end-tangent magnitudes). Its bending energy

    E = integral of kappa^2 ds = integral of |c' x c''|^2 / |c'|^5 du

and its length ``L = integral of |c'| du`` follow from the derivatives of the polynomial, evaluated
by Gauss-Legendre quadrature. The two magnitudes are the only free parameters of a given pair of
ends. Bending alone would lengthen the curve without limit (the energy of an arc falls as its
length grows), so the vessel keeps its length: the objective is

    J = L_ref * E + k_s * (L / L_ref - 1)^2,

the bending energy in units of the reference length plus the stretch of an elastic wall, with the
reference length ``L_ref`` the vessel's own length between the ends (``vessel_tubes_build`` states
it per vessel). A curve that is already the patient's own arc has ``L = L_ref`` and the least J
among cubics: it is returned unchanged to the accuracy of the cubic (about 1e-5 of the radius of
a 45 degree arc).

``solve_magnitudes`` finds the minimizer by an exhaustive grid in ``(ln a0, ln a1)`` followed by
repeated zooms into the best cell: no iteration order, no random start, no penalty continuation;
identical inputs give identical curves. Everything is torch and batched over leading dimensions,
so a scan of thousands of candidate ends costs one call (device and dtype follow the inputs).
"""

from __future__ import annotations

import numpy as np
import torch

STRETCH_STIFFNESS = 1e5
"""``k_s`` of the objective at rest: the vessel keeps its own length to a few parts in a million
(a rest arc is returned unchanged); one radian of turn over the vessel costs about 1."""
SCAN_STIFFNESS = 300.0
"""``k_s`` of the broad scans and the first refinement stage."""
DYNAMIC_STIFFNESS = 300.0
"""``k_s`` of the frames of the beat about the length of the rest shape: an axial strain of 5 %
costs 0.75, as much as a turn of 50 degrees over the vessel, so the vessel gives in length before
it bends hard, within the limit of 20 % of the beat."""
GRID = 12
"""Points per magnitude of the first scan, geometric between ``MAG_LO`` and ``MAG_HI`` reference
lengths."""
MAG_LO, MAG_HI = 0.15, 2.5
SYMMETRY = 1e-3
"""Weight of ``ln(a0/a1)^2`` in J: the bending energy is nearly flat along the valley of equal
length (a rest arc is reproduced with either end faster to within 2e-4 of J), and this term picks
the symmetric member of it, so the minimiser is unique and moves continuously with the ends."""
SPEED_PRIOR = 1e-4
"""Weight of ``(ln a / L_ref)^2`` for each magnitude: among the curves of equal energy (any speed
along a straight line) the parameterisation closest to uniform speed, which keeps the curve
parameter proportional to arc length."""
QUAD_SCAN = 12
QUAD_FINE = 24


def _gauss(n, device, dtype):
    x, w = np.polynomial.legendre.leggauss(n)
    u = torch.as_tensor(0.5 * (x + 1.0), device=device, dtype=dtype)
    return u, torch.as_tensor(0.5 * w, device=device, dtype=dtype)


_CACHE: dict = {}


def quadrature(n, device, dtype):
    key = (n, str(device), dtype)
    if key not in _CACHE:
        _CACHE[key] = _gauss(n, device, dtype)
    return _CACHE[key]


def controls(p0, t0, a0, p1, t1, a1):
    """Bezier control points B1, B2 of the curve (B0 = p0, B3 = p1); ``a0``, ``a1`` [...]."""
    return p0 + (a0 / 3.0)[..., None] * t0, p1 - (a1 / 3.0)[..., None] * t1


def length_energy(p0, b1, b2, p1, n=QUAD_FINE, profile=None):
    """Length ``L`` [...] and bending energy ``E`` = integral of kappa^2 ds [...] (1/mm), and the
    largest curvature at the quadrature points (1/mm). With ``profile = (r0, r1, transition_mm)``
    (tensors broadcasting with ``L``) the energy is the bending in units of the lumen radius,
    ``E = integral of kappa^2 (r(s) / r_m)^2 ds`` with ``r_m = (r0 + r1) / 2`` and the radius
    running from ``r0`` to ``r1`` by a smoothstep over ``min(transition_mm, L)`` (the arc ``s`` of a
    point is taken as ``L u``): the same as the plain energy for a tube of one radius."""
    u, w = quadrature(n, p0.device, p0.dtype)
    d0, d1, d2 = b1 - p0, b2 - b1, p1 - b2
    u = u[:, None]
    c1 = 3.0 * (
        (1 - u) ** 2 * d0[..., None, :]
        + 2 * (1 - u) * u * d1[..., None, :]
        + u**2 * d2[..., None, :]
    )
    c2 = 6.0 * ((1 - u) * (d1 - d0)[..., None, :] + u * (d2 - d1)[..., None, :])
    speed = c1.norm(dim=-1).clamp(min=1e-9)
    cross = torch.cross(c1, c2, dim=-1).norm(dim=-1)
    kappa = cross / speed**3
    length = (speed * w).sum(-1)
    k2 = kappa**2
    if profile is not None:
        r0, r1, trans = profile
        arc = length[..., None] * u[:, 0]
        x = (arc / torch.minimum(trans, length)[..., None].clamp(min=1e-9)).clamp(0.0, 1.0)
        x = 3 * x**2 - 2 * x**3
        r = r0[..., None] * (1 - x) + r1[..., None] * x
        k2 = k2 * (r / (0.5 * (r0 + r1))[..., None]) ** 2
    return length, (k2 * speed * w).sum(-1), kappa.amax(-1)


def objective(p0, t0, p1, t1, a0, a1, l_ref, k_s=STRETCH_STIFFNESS, n=QUAD_SCAN):
    b1, b2 = controls(p0, t0, a0, p1, t1, a1)
    length, energy, _ = length_energy(p0, b1, b2, p1, n)
    prior = _prior(torch.log(a0), torch.log(a1), l_ref)
    j = l_ref * energy + k_s * (length / l_ref - 1.0) ** 2 + prior
    return j, length, energy


def _prior(x0, x1, l_ref):
    """The symmetry and speed terms of J for ``ln a0 = x0``, ``ln a1 = x1`` (broadcast together)."""
    ln = torch.log(l_ref)
    return SYMMETRY * (x0 - x1) ** 2 + SPEED_PRIOR * ((x0 - ln) ** 2 + (x1 - ln) ** 2)


def _grid_search(p0, t0, p1, t1, l_ref, lo, hi, k_s, n, one_sided, profile=None):
    """Best (ln a0, ln a1) on the product grid ``lo..hi`` per element; returns the logs, J, L, E."""
    shape = p0.shape[:-1]
    g = torch.linspace(0.0, 1.0, GRID, device=p0.device, dtype=p0.dtype)
    # lo/hi: [...,2] bounds of (ln a0, ln a1)
    x0 = lo[..., 0:1] + (hi[..., 0:1] - lo[..., 0:1]) * g
    x1 = lo[..., 1:2] + (hi[..., 1:2] - lo[..., 1:2]) * g
    a0 = torch.exp(x0)[..., :, None].expand(*shape, GRID, GRID)
    a1 = torch.exp(x1)[..., None, :].expand(*shape, GRID, GRID)
    ex = lambda v: v[..., None, None, :].expand(*shape, GRID, GRID, 3)  # noqa: E731
    lr = l_ref[..., None, None].expand(*shape, GRID, GRID)
    b1, b2 = controls(ex(p0), ex(t0), a0, ex(p1), ex(t1), a1)
    prof = (
        None
        if profile is None
        else tuple(v[..., None, None].expand(*shape, GRID, GRID) for v in profile)
    )
    length, energy, _ = length_energy(ex(p0), b1, b2, ex(p1), n, prof)
    stretch = length / lr - 1.0
    if one_sided:
        stretch = stretch.clamp(min=0.0)
    j = lr * energy + k_s * stretch**2 + _prior(x0[..., :, None], x1[..., None, :], lr)
    flat = j.reshape(*shape, -1)
    k = flat.argmin(-1)
    i0, i1 = k // GRID, k % GRID
    take = lambda arr, idx: torch.gather(arr.reshape(*shape, -1), -1, idx[..., None])[..., 0]  # noqa: E731
    best = (
        torch.gather(x0, -1, i0[..., None])[..., 0],
        torch.gather(x1, -1, i1[..., None])[..., 0],
        take(j, k),
        take(length, k),
        take(energy, k),
    )
    return best, (x0, x1, i0, i1)


def _j_stencil(p0, t0, p1, t1, l_ref, x0, x1, k_s, n, profile=None):
    """J at ``M`` pairs ``(x0, x1)`` [..., M] of (ln a0, ln a1) for each batch element."""
    m = x0.shape[-1]
    ex = lambda v: v[..., None, :].expand(*v.shape[:-1], m, 3)  # noqa: E731
    lr = l_ref[..., None].expand(*l_ref.shape, m)
    b1, b2 = controls(ex(p0), ex(t0), torch.exp(x0), ex(p1), ex(t1), torch.exp(x1))
    prof = None if profile is None else tuple(v[..., None].expand(*v.shape, m) for v in profile)
    length, energy, _ = length_energy(ex(p0), b1, b2, ex(p1), n, prof)
    return lr * energy + k_s * (length / lr - 1.0) ** 2 + _prior(x0, x1, lr)


_STENCIL = torch.tensor([[a, b] for a in (-1.0, 0.0, 1.0) for b in (-1.0, 0.0, 1.0)])
_STEPS = torch.tensor([1.0, 0.5, 0.25, 0.125, 0.0625])


def _newton(p0, t0, p1, t1, l_ref, x0, x1, k_s, iterations, max_step=0.3, h=1e-4, profile=None):
    """Damped Newton steps on ``J(ln a0, ln a1)`` (central differences on a 3 x 3 stencil, the
    Hessian made positive definite, the longest of five step fractions that lowers J): the valley
    of equal length is narrow at a large ``k_s`` and a grid cannot follow it, a Newton step along
    it can."""
    st = _STENCIL.to(device=p0.device, dtype=p0.dtype)
    steps = _STEPS.to(device=p0.device, dtype=p0.dtype)
    for _ in range(iterations):
        j = _j_stencil(
            p0,
            t0,
            p1,
            t1,
            l_ref,
            x0[..., None] + h * st[:, 0],
            x1[..., None] + h * st[:, 1],
            k_s,
            QUAD_FINE,
            profile,
        ).reshape(*x0.shape, 3, 3)
        g0 = (j[..., 2, 1] - j[..., 0, 1]) / (2 * h)
        g1 = (j[..., 1, 2] - j[..., 1, 0]) / (2 * h)
        h00 = (j[..., 2, 1] - 2 * j[..., 1, 1] + j[..., 0, 1]) / h**2
        h11 = (j[..., 1, 2] - 2 * j[..., 1, 1] + j[..., 1, 0]) / h**2
        h01 = (j[..., 2, 2] - j[..., 2, 0] - j[..., 0, 2] + j[..., 0, 0]) / (4 * h**2)
        tr, det = h00 + h11, h00 * h11 - h01**2
        lam_min = tr / 2 - torch.sqrt((tr / 2) ** 2 - det).nan_to_num(0.0)
        lam = (1e-9 * tr.abs() - lam_min).clamp(min=0.0) + 1e-12
        a, d = h00 + lam, h11 + lam
        det2 = (a * d - h01**2).clamp(min=1e-30)
        s0 = -(d * g0 - h01 * g1) / det2
        s1 = -(-h01 * g0 + a * g1) / det2
        norm = torch.sqrt(s0**2 + s1**2).clamp(min=1e-30)
        scale = torch.clamp(max_step / norm, max=1.0)
        s0, s1 = s0 * scale, s1 * scale
        cand0 = x0[..., None] + s0[..., None] * steps
        cand1 = x1[..., None] + s1[..., None] * steps
        jc = _j_stencil(p0, t0, p1, t1, l_ref, cand0, cand1, k_s, QUAD_FINE, profile)
        j0 = j[..., 1, 1][..., None]
        jc = torch.cat([j0, jc], -1)
        best = jc.argmin(-1)
        pick0 = torch.cat([x0[..., None], cand0], -1)
        pick1 = torch.cat([x1[..., None], cand1], -1)
        x0 = torch.gather(pick0, -1, best[..., None])[..., 0]
        x1 = torch.gather(pick1, -1, best[..., None])[..., 0]
    return x0, x1


def solve_magnitudes(p0, t0, p1, t1, l_ref, *, k_s=STRETCH_STIFFNESS, start=None, window=None,
                     refine=True, scan_stiffness=SCAN_STIFFNESS, iterations=6,
                     profile=None):  # fmt: skip
    """Tangent magnitudes ``(a0, a1)`` minimizing ``J`` for each batch element.

    ``p0``, ``t0``, ``p1``, ``t1`` [...,3] (unit tangents), ``l_ref`` [...] the reference length.
    Without ``start`` a grid of ``GRID`` x ``GRID`` magnitudes between ``MAG_LO`` and ``MAG_HI``
    reference lengths (geometric) is scanned at the stiffness ``scan_stiffness`` and the best
    point is
    the start; with ``start`` [...,2] (magnitudes) the solve begins there. Damped Newton steps
    (``_newton``) then follow a ladder of stiffnesses ``scan_stiffness`` ... ``k_s``: the valley of
    equal length narrows with ``k_s``, and each stage starts inside the valley of the one before.
    ``profile = (r0, r1, transition_mm)`` (tensors [...]) makes the bending energy the one in units
    of the lumen radius (``length_energy``). Returns a dict with ``a0, a1, J, length, energy,
    kappa_max`` (arrays [...])."""
    p0, t0, p1, t1, l_ref = (torch.as_tensor(v) for v in (p0, t0, p1, t1, l_ref))
    k_first = min(scan_stiffness, k_s)
    if start is None:
        lo = torch.log(l_ref * MAG_LO)[..., None].expand(*l_ref.shape, 2)
        hi = torch.log(l_ref * MAG_HI)[..., None].expand(*l_ref.shape, 2)
        best, _ = _grid_search(p0, t0, p1, t1, l_ref, lo, hi, k_first, QUAD_SCAN, False, profile)
        c0, c1, j_s, len_s, en_s = best
        if not refine:
            return {"a0": torch.exp(c0), "a1": torch.exp(c1), "J": j_s, "length": len_s,
                    "energy": en_s}  # fmt: skip
    else:
        c = torch.log(torch.as_tensor(start))
        c0, c1 = c[..., 0], c[..., 1]
    ladder = [k_first] + [k for k in (3000.0, 30000.0) if k_first < k < k_s]
    if k_s > k_first:
        ladder.append(k_s)
    for k in ladder:
        c0, c1 = _newton(p0, t0, p1, t1, l_ref, c0, c1, k, iterations, profile=profile)
    a0, a1 = torch.exp(c0), torch.exp(c1)
    b1, b2 = controls(p0, t0, a0, p1, t1, a1)
    length, energy, kmax = length_energy(p0, b1, b2, p1, QUAD_FINE, profile)
    return {
        "a0": a0, "a1": a1, "length": length, "energy": energy, "kappa_max": kmax,
        "J": l_ref * energy + k_s * (length / l_ref - 1.0) ** 2 + _prior(c0, c1, l_ref),
    }  # fmt: skip


STRAIN_TOLERANCE = 0.01
"""The vessel keeps the length of the patient's own vessel unless the soft solve lengthens it by
more than this: a curve that cannot turn smoothly at its own length lengthens as little as it
can."""


def solve_rest(p0, t0, p1, t1, l_ref):
    """The rest shape of a tube (end diastole): the soft solve (``SCAN_STIFFNESS``) says whether the
    vessel's own length ``l_ref`` suffices; if it lengthens the curve by more than
    ``STRAIN_TOLERANCE`` the vessel takes that length (a static strain, reported), otherwise it
    keeps ``l_ref``. The magnitudes are then those of the stiff solve (``STRETCH_STIFFNESS``) at
    that length, so a patient's centerline that already meets the heart end is returned as it
    is. Adds ``l_rest`` (the rest length) and ``J_soft`` (J of the soft solve, the score of the
    scans) to the result of ``solve_magnitudes``."""
    p0, t0, p1, t1, l_ref = (torch.as_tensor(v) for v in (p0, t0, p1, t1, l_ref))
    soft = solve_magnitudes(p0, t0, p1, t1, l_ref, k_s=SCAN_STIFFNESS)
    l_rest = torch.where(soft["length"] > l_ref * (1.0 + STRAIN_TOLERANCE), soft["length"], l_ref)
    start = torch.stack([soft["a0"], soft["a1"]], -1)
    out = solve_magnitudes(p0, t0, p1, t1, l_rest, start=start, k_s=STRETCH_STIFFNESS, iterations=8)
    out["l_rest"], out["J_soft"] = l_rest, soft["J"]
    return out


# ------------------------------------------------------------------------------ sampling
def points(p0, t0, a0, p1, t1, a1, u):
    """Curve points [..., Q, 3] at parameters ``u`` [..., Q] (or [Q])."""
    b1, b2 = controls(p0, t0, a0, p1, t1, a1)
    u = torch.as_tensor(u, device=p0.device, dtype=p0.dtype)
    if u.ndim == 1:
        u = u.expand(*p0.shape[:-1], len(u))
    uu = u[..., None]
    return (
        (1 - uu) ** 3 * p0[..., None, :]
        + 3 * (1 - uu) ** 2 * uu * b1[..., None, :]
        + 3 * (1 - uu) * uu**2 * b2[..., None, :]
        + uu**3 * p1[..., None, :]
    )


def curvature_vector(p0, t0, a0, p1, t1, a1, u):
    """Curvature vector [..., Q, 3] (1/mm) at ``u``."""
    b1, b2 = controls(p0, t0, a0, p1, t1, a1)
    u = torch.as_tensor(u, device=p0.device, dtype=p0.dtype)
    if u.ndim == 1:
        u = u.expand(*p0.shape[:-1], len(u))
    uu = u[..., None]
    d0, d1, d2 = (b1 - p0)[..., None, :], (b2 - b1)[..., None, :], (p1 - b2)[..., None, :]
    c1 = 3.0 * ((1 - uu) ** 2 * d0 + 2 * (1 - uu) * uu * d1 + uu**2 * d2)
    c2 = 6.0 * ((1 - uu) * (d1 - d0) + uu * (d2 - d1))
    speed2 = (c1**2).sum(-1, keepdim=True).clamp(min=1e-18)
    # kappa N = (c'' - (c'' . t) t) / |c'|^2
    along = (c2 * c1).sum(-1, keepdim=True) / speed2
    return (c2 - along * c1) / speed2


def bump_derivatives(u, centre, half_width):
    """First and second derivative of ``bump_at`` with respect to ``u`` (autograd)."""
    with torch.enable_grad():
        v = u.detach().clone().requires_grad_(True)
        f = bump_at(v, centre, half_width)
        g = torch.autograd.grad(f.sum(), v, create_graph=True)[0]
        h = torch.autograd.grad(g.sum(), v, allow_unused=True)[0]
    return g.detach(), (torch.zeros_like(g) if h is None else h.detach())


def curvature_vector_offset(p0, t0, a0, p1, t1, a1, u, direction, offset_mm, centre=0.5,
                            half_width=0.5):  # fmt: skip
    """Curvature vector [..., Q, 3] (1/mm) of the curve with the local offset
    ``offset_mm * bump_at(u, center, half_width) * direction`` added (positions at ``u``, so the
    curvature of the offset curve is exact, not that of its nodes)."""
    b1, b2 = controls(p0, t0, a0, p1, t1, a1)
    u = torch.as_tensor(u, device=p0.device, dtype=p0.dtype)
    if u.ndim == 1:
        u = u.expand(*p0.shape[:-1], len(u))
    uu = u[..., None]
    d0, d1, d2 = (b1 - p0)[..., None, :], (b2 - b1)[..., None, :], (p1 - b2)[..., None, :]
    c1 = 3.0 * ((1 - uu) ** 2 * d0 + 2 * (1 - uu) * uu * d1 + uu**2 * d2)
    c2 = 6.0 * ((1 - uu) * (d1 - d0) + uu * (d2 - d1))
    g, h = bump_derivatives(u, centre, half_width)
    m = torch.as_tensor(direction, device=p0.device, dtype=p0.dtype)
    c1 = c1 + offset_mm * g[..., None] * m
    c2 = c2 + offset_mm * h[..., None] * m
    speed2 = (c1**2).sum(-1, keepdim=True).clamp(min=1e-18)
    along = (c2 * c1).sum(-1, keepdim=True) / speed2
    return (c2 - along * c1) / speed2


def arc_parameters(p0, t0, a0, p1, t1, a1, fractions, dense=257):
    """Parameters ``u`` [..., Q] at which the arc length is the given ``fractions`` [Q] of the
    total, and the total length [...]."""
    uu = torch.linspace(0.0, 1.0, dense, device=p0.device, dtype=p0.dtype)
    x = points(p0, t0, a0, p1, t1, a1, uu)
    seg = (x[..., 1:, :] - x[..., :-1, :]).norm(dim=-1)
    cum = torch.cat([torch.zeros_like(seg[..., :1]), seg.cumsum(-1)], -1)
    total = cum[..., -1]
    target = torch.as_tensor(fractions, device=p0.device, dtype=p0.dtype) * total[..., None]
    idx = torch.searchsorted(cum.contiguous(), target.contiguous()).clamp(1, dense - 1)
    c_lo = torch.gather(cum, -1, idx - 1)
    c_hi = torch.gather(cum, -1, idx)
    w = (target - c_lo) / (c_hi - c_lo).clamp(min=1e-12)
    return (idx - 1 + w) / (dense - 1), total


def bump(u):
    """``64 u^3 (1-u)^3``: one at the middle, zero with its first two derivatives at both ends, so
    adding ``beta m bump(u)`` to a curve moves its middle by ``beta`` along ``m`` and leaves the end
    positions, directions and curvatures as they are (the displaced interior control point)."""
    return 64.0 * u**3 * (1.0 - u) ** 3


def bump_at(u, centre=0.5, half_width=0.5):
    """``bump`` rescaled to the interval ``[center - half_width, center + half_width]`` of the curve
    parameter (zero outside): one at ``centre``, zero with its first two derivatives at both edges,
    so a local offset of a curve leaves everything outside the interval, the end positions,
    directions and curvatures as they are."""
    v = (u - (centre - half_width)) / (2.0 * half_width)
    inside = (v > 0.0) & (v < 1.0)
    return torch.where(inside, bump(v.clamp(0.0, 1.0)), torch.zeros_like(v))
