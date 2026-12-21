"""Force law of the fixed pericardial sac on its gap field: a local film and one global pressure.

Both act on the heart patch (surface 195, the exposed outer surface of heart and fat), at the three
quadrature points of every patch triangle (shape weights 2/3, 1/6, 1/6), and read the gap ``g(x)`` of the
fixed sac and its derivatives from the B-spline field (``mechanics/sac_field.py``), not from a nearest-point
search.

Local film (the holding force). Traction ``k (g - g0)`` per area at every quadrature point, ``g0`` the gap at the
rest configuration, along the unit direction ``d`` towards the sac. Default ``d`` is the field gradient
direction at the rest configuration, held fixed (the law of the search-based film). The ``gradient`` form uses
the current field gradient: the film is then the exact potential ``W = sum_q w0_q k (g - g0)^2 / 2`` with
reference-area weights and a symmetric tangent. Sliding is free.

Outward stiffness ratio (optional, ``film_outward_stiffness_ratio`` r > 1). The film is bilinear in the
excess ``s = g - g0``: stiffness ``k`` for ``s > 0`` (the wall has moved away from the sac; the thin fluid film's
suction holds it, and the fluid can redistribute) and ``r k`` for ``s < 0`` (the wall moves towards and through
the nearly inextensible sac). The stiffness ``K(s) = k (1 + (r - 1) h(s))`` changes between the two over the
width ``w`` by the cubic smoothstep ``h(s) = 3u^2 - 2u^3``, ``u = clamp(1/2 - s/w, 0, 1)`` (``h = 1`` for
``s <= -w/2``, ``h = 0`` for ``s >= w/2``). The traction is its integral,
``T(s) = k (s + (r - 1) H1(s))`` with ``H1 = w (3/32 - u^3 + u^4/2) + min(s + w/2, 0)`` (C2, ``T' = K``
continuous, so the tangent is continuous), and the energy is ``W(s) = integral T ds``; the gradient form
is the potential ``sum w0_q W(s_q)``. ``r = 1`` is the plain spring (same arithmetic, no blend). The per-face
stiffness factor and the dashpot are unchanged.

Dashpot (optional, ``film_damping_pa_s_per_m`` c > 0, the damper of the published film law of Pfaller et
al. 2019 in parallel with the spring). The traction per reference area becomes ``k (g - g0) + c g_dot`` along
``d``, ``g_dot = -v . d`` the rate of the gap along the rest normal (no tangential term), ``v`` the
Newmark-consistent velocity ``v_pred + gamma/(beta dt) (x - x_pred)`` of the surface point. The mechanics
hands ``x_pred``, ``v_pred`` and ``gamma/(beta dt)`` to ``set_newmark_state`` once per ``advance`` (copied
into static buffers, so a captured graph replays with them); the tangent gains
``c gamma/(beta dt) w N_i N_j d d^T``. Zero damping adds nothing. Without a time integration state the damper
is off (the law is evaluated at rest). Only the rest-normal, reference-area film carries a damper.

Global pressure (fluid and sac tightness). The film volume ``V(x) = sum_q w0_q g(x_q)`` is the gap integrated over
the patch with reference-area weights (a material surface measure: the current-area form adds a tangential force
``p g dA/dx`` that no fluid exerts and breaks the potential). The fluid volume ``V_f`` defaults to the film volume
of the rest configuration, so the heart at rest sits at ``v = 0``. The excess volume
``v = V_f - V(x) + dV_cap`` (``dV_cap`` the loss of sac capacity) gives the pressure ``p = P_sac(v)`` of
``SacPressureVolume``. The pressure presses the heart inward (towards larger gap) for ``p > 0``. The energy is
``Pi(v(x))`` with ``Pi' = P_sac``: force ``-p grad V``, tangent ``P_sac' g g^T + p d2v/dx2`` with ``g = dv/dx``
(one rank-one term and local three-node blocks).

``p`` is a model pressure with the qualitative shape of the pericardial pressure-volume relation (flat reserve,
then steep; acute 100-200 mL causes tamponade, slow chronic effusions of 1-2 L do not: Holt, Am J Cardiol 1970;
Freeman and LeWinter, Circ Res 1984); its numbers are declared parameters, not fitted to a measurement.
"""

import math

import torch

from cardioforger.coupling.circulation import MMHG_TO_PA
from cardioforger.mechanics.boundary_tangent import (
    BoundaryTangent,
    SumBoundaryTangent,
    _device_kernels,
)
from cardioforger.mechanics.low_rank_boundary import LowRankBoundaryTangent

SHAPE = ((2 / 3, 1 / 6, 1 / 6), (1 / 6, 2 / 3, 1 / 6), (1 / 6, 1 / 6, 2 / 3))


class SacPressureVolume:
    """``P_sac(v)`` in mmHg of the excess volume ``v`` in mL. C1, increasing, odd-capped for ``v < 0``.

    ``v < 0`` (the heart pulls away from the fluid: holding): ``P_d tanh(s0 v / P_d)``, slope ``s0`` at zero,
    capped at ``-P_d``. ``v >= 0``: ``s0 v + P1 (exp(v/ve) - 1 - v/ve)``, slope ``s0`` at zero (C1 join), a flat
    reserve (quadratic) of scale ``ve`` and then exponential. Above the continuation pressure ``P_c`` the curve
    continues linearly with the slope it has there (C1), so the tangent stays finite; above ``P_f`` the sac has
    failed (named error through the step validity and the report).
    """

    def __init__(
        self,
        slope_mmhg_per_ml=0.01,
        deficit_cap_mmhg=3.0,
        reserve_scale_ml=60.0,
        excess_scale_mmhg=0.63,
        continuation_mmhg=30.0,
        failure_mmhg=60.0,
    ):
        values = (slope_mmhg_per_ml, deficit_cap_mmhg, reserve_scale_ml, excess_scale_mmhg)
        if not all(math.isfinite(v) and v > 0 for v in values):
            raise ValueError("Sac pressure-volume parameters must be positive and finite")
        if not 0 < continuation_mmhg < failure_mmhg:
            raise ValueError("Need 0 < continuation pressure < failure pressure")
        self.s0, self.cap, self.ve = (
            float(slope_mmhg_per_ml),
            float(deficit_cap_mmhg),
            float(reserve_scale_ml),
        )
        self.p1, self.continuation, self.failure = (
            float(excess_scale_mmhg),
            float(continuation_mmhg),
            float(failure_mmhg),
        )
        lo, hi = 0.0, self.ve
        while self._exponential(hi) < self.continuation:
            hi *= 2
        for _ in range(200):
            mid = 0.5 * (lo + hi)
            lo, hi = (mid, hi) if self._exponential(mid) < self.continuation else (lo, mid)
        self.continuation_ml = 0.5 * (lo + hi)
        self.continuation_slope = self._exponential_slope(self.continuation_ml)

    def _exponential(self, v):
        x = v / self.ve
        return self.s0 * v + self.p1 * (math.expm1(x) - x)

    def _exponential_slope(self, v):
        return self.s0 + self.p1 / self.ve * math.expm1(v / self.ve)

    @property
    def identity(self):
        return {
            "format": "sac-pressure-volume-v1",
            "slope_mmhg_per_ml": self.s0,
            "deficit_cap_mmhg": self.cap,
            "reserve_scale_ml": self.ve,
            "excess_scale_mmhg": self.p1,
            "continuation_mmhg": self.continuation,
            "failure_mmhg": self.failure,
        }

    def evaluate(self, v_ml):
        """Pressure and slope (mmHg, mmHg/mL) at the excess volume tensor ``v_ml`` plus the active flags."""
        negative = v_ml < 0
        beyond = v_ml > self.continuation_ml
        v = v_ml.clamp(min=0, max=self.continuation_ml)
        x = v / self.ve
        positive = self.s0 * v + self.p1 * (torch.expm1(x) - x)
        positive_slope = self.s0 + self.p1 / self.ve * torch.expm1(x)
        vn = v_ml.clamp(max=0)
        tanh = torch.tanh(self.s0 * vn / self.cap)
        pressure = torch.where(negative, self.cap * tanh, positive)
        slope = torch.where(negative, self.s0 * (1 - tanh * tanh), positive_slope)
        pressure = torch.where(
            beyond,
            self.continuation + self.continuation_slope * (v_ml - self.continuation_ml),
            pressure,
        )
        slope = torch.where(beyond, torch.full_like(slope, self.continuation_slope), slope)
        return pressure, slope, beyond, pressure > self.failure


def _quadrature(nodes, patch):
    """Quadrature points [T, 3, 3] of every patch triangle."""
    shape = nodes.new_tensor(SHAPE)
    return torch.einsum("qi,tic->tqc", shape, nodes[patch])


def _area_gradient(coords):
    """Triangle area [T] and its gradient with respect to the three nodes [T, 3, 3]."""
    area = lambda c: 0.5 * torch.linalg.vector_norm(torch.linalg.cross(c[1] - c[0], c[2] - c[0]))  # noqa: E731
    return torch.vmap(area)(coords), torch.vmap(torch.func.grad(area))(coords)


class SacLaw:
    """Local film and global pressure on the patch of a fixed sac (field form)."""

    def __init__(
        self,
        field,
        patch,
        reference,
        fixed,
        *,
        film_stiffness_pa_per_m,
        film_direction="rest-normal",
        film_area="reference",
        pressure_volume=None,
        added_fluid_ml=0.0,
        capacity_reduction_ml=0.0,
        film_fading_half_volume_ml=100.0,
        fluid_volume_ml=None,
        load_ramp_s=None,
        film_damping_pa_s_per_m=0.0,
        film_scale=None,
        volume_faces=None,
        face_group=None,
        group_names=(),
        film_outward_stiffness_ratio=1.0,
        film_outward_blend_width_m=None,
    ):
        if film_direction not in ("rest-normal", "gradient"):
            raise ValueError("film_direction is 'rest-normal' or 'gradient'")
        if film_area not in ("reference", "current"):
            raise ValueError("film_area is 'reference' or 'current'")
        if film_direction == "gradient" and film_area != "reference":
            raise ValueError("the gradient form is the exact potential only with reference areas")
        if not (math.isfinite(film_stiffness_pa_per_m) and film_stiffness_pa_per_m > 0):
            raise ValueError("The film stiffness must be positive and finite")
        if not (math.isfinite(added_fluid_ml) and math.isfinite(capacity_reduction_ml)):
            raise ValueError("Added fluid and capacity reduction must be finite")
        if added_fluid_ml < 0 or capacity_reduction_ml < 0:
            raise ValueError("Added fluid and capacity reduction are not negative")
        if not (math.isfinite(film_damping_pa_s_per_m) and film_damping_pa_s_per_m >= 0):
            raise ValueError("The film damping must be finite and not negative")
        if film_damping_pa_s_per_m > 0 and (
            film_direction != "rest-normal" or film_area != "reference"
        ):
            raise ValueError("The film damper needs the rest-normal, reference-area film")
        if not film_fading_half_volume_ml > 0:
            raise ValueError("The film fading volume must be positive")
        ratio = torch.as_tensor(film_outward_stiffness_ratio, dtype=torch.float64).reshape(-1)
        if not (bool(torch.isfinite(ratio).all()) and bool((ratio >= 1).all())):
            raise ValueError("The film outward stiffness ratio must be finite and at least 1")
        bilinear = bool((ratio != 1).any())
        if bilinear and not (
            film_outward_blend_width_m is not None
            and math.isfinite(film_outward_blend_width_m)
            and film_outward_blend_width_m > 0
        ):
            raise ValueError("The film outward blend width must be positive and finite")
        self.blend_width = float(film_outward_blend_width_m) if bilinear else None
        self.field = field
        self.fixed = fixed
        patch = patch.to(torch.int64)
        patch_all = patch
        keep = ~fixed[patch].any(dim=(1, 2))
        self.patch = patch[keep].contiguous()
        if not len(self.patch):
            raise ValueError("The film patch has no face")
        # Optional per-face film stiffness factor (default 1) and the faces that carry the global
        # volume/pressure term and the crossed-area measure (default all): the film may act on faces
        # (the myocardium under the fat) that are not part of the exposed outer surface.
        scale = torch.ones(len(patch), dtype=reference.dtype, device=patch.device)
        if film_scale is not None:
            scale = torch.as_tensor(film_scale, dtype=reference.dtype, device=patch.device)
        carries = torch.ones(len(patch), dtype=torch.bool, device=patch.device)
        if volume_faces is not None:
            carries = torch.as_tensor(volume_faces, dtype=torch.bool, device=patch.device)
        if scale.shape != (len(patch),) or carries.shape != (len(patch),):
            raise ValueError("film_scale and volume_faces need one entry per patch face")
        if bool((scale < 0).any()) or not bool(torch.isfinite(scale).all()):
            raise ValueError("film_scale must be finite and not negative")
        scale, carries = scale[keep], carries[keep]
        # outward stiffness ratio per patch face (a scalar applies to all); None = single stiffness
        self.outward_extra = None
        if bilinear:
            if ratio.numel() not in (1, len(patch_all)):
                raise ValueError("film_outward_stiffness_ratio needs one entry per patch face")
            ratio = ratio.expand(len(patch_all)).to(reference.dtype).to(patch.device)
            self.outward_extra = (ratio[keep] - 1.0)[:, None].contiguous()
        # optional face groups (index into ``group_names``) for a split crossed-area report
        self.group_names = tuple(group_names)
        self.group = None
        if face_group is not None:
            group = torch.as_tensor(face_group, dtype=torch.int64, device=patch.device)
            if group.shape != (len(patch),):
                raise ValueError("face_group needs one entry per patch face")
            self.group = group[keep]
        if not bool(carries.any()):
            raise ValueError("The sac volume term has no face")
        self.film_direction = film_direction
        self.film_area = film_area
        self.base_stiffness = float(film_stiffness_pa_per_m)
        self.base_damping = float(film_damping_pa_s_per_m)
        self.damping = self.base_damping
        # Newmark state of the current advance (static buffers, filled in place)
        self._xp = torch.zeros_like(reference)
        self._vp = torch.zeros_like(reference)
        self._rate = reference.new_zeros(())
        self.added_fluid_ml = float(added_fluid_ml)
        self.capacity_reduction_ml = float(capacity_reduction_ml)
        self.fading_half_ml = float(film_fading_half_volume_ml)
        if load_ramp_s is not None and not (math.isfinite(load_ramp_s) and load_ramp_s > 0):
            raise ValueError("The load ramp duration must be positive and finite")
        self.load_ramp_s = None if load_ramp_s is None else float(load_ramp_s)
        self.load_fraction = None
        self.curve = pressure_volume or SacPressureVolume()
        self.shape = reference.new_tensor(SHAPE)
        points = _quadrature(reference, self.patch)
        flat = points.reshape(-1, 3)
        field.check_inside(flat, "rest-state patch quadrature points")
        area, _ = _area_gradient(reference[self.patch])
        geometry = (area / 3)[:, None].expand(-1, 3).contiguous()  # [T, 3] reference-area weights
        self.weight0 = geometry * carries[:, None]  # volume / pressure / crossed-area weights
        self.film_weight0 = geometry * scale[:, None]  # film weights (stiffness factor)
        self.film_scale = scale
        gap, gradient, _, _ = field.evaluate(flat, second=False)
        self.rest_gap = gap.reshape(-1, 3)
        # Unit direction towards the sac: the outward normal, minus the gap gradient.
        self.rest_direction = (-torch.nn.functional.normalize(gradient, dim=1)).reshape(-1, 3, 3)
        self.rest_film_volume_m3 = float((self.weight0 * self.rest_gap).sum())
        self._base_fluid_m3 = (
            self.rest_film_volume_m3 if fluid_volume_ml is None else float(fluid_volume_ml) * 1e-6
        )
        self.set_time(0.0)

    def set_time(self, time_s):
        """Apply the load fraction at the step endpoint time (added fluid, capacity loss, film fading).

        Without a ramp the load is on from the start. With one it rises by a smoothstep from the normal
        heart (fraction zero) to the declared load at ``load_ramp_s``; the fraction depends on time only,
        so retries and resumes reproduce it. Returns True when the operator changed.
        """
        if self.load_ramp_s is None or time_s is None:
            fraction = 1.0
        else:
            s = min(max(float(time_s) / self.load_ramp_s, 0.0), 1.0)
            fraction = 1.0 if s >= 1.0 else s * s * (3.0 - 2.0 * s)
        changed = fraction != self.load_fraction
        self.load_fraction = fraction
        added = fraction * self.added_fluid_ml
        self.fluid_m3 = self._base_fluid_m3 + added * 1e-6
        self._cap_m3 = fraction * self.capacity_reduction_ml * 1e-6
        self.stiffness = self.base_stiffness / (1 + added / self.fading_half_ml)
        self.damping = self.base_damping / (1 + added / self.fading_half_ml)
        return changed

    def set_newmark_state(self, predicted_position, predicted_velocity, rate):
        """Newmark predictor and ``gamma/(beta dt)`` of the advance about to run (damper only)."""
        if self.base_damping > 0:
            self._xp.copy_(predicted_position)
            self._vp.copy_(predicted_velocity)
            self._rate.fill_(float(rate))

    def _gap_rate(self, nodes):
        """``g_dot = -v . d`` [T, 3] at the quadrature points from the Newmark-consistent velocity."""
        velocity = self._vp + self._rate * (nodes - self._xp)
        v = torch.einsum("qi,tic->tqc", self.shape, velocity[self.patch])
        return -(v * self.rest_direction).sum(-1)

    # ------------------------------------------------------------------ evaluation
    def _gap(self, nodes, second=False):
        points = _quadrature(nodes, self.patch)
        gap, gradient, hessian, outside = self.field.evaluate(points.reshape(-1, 3), second=second)
        t = len(self.patch)
        return (
            gap.reshape(t, 3),
            gradient.reshape(t, 3, 3),
            None if hessian is None else hessian.reshape(t, 3, 3, 3),
            outside.reshape(t, 3),
        )

    def film_volume_m3(self, nodes):
        gap, _, _, _ = self._gap(nodes)
        return (self.weight0 * gap).sum()

    def excess_ml(self, nodes):
        """Excess volume ``v`` in mL."""
        return (self.fluid_m3 - self.film_volume_m3(nodes) + self._cap_m3) * 1e6

    def pressure_pa(self, nodes):
        return self.curve.evaluate(self.excess_ml(nodes))[0] * MMHG_TO_PA

    def failed(self, nodes):
        """Device flag: a point left the field grid or the pressure passed the failure pressure."""
        gap, _, _, outside = self._gap(nodes)
        v = (self.fluid_m3 - (self.weight0 * gap).sum() + self._cap_m3) * 1e6
        return outside.any() | self.curve.evaluate(v)[3]

    def crossed(self, nodes):
        """Crossed area fraction and deepest crossing (m) of the patch.

        A face is crossed when the mean of the signed gaps at its three quadrature points is
        negative (the wall is on the far side of the sac surface there). The fraction is the
        reference area of the crossed faces over the reference area of the whole patch."""
        gap, _, _, _ = self._gap(nodes)
        area = self.weight0.sum(1)
        crossed = gap.mean(1) < 0
        fraction = (area * crossed).sum() / area.sum()
        return fraction, (-gap).clamp(min=0).amax()

    def crossed_by_group(self, nodes):
        """Per face group: {name: (share of the gate's area that is crossed, deepest crossing (m))}.

        The shares add up to the fraction of ``crossed`` (same area weights, same crossed rule); a
        group without volume weight (the wall under the fat) has share 0. Empty without groups."""
        if self.group is None:
            return {}
        gap, _, _, _ = self._gap(nodes)
        area = self.weight0.sum(1)
        crossed = gap.mean(1) < 0
        depth = (-gap).clamp(min=0).amax(1)
        total = area.sum()
        return {
            name: (
                (area * crossed * (self.group == index)).sum() / total,
                (depth * (self.group == index)).amax(),
            )
            for index, name in enumerate(self.group_names)
        }

    def _film(self, excess):
        """Spring traction ``T(s)`` per area and, for a bilinear film, its stiffness ``K(s) = T'(s)``.

        Single stiffness (every ratio 1): ``(k s, None)``, the plain spring (the caller uses the
        scalar ``k``). Faces of ratio 1 inside a bilinear film have a zero blend term: ``k s``, ``k``."""
        if self.outward_extra is None:
            return self.stiffness * excess, None
        w, extra = self.blend_width, self.outward_extra
        u = (0.5 - excess / w).clamp(0.0, 1.0)
        smooth = u * u * (3.0 - 2.0 * u)
        integral = w * (3.0 / 32.0 - u**3 + 0.5 * u**4) + (excess + 0.5 * w).clamp(max=0.0)
        return self.stiffness * (excess + extra * integral), self.stiffness * (1.0 + extra * smooth)

    def _scatter(self, nodes, values):
        """Sum per-triangle node values [T, 3, C] onto the nodes."""
        out = torch.zeros_like(nodes)
        return out.index_add_(0, self.patch.reshape(-1), values.reshape(-1, values.shape[-1]))

    def _film_weight_and_direction(self, nodes, gradient):
        if self.film_direction == "gradient":
            return self.film_weight0, -gradient
        if self.film_area == "reference":
            return self.film_weight0, self.rest_direction
        coords = nodes[self.patch]
        area, _ = _area_gradient(coords)
        return (area / 3)[:, None] * self.film_scale[:, None].expand(-1, 3), self.rest_direction

    def force(self, nodes):
        gap, gradient, _, _ = self._gap(nodes)
        excess = gap - self.rest_gap
        weight, direction = self._film_weight_and_direction(nodes, gradient)
        # Film residual (dW/dx convention): minus the physical traction along d.
        traction = self._film(excess)[0]
        if self.base_damping > 0:
            traction = traction + self.damping * self._gap_rate(nodes)
        reaction = -(weight * traction)[..., None] * direction  # [T, q, 3]
        local = torch.einsum("qi,tqc->tic", self.shape, reaction)
        v = (self.fluid_m3 - (self.weight0 * gap).sum() + self._cap_m3) * 1e6
        pressure = self.curve.evaluate(v)[0] * MMHG_TO_PA
        # dW/dx of the pressure energy is p dv/dx = -p sum_q w0 grad g N.
        pressure_force = -pressure * torch.einsum(
            "qi,tq,tqc->tic", self.shape, self.weight0, gradient
        )
        return (self._scatter(nodes, local + pressure_force)).masked_fill(self.fixed, 0)

    def volume_gradient(self, nodes):
        """dv/dx [nodes, 3] (fixed rows zero)."""
        _, gradient, _, _ = self._gap(nodes)
        value = -torch.einsum("qi,tq,tqc->tic", self.shape, self.weight0, gradient)
        return self._scatter(nodes, value).masked_fill(self.fixed, 0)

    def linearize(self, nodes):
        gap, gradient, hessian, _ = self._gap(nodes, second=True)
        t = len(self.patch)
        excess = gap - self.rest_gap
        weight, direction = self._film_weight_and_direction(nodes, gradient)
        v = (self.fluid_m3 - (self.weight0 * gap).sum() + self._cap_m3) * 1e6
        pressure_mmhg, slope_mmhg_per_ml, _, _ = self.curve.evaluate(v)
        pressure = pressure_mmhg * MMHG_TO_PA
        shape = self.shape
        # film blocks [T, i, a, j, b]; a bilinear film replaces k by K(s) and k s by T(s)
        spring, slope = self._film(excess)
        factor = self.stiffness if slope is None else 1.0
        curvature = excess if slope is None else spring
        if self.film_direction == "gradient":
            outer = torch.einsum("tqa,tqb->tqab", gradient, gradient)
            if slope is None:
                film = factor * torch.einsum(
                    "tq,qi,qj,tqab->tiajb",
                    self.film_weight0,
                    shape,
                    shape,
                    outer + excess[..., None, None] * hessian,
                )
            else:  # d2W/dx2 = K g g^T + T d2g/dx2 per point
                film = torch.einsum(
                    "tq,qi,qj,tqab->tiajb",
                    self.film_weight0,
                    shape,
                    shape,
                    slope[..., None, None] * outer + spring[..., None, None] * hessian,
                )
        elif self.film_area == "reference":
            # -k w0 (g-g0) d N_i: only the gap changes with the nodes
            film = -factor * torch.einsum(
                "qi,tq,tqa,qj,tqb->tiajb",
                shape,
                weight if slope is None else weight * slope,
                direction,
                shape,
                gradient,
            )
            if self.base_damping > 0:
                # d/dx of c w (v . d) d with v = ... + rate x: positive semidefinite
                film = film + self.damping * self._rate * torch.einsum(
                    "qi,tq,tqa,qj,tqb->tiajb", shape, weight, direction, shape, direction
                )
        else:
            _, area_gradient = _area_gradient(nodes[self.patch])
            # d/dx_j of  -k (A/3) (g-g0) d N_i : area part and gap part
            d_area = torch.einsum(
                "qi,tqa,tq,tjb->tiajb",
                shape,
                direction,
                curvature / 3 * self.film_scale[:, None],
                area_gradient,
            )
            d_gap = torch.einsum(
                "qi,tq,tqa,qj,tqb->tiajb",
                shape,
                weight if slope is None else weight * slope,
                direction,
                shape,
                gradient,
            )
            film = -factor * (d_area + d_gap)
        # pressure blocks: p d2v/dx2 = -p sum_q w0 N_i N_j H
        local = -pressure * torch.einsum(
            "tq,qi,qj,tqab->tiajb", self.weight0, shape, shape, hessian
        )
        blocks = (film + local).reshape(t, 9, 9).contiguous()
        kernels = _device_kernels(nodes.device) if nodes.is_cuda else None
        local_tangent = BoundaryTangent(self.patch.contiguous(), blocks, self.fixed, kernels)
        # rank one: P' (dv/dx)(dv/dx)^T with P' in Pa/m^3
        slope_pa_per_m3 = slope_mmhg_per_ml * MMHG_TO_PA * 1e6
        factor = (self.volume_gradient(nodes) * slope_pa_per_m3.sqrt())[..., None]
        return SumBoundaryTangent((local_tangent, LowRankBoundaryTangent(factor.contiguous())))

    # ------------------------------------------------------------------ record
    def report(self, nodes):
        gap, _, _, outside = self._gap(nodes)
        excess = gap - self.rest_gap
        v = (self.fluid_m3 - (self.weight0 * gap).sum() + self._cap_m3) * 1e6
        pressure, _, beyond, failed = self.curve.evaluate(v)
        traction = self._film(excess)[0]
        rest = self.rest_gap.abs()
        return {
            "sac_pressure_mmhg": pressure,
            "sac_excess_volume_ml": v,
            "sac_film_volume_ml": (self.weight0 * gap).sum() * 1e6,
            "sac_continuation_active": beyond.to(v.dtype),
            "sac_pressure_failed": (failed | outside.any()).to(v.dtype),
            "sac_field_outside_points": outside.sum().to(v.dtype),
            "film_rest_gap_max_mm": rest.max() * 1000,
            "film_rest_gap_points_over_10mm": (rest > 0.010).sum().to(v.dtype),
            "film_rest_gap_points_over_20mm": (rest > 0.020).sum().to(v.dtype),
            "film_points": torch.as_tensor(float(rest.numel()), device=v.device, dtype=v.dtype),
            "film_traction_mean_abs_pa": traction.abs().mean(),
            "film_traction_max_abs_pa": traction.abs().max(),
            "film_largest_opening_mm": excess.max() * 1000,
            "film_largest_closing_mm": -excess.min() * 1000,
        }

    @property
    def identity(self):
        return {
            "law": "gap-field film plus global pressure-volume law of the fixed sac (v1)",
            "field": self.field.identity,
            "film_stiffness_pa_per_m": self.base_stiffness,
            "film_direction": self.film_direction,
            "film_area": self.film_area,
            "film_fading": f"k / (1 + added_fluid / {self.fading_half_ml} mL)",
            "added_fluid_ml": self.added_fluid_ml,
            "capacity_reduction_ml": self.capacity_reduction_ml,
            "pressure_volume": self.curve.identity,
            "film_volume_weights": "reference patch area (in-plane area change of the wall is neglected in V_film)",
            "load_ramp_s": self.load_ramp_s,
            **(
                {
                    "film_outward_stiffness_ratio_faces": sorted(
                        {float(v) + 1.0 for v in self.outward_extra.unique()}
                    ),
                    "film_outward_blend_width_m": self.blend_width,
                    "film_outward_law": "k for gap above rest, r k below, cubic smoothstep of the "
                    "stiffness over the blend width (traction C2)",
                }
                if self.outward_extra is not None
                else {}
            ),
            **(
                {
                    "film_damping_pa_s_per_m": self.base_damping,
                    "film_damper": "c g_dot along the rest normal, g_dot = -v.d, Newmark-consistent "
                    "velocity (Pfaller et al. 2019 spring and dashpot in parallel)",
                }
                if self.base_damping > 0
                else {}
            ),
        }


def _flatten(tangent):
    if isinstance(tangent, SumBoundaryTangent):
        return tuple(term for part in tangent.terms for term in _flatten(part))
    return (tangent,)


class SacBoundary:
    """Backstop contact plus the field law as one boundary (contact attributes pass through).

    With ``backstop`` False the contact adds no force and no tangent (it is kept for its attributes
    and reports): the film is then the only wall-to-sac force and acts on both sides of the sac."""

    def __init__(self, contact, law, backstop=True):
        self.contact, self.law, self.backstop = contact, law, backstop

    def __getattr__(self, name):
        if name in ("contact", "law"):
            raise AttributeError(name)
        return getattr(self.contact, name)

    def set_newmark_state(self, predicted_position, predicted_velocity, rate):
        self.law.set_newmark_state(predicted_position, predicted_velocity, rate)

    def force(self, nodes):
        if not self.backstop:
            return self.law.force(nodes)
        return self.contact.force(nodes) + self.law.force(nodes)

    def linearize(self, nodes):
        if not self.backstop:
            return self.law.linearize(nodes)
        return SumBoundaryTangent(
            _flatten(self.contact.linearize(nodes)) + _flatten(self.law.linearize(nodes))
        )

    def jvp(self, nodes, direction):
        self.contact.update(nodes)
        return self.linearize(nodes).apply(direction)
