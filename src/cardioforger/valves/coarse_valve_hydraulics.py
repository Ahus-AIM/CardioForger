"""Leaflet-driven, SI-unit reduced valve hydraulics for coarse-flow coupling.

No source 0D opening variable, phase or prescribed leaflet target is consumed.
The Borda loss is an unresolved throat closure, not resolved Navier--Stokes flow.
A subgrid area gain must be declared explicitly; effective area remains bounded
by both the instantaneous annulus and any supplied anatomical port-area ceiling.
This module does not update chamber volumes or apply solid/fluid reactions: the
outer coupled solve must use the returned flow and pressure consistently.
"""

import math
from dataclasses import asdict, dataclass

import torch

from cardioforger.valves.valve_contract import leaflet_surface_state


@dataclass(frozen=True)
class CoarseValveHydraulicOptions:
    density_kg_m3: float = 1059.9099
    proximal_resistance_pa_s_m3: float = 0.0
    base_inertance_pa_s2_m3: float = 0.0
    leakage_area_m2: float = 7.007007007007007e-7
    subgrid_area_gain: float = 1.0
    maximum_area_m2: float | None = None

    def __post_init__(self):
        values = asdict(self)
        if any(not math.isfinite(v) for v in values.values() if v is not None):
            raise ValueError("Hydraulic options must be finite")
        if (
            self.density_kg_m3 <= 0
            or self.proximal_resistance_pa_s_m3 < 0
            or self.base_inertance_pa_s2_m3 < 0
            or self.leakage_area_m2 <= 0
            or self.subgrid_area_gain <= 0
            or (self.maximum_area_m2 is not None and self.maximum_area_m2 <= self.leakage_area_m2)
        ):
            raise ValueError("Invalid hydraulic material, leakage, gain or area ceiling")


def _scalar(value, reference, name):
    if isinstance(value, torch.Tensor):
        if value.shape != () or value.dtype != torch.float64 or value.device != reference.device:
            raise ValueError(f"{name} must be scalar float64 on {reference.device}")
        return value
    # Device fill, rather than a CPU-scalar-to-CUDA copy, is graph capturable.
    return torch.full_like(reference, value)


def projected_valve_aperture(model, state, source_position, *, prepared_context=None):
    """Device-only projected aperture of admissible, separately meshed leaflets.

    Uses the model's objective annulus frame and its ordered annular vertices.
    Positive individual projected Jacobians and absence of overlapping projected
    leaflet interiors are caller prerequisites: a signed-area difference alone
    does not certify an orifice. Raw areas/validity are returned for acceptance.
    This is an area proxy, not an independently measured effective flow area.
    """
    _, aperture = leaflet_surface_state(
        model, state, source_position, prepared_context=prepared_context
    )
    return aperture


class CoarseValveHydraulics:
    """Monotone backward-Euler throat solve with an explicit work ledger.

    Frozen over a trial step:
      I*(Q1-Q0)/h + R*Q1 + rho*Q1*abs(Q1)/(2*Aeff**2) = dp - correction.

    ``extra_inertance`` is supplied by the spatial fluid model. Its eliminated
    old-flow/wall terms belong in ``fluid_pressure_correction_pa`` with the sign
    shown above. Base inertance defaults to zero to avoid silently duplicating
    resolved fluid added mass. A time-varying I requires the caller to account
    separately for geometry-dependent fluid energy; the ledger here freezes I.
    The nonlinear throat and proximal resistance are strictly dissipative.
    Returned local leaflet pressure excludes this extra bulk inertial drop;
    local throat-added mass belongs in ``base_inertance`` instead.
    """

    def __init__(self, options=None):
        self.options = options or CoarseValveHydraulicOptions()

    @property
    def configuration_metadata(self):
        return {
            "identity": "leaflet-aperture-borda-backward-euler-v1",
            **asdict(self.options),
            "units": "m, s, kg, Pa; flow m3/s; inertance Pa*s2/m3",
            "area_model": "leakage + explicit gain * projected aperture, anatomical ceiling",
            "limitations": (
                "Unresolved throat loss; no vortices, viscous boundary layers or resolved jet. "
                "Subgrid gain is not measured geometry. Frozen-inertance work ledger; "
                "outer solver owns variable-geometry added-mass work and leaflet reactions."
            ),
        }

    def aperture(self, model, state, source_position, *, prepared_context=None):
        diagnostic = projected_valve_aperture(
            model, state, source_position, prepared_context=prepared_context
        )
        annulus = diagnostic["annular_area_m2"]
        cap = annulus
        if self.options.maximum_area_m2 is not None:
            cap = torch.minimum(cap, torch.full_like(annulus, self.options.maximum_area_m2))
        unconstrained = (
            self.options.leakage_area_m2
            + self.options.subgrid_area_gain * diagnostic["geometric_aperture_m2"]
        )
        diagnostic["effective_area_m2"] = torch.minimum(unconstrained, cap)
        diagnostic["hydraulic_area_ceiling_m2"] = cap
        diagnostic["effective_area_saturated"] = unconstrained >= cap
        diagnostic["hydraulic_area_valid"] = (
            diagnostic["aperture_finite"]
            & diagnostic["projected_orientation_valid"]
            & (cap >= self.options.leakage_area_m2)
        )
        return diagnostic

    def step(
        self,
        old_flow_m3_s,
        dt_s,
        upstream_minus_reservoir_pa,
        area_m2,
        *,
        extra_inertance_pa_s2_m3=0.0,
        fluid_pressure_correction_pa=0.0,
    ):
        """Return a fresh scalar flow tensor and device acceptance diagnostics.

        Invalid dynamic area/inertance inputs produce ``finite=False`` rather
        than a host synchronization. The caller must reject them. Inputs are
        never changed. A fixed finite positive Python timestep is required.
        """
        if not isinstance(old_flow_m3_s, torch.Tensor) or (
            old_flow_m3_s.shape != () or old_flow_m3_s.dtype != torch.float64
        ):
            raise ValueError("old_flow_m3_s must be a scalar float64 tensor")
        if not isinstance(dt_s, (float, int)) or not math.isfinite(dt_s) or dt_s <= 0:
            raise ValueError("dt_s must be finite and positive")
        old = old_flow_m3_s
        area = _scalar(area_m2, old, "area_m2")
        dp = _scalar(upstream_minus_reservoir_pa, old, "upstream_minus_reservoir_pa")
        correction = _scalar(fluid_pressure_correction_pa, old, "fluid_pressure_correction_pa")
        extra = _scalar(extra_inertance_pa_s2_m3, old, "extra_inertance_pa_s2_m3")
        inertia = extra + self.options.base_inertance_pa_s2_m3
        resistance = self.options.proximal_resistance_pa_s_m3
        valid_inputs = (
            torch.isfinite(torch.stack((old, area, dp, correction, extra))).all()
            & (area > 0)
            & (extra >= 0)
        )
        # Safe inactive evaluations keep invalid trials diagnosable on-device;
        # validity is never repaired by these computational denominators.
        safe_area = torch.where(area > 0, area, area.new_ones(()))
        safe_inertia = inertia.clamp_min(0)
        borda = self.options.density_kg_m3 / (2 * safe_area.square())
        effective_dp = dp - correction
        a = safe_inertia / dt_s + resistance
        rhs = effective_dp + safe_inertia / dt_s * old
        root = (a * a + 4 * borda * rhs.abs()).clamp_min(torch.finfo(old.dtype).tiny).sqrt()
        flow = 2 * rhs / (a + root)
        inertial_drop = safe_inertia * (flow - old) / dt_s
        resistance_drop = resistance * flow
        throat_drop = borda * flow * flow.abs()
        residual = inertial_drop + resistance_drop + throat_drop - effective_dp
        scale = effective_dp.abs() + inertial_drop.abs() + throat_drop.abs() + 1.0
        initial_energy = 0.5 * safe_inertia * old.square()
        final_energy = 0.5 * safe_inertia * flow.square()
        pressure_work = dt_s * effective_dp * flow
        proximal_loss = dt_s * resistance * flow.square()
        throat_loss = dt_s * borda * flow.abs().pow(3)
        numerical_loss = 0.5 * safe_inertia * (flow - old).square()
        error = final_energy - initial_energy - pressure_work
        error = error + proximal_loss + throat_loss + numerical_loss
        finite = (
            valid_inputs
            & torch.isfinite(
                torch.stack((flow, residual, initial_energy, final_energy, pressure_work, error))
            ).all()
        )
        return flow, {
            "finite": finite,
            "converged": finite & (residual.abs() <= 1e-10 * scale),
            "residual_pa": residual,
            "effective_area_m2": area,
            "total_inertance_pa_s2_m3": inertia,
            "fluid_pressure_correction_pa": correction,
            "pre_bulk_inertance_delta_pressure_pa": effective_dp - resistance_drop,
            "bulk_inertial_pressure_drop_pa": extra * (flow - old) / dt_s,
            "local_leaflet_delta_pressure_pa": (
                effective_dp - resistance_drop - extra * (flow - old) / dt_s
            ),
            "local_throat_delta_pressure_pa": (
                effective_dp - resistance_drop - extra * (flow - old) / dt_s
            ),
            "inertial_pressure_drop_pa": inertial_drop,
            "proximal_pressure_drop_pa": resistance_drop,
            "throat_pressure_drop_pa": throat_drop,
            "initial_frozen_inertance_energy_j": initial_energy,
            "final_frozen_inertance_energy_j": final_energy,
            "effective_pressure_work_j": pressure_work,
            "reservoir_pressure_work_j": dt_s * dp * flow,
            "fluid_pressure_correction_work_j": dt_s * correction * flow,
            "proximal_dissipation_j": proximal_loss,
            "throat_dissipation_j": throat_loss,
            "backward_euler_dissipation_j": numerical_loss,
            "frozen_inertance_energy_balance_error_j": error,
        }
