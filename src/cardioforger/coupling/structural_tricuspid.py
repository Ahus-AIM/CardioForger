"""Structural TV area with adaptive Tsit5 momentum, volume and work stages."""

import math

import torch

from cardioforger.coupling.circulation import MMHG_TO_PA
from cardioforger.valves.coarse_valve_hydraulics import projected_valve_aperture


def structural_tricuspid_aperture(
    model, state, source_position, reference_area_m2, minimum_index, gain=1.0
):
    """Structural orifice -> native Borda effective area, with explicit recovery.

    The native Aeff=Aref*index/(1-index) equals
    (1/Aorifice-1/Aref)**-1 for Aorifice=Aref*index. Only the geometric
    orifice is annulus-bounded; Aeff is a hydraulic coefficient, not geometry.
    Gain1 and inherited closed leakage are assumptions, not healthy calibration.
    """
    if (
        not math.isfinite(reference_area_m2)
        or reference_area_m2 <= 0
        or not math.isfinite(minimum_index)
        or not 0 < minimum_index < 1
        or not math.isfinite(gain)
        or gain <= 0
    ):
        raise ValueError("Finite positive TV reference area/gain and index in (0,1) required")
    area = projected_valve_aperture(model, state, source_position)
    geometric_floor = reference_area_m2 * minimum_index
    orifice = torch.minimum(
        area["annular_area_m2"],
        geometric_floor + gain * area["geometric_aperture_m2"],
    )
    valid_orifice = torch.isfinite(orifice) & (orifice > 0) & (orifice < reference_area_m2)
    # Computational denominator only: invalid dynamic orifices stay invalid.
    denominator = torch.where(valid_orifice, reference_area_m2 - orifice, torch.ones_like(orifice))
    effective = orifice * reference_area_m2 / denominator
    return {
        **area,
        "orifice_area_m2": orifice,
        "borda_effective_area_m2": effective,
        "reference_area_m2": torch.full_like(orifice, reference_area_m2),
        "geometric_leakage_floor_m2": torch.full_like(orifice, geometric_floor),
        "hydraulic_area_valid": (
            area["aperture_finite"]
            & area["projected_orientation_valid"]
            & valid_orifice
            & (area["annular_area_m2"] >= geometric_floor)
        ),
    }


def tricuspid_coefficients(area_m2, blood_density):
    """Native effective inertia and Borda loss from Borda Aeff, expressed in SI.

    Native area is cm2, flow ml/s, pressure mmHg. Thus A_native=1e4*A_SI,
    rho_SI=rho_native*133.322*1e4, I_SI=6.28*rho_SI/sqrt(A_SI).
    The inherited effective inertance is not a measured anatomical throat.
    """
    density_si = blood_density * MMHG_TO_PA * 1e4
    return 6.28 * density_si / area_m2**0.5, density_si / (2 * area_m2**2)


def advance_structural_tricuspid(
    circulation, state, dt_s, p4, q3, area_m2, old_area_m2, *, arterial_pressure=None
):
    """Return a new trial circulation and a frozen-inertance work ledger.

    ``area_m2``/``old_area_m2`` are Borda effective areas, not geometric area.
    Inputs and accepted histories are immutable. Actual trial reduced-TV area
    controls momentum; older z13 still evolves but is not a second flow law.
    The positive leakage floor/cap and reduced geometry checks belong to the
    caller. Invalid dynamic areas yield finite=False, never an accepted repair.
    A separate geometry-energy term does not supply missing leaflet reactions
    or establish globally conservative fluid/solid work.
    """
    for tensor, size, name in ((state, 17, "state"), (p4, 4, "p4"), (q3, 3, "q3")):
        circulation._check(tensor, size, name)
    for area in (area_m2, old_area_m2):
        if not isinstance(area, torch.Tensor) or (
            area.shape != () or area.dtype != torch.float64 or area.device != state.device
        ):
            raise ValueError("TV areas must be scalar float64 on the circulation device")
    if not math.isfinite(dt_s) or dt_s < 0:
        raise ValueError("dt_s must be finite and nonnegative")
    if not math.isfinite(circulation.max_step_s) or circulation.max_step_s <= 0:
        raise ValueError("circulation.max_step_s must be finite and positive")
    density = circulation.parameters["BloodDensity"]
    if not math.isfinite(density) or density <= 0:
        raise ValueError("Native blood density must be finite and positive")
    valid_area = torch.isfinite(area_m2) & (area_m2 > 0)
    valid_old_area = torch.isfinite(old_area_m2) & (old_area_m2 > 0)
    safe_area = torch.where(valid_area, area_m2, torch.ones_like(area_m2))
    safe_old_area = torch.where(valid_old_area, old_area_m2, torch.ones_like(old_area_m2))
    from .adaptive_circulation import advance

    areas = torch.stack((safe_area, torch.ones_like(safe_area)))
    output, all_totals, stats = advance(
        circulation,
        state,
        p4,
        dt_s,
        prescribed=q3,
        areas=areas,
        law="tricuspid",
        arterial_pressure=arterial_pressure,
    )
    totals = all_totals[:5]
    steps = stats[1]
    inertia, _ = tricuspid_coefficients(safe_area, density)
    old_inertia, _ = tricuspid_coefficients(safe_old_area, density)
    old_flow, current_flow = state[9] * 1e-6, output[9] * 1e-6
    initial = 0.5 * inertia * old_flow.square()
    final = 0.5 * inertia * current_flow.square()
    geometry = 0.5 * (inertia - old_inertia) * old_flow.square()
    frozen_error = final - initial - totals[0] + totals[1] + totals[2]
    finite = (
        valid_area
        & valid_old_area
        & torch.isfinite(output).all()
        & torch.isfinite(torch.cat((totals, torch.stack((initial, final, geometry))))).all()
    )
    return output, {
        "finite": finite,
        "converged": finite & (totals[4] <= 1e-10),
        "borda_effective_area_m2": area_m2,
        "old_accepted_borda_effective_area_m2": old_area_m2,
        "native_effective_inertance_pa_s2_m3": inertia,
        "pressure_work_j": totals[0],
        "borda_dissipation_j": totals[1],
        "backward_euler_dissipation_j": totals[2],
        "maximum_substep_momentum_residual_pa": totals[3],
        "maximum_substep_scaled_residual": totals[4],
        "initial_frozen_inertance_energy_j": initial,
        "final_frozen_inertance_energy_j": final,
        "geometry_energy_change_j": geometry,
        "frozen_inertance_energy_error_j": frozen_error,
        "substeps": steps,
    }


def compatible_tricuspid_hydraulics_fork(source, target):
    """Only the declared TV policy may change; all other coarse physics match."""
    if source is None or target is None:
        return False
    source, target = dict(source), dict(target)
    old = source.pop("tricuspid_hydraulics", None)
    new = target.pop("tricuspid_hydraulics", None)
    model = "structural-tricuspid-native-borda-tsit5-v2"
    return (
        old != new
        and source == target
        and all(value is None or value.get("model") == model for value in (old, new))
    )
