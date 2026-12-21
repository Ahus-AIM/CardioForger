"""Shell-area TV/PV hydraulics with adaptive Tsit5 and integrated work.

Lagged shell orifices retain the native Borda effective area map and inertance.
The continuous signed momentum equations, all chamber volumes and pressure/
throat work share accepted RK stages. Geometry energy is reported separately.
Chamber pressures and shell areas remain fixed for each coupling trial.
"""

import math

import numpy as np
import torch

from cardioforger.coupling import right_shell_methods
from cardioforger.coupling.circulation import MMHG_TO_PA

MODEL = "right-shell-native-borda-tsit5-v2"


def hydraulic_parameters(circulation, ceilings_m2):
    """Native reference areas and the prepared orifice-disk ceilings (TV, PV), SI."""
    p = circulation.parameters
    reference = np.array([p["RavValveAreaRef"], p["PulArtValveAreaRef"]], float) * 1e-4
    ceilings = np.asarray(ceilings_m2, float)
    if ceilings.shape != (2,) or not np.all(np.isfinite(ceilings)) or np.any(ceilings <= 0):
        raise ValueError("Right shell area ceilings must be two positive areas")
    if np.any(ceilings >= reference):
        raise ValueError("Right shell orifice ceilings must stay below the native Aref")
    return {
        "reference_area_m2": reference.tolist(),
        "ceiling_area_m2": ceilings.tolist(),
        "pulmonary_resistance_mmhg_s_ml": p["PulArtResist"],
    }


def right_shell_areas(raw_m2, parameters):
    """Lagged shell orifices (TV, PV) -> capped orifice and native Borda effective area."""
    from cardioforger.coupling.interface_graph import device_constant

    reference = device_constant(raw_m2, parameters["reference_area_m2"])
    ceiling = device_constant(raw_m2, parameters["ceiling_area_m2"])
    valid_raw = torch.isfinite(raw_m2) & (raw_m2 > 0)
    orifice = torch.where(valid_raw, torch.minimum(raw_m2, ceiling), raw_m2)
    valid = valid_raw & (orifice < reference)
    denominator = torch.where(valid, reference - orifice, torch.ones_like(orifice))
    return {
        "raw_shell_area_m2_tv_pv": raw_m2,
        "orifice_area_m2_tv_pv": orifice,
        "borda_effective_area_m2_tv_pv": orifice * reference / denominator,
        "area_saturated_tv_pv": valid_raw & (raw_m2 >= ceiling),
        "hydraulic_area_valid_tv_pv": valid,
    }


def _coefficients(area_m2, density_native, inertia_coefficient):
    density = density_native * MMHG_TO_PA * 1e4
    return inertia_coefficient * density / np.sqrt(area_m2), density / (2 * area_m2**2)


def advance_right_shells(
    circulation, state, dt_s, p4, q3, area_m2, old_area_m2, *, arterial_pressure=None
):
    """Trial circulation with shell-area TV/PV momentum and a per-valve work ledger.

    ``area_m2``/``old_area_m2`` are (TV, PV) Borda effective areas (float64 device
    tensors); the old pair only enters the frozen-inertance geometry-energy term.
    Invalid areas yield ``finite=False`` (the caller rejects the trial), never a repair.
    """
    for tensor, size, name in ((state, 17, "state"), (p4, 4, "p4"), (q3, 3, "q3")):
        circulation._check(tensor, size, name)
    for area in (area_m2, old_area_m2):
        if not isinstance(area, torch.Tensor) or (
            area.shape != (2,) or area.dtype != torch.float64 or area.device != state.device
        ):
            raise ValueError("Right shell areas must be (2,) float64 on the circulation device")
    if not math.isfinite(dt_s) or dt_s < 0:
        raise ValueError("dt_s must be finite and nonnegative")
    valid = torch.isfinite(area_m2) & (area_m2 > 0)
    valid_old = torch.isfinite(old_area_m2) & (old_area_m2 > 0)
    safe = torch.where(valid, area_m2, torch.ones_like(area_m2))
    safe_old = torch.where(valid_old, old_area_m2, torch.ones_like(old_area_m2))
    from .adaptive_circulation import advance

    output, totals, stats = advance(
        circulation,
        state,
        p4,
        dt_s,
        prescribed=q3,
        areas=safe,
        law="right",
        arterial_pressure=arterial_pressure,
    )
    steps = stats[1]
    density = circulation.parameters["BloodDensity"] * MMHG_TO_PA * 1e4
    coefficient = circulation.right_valve_inertia_coefficient
    inertia = coefficient * density / safe.sqrt()
    old_inertia = coefficient * density / safe_old.sqrt()
    totals = totals.view(2, 5)
    old_flow, flow = state[9:11] * 1e-6, output[9:11] * 1e-6
    initial = 0.5 * inertia * old_flow.square()
    final = 0.5 * inertia * flow.square()
    geometry = 0.5 * (inertia - old_inertia) * old_flow.square()
    finite = (
        valid.all()
        & valid_old.all()
        & torch.isfinite(output).all()
        & torch.isfinite(totals).all()
        & torch.isfinite(torch.cat((initial, final, geometry))).all()
    )
    report = {
        "finite": finite,
        "converged": finite & (totals[:, 4].max() <= 1e-10),
        "borda_effective_area_m2_tv_pv": area_m2,
        "old_accepted_borda_effective_area_m2_tv_pv": old_area_m2,
        "native_effective_inertance_pa_s2_m3_tv_pv": inertia,
        "pressure_work_j_tv_pv": totals[:, 0],
        "throat_dissipation_j_tv_pv": totals[:, 1],
        "backward_euler_dissipation_j_tv_pv": totals[:, 2],
        "maximum_substep_momentum_residual_pa_tv_pv": totals[:, 3],
        "maximum_substep_scaled_residual_tv_pv": totals[:, 4],
        "frozen_inertance_energy_error_j_tv_pv": final
        - initial
        - totals[:, 0]
        + totals[:, 1]
        + totals[:, 2],
        "geometry_energy_change_j_tv_pv": geometry,
        "substeps": steps,
    }
    if circulation.right_shell_integrator == "auto":
        report["implicit_substeps"] = stats[5]
    return output, report


def pulmonary_leaflet_pressure_pa(circulation, state, rv_mmhg):
    """RV minus the pressure just distal to the PV (``pa + R Q``, native algebraic), Pa."""
    p = circulation.parameters
    pa = (state[5] - p["PulArtVolumeUnstr"]) / p["PulArtCompli"]
    return (rv_mmhg - pa - p["PulArtResist"] * state[10]) * MMHG_TO_PA


def compatible_right_shell_fork(source, target):
    """Coarse identities equal except the added right-shell hydraulics entry."""
    if source is None or target is None:
        return False
    source, target = dict(source), dict(target)
    added = target.pop("right_valve_hydraulics", None)
    return (
        added is not None
        and added.get("model") == MODEL
        and "right_valve_hydraulics" not in source
        and "tricuspid_hydraulics" not in source
        and source == target
    )


def compatible_integrator_fork(source, target):
    """Recognize only right-shell solver changes between otherwise identical flows."""

    def default_identity(flow):
        if not flow:
            return None
        right = dict(flow.get("right_valve_hydraulics") or {})
        if right.get("model") != MODEL:
            return None
        integrator = right.pop("integrator", None)
        if integrator is None:
            if right.get("momentum") != right_shell_methods.DEFAULT_MOMENTUM:
                return None
        else:
            policy = {"integrator": integrator, "momentum": right.get("momentum")}
            if not any(
                policy == right_shell_methods.optional_identity(method)
                for method in right_shell_methods.RIGHT_SHELL_INTEGRATORS
            ):
                return None
            right["momentum"] = right_shell_methods.DEFAULT_MOMENTUM
        return {**flow, "right_valve_hydraulics": right}

    normalized = default_identity(source)
    return normalized is not None and normalized == default_identity(target) and source != target
