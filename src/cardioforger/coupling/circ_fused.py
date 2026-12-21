"""Lower-latency coarse circulation coupling on CUDA (fused scalar stages).

Execution only; equations, tolerances, iteration counts and decisions are unchanged.

Unsupported structures (no right-shell hydraulics, structural tricuspid, linearized area
coupling) and CPU tensors keep the eager stages of ``CoarseBloodFlow.advance``, which
are also the reference of ``tests/test_circ_fused.py``.
"""

import math
from types import SimpleNamespace

import numpy as np
import torch

from cardioforger.coupling.adaptive_circulation import cuda_device_source
from cardioforger.coupling.circulation import MMHG_TO_PA
from cardioforger.coupling.interface_graph import _capture
from cardioforger.coupling.right_shell_methods import DEFAULT_RIGHT_SHELL_INTEGRATOR
from cardioforger.flow.coarse_flow import PotentialOperators

_SOURCE = r"""
#define MMHG 133.322
__device__ __forceinline__ bool finite_(double x) { return isfinite(x); }
// torch.minimum / torch.maximum: NaN propagating.
__device__ __forceinline__ double tmin(double a, double b) {
    return isnan(a) ? a : (isnan(b) ? b : fmin(a, b));
}
__device__ __forceinline__ double tmax(double a, double b) {
    return isnan(a) ? a : (isnan(b) ? b : fmax(a, b));
}
// Tensor.clamp_min(lo): NaN propagating.
__device__ __forceinline__ double clamp_min_(double v, double lo) {
    return isnan(v) ? v : fmax(v, lo);
}

// Match the CUDA sum over the first eight contiguous FP64 state entries.
// The eager reference rounds in a warp reduction with offsets 4, 2, 1.
template<bool absolute = false>
__device__ __forceinline__ double volume_sum(const double *s) {
    double a[4];
    for (int i = 0; i < 4; ++i) {
        a[i] = absolute ? fabs(s[i]) + fabs(s[i + 4]) : s[i] + s[i + 4];
    }
    return (a[0] + a[2]) + (a[1] + a[3]);
}

// FRONT output layout (doubles).
#define F_TOTALS 0
#define F_INERTIA 10
#define F_ENERGY 12
#define F_GEOMETRY 14
#define F_DP 16
#define F_LEAFLET 19
#define F_PULMONARY 22
#define F_SIZE 23

extern "C" __global__ void circ_front(
    const double *unknown, const double *state, const double *p, const double *area_in,
    const double *old_area_in, const double *fluid_drop, const double *resistance,
    const double duration, const double max_step, const double inertia_coefficient,
    const double coef_density, const double sa_unstr, const double sa_inv_c,
    const double pv_unstr, const double pv_inv_c, const double pa_unstr,
    const double pa_inv_c, const double pa_resist,
    double *circulation, double *flow_out, double *out, unsigned char *flags,
    long long *stats) {
    if (blockIdx.x != 0 || threadIdx.x != 0) return;
    // flow = unknown[4:] * 1e-6 ; pressure = unknown[:4]
    double q[3], ch[4];
    for (int i = 0; i < 3; ++i) q[i] = unknown[4 + i] * 1e-6;
    for (int i = 0; i < 4; ++i) ch[i] = unknown[i];
    // advance_right_shells: validity and safe areas (torch.where).
    bool valid[2], valid_old[2];
    double area[2], safe_old[2];
    for (int k = 0; k < 2; ++k) {
        valid[k] = finite_(area_in[k]) && area_in[k] > 0.;
        valid_old[k] = finite_(old_area_in[k]) && old_area_in[k] > 0.;
        area[k] = valid[k] ? area_in[k] : 1.0;
        safe_old[k] = valid_old[k] ? old_area_in[k] : 1.0;
    }
    double s[17], totals[10];
    run_circulation<2, 21>(state, ch, p, q, area, duration, max_step,
                           inertia_coefficient, s, totals, stats);
    // Project only the roundoff-size volume defect, using the same two passes
    // as the eager solver. Nonfinite or larger defects invalidate the trial.
    const double initial_volume = volume_sum(state);
    const double volume_limit = (100.0 * 0x1.0p-52) * volume_sum<true>(state);
    for (int i = 0; i < 2; ++i) {
        const double correction = initial_volume - volume_sum(s);
        s[2] += fabs(correction) <= volume_limit ? correction : nan("");
    }
    // advance_right_shells: Torch tail (ledger, finiteness).
    bool finite = valid[0] && valid[1] && valid_old[0] && valid_old[1];
    for (int i = 0; i < 17; ++i) finite = finite && finite_(s[i]);
    for (int i = 0; i < 10; ++i) finite = finite && finite_(totals[i]);
    double inertia[2], energy[2], geometry[2];
    for (int k = 0; k < 2; ++k) {
        inertia[k] = (1.0 / sqrt(area[k])) * coef_density;
        const double old_inertia = (1.0 / sqrt(safe_old[k])) * coef_density;
        const double old_flow = state[9 + k] * 1e-6, flow = s[9 + k] * 1e-6;
        const double initial = (inertia[k] * 0.5) * (old_flow * old_flow);
        const double final_ = (inertia[k] * 0.5) * (flow * flow);
        geometry[k] = ((inertia[k] - old_inertia) * 0.5) * (old_flow * old_flow);
        finite = finite && finite_(initial) && finite_(final_) && finite_(geometry[k]);
        const double *t = totals + 5 * k;
        energy[k] = (((final_ - initial) - t[0]) + t[1]) + t[2];
    }
    const bool converged = finite && (tmax(totals[4], totals[9]) <= 1e-10);
    for (int i = 0; i < 17; ++i) circulation[i] = s[i];
    for (int i = 0; i < 10; ++i) out[F_TOTALS + i] = totals[i];
    for (int k = 0; k < 2; ++k) {
        out[F_INERTIA + k] = inertia[k];
        out[F_ENERGY + k] = energy[k];
        out[F_GEOMETRY + k] = geometry[k];
    }
    flags[0] = finite;
    flags[1] = converged;
    // _evaluate_front: pressure jumps and leaflet loads.
    const double arterial = (s[1] - sa_unstr) * sa_inv_c;
    const double venous = (s[6] - pv_unstr) * pv_inv_c;
    const double lv = ch[0], ra = ch[1], rv = ch[2], la = ch[3];
    double dp[3] = {(lv - arterial) * MMHG, (la - lv) * MMHG, (venous - la) * MMHG};
    double local[3];
    for (int i = 0; i < 3; ++i) {
        flow_out[i] = q[i];
        out[F_DP + i] = dp[i];
        local[i] = (dp[i] - fluid_drop[i]) - (resistance[i] * q[i]);
    }
    out[F_LEAFLET + 0] = local[1];
    out[F_LEAFLET + 1] = (ra - rv) * MMHG;
    out[F_LEAFLET + 2] = local[0];
    // pulmonary_leaflet_pressure_pa (used by the back stage).
    const double pa = (s[5] - pa_unstr) * pa_inv_c;
    out[F_PULMONARY] = ((rv - pa) - (s[10] * pa_resist)) * MMHG;
}

// BACK output layout (doubles): per valve block, then globals.
#define B_VALVE 22
#define B_CAP 0
#define B_GAIN_EFFECTIVE 1
#define B_EFFECTIVE 2
#define B_FLOW 3
#define B_REPORT 4   /* 18 report doubles, HYDRO_FIELDS order */
#define B_CORRECTION 44
#define B_RESIDUAL 47 /* volume residual (4) then hydraulic residual (3) */
#define B_MOMENTUM 54
#define B_ENERGY_ERROR 57
#define B_SIZE 59
// bool layout: per valve 6 (gain_saturated, gain_valid, saturated, area_valid, finite,
// converged), then valid.
#define BB_VALVE 6
#define BB_VALID 12
#define BB_SIZE 13

__device__ void throat_(double old, double dt, double inv_dt, double dp, double area,
                        double correction, double extra, double base_inertance,
                        double resistance, double density, double dt_resistance,
                        double tiny, double *r, unsigned char *finite_out,
                        unsigned char *converged_out, double *flow_out) {
    // CoarseValveHydraulics.step, operation by operation.
    const double inertia = extra + base_inertance;
    const bool valid_inputs = finite_(old) && finite_(area) && finite_(dp)
        && finite_(correction) && finite_(extra) && (area > 0.) && (extra >= 0.);
    const double safe_area = area > 0. ? area : 1.0;
    const double safe_inertia = clamp_min_(inertia, 0.);
    const double borda = (1.0 / ((safe_area * safe_area) * 2.)) * density;
    const double effective_dp = dp - correction;
    const double a = (safe_inertia * inv_dt) + resistance;
    const double rhs = effective_dp + ((safe_inertia * inv_dt) * old);
    const double root = sqrt(clamp_min_((a * a) + ((borda * 4.) * fabs(rhs)), tiny));
    const double flow = (rhs * 2.) / (a + root);
    const double inertial_drop = (safe_inertia * (flow - old)) * inv_dt;
    const double resistance_drop = flow * resistance;
    const double throat_drop = (borda * flow) * fabs(flow);
    const double residual = ((inertial_drop + resistance_drop) + throat_drop) - effective_dp;
    const double scale = ((fabs(effective_dp) + fabs(inertial_drop)) + fabs(throat_drop)) + 1.0;
    const double initial_energy = (safe_inertia * 0.5) * (old * old);
    const double final_energy = (safe_inertia * 0.5) * (flow * flow);
    const double pressure_work = (effective_dp * dt) * flow;
    const double proximal_loss = (flow * flow) * dt_resistance;
    const double absolute = fabs(flow);
    const double throat_loss = (borda * dt) * ((absolute * absolute) * absolute);
    const double numerical_loss = (safe_inertia * 0.5) * ((flow - old) * (flow - old));
    double error = (final_energy - initial_energy) - pressure_work;
    error = ((error + proximal_loss) + throat_loss) + numerical_loss;
    const bool finite = valid_inputs && finite_(flow) && finite_(residual)
        && finite_(initial_energy) && finite_(final_energy) && finite_(pressure_work)
        && finite_(error);
    const double bulk = (extra * (flow - old)) * inv_dt;
    const double pre_bulk = effective_dp - resistance_drop;
    *flow_out = flow;
    *finite_out = finite;
    *converged_out = finite && (fabs(residual) <= (scale * 1e-10));
    r[0] = residual;
    r[1] = inertia;
    r[2] = pre_bulk;
    r[3] = bulk;
    r[4] = pre_bulk - bulk;
    r[5] = pre_bulk - bulk;
    r[6] = inertial_drop;
    r[7] = resistance_drop;
    r[8] = throat_drop;
    r[9] = initial_energy;
    r[10] = final_energy;
    r[11] = pressure_work;
    r[12] = (dp * dt) * flow;
    r[13] = (correction * dt) * flow;
    r[14] = proximal_loss;
    r[15] = throat_loss;
    r[16] = numerical_loss;
    r[17] = error;
}

extern "C" __global__ void circ_back(
    const double *unknown, const double *old_flow, const double *diagonal,
    const double *fluid_drop, const double *front, const double *circulation,
    const double *resistance, const double *volumes,
    const double *annulus0, const double *geometric0, const bool *aperture_finite0,
    const bool *orientation0, const double *annulus1, const double *geometric1,
    const bool *aperture_finite1, const bool *orientation1, const double *raw_override,
    const bool *valve_valid_in, const bool *right_valid, const unsigned char *right_flags,
    const double dt, const double inv_dt, const double dt_1e6, const double density,
    const double tiny, const double base0, const double proximal0, const double density0,
    const double dt_r0, const double leakage0, const double gain0, const double cap0,
    const double base1, const double proximal1, const double density1, const double dt_r1,
    const double leakage1, const double gain1, const double cap1, const int flags_in,
    double *out, bool *bout) {
    if (blockIdx.x != 0 || threadIdx.x != 0) return;
    // flags_in bits: 0/1 override AV/MV, 2/3 replaced (diagnostic only) AV/MV,
    // 4/5 capped AV/MV, 6 right-shell hydraulics.
    const double *dp = front + F_DP;
    double flow[3], correction[3];
    for (int i = 0; i < 3; ++i) {
        flow[i] = unknown[4 + i] * 1e-6;
        correction[i] = fluid_drop[i] - ((diagonal[i] * (flow[i] - old_flow[i])) * inv_dt);
        out[B_CORRECTION + i] = correction[i];
    }
    bool valve_valid = *valve_valid_in;
    if (flags_in & 64) valve_valid = valve_valid && (right_valid[0] && right_valid[1])
        && (bool)right_flags[1];
    const double *annulus[2] = {annulus0, annulus1};
    const double *geometric[2] = {geometric0, geometric1};
    const bool *aperture_finite[2] = {aperture_finite0, aperture_finite1};
    const bool *orientation[2] = {orientation0, orientation1};
    const double base[2] = {base0, base1}, proximal[2] = {proximal0, proximal1};
    const double hdensity[2] = {density0, density1}, dt_r[2] = {dt_r0, dt_r1};
    const double leakage[2] = {leakage0, leakage1}, gain[2] = {gain0, gain1};
    const double cap_value[2] = {cap0, cap1};
    double predictions[3], effective[2];
    for (int k = 0; k < 2; ++k) {
        double *o = out + B_VALVE * k;
        bool *bo = bout + BB_VALVE * k;
        // CoarseValveHydraulics.aperture tail.
        const double cap = (flags_in & (16 << k)) ? tmin(*annulus[k], cap_value[k]) : *annulus[k];
        const double unconstrained = ((*geometric[k]) * gain[k]) + leakage[k];
        const double gain_effective = tmin(unconstrained, cap);
        const bool gain_saturated = unconstrained >= cap;
        const bool gain_valid = (*aperture_finite[k]) && (*orientation[k]) && (cap >= leakage[k]);
        double area = gain_effective;
        bool saturated = gain_saturated, area_valid = gain_valid;
        if (flags_in & (1 << k)) {  // _apply_hydraulic_area_override
            const double raw = raw_override[k];
            const bool valid_raw = finite_(raw) && raw > 0.;
            area = valid_raw ? tmin(raw, cap) : raw;
            saturated = valid_raw && (raw >= cap);
            area_valid = gain_valid && valid_raw;
        }
        effective[k] = area;
        o[B_CAP] = cap;
        o[B_GAIN_EFFECTIVE] = gain_effective;
        o[B_EFFECTIVE] = area;
        bo[0] = gain_saturated;
        bo[1] = gain_valid;
        bo[2] = saturated;
        bo[3] = area_valid;
        unsigned char finite, converged;
        throat_(old_flow[k], dt, inv_dt, dp[k], area, correction[k], diagonal[k], base[k],
                proximal[k], hdensity[k], dt_r[k], tiny, o + B_REPORT, &finite, &converged,
                &predictions[k]);
        o[B_FLOW] = predictions[k];
        bo[4] = finite;
        bo[5] = converged;
        const bool gate = (flags_in & (4 << k)) ? (finite_(area) && area > 0.) : area_valid;
        valve_valid = valve_valid && gate && (bool)converged;
    }
    predictions[2] = ((dp[2] - correction[2]) + ((diagonal[2] * old_flow[2]) * inv_dt))
        / (resistance[2] + (diagonal[2] * inv_dt));
    double *residual = out + B_RESIDUAL;
    const int cavity[4] = {0, 3, 4, 7};
    for (int i = 0; i < 4; ++i) residual[i] = volumes[i] - circulation[cavity[i]];
    for (int i = 0; i < 3; ++i) residual[4 + i] = (flow[i] - predictions[i]) * dt_1e6;
    double momentum[3];
    for (int k = 0; k < 2; ++k) {
        const double current = flow[k], previous = old_flow[k];
        const double quadratic = (1.0 / ((effective[k] * effective[k]) * 2.)) * density;
        const double pressure_residual =
            (((((current - previous) * base[k]) * inv_dt + resistance[k] * current)
              + ((quadratic * current) * fabs(current))) + fluid_drop[k]) - dp[k];
        momentum[k] = pressure_residual;
        out[B_ENERGY_ERROR + k] = ((-pressure_residual) * current) * dt;
    }
    momentum[2] = ((resistance[2] * flow[2]) + fluid_drop[2]) - dp[2];
    bool valid = valve_valid;
    for (int i = 0; i < 7; ++i) valid = valid && finite_(residual[i]) && finite_(unknown[i]);
    for (int i = 0; i < 3; ++i) {
        out[B_MOMENTUM + i] = momentum[i];
        valid = valid && finite_(momentum[i]);
    }
    bout[BB_VALID] = valid;
}
"""

# circ_front layout (see _SOURCE).
_F = {"totals": 0, "inertia": 10, "energy": 12, "geometry": 14, "dp": 16, "leaflet": 19}
_F_PULMONARY, _F_SIZE = 22, 23
# circ_back layout.
_B_VALVE, _B_CORRECTION, _B_RESIDUAL, _B_MOMENTUM, _B_ENERGY_ERROR, _B_SIZE = 22, 44, 47, 54, 57, 59
_BB_VALVE, _BB_VALID, _BB_SIZE = 6, 12, 13
# CoarseValveHydraulics.step report keys, in order; None marks a pass-through input.
_HYDRO_KEYS = (
    ("finite", "bool", 4),
    ("converged", "bool", 5),
    ("residual_pa", "double", 0),
    ("effective_area_m2", None, "area"),
    ("total_inertance_pa_s2_m3", "double", 1),
    ("fluid_pressure_correction_pa", None, "correction"),
    ("pre_bulk_inertance_delta_pressure_pa", "double", 2),
    ("bulk_inertial_pressure_drop_pa", "double", 3),
    ("local_leaflet_delta_pressure_pa", "double", 4),
    ("local_throat_delta_pressure_pa", "double", 5),
    ("inertial_pressure_drop_pa", "double", 6),
    ("proximal_pressure_drop_pa", "double", 7),
    ("throat_pressure_drop_pa", "double", 8),
    ("initial_frozen_inertance_energy_j", "double", 9),
    ("final_frozen_inertance_energy_j", "double", 10),
    ("effective_pressure_work_j", "double", 11),
    ("reservoir_pressure_work_j", "double", 12),
    ("fluid_pressure_correction_work_j", "double", 13),
    ("proximal_dissipation_j", "double", 14),
    ("throat_dissipation_j", "double", 15),
    ("backward_euler_dissipation_j", "double", 16),
    ("frozen_inertance_energy_balance_error_j", "double", 17),
)
_REPORT_OFFSET = 4

_KERNELS = {}


def _kernel(device, name, integrator):
    key = (device.index, name, integrator)
    kernel = _KERNELS.get(key)
    if kernel is None:
        import cupy

        with cupy.cuda.Device(device.index):
            module = cupy.RawModule(
                code=cuda_device_source(integrator) + _SOURCE,
                options=("--std=c++17", "--fmad=false"),
            )
            for entry in ("circ_front", "circ_back"):
                _KERNELS.setdefault((device.index, entry, integrator), module.get_function(entry))
            # The back stage is identical for every integrator.
            _KERNELS.setdefault(
                (device.index, "circ_back", DEFAULT_RIGHT_SHELL_INTEGRATOR),
                _KERNELS[(device.index, "circ_back", integrator)],
            )
        kernel = _KERNELS[key]
    return kernel


def _launch(device, name, arguments, *, integrator=DEFAULT_RIGHT_SHELL_INTEGRATOR):
    import cupy

    with (
        cupy.cuda.Device(device.index),
        cupy.cuda.ExternalStream(torch.cuda.current_stream(device).cuda_stream),
    ):
        _kernel(device, name, integrator)((1,), (1,), arguments)


def _pointer(tensor, dtype, size):
    if (
        tensor.dtype != dtype
        or tensor.numel() != size
        or not tensor.is_contiguous()
        or not tensor.is_cuda
    ):
        raise ValueError("Fused circulation input layout differs")
    return np.uint64(tensor.data_ptr())


def supported(context):
    """Structures the fused stages reproduce; others keep the eager evaluation."""
    return (
        context.right_areas is not None
        and context.old_tv_area is None
        and context.sensitivity is None
        and context.fluid.predicted_position.is_cuda
    )


def front(circulation, state, dt_s, unknown, fluid_drop, resistance, area, old_area):
    """(circulation, right report, flow, dp, leaflet pressure, pulmonary leaflet pressure,
    output values, output flags).

    Same values as ``advance_right_shells`` followed by the pressure-jump block of the
    eager front stage and ``pulmonary_leaflet_pressure_pa``.
    """
    device = unknown.device
    if not math.isfinite(dt_s) or dt_s < 0:
        raise ValueError("dt_s must be finite and nonnegative")
    max_step = circulation.max_step_s
    if not math.isfinite(max_step) or max_step <= 0:
        raise ValueError("Positive circulation maximum step required")
    p = circulation.parameters
    density = p["BloodDensity"] * MMHG_TO_PA * 1e4
    coefficient = circulation.right_valve_inertia_coefficient
    output = torch.empty_like(state)
    flow = unknown.new_empty(3)
    values = unknown.new_empty(_F_SIZE)
    flags = torch.empty(2, dtype=torch.uint8, device=device)
    stats = torch.empty(6, dtype=torch.int64, device=device)
    _launch(
        device,
        "circ_front",
        (
            _pointer(unknown, torch.float64, 7),
            _pointer(state, torch.float64, 17),
            _pointer(circulation._cuda_parameters, torch.float64, 35),
            _pointer(area, torch.float64, 2),
            _pointer(old_area, torch.float64, 2),
            _pointer(fluid_drop, torch.float64, 3),
            _pointer(resistance, torch.float64, 3),
            np.float64(dt_s),
            np.float64(max_step),
            np.float64(coefficient),
            np.float64(coefficient * density),
            np.float64(p["SysArtVolumeUnstr"]),
            np.float64(1.0 / p["SysArtCompli"]),
            np.float64(p["PulVenVolumeUnstr"]),
            np.float64(1.0 / p["PulVenCompli"]),
            np.float64(p["PulArtVolumeUnstr"]),
            np.float64(1.0 / p["PulArtCompli"]),
            np.float64(p["PulArtResist"]),
            np.uint64(output.data_ptr()),
            np.uint64(flow.data_ptr()),
            np.uint64(values.data_ptr()),
            np.uint64(flags.data_ptr()),
            np.uint64(stats.data_ptr()),
        ),
        integrator=circulation.right_shell_integrator,
    )
    circulation.last_adaptive_diagnostics = stats
    booleans = flags.view(torch.bool)
    totals = values[_F["totals"] : _F["totals"] + 10].view(2, 5)
    report = {
        "finite": booleans[0],
        "converged": booleans[1],
        "borda_effective_area_m2_tv_pv": area,
        "old_accepted_borda_effective_area_m2_tv_pv": old_area,
        "native_effective_inertance_pa_s2_m3_tv_pv": values[_F["inertia"] : _F["inertia"] + 2],
        "pressure_work_j_tv_pv": totals[:, 0],
        "throat_dissipation_j_tv_pv": totals[:, 1],
        "backward_euler_dissipation_j_tv_pv": totals[:, 2],
        "maximum_substep_momentum_residual_pa_tv_pv": totals[:, 3],
        "maximum_substep_scaled_residual_tv_pv": totals[:, 4],
        "frozen_inertance_energy_error_j_tv_pv": values[_F["energy"] : _F["energy"] + 2],
        "geometry_energy_change_j_tv_pv": values[_F["geometry"] : _F["geometry"] + 2],
        "substeps": stats[1],
    }
    if circulation.right_shell_integrator == "auto":
        report["implicit_substeps"] = stats[5]
    return (
        output,
        report,
        flow,
        values[_F["dp"] : _F["dp"] + 3],
        values[_F["leaflet"] : _F["leaflet"] + 3],
        values[_F_PULMONARY],
        values,
        flags,
    )


def back(
    *,
    unknown,
    old_flow,
    diagonal,
    fluid_drop,
    front_values,
    front_flags,
    circulation,
    resistance,
    volumes,
    apertures,
    hydraulics,
    override_areas,
    override_valves,
    replaced,
    valve_valid,
    right_valid,
    dt,
    density,
):
    """Scalar back stage: ``(hydro reports, area reports, predictions, correction,
    volume residual, hydraulic residual, residual, momentum, energy error, valid)``.

    ``apertures``: the two ``projected_valve_aperture`` dicts (AV, MV); ``hydraulics``: the two
    ``CoarseValveHydraulics``; ``override_valves``/``replaced``: per-valve flags of the eager
    override and diagnostic-only check.
    """
    device = unknown.device
    values = unknown.new_empty(_B_SIZE)
    booleans = torch.empty(_BB_SIZE, dtype=torch.bool, device=device)
    flags = 0
    for k in range(2):
        flags |= int(override_valves[k]) << k
        flags |= int(replaced[k]) << (2 + k)
        flags |= int(hydraulics[k].options.maximum_area_m2 is not None) << (4 + k)
    flags |= int(right_valid is not None) << 6
    valve_parameters = []
    for hydraulic in hydraulics:
        o = hydraulic.options
        valve_parameters += [
            np.float64(o.base_inertance_pa_s2_m3),
            np.float64(o.proximal_resistance_pa_s_m3),
            np.float64(o.density_kg_m3),
            np.float64(dt * o.proximal_resistance_pa_s_m3),
            np.float64(o.leakage_area_m2),
            np.float64(o.subgrid_area_gain),
            np.float64(0.0 if o.maximum_area_m2 is None else o.maximum_area_m2),
        ]
    if override_areas is not None and (
        override_areas.dtype != torch.float64 or not override_areas.is_contiguous()
    ):
        raise ValueError("Fused circulation override layout differs")
    if right_valid is not None:
        _pointer(right_valid, torch.bool, 2)
    dummy = unknown
    pointers = []
    for aperture in apertures:
        pointers += [
            _pointer(aperture["annular_area_m2"], torch.float64, 1),
            _pointer(aperture["geometric_aperture_m2"], torch.float64, 1),
            _pointer(aperture["aperture_finite"], torch.bool, 1),
            _pointer(aperture["projected_orientation_valid"], torch.bool, 1),
        ]
    _launch(
        device,
        "circ_back",
        (
            _pointer(unknown, torch.float64, 7),
            _pointer(old_flow, torch.float64, 3),
            _pointer(diagonal, torch.float64, 3),
            _pointer(fluid_drop, torch.float64, 3),
            _pointer(front_values, torch.float64, _F_SIZE),
            _pointer(circulation, torch.float64, 17),
            _pointer(resistance, torch.float64, 3),
            _pointer(volumes, torch.float64, 4),
            *pointers,
            np.uint64((dummy if override_areas is None else override_areas).data_ptr()),
            _pointer(valve_valid, torch.bool, 1),
            np.uint64((valve_valid if right_valid is None else right_valid).data_ptr()),
            _pointer(front_flags, torch.uint8, 2),
            np.float64(dt),
            np.float64(1.0 / dt),
            np.float64(dt * 1e6),
            np.float64(density),
            np.float64(torch.finfo(torch.float64).tiny),
            *valve_parameters,
            np.int32(flags),
            np.uint64(values.data_ptr()),
            np.uint64(booleans.data_ptr()),
        ),
    )
    correction = values[_B_CORRECTION : _B_CORRECTION + 3]
    hydro_reports, area_reports, predictions = [], [], []
    for k, aperture in enumerate(apertures):
        block = values[_B_VALVE * k : _B_VALVE * (k + 1)]
        flags_k = booleans[_BB_VALVE * k : _BB_VALVE * (k + 1)]
        cap, gain_effective, effective = block[0], block[1], block[2]
        area = {
            **aperture,
            "effective_area_m2": gain_effective,
            "hydraulic_area_ceiling_m2": cap,
            "effective_area_saturated": flags_k[0],
            "hydraulic_area_valid": flags_k[1],
        }
        if override_valves[k]:
            area = {
                **area,
                "gain_effective_area_m2": gain_effective,
                "raw_shell_area_m2": override_areas[k],
                "effective_area_m2": effective,
                "effective_area_saturated": flags_k[2],
                "hydraulic_area_valid": flags_k[3],
            }
        passthrough = {"area": area["effective_area_m2"], "correction": correction[k]}
        report = {}
        for key, kind, index in _HYDRO_KEYS:
            if kind is None:
                report[key] = passthrough[index]
            elif kind == "bool":
                report[key] = flags_k[index]
            else:
                report[key] = block[_REPORT_OFFSET + index]
        predictions.append(block[3])
        hydro_reports.append(report)
        area_reports.append(area)
    residual = values[_B_RESIDUAL : _B_RESIDUAL + 7]
    return SimpleNamespace(
        hydro_reports=hydro_reports,
        area_reports=area_reports,
        correction=correction,
        volume_residual=residual[:4],
        hydraulic_residual=residual[4:],
        residual=residual,
        momentum=values[_B_MOMENTUM : _B_MOMENTUM + 3],
        energy_error=values[_B_ENERGY_ERROR : _B_ENERGY_ERROR + 2],
        valid=booleans[_BB_VALID],
        values=values,
        booleans=booleans,
    )


class OperatorGraph:
    """Both chambers' operator terms (no host read) replayed from one CUDA graph."""

    def __init__(self, chambers):
        self.chambers = chambers
        self._key = None
        self._graph = None

    def __call__(self, position):
        key = (tuple(position.shape), position.dtype, position.device)
        if self._key != key:
            self._static = torch.empty_like(position)
            self._static.copy_(position)

            def run():
                return tuple(chamber.operator_terms(self._static) for chamber in self.chambers)

            self._graph = _capture(run, position.device)
            self._key = key
        self._static.copy_(position)
        graph, outputs = self._graph
        graph.replay()
        # Owned copies: a later replay must not change this step's operators.
        return tuple(tuple(term.clone() for term in terms) for terms in outputs)


def complete_operators(terms):
    """``PotentialOperators`` from graph terms, adding the deferred spectrum."""
    return tuple(PotentialOperators(*t[:5], torch.linalg.eigvalsh(t[0]).min(), t[5]) for t in terms)
