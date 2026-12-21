"""Adaptive integration for native 17-state circulation paths."""

import math

import numpy as np
import torch

from cardioforger.core.adaptive_rk import cuda_header, tsit5_numpy
from cardioforger.coupling import right_shell_methods

POLICY = {
    "method": "adaptive-cuda-tsit5-v1",
    "controller": "PID(0.4,0.3,0)",
    "rtol": 1e-7,
    "scaled_atol": 1e-9,
    "shell_work_rtol": right_shell_methods.SHELL_RTOL,
    "shell_work_scaled_atol": right_shell_methods.SHELL_SCALED_ATOL,
    "precision": "float64",
    "volume_invariant": "roundoff projection into systemic venous volume",
}


def legacy_flow_identity(target):
    """Exact old identity for the authorized eirik numerical migration only."""
    from copy import deepcopy

    result = deepcopy(target)
    if result is None:
        return None
    right = result.get("right_valve_hydraulics")
    if right and right.get("model") == "right-shell-native-borda-tsit5-v2":
        right.pop("integrator", None)
        right["model"] = "right-shell-native-borda-BE-substeps-v1"
        right["momentum"] = (
            "Native I(Aeff), Borda(Aeff) and PulArtResist; backward Euler per "
            "native circulation substep, volumes RK4 with the frozen substep flows"
        )
    tv = result.get("tricuspid_hydraulics")
    if tv and tv.get("model") == "structural-tricuspid-native-borda-tsit5-v2":
        tv["model"] = "structural-tricuspid-native-borda-BE-substeps-v1"
        tv["momentum"] = "Native I(Aeff), B(Aeff); backward Euler in native circulation substeps"
    return result


_SCALES = np.array([100.0] * 12 + [1.0] * 4 + [100.0] + [0.001] * 4)
_MODULES = {}
_SOURCE = r"""
template<int Law,int N,bool ImposedArterialPressure> struct CirculationRhs {
 const double *ch,*p,*q;
 double *residual;
 double inertia[2],borda[2],resistance[2];
 __device__ double scale(int i)const{return i<12||i==16?100.:(i<17?1.:.001);}
 __device__ void operator()(double t,const double* s,double* r)const {
  if constexpr(Law==0) rates(s,ch,p,r);
  else if constexpr(ImposedArterialPressure) right_rates_with_arterial_pressure(s,ch,p,q,q[3],r);
  else right_rates(s,ch,p,q,r);
  for(int i=17;i<N;i++)r[i]=0;
  if(Law>=2)for(int k=0;k<(Law==2?2:1);k++) {
   double pa=(s[5]-p[10])/p[9];
   double dp=(k==0?ch[1]-ch[2]:ch[2]-pa)*133.322;
   double I=inertia[k],B=borda[k],R=resistance[k],Q=s[9+k]*1e-6;
   double derivative=(dp-R*Q-B*Q*fabs(Q))/I;
   r[9+k]=derivative*1e6;
   r[17+2*k]=dp*Q;r[18+2*k]=R*Q*Q+B*fabs(Q)*Q*Q;
  }
 }
 __device__ void accepted(double,const double* s)const {
  if(Law>=2)for(int k=0;k<(Law==2?2:1);k++) {
   double pa=(s[5]-p[10])/p[9],dp=(k==0?ch[1]-ch[2]:ch[2]-pa)*133.322;
   double I=inertia[k],B=borda[k],R=resistance[k],Q=s[9+k]*1e-6;
   double derivative=(dp-R*Q-B*Q*fabs(Q))/I;
   double err=I*derivative+R*Q+B*Q*fabs(Q)-dp;
   if(isfinite(err)){
    residual[2*k]=fmax(residual[2*k],fabs(err));
    residual[2*k+1]=fmax(residual[2*k+1],fabs(err)/(fabs(I*derivative)+fabs(R*Q)+fabs(B*Q*fabs(Q))+fabs(dp)+1));
   }
  }
 }
};
template<int Law,int N,bool ImposedArterialPressure=false>
__device__ void run_circulation(const double* initial,
 const double* ch,const double* p,const double* q,const double* area,double duration,
 double max_step,double inertia_coefficient,double* output,double* totals,long long* stats) {
 double y[N],result[N],residual[4]={0,0,0,0};
 for(int i=0;i<N;i++)y[i]=i<17?initial[i]:0;
 if(Law!=0){y[8]=q[0]*1e6;y[11]=q[1]*1e6;}
 CirculationRhs<Law,N,ImposedArterialPressure> rhs{ch,p,q,residual,{},{},{}};
 // The shell areas and resistance are frozen for the whole coupling trial.
 if constexpr(Law>=2) {
  double rho=p[0]*133.322*1e4;
  double coefficient=Law==3?6.28:inertia_coefficient;
  for(int k=0;k<(Law==2?2:1);k++) {
   rhs.inertia[k]=coefficient*rho/sqrt(area[k]);
   rhs.borda[k]=rho/(2*area[k]*area[k]);
   rhs.resistance[k]=k==0?0:p[8]*133.322*1e6;
  }
 }
 if constexpr(Law==2) {
  solve_right_shell<N>(y,result,duration,max_step,rhs,stats);
 } else {
  cardiac_rk::solve<cardiac_rk::Tsit5,N,double,true>(y,result,nullptr,duration,
    fmin(2e-6,max_step),max_step,Law==3?shell_rtol:1e-7,
    Law==3?shell_scaled_atol:1e-9,false,rhs,stats);
 }
 for(int i=0;i<17;i++)output[i]=result[i];
 for(int k=0;k<2;k++) {
  totals[5*k]=Law>=2?result[17+2*k]:0;
  totals[5*k+1]=Law>=2?result[18+2*k]:0;
  totals[5*k+2]=0; // no backward-Euler artificial dissipation
  totals[5*k+3]=residual[2*k];totals[5*k+4]=residual[2*k+1];
 }
}
"""

_CUDA_KERNELS = r"""
#define CIRC(NAME,LAW,N,IMPOSED) \
extern "C" __global__ void NAME(const double* initial,const double* ch,const double* p, \
 const double* q,const double* area,double duration,double max_step,double inertia, \
 double* output,double* totals,long long* stats) { \
 run_circulation<LAW,N,IMPOSED>(initial,ch,p,q,area,duration,max_step,inertia,output,totals,stats);}
CIRC(circulation_native,0,17,false)
CIRC(circulation_prescribed,1,17,false)
CIRC(circulation_right,2,21,false)
CIRC(circulation_tricuspid,3,21,false)
CIRC(circulation_prescribed_aortic,1,17,true)
CIRC(circulation_right_aortic,2,21,true)
CIRC(circulation_tricuspid_aortic,3,21,true)
"""


def cuda_device_source(right_integrator=right_shell_methods.DEFAULT_RIGHT_SHELL_INTEGRATOR):
    """Shared device integration code for standalone and fused circulation kernels."""
    from .circulation import _RATES_CUDA
    from .coarse_circulation import _KERNEL

    return (
        cuda_header()
        + _RATES_CUDA.split('extern "C"')[0]
        + _KERNEL.split('extern "C"')[0]
        + right_shell_methods.cuda_source(right_integrator)
        + _SOURCE
    )


def _cpu(model, state, pressure, prescribed, area, duration, limit, law, arterial_pressure):
    from .coarse_circulation import _cpu_rates

    y = np.zeros(21 if law in {"right", "tricuspid"} else 17)
    y[:17] = state.detach().numpy()
    if law != "native":
        y[8], y[11] = prescribed[:2] * 1e6
    p = model.parameters
    rho = p["BloodDensity"] * 133.322 * 1e4
    count = 2 if law == "right" else 1
    residual = np.zeros(4)

    def rates(value):
        if law == "native":
            return model.rates(torch.from_numpy(value), torch.from_numpy(pressure)).numpy()
        result = np.zeros_like(value)
        result[:17] = _cpu_rates(value[:17], pressure, prescribed, p, arterial_pressure)
        if len(value) > 17:
            pa = (value[5] - p["PulArtVolumeUnstr"]) / p["PulArtCompli"]
            drops = np.array([pressure[1] - pressure[2], pressure[2] - pa]) * 133.322
            for k in range(count):
                inertia = (
                    (6.28 if law == "tricuspid" else model.right_valve_inertia_coefficient)
                    * rho
                    / np.sqrt(area[k])
                )
                borda = rho / (2 * area[k] ** 2)
                resistance = 0 if k == 0 else p["PulArtResist"] * 133.322 * 1e6
                flow = value[9 + k] * 1e-6
                derivative = (drops[k] - resistance * flow - borda * flow * abs(flow)) / inertia
                result[9 + k] = derivative * 1e6
                result[17 + 2 * k] = drops[k] * flow
                result[18 + 2 * k] = resistance * flow**2 + borda * abs(flow) ** 3
        return result

    def accepted(value):
        if len(value) == 17:
            return
        rate = rates(value)
        pa = (value[5] - p["PulArtVolumeUnstr"]) / p["PulArtCompli"]
        drops = np.array([pressure[1] - pressure[2], pressure[2] - pa]) * 133.322
        for k in range(count):
            inertia = (
                (6.28 if law == "tricuspid" else model.right_valve_inertia_coefficient)
                * rho
                / np.sqrt(area[k])
            )
            borda = rho / (2 * area[k] ** 2)
            resistance = 0 if k == 0 else p["PulArtResist"] * 133.322 * 1e6
            flow = value[9 + k] * 1e-6
            terms = [inertia * rate[9 + k] * 1e-6, resistance * flow, borda * flow * abs(flow)]
            error = abs(sum(terms) - drops[k])
            residual[2 * k] = max(residual[2 * k], error)
            residual[2 * k + 1] = max(
                residual[2 * k + 1], error / (sum(abs(v) for v in terms) + abs(drops[k]) + 1)
            )

    shell = len(y) > 17
    result, stats = tsit5_numpy(
        y,
        rates,
        duration,
        scales=_SCALES[: len(y)],
        max_step=limit,
        rtol=POLICY["shell_work_rtol"] if shell else POLICY["rtol"],
        atol=POLICY["shell_work_scaled_atol"] if shell else POLICY["scaled_atol"],
        accepted=accepted,
    )
    totals = np.zeros((2, 5))
    if shell:
        for k in range(count):
            totals[k, :2] = result[17 + 2 * k : 19 + 2 * k]
            totals[k, 3:] = residual[2 * k : 2 * k + 2]
    output = torch.from_numpy(result[:17].copy())
    _preserve_volume(output, state)
    return (
        output,
        torch.from_numpy(totals.ravel()),
        torch.from_numpy(stats),
    )


def _preserve_volume(output, initial):
    # The eight volume equations have one redundant linear invariant. Restore
    # only summation roundoff, never a finite integration defect or failed solve.
    for _ in range(2):
        correction = initial[:8].sum() - output[:8].sum()
        limit = 100 * torch.finfo(output.dtype).eps * initial[:8].abs().sum()
        output[2] += torch.where(
            correction.abs() <= limit, correction, torch.full_like(correction, float("nan"))
        )


def advance(
    model,
    state,
    pressure,
    duration,
    *,
    prescribed=None,
    areas=None,
    law="native",
    max_step=None,
    arterial_pressure=None,
):
    """Return endpoint, work ledger and device diagnostics for an immutable trial."""
    if not math.isfinite(duration) or duration < 0:
        raise ValueError("Finite nonnegative circulation duration required")
    limit = model.max_step_s if max_step is None else max_step
    if not math.isfinite(limit) or limit <= 0:
        raise ValueError("Positive circulation maximum step required")
    if arterial_pressure is not None and (
        law == "native"
        or arterial_pressure.shape != ()
        or arterial_pressure.dtype != state.dtype
        or arterial_pressure.device != state.device
    ):
        raise ValueError(
            "Prescribed left flow requires a scalar arterial pressure on the state device"
        )
    if state.device.type != "cuda":
        flow = np.zeros(3) if prescribed is None else prescribed.detach().numpy()
        area = np.ones(2) if areas is None else areas.detach().numpy()
        return _cpu(
            model,
            state,
            pressure.detach().numpy(),
            flow,
            area,
            duration,
            limit,
            law,
            None if arterial_pressure is None else float(arterial_pressure),
        )
    import cupy as cp

    index = state.device.index
    integrator = (
        model.right_shell_integrator
        if law == "right"
        else right_shell_methods.DEFAULT_RIGHT_SHELL_INTEGRATOR
    )
    key = (index, integrator)
    flow = state.new_zeros(3) if prescribed is None else prescribed
    if arterial_pressure is not None:
        flow = torch.cat((flow, arterial_pressure[None]))
    kernel = "circulation_" + law + ("_aortic" if arterial_pressure is not None else "")
    area = state.new_ones(2) if areas is None else areas
    output, totals = torch.empty_like(state), state.new_empty(10)
    stats = torch.empty(6, dtype=torch.int64, device=state.device)
    with (
        cp.cuda.Device(index),
        cp.cuda.ExternalStream(torch.cuda.current_stream(state.device).cuda_stream),
    ):
        if key not in _MODULES:
            _MODULES[key] = cp.RawModule(
                code=cuda_device_source(integrator) + _CUDA_KERNELS,
                options=("--std=c++17", "--fmad=false"),
            )
        args = [
            cp.from_dlpack(t.contiguous())
            for t in (state, pressure, model._cuda_parameters, flow, area)
        ]
        _MODULES[key].get_function(kernel)(
            (1,),
            (1,),
            (
                *args,
                np.float64(duration),
                np.float64(limit),
                np.float64(model.right_valve_inertia_coefficient),
                cp.from_dlpack(output),
                cp.from_dlpack(totals),
                cp.from_dlpack(stats),
            ),
        )
    _preserve_volume(output, state)
    model.last_adaptive_diagnostics = stats
    return output, totals, stats
