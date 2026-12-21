"""Opt-in FP64 quintic evaluation of pinned OHara voltage-only gate rates.

The complete reference kernel generates each grid, preserving all CPP macro and
parameter branches. Two-sided six-point Newton polynomials replace only the
reviewed gate inf/decay list. A whole-cell dispatch selects the original body
before any state write whenever voltage or any interpolated coefficient is
outside the validated domain. No coefficients, state or voltages are clamped.
"""

import hashlib
import json
import re
from pathlib import Path

import numpy as np
import torch

from cardioforger.electrical.ghk import ionic_cuda_source
from cardioforger.electrical.ionic_algebra import algebra_ohara_source
from cardioforger.electrical.ionic_specialization import specialize_parameters

VOLTAGE_RATE_POLICY = "experimental-ohara-fp64-voltage-rates-quintic-v1"
VOLTAGE_RATE_PRECISION = (
    "FP64 state, coefficients and arithmetic; six-point quintic voltage-rate interpolation; "
    "whole-cell direct-expression fallback, OHara --fmad=true, no fast-math"
)

# gate -> (pure-voltage inf variable, exact reference decay expression).
# Aliases are deliberately represented by their original local names: complete
# reference source evaluation, not a guessed textual dependency expander.
GATES = {
    "m": ("m_inf", "exp(-tinc / tau_m)"),
    "h_fast": ("h_inf", "exp(-tinc / tau_h_fast)"),
    "h_slow": ("h_inf", "exp(-tinc / tau_h_slow)"),
    "j": ("j_inf", "exp(-tinc / tau_j)"),
    "h_CaMK_slow": ("h_CaMK_inf", "exp(-tinc / tau_h_CaMK_slow)"),
    "j_CaMK": ("j_CaMK_inf", "exp(-tinc / tau_j_CaMK)"),
    "m_L": ("m_L_inf", "exp(-tinc / tau_m_L)"),
    "h_L": ("h_L_inf", None),
    "h_L_CaMK": ("h_L_CaMK_inf", None),
    "a": ("a_inf", "exp(-tinc / tau_a)"),
    "i_fast": ("i_inf", "exp(-tinc / tau_i_fast)"),
    "i_slow": ("i_inf", "exp(-tinc / tau_i_slow)"),
    "a_CaMK": ("a_CaMK_inf", "exp(-tinc / tau_a_CaMK)"),
    "d": ("d_inf", "exp(-tinc / tau_d)"),
    "f_fast": ("f_inf", "exp(-tinc / tau_f_fast)"),
    "f_slow": ("f_inf", "exp(-tinc / tau_f_slow)"),
    "f_Ca_fast": ("f_Ca_inf", "exp(-tinc / tau_f_Ca_fast)"),
    "f_Ca_slow": ("f_Ca_inf", "exp(-tinc / tau_f_Ca_slow)"),
    "j_Ca": ("j_Ca_inf", None),
    "f_CaMK_fast": ("f_CaMK_inf", "exp(-tinc / tau_f_CaMK_fast)"),
    "f_Ca_CaMK_fast": ("f_Ca_CaMK_inf", "exp(-tinc / tau_f_Ca_CaMK_fast)"),
    "x_r_fast": ("x_r_inf", "exp(-tinc / tau_x_r_fast)"),
    "x_r_slow": ("x_r_inf", "exp(-tinc / tau_x_r_slow)"),
    "x_s1": ("x_s1_inf", "exp(-tinc / tau_x_s1)"),
    "x_s2": ("x_s2_inf", "exp(-tinc / tau_x_s2)"),
    "x_K1": ("x_K1_inf", "exp(-tinc / tau_x_K1)"),
}
# Collapse proven source aliases to avoid tables/loads for repeated coefficients.
ALIASES = {
    "j_inf": "h_inf",
    "j_CaMK_inf": "j_inf",
    "tau_m_L": "tau_m",
    "tau_a_CaMK": "tau_a",
    "i_CaMK_inf": "i_inf",
    "f_Ca_inf": "f_inf",
    "j_Ca_inf": "f_Ca_inf",
    "f_CaMK_inf": "f_inf",
    "f_Ca_CaMK_inf": "f_inf",
    "x_s2_inf": "x_s1_inf",
}


def canonical(expr):
    while True:
        previous = expr
        for a, b in ALIASES.items():
            expr = re.sub(r"\b" + a + r"\b", b, expr)
        if expr == previous:
            return expr


FIELDS = list(dict.fromkeys(canonical(x) for pair in GATES.values() for x in pair if x is not None))


def voltage_rate_sources(parameters, *, ghk_mode="upstream", spacing=0.01, lo=-160.0, hi=80.0):
    source, _ = algebra_ohara_source(ionic_cuda_source("ohara", ghk_mode), eighth_powers=True)
    source = specialize_parameters(source, parameters)
    for old, new in ALIASES.items():
        # Assert alias really is a direct reference assignment in the pinned source.
        if old.startswith("tau_") or old.endswith("_inf"):
            assert re.search(r"\b" + old + r"\s*=\s*" + new + r"\s*;", source), old
    intervals = round((hi - lo) / spacing) + 1
    nodes = intervals + 5
    grid = source
    end = grid.rfind("}")
    grid = (
        grid[:end]
        + "\n"
        + "".join(f"out[{j}*cell_count+cell_index]={expr};\n" for j, expr in enumerate(FIELDS))
        + grid[end:]
    )
    candidate = source
    for gate, (inf, decay) in GATES.items():
        matches = list(re.finditer(r"(?m)^\s*" + re.escape(gate) + r"\s*=\s*([^;]+);", candidate))
        assert len(matches) == 1, (gate, len(matches))
        match = matches[0]
        rhs = match[1]
        new = rhs
        new = re.sub(
            r"\b" + re.escape(inf) + r"\b",
            f"vrate(tables,{FIELDS.index(canonical(inf))},rate_i,rate_u)",
            new,
        )
        if decay:
            assert new.count(decay) == 1, (gate, decay, new)
            new = new.replace(
                decay, f"vrate(tables,{FIELDS.index(canonical(decay))},rate_i,rate_u)"
            )
        candidate = candidate[: match.start()] + f"\n{gate}=({new});" + candidate[match.end() :]
    marker = "double V_m = V * 1000.0;"
    assert candidate.count(marker) == 1
    candidate = candidate.replace(
        marker,
        marker + f"\nconst double rate_f=(V_m-({lo.hex()}))*{(1 / spacing).hex()};"
        "\nconst int rate_i=(int)rate_f;const double rate_u=rate_f-rate_i;",
    )
    helper = f"""__device__ __forceinline__ double vrate(
 const double* coefficients,int coefficient,int i,double u){{
 const double* c=coefficients+((long long)coefficient*{intervals}+i)*6;
 return (((((c[5]*(u-2.)+c[4])*(u-1.)+c[3])*u+c[2])*(u+1.)+c[1])*(u+2.)+c[0]);
 }}\n"""
    # Choose the complete original or lookup body BEFORE any state write. Validate
    # every interpolated coefficient first; invalid/overshooting coefficients use
    # original whole-cell formulas, never clipping or restarting partial history.
    marker_kernel = 'extern "C" __global__ void ionic('
    start = source.index(marker_kernel)
    brace = source.index("{", start)
    signature = source[start + len('extern "C" __global__ void ') : brace].strip()
    arguments = (
        "cell_count,state,parameters,tables,ntable,voltage,stimulation,stretches,"
        "dt,sr_release_mode,out"
    )
    prefix = source[:start]
    original_body = source[brace:]
    table_start = candidate.index(marker_kernel)
    table_brace = candidate.index("{", table_start)
    table_body = candidate[table_brace:]
    direct = (
        "__device__ __forceinline__ void "
        + signature.replace("ionic(", "ionic_direct(", 1)
        + original_body
    )
    lookup = (
        "__device__ __forceinline__ void "
        + signature.replace("ionic(", "ionic_table(", 1)
        + table_body
    )
    wrapper = f"""extern "C" __global__ void {signature}{{
 int node=blockDim.x*blockIdx.x+threadIdx.x;if(node>=cell_count)return;
 double vm=voltage[node]*1000.;bool valid=vm>={lo.hex()}&&vm<={hi.hex()};
 if(valid){{
  double f=(vm-({lo.hex()}))*{(1 / spacing).hex()};int i=(int)f;double u=f-i;
  for(int coefficient=0;coefficient<{len(FIELDS)};++coefficient){{
   double value=vrate(tables,coefficient,i,u);
   if(!(value>=0.&&value<=1.)){{valid=false;break;}}
  }}
 }}
 if(valid)ionic_table({arguments});else ionic_direct({arguments});
 }}
"""
    candidate = prefix + helper + direct + lookup + wrapper
    return (
        grid,
        candidate,
        {
            "spacing_mv": spacing,
            "range_mv": [lo, hi],
            "intervals": intervals,
            "nodes": nodes,
            "fields": FIELDS,
            "gate_names": list(GATES),
            "excluded": ["n", "i_CaMK_fast", "i_CaMK_slow", "GHK"],
            "coefficient_bytes": len(FIELDS) * intervals * 6 * 8,
            "source_sha256": hashlib.sha256(candidate.encode()).hexdigest(),
            "grid_source_sha256": hashlib.sha256(grid.encode()).hexdigest(),
            "compiler_options": ["--std=c++17", "--fmad=true"],
            "stencil": [-2, -1, 0, 1, 2, 3],
        },
    )


COEFFICIENT_KERNEL = r"""
extern "C" __global__ void coefficients(
 int intervals,int nodes,int fields,const double* values,double* result){
 int k=blockDim.x*blockIdx.x+threadIdx.x;if(k>=intervals*fields)return;
 int field=k/intervals,i=k%intervals;double y[6];
 #pragma unroll
 for(int j=0;j<6;++j)y[j]=values[(long long)field*nodes+i+j];
 result[(long long)k*6]=y[0];double factorial=1.;
 #pragma unroll
 for(int order=1;order<6;++order){
  #pragma unroll
  for(int j=0;j<6-order;++j)y[j]=y[j+1]-y[j];
  factorial*=order;result[(long long)k*6+order]=y[0]/factorial;
 }
}
"""


def prepare_voltage_rates(data, device, dt_seconds, *, ghk_mode="upstream"):
    """Construct immutable FP64 coefficient storage before any graph capture.

    Only the native 10 us fixture is tested for this policy. All construction and coefficient
    arithmetic runs on CUDA, with no per-step host copies.
    """
    if dt_seconds != 1e-5 or data.metadata["dt_seconds"] != 1e-5:
        raise ValueError("Voltage-rate interpolation requires the native 10 us fixture")
    device = torch.device(device)
    if device.type != "cuda":
        raise ValueError("Voltage-rate coefficient construction requires CUDA")
    with torch.cuda.device(device):
        if torch.cuda.is_current_stream_capturing():
            raise ValueError("Build voltage-rate coefficients before CUDA graph capture")
    import cupy as cp

    source, candidate, identity = voltage_rate_sources(data.parameters, ghk_mode=ghk_mode)
    identity.update(
        policy=VOLTAGE_RATE_POLICY,
        dt_seconds_hex=float(dt_seconds).hex(),
        parameter_sha256=hashlib.sha256(data.parameters.tobytes()).hexdigest(),
        coefficient_builder_sha256=hashlib.sha256(COEFFICIENT_KERNEL.encode()).hexdigest(),
        coefficient_builder_options=["--std=c++17", "--fmad=false"],
        grid_arithmetic="FP64 (arange(nodes)-2)*spacing+lo, then *0.001; reference V*1000",
        immutable=(
            "Torch tensor identity/version guarded; external raw-pointer mutation unsupported"
        ),
        builder_source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    )
    key = hashlib.sha256(
        json.dumps(identity, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()
    identity["table_key_sha256"] = key
    candidate = "// immutable-voltage-rate-table=" + key + "\n" + candidate
    nodes, intervals, fields = identity["nodes"], identity["intervals"], len(FIELDS)
    device = torch.device(device)
    with torch.cuda.device(device), cp.cuda.Device(device.index or 0):
        grid_module = cp.RawModule(code=source, options=("--std=c++17", "--fmad=true"))
        grid_kernel = grid_module.get_function("ionic")
        state = torch.as_tensor(data.initial_state, device=device)[:, None].repeat(1, nodes)
        parameters = torch.as_tensor(data.parameters, device=device)
        # OHara's reference kernel uses ntable for its original invalid-voltage
        # sentinel but never reads the table payload. Keep the native ABI.
        unused_tables = torch.zeros(1, device=device, dtype=torch.float64)
        volts = (torch.arange(nodes, device=device, dtype=torch.float64) - 2) * 0.01 - 160.0
        volts = volts * 0.001
        stimulus, stretch = torch.zeros_like(volts), torch.ones_like(volts)
        values = torch.empty(fields * nodes, device=device, dtype=torch.float64)
        coefficients = torch.empty(fields * intervals * 6, device=device, dtype=torch.float64)
        coefficient_module = cp.RawModule(
            code=COEFFICIENT_KERNEL, options=("--std=c++17", "--fmad=false")
        )
        with cp.cuda.ExternalStream(torch.cuda.current_stream(device).cuda_stream):
            grid_kernel(
                ((nodes + 127) // 128,),
                (128,),
                (
                    np.int32(nodes),
                    cp.from_dlpack(state),
                    cp.from_dlpack(parameters),
                    cp.from_dlpack(unused_tables),
                    np.int32(4000),
                    cp.from_dlpack(volts),
                    cp.from_dlpack(stimulus),
                    cp.from_dlpack(stretch),
                    np.float64(dt_seconds),
                    np.int32(1),
                    cp.from_dlpack(values),
                ),
            )
            coefficient_module.get_function("coefficients")(
                ((fields * intervals + 127) // 128,),
                (128,),
                (
                    np.int32(intervals),
                    np.int32(nodes),
                    np.int32(fields),
                    cp.from_dlpack(values),
                    cp.from_dlpack(coefficients),
                ),
            )
        if not torch.isfinite(coefficients).all():
            raise ValueError("Voltage-rate coefficient construction produced nonfinite values")
    return candidate, coefficients, identity
