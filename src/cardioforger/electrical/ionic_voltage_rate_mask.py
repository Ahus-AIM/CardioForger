"""Opt-in exact cache of voltage-rate interpolation admissibility.

A conservative Bernstein certificate skips the existing per-query validator only
when its represented quintic and FP64 Horner evaluation stay inside [0,1] across
the entire grid cell. Unknown cells run the original validator unchanged. The
coefficient payload, interpolator and ionic cell bodies are never modified.
"""

import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from cardioforger.electrical.ionic_rate_cache import prepare_cached_voltage_rates
from cardioforger.electrical.ionic_voltage_rates import FIELDS

MASK_EXECUTION_POLICY = "bernstein-safe-admissibility-cache-v1"

MASK_KERNEL = r"""
extern "C" __global__ void safe_mask(int intervals,int fields,const double* coefficients,
 double* result){
 int i=blockIdx.x*blockDim.x+threadIdx.x;if(i>=intervals)return;
 const int choose[6][6]={{1,0,0,0,0,0},{1,1,0,0,0,0},{1,2,1,0,0,0},
 {1,3,3,1,0,0},{1,4,6,4,1,0},{1,5,10,10,5,1}};
 const double eps=0x1p-52;bool safe=true;
 for(int field=0;field<fields && safe;++field){
  const double* c=coefficients+((long long)field*intervals+i)*6;
  bool constant=true;
  for(int j=1;j<6;++j)if(c[j]!=0.)constant=false;
  if(constant){if(!(c[0]>=0.&&c[0]<=1.))safe=false;continue;}
  // The power-basis conversion is exactly the same algebraic Newton Horner
  // expansion, but operates on polynomial coefficients rather than a query.
  double p[6]={c[5],0.,0.,0.,0.,0.};double sumabs=0.;
  const double weights[6]={1.,3.,6.,6.,6.,12.};
  for(int j=0;j<6;++j)sumabs+=weights[j]*fabs(c[j]);
  int degree=0;
  for(int j=4;j>=0;--j){
   double shift=(double)(j-2);
   for(int k=degree+1;k>=1;--k){
    double product=shift*p[k];sumabs+=fabs(p[k-1])+fabs(product);
    p[k]=p[k-1]-product;sumabs+=fabs(p[k]);
   }
   double product=shift*p[0];sumabs+=fabs(c[j])+fabs(product);
   p[0]=c[j]-product;sumabs+=fabs(p[0]);++degree;
  }
  double b[6];
  for(int k=0;k<6;++k){
   double value=0.;
   for(int j=0;j<=k;++j){
    double term=p[j]*((double)choose[k][j]/(double)choose[5][j]);
    value+=term;sumabs+=fabs(term)+fabs(value);
   }
   b[k]=value;
  }
  // max(1,S) prevents subnormal/zero error margins. Unknown tiny tails use
  // the old exact per-query validator. The separate constant case above is exact.
  if(!isfinite(sumabs)){safe=false;break;}
  double scale=fmax(1.,sumabs);double margin=256.*eps*scale;
  if(!isfinite(scale)||!isfinite(margin)){safe=false;break;}
  for(int k=0;k<6;++k){
   if(!(b[k]>=margin && b[k]<=1.-margin)){safe=false;break;}
  }
 }
 result[i]=safe?1.:0.;
}
"""


def masked_rate_source(source, coefficient_count, identity):
    """Bind the proof recipe to source while retaining the exact unknown predicate."""
    fields = len(FIELDS)
    original = f"""  for(int coefficient=0;coefficient<{fields};++coefficient){{
   double value=vrate(tables,coefficient,i,u);
   if(!(value>=0.&&value<=1.)){{valid=false;break;}}
  }}"""
    if source.count(original) != 1:
        raise ValueError("Safe rate cache requires the pinned per-query validator")
    replacement = f"""  if(tables[{coefficient_count}LL+i]!=1.){{
{original}
  }}"""
    proof = {
        "execution_policy": MASK_EXECUTION_POLICY,
        "coefficient_table_key_sha256": identity["table_key_sha256"],
        "builder_source_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "mask_kernel_sha256": hashlib.sha256(MASK_KERNEL.encode()).hexdigest(),
        "builder_options": ["--std=c++17", "--fmad=false"],
        "margin": "256*DBL_EPSILON*max(1,sumabs(conversion+Bernstein+Horner-weighted terms))",
        "subnormal_guard": "max(1,S) gives a normal positive margin; unknown tiny tails unchanged",
        "constant_case": "c1..c5 exact zero and c0 in [0,1]",
        "unknown": "Exact original per-query validator, not forced direct fallback",
        "mask_offset_doubles": coefficient_count,
        "intervals": identity["intervals"],
    }
    key = hashlib.sha256(
        json.dumps(proof, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()
    proof["cache_key_sha256"] = key
    candidate = (
        "// exact-rate-predicate-cache=" + key + "\n" + source.replace(original, replacement)
    )
    return candidate, proof


def prepare_masked_voltage_rates(data, device, dt_seconds, *, ghk_mode="upstream"):
    """Build a guarded appended mask before graph capture; never copy tables to host."""
    import cupy as cp

    source, coefficients, identity = prepare_cached_voltage_rates(
        data, device, dt_seconds, ghk_mode=ghk_mode
    )
    intervals = identity["intervals"]
    extended = torch.empty(
        coefficients.numel() + intervals, device=coefficients.device, dtype=torch.float64
    )
    extended[: coefficients.numel()].copy_(coefficients)
    mask = extended[coefficients.numel() :]
    module = cp.RawModule(code=MASK_KERNEL, options=("--std=c++17", "--fmad=false"))
    with (
        torch.cuda.device(coefficients.device),
        cp.cuda.Device(coefficients.device.index or 0),
        cp.cuda.ExternalStream(torch.cuda.current_stream(coefficients.device).cuda_stream),
    ):
        module.get_function("safe_mask")(
            ((intervals + 127) // 128,),
            (128,),
            (
                np.int32(intervals),
                np.int32(len(FIELDS)),
                cp.from_dlpack(coefficients),
                cp.from_dlpack(mask),
            ),
        )
    candidate, proof = masked_rate_source(source, coefficients.numel(), identity)
    proof["safe_intervals"] = int(mask.sum())
    identity = {**identity, "predicate_cache": proof}
    return candidate, extended, identity
