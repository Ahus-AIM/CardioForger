"""Experimental FP32 thorax forward with separate canonical per-ray rescue."""

import re
from pathlib import Path

import numpy as np
import torch

_MODULES = {}


def _source():
    original = Path(__file__).with_name("shadow_kernels.cu").read_text()
    helpers = original[: original.index("// FP32 intervals")]
    helpers = helpers.replace("double", "float").replace("INF_D", "FAST_INF")
    helpers = re.sub(
        r"#define FAST_INF[^\n]*", "#define FAST_INF __int_as_float(0x7f800000)", helpers
    )
    helpers = helpers.replace("sqrt(", "sqrtf(").replace("fmax(", "fmaxf(")
    helpers = helpers.replace("fmin(", "fminf(").replace("fabs(", "fabsf(")
    helpers = helpers.replace("floor(", "floorf(")
    names = re.findall(r"__device__\s+(?:\w+\s+)?(\w+)\(", helpers)
    for name in names:
        helpers = re.sub(r"\b" + name + r"\b", "fast_" + name, helpers)
    helpers = helpers.replace("Interval", "FastInterval")
    guarded = ["quadric", "slab", "cylinder", "body_interval", "in_organ", "in_cavity", "excluded"]
    # Add a private ray flag to each guarded helper and every helper invocation.
    for name in guarded:
        token = "fast_" + name + "("
        start = 0
        while (at := helpers.find(token, start)) >= 0:
            end = at + len(token)
            depth = 1
            while depth:
                depth += (helpers[end] == "(") - (helpers[end] == ")")
                end += 1
            definition = helpers[max(0, at - 40) : at].rfind("__device__") >= 0
            addition = ",bool& rescue" if definition else ",rescue"
            helpers = helpers[: end - 1] + addition + helpers[end - 1 :]
            start = end + len(addition)
    helpers = (
        helpers.replace("return valid_interval", "return fast_valid_interval")
        if "return valid_interval" in helpers
        else helpers
    )
    helpers = helpers.replace(
        "return fast_valid_interval((-b-root)",
        "if(fabsf(disc)<1e-4f*(b*b+fabsf(a*cc)+1e-12f))rescue=true;"
        "return fast_valid_interval((-b-root)",
    )
    helpers = helpers.replace(
        "bool parallel=fabsf(d[k])<1e-12;",
        "if(fabsf(d[k])<1e-6f&&(fabsf(o[k]-low[k])<1e-5f||"
        "fabsf(o[k]-high[k])<1e-5f))rescue=true;bool parallel=fabsf(d[k])<1e-12;",
    )
    helpers = helpers.replace(
        "return fast_norm3f(p)<1.0f;",
        "float norm=fast_norm3f(p);if(fabsf(norm-1.f)<1e-4f)rescue=true;return norm<1.0f;",
    )
    helpers = helpers.replace(
        "return sdf<=float(-g[34]);",
        "if(fabsf(sdf+g[34])<1e-5f)rescue=true;return sdf<=float(-g[34]);",
    )
    helpers = helpers.replace(
        "float ax=floorf(",
        "for(int k=0;k<3;k++){float cell=(world[k]-g[35+k])*(1.f/g[38]);"
        "float frac=cell-floorf(cell);if(frac<1e-3f||frac>1.f-1e-3f)rescue=true;}"
        "float ax=floorf(",
    )
    helpers = re.sub(r"(?<![\w.])(\d+\.\d*(?:e[+-]?\d+)?|\d+e[+-]?\d+)(?![\w.])", r"\1f", helpers)
    # Separate rescue shader avoids inflating the fast shader's register allocation.
    begin = original.index("template<typename Output,bool Adaptive")
    end = original.index("#define SHADOW_KERNEL", begin)
    rescue = original[begin:end].replace("shadow_impl(", "shadow_rescue_impl(long long ray,")
    rescue = rescue.replace(
        "for(long long i=(long long)blockIdx.x*blockDim.x+threadIdx.x;i<n;"
        "i+=(long long)gridDim.x*blockDim.x){",
        "{long long i=ray;",
    )
    return (
        original
        + "\n"
        + helpers
        + "\n"
        + rescue
        + r"""
extern "C" __global__ void shadow_fast(const float* points,long long n,const float* origins,
 const float* g,const float* bodies,int nb,const float* field,int nx,int ny,int nz,
 int samples,float* out,unsigned char* flags){
 int origin_index=blockIdx.y;const float* origin=origins+3*origin_index;
 for(long long i=(long long)blockIdx.x*blockDim.x+threadIdx.x;i<n;
     i+=(long long)gridDim.x*blockDim.x){
  bool rescue=false;float o[3],x[3],d[3];
  fast_reference_body(origin,g,o);fast_reference_body(points+3*i,g,x);
  for(int k=0;k<3;k++)d[k]=x[k]-o[k];float length=sqrtf(fast_dot3d(d,d)),db=0;
  for(int j=0;j<nb;j++){
   const float* b=bodies+10*j;if(b[9]==0)continue;
   FastInterval interval=fast_body_interval(b,o,d,rescue);
   float first=fmaxf(interval.first,0),last=fminf(interval.last,1);
   float fraction=fmaxf(last-first,0);if(!isfinite(fraction))fraction=0;
   if(fabsf(interval.first)<1e-5f||fabsf(interval.last-1.f)<1e-5f)rescue=true;
   if(b[1]!=0){
    if(!isfinite(interval.first)||last<=first)fraction=0;
    else {int member=0;
     for(int s=0;s<samples;s++){
      float k=(float(s)+.5f)/samples,t=first+(last-first)*k,u[3],world[3];
      for(int a=0;a<3;a++)u[a]=o[a]+t*d[a];
      if(!fast_in_organ(u,b,rescue)||!fast_in_cavity(u,g,rescue))continue;
      fast_posed_world(u,g,world);member+=!fast_excluded(world,g,field,nx,ny,nz,rescue);
     }
     fraction=(float(member)/samples)*(last-first);
    }
   }
   db+=(b[9]*(fraction*length))*100.f;
  }
  out[(long long)origin_index*n+i]=powf(10.f,-db/20.f);
  flags[(long long)origin_index*n+i]=rescue;
 }
}
extern "C" __global__ void shadow_rescue(const double* points,long long n,const double* origins,
 const double* g,const double* bodies,int nb,const float* field,int nx,int ny,int nz,
 int samples,float* out,const long long* selected,long long count){
 long long slot=(long long)blockIdx.x*blockDim.x+threadIdx.x;
 if(slot>=count)return;long long packed=selected[slot],i=packed%n,origin_index=packed/n;
 shadow_rescue_impl<float,false,false,false>(i,points,n,origins+3*origin_index,g,bodies,nb,
   field,nx,ny,nz,samples,out+origin_index*n);
}
"""
    )


def shadowing_fast(layer, points, origins, time_s, frequency_hz, alphas, baseline, samples=32):
    """Experimental forward only; return factors and per-ray canonical-rescue flags."""
    if not points.is_cuda or points.requires_grad or origins.requires_grad:
        raise ValueError("Experimental shadow fast path requires unfitted CUDA inputs")
    if torch.cuda.is_current_stream_capturing():
        raise ValueError("Experimental shadow rescue compaction requires an uncaptured stream")
    if points.ndim != 2 or origins.ndim != 2 or points.shape[1] != 3 or origins.shape[1] != 3:
        raise ValueError("Experimental shadow inputs must have shape (N,3)")
    if not 1 <= samples <= 128:
        raise ValueError("Experimental shadow sample count must be between 1 and 128")
    if not len(points) or not len(origins):
        shape = (len(points), len(origins))
        return points.new_empty(shape, dtype=torch.float32), points.new_empty(
            shape, dtype=torch.uint8
        )
    if layer.exclusion.distance.requires_grad:
        raise ValueError("Experimental shadow exclusion field must be unfitted")
    import cupy

    from .shadow_cuda import _packet

    geometry, bodies, field, _, _ = _packet(layer, time_s, frequency_hz, alphas, baseline)
    points = points.double().contiguous()
    origins = origins.double().contiguous()
    fast = [value.float() for value in (points, origins, geometry, bodies)]
    output = torch.empty(len(origins), len(points), device=points.device)
    flags = torch.empty_like(output, dtype=torch.uint8)
    index = points.device.index or 0
    with (
        torch.cuda.device(index),
        cupy.cuda.Device(index),
        cupy.cuda.ExternalStream(torch.cuda.current_stream(index).cuda_stream),
    ):
        if index not in _MODULES:
            _MODULES[index] = cupy.RawModule(
                code=_source(), options=("--std=c++17", "--fmad=false")
            )
        tail = (
            np.int32(len(bodies)),
            cupy.from_dlpack(field),
            *(np.int32(size) for size in field.shape),
            np.int32(samples),
            cupy.from_dlpack(output),
            cupy.from_dlpack(flags),
        )
        values = fast
        args = (
            cupy.from_dlpack(values[0]),
            np.int64(len(points)),
            *(cupy.from_dlpack(value) for value in values[1:]),
            *tail,
        )
        _MODULES[index].get_function("shadow_fast")(
            ((len(points) + 127) // 128, len(origins)), (128,), args
        )
        selected = torch.nonzero(flags.reshape(-1), as_tuple=False).flatten()
        if len(selected):
            values = (points, origins, geometry, bodies)
            rescue_tail = (*tail[:-1], cupy.from_dlpack(selected), np.int64(len(selected)))
            args = (
                cupy.from_dlpack(values[0]),
                np.int64(len(points)),
                *(cupy.from_dlpack(value) for value in values[1:]),
                *rescue_tail,
            )
            _MODULES[index].get_function("shadow_rescue")(
                ((len(selected) + 127) // 128,), (128,), args
            )
    return output.T.contiguous(), flags.T.contiguous()
