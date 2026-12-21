// Preserve the prepared FP32 pair law while streaming segment boxes.
#include <cuda_runtime.h>
using int64_t = long long;

// Reject nonfinite/subnormal inputs by bits, before FTZ arithmetic.
__device__ void reject(int* flag) { atomicExch(flag,1); }
__device__ unsigned checked(float a,int* flag) {
    unsigned bits=__float_as_uint(a), magnitude=bits&0x7fffffffU;
    if(magnitude>=0x7f800000U || (magnitude!=0 && magnitude<0x00800000U)) reject(flag);
    return bits;
}
__device__ float add(float a,float b,int* flag) {
    unsigned aa=checked(a,flag),bb=checked(b,flag);
    float r=__fadd_rn(a,b);
    unsigned rr=checked(r,flag);
    if((rr&0x7fffffffU)==0 &&
       !((aa&0x7fffffffU)==0 && (bb&0x7fffffffU)==0) &&
       (aa^bb)!=0x80000000U) reject(flag);
    return r;
}
__device__ float mul(float a,float b,int* flag) {
    unsigned aa=checked(a,flag)&0x7fffffffU,bb=checked(b,flag)&0x7fffffffU;
    if(aa!=0 && bb!=0) {
        int exponent=int(aa>>23)+int(bb>>23)-254;
        // Product lies in[2^exponent,2^(exponent+2)); deliberately conservative.
        if(exponent < -126 || exponent > 125) reject(flag);
    }
    float r=__fmul_rn(a,b);checked(r,flag);return r;
}
__device__ float div(float a,float b,int* flag) {
    unsigned aa=checked(a,flag)&0x7fffffffU,bb=checked(b,flag)&0x7fffffffU;
    float r=__fdiv_rn(a,b);unsigned rr=checked(r,flag)&0x7fffffffU;
    if(bb==0 || (aa!=0 && rr==0)) reject(flag);
    return r;
}

__device__ void minimum(float* address, float value) {
    int* bits = reinterpret_cast<int*>(address);
    int old = atomicCAS(bits,0,0);
    while (value < __int_as_float(old)) {
        int seen = atomicCAS(bits, old, __float_as_int(value));
        if (seen == old) break;
        old = seen;
    }
}
extern "C" __global__ void margin(
    const float* a, const float* ab, const float* denom,
    const float* r0, const float* r1, const int64_t* first,
    const int64_t* last, const int64_t segments,
    const int64_t sy, const int64_t sz, const float spacing, float* output, int* unsafe) {
    const int64_t s = blockIdx.x;
    if (s >= segments) return;
    const int64_t ex = max(int64_t(0),last[3*s]-first[3*s]);
    const int64_t ey = max(int64_t(0),last[3*s+1]-first[3*s+1]);
    const int64_t ez = max(int64_t(0),last[3*s+2]-first[3*s+2]);
    const int64_t n = ex*ey*ez;
    const float ax=a[3*s],ay=a[3*s+1],az=a[3*s+2];
    const float dx=ab[3*s],dy=ab[3*s+1],dz=ab[3*s+2];
    for(int64_t k=int64_t(blockIdx.y)*blockDim.x+threadIdx.x;k<n;k+=int64_t(gridDim.y)*blockDim.x){
        const int64_t ix=k/(ey*ez)+first[3*s];
        const int64_t iy=(k/ez)%ey+first[3*s+1];
        const int64_t iz=k%ez+first[3*s+2];
        const float px=mul(add(float(ix),0.5f,unsafe),spacing,unsafe);
        const float py=mul(add(float(iy),0.5f,unsafe),spacing,unsafe);
        const float pz=mul(add(float(iz),0.5f,unsafe),spacing,unsafe);
        const float vx=add(px,-ax,unsafe),vy=add(py,-ay,unsafe),vz=add(pz,-az,unsafe);
        const float dot=add(add(mul(vx,dx,unsafe),mul(vz,dz,unsafe),unsafe),mul(vy,dy,unsafe),unsafe);
        const float t=fminf(fmaxf(div(dot,denom[s],unsafe),0.0f),1.0f);
        const float qx=add(ax,mul(t,dx,unsafe),unsafe);
        const float qy=add(ay,mul(t,dy,unsafe),unsafe);
        const float qz=add(az,mul(t,dz,unsafe),unsafe);
        const float rx=add(px,-qx,unsafe),ry=add(py,-qy,unsafe),rz=add(pz,-qz,unsafe);
        const float squared=add(add(mul(rx,rx,unsafe),mul(rz,rz,unsafe),unsafe),mul(ry,ry,unsafe),unsafe);
        const float distance=sqrtf(squared);checked(distance,unsafe);
        const float radius=add(r0[s],mul(t,add(r1[s],-r0[s],unsafe),unsafe),unsafe);
        const float value=add(distance,-radius,unsafe);
        minimum(output+(ix*sy+iy)*sz+iz,value);
    }
}
