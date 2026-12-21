#include <cuda_runtime.h>
#include <math.h>
struct V3 { float x,y,z; };
__device__ __forceinline__ float norm(float x,float low,float factor) {
 // Match only the legacy AUTO particle_grid coordinate operations (CuPy -ftz=true).
 float a,b,c;
 asm("sub.rn.ftz.f32 %0, %1, %2;" : "=f"(a) : "f"(x), "f"(low));
 asm("mul.rn.ftz.f32 %0, %1, %2;" : "=f"(b) : "f"(a), "f"(factor));
 asm("sub.rn.ftz.f32 %0, %1, %2;" : "=f"(c) : "f"(b), "f"(1.f));
 return c;
}
__device__ __forceinline__ float source(float q,int size) {
 // Installed GridSampler.cuh and sm120 SASS: add, inner FMA, multiply by half.
 float s=__fmul_rn(__fmaf_rn(__fadd_rn(q,1.f),(float)size,-1.f),.5f);
 if(s>2147483648.f || s< -2147483648.f || !isfinite(s)) s=-100.f;
 return s;
}
__device__ __forceinline__ void sample_two(
 const float* f0,const float* f1,V3 p,const float* low,const float* factor,
 int D,int H,int W,V3& a,V3& b,float* diagnostic=nullptr) {
 float qx=norm(p.x,low[0],factor[0]), qy=norm(p.y,low[1],factor[1]), qz=norm(p.z,low[2],factor[2]);
 float x=source(qx,D),y=source(qy,H),z=source(qz,W);
 int ix=__float2int_rd(x),iy=__float2int_rd(y),iz=__float2int_rd(z);
 float wx[2]={__fsub_rn((float)(ix+1),x),__fsub_rn(x,(float)ix)};
 float wy[2]={__fsub_rn((float)(iy+1),y),__fsub_rn(y,(float)iy)};
 float wz[2]={__fsub_rn((float)(iz+1),z),__fsub_rn(z,(float)iz)};
 float weight[8]; int index[8]; bool valid[8];
 #pragma unroll
 for(int d=0;d<2;++d) {
  #pragma unroll
  for(int h=0;h<2;++h) {
   #pragma unroll
   for(int w=0;w<2;++w) {
    int k=4*d+2*h+w;
    // Tensor W,H,D corresponds to world z,y,x. Original corner order is tnw,tne,tsw,tse,bnw,bne,bsw,bse.
    weight[k]=__fmul_rn(__fmul_rn(wz[w],wy[h]),wx[d]);
    valid[k]=ix+d>=0 && ix+d<D && iy+h>=0 && iy+h<H && iz+w>=0 && iz+w<W;
    index[k]=valid[k] ? ((ix+d)*H+iy+h)*W+iz+w : 0;
   }
  }
 }
 float av[3],bv[3];
 #pragma unroll
 for(int c=0;c<3;++c) {
  float sum0=0.f,sum1=0.f;
  #pragma unroll
  for(int k=0;k<8;++k) {
   if(valid[k]) {
    sum0=__fmaf_rn(weight[k],f0[c*D*H*W+index[k]],sum0);
    sum1=__fmaf_rn(weight[k],f1[c*D*H*W+index[k]],sum1);
   }
  }
  av[c]=sum0;bv[c]=sum1;
 }
 a={av[0],av[1],av[2]};b={bv[0],bv[1],bv[2]};
 if(diagnostic) {
  diagnostic[0]=qx;diagnostic[1]=qy;diagnostic[2]=qz;
  diagnostic[3]=x;diagnostic[4]=y;diagnostic[5]=z;
  #pragma unroll
  for(int k=0;k<8;++k)diagnostic[6+k]=weight[k];
 }
}
__device__ __forceinline__ V3 velocity(const float* f0,const float* f1,V3 p,const float* low,const float* factor,int D,int H,int W,float w0,float w1) {
 V3 a,b;sample_two(f0,f1,p,low,factor,D,H,W,a,b);
 return {__fadd_rn(__fmul_rn(w0,a.x),__fmul_rn(w1,b.x)),__fadd_rn(__fmul_rn(w0,a.y),__fmul_rn(w1,b.y)),__fadd_rn(__fmul_rn(w0,a.z),__fmul_rn(w1,b.z))};
}
extern "C" __global__ void sample_probe(const float* pos,const float* f0,const float* f1,const float* low,const float* factor,float* out0,float* out1,float* diagnostics,int n,int D,int H,int W) {
 for(int i=blockIdx.x*blockDim.x+threadIdx.x;i<n;i+=blockDim.x*gridDim.x) {
  V3 a,b;sample_two(f0,f1,{pos[3*i],pos[3*i+1],pos[3*i+2]},low,factor,D,H,W,a,b,diagnostics+14*i);
  out0[3*i]=a.x;out0[3*i+1]=a.y;out0[3*i+2]=a.z;
  out1[3*i]=b.x;out1[3*i+1]=b.y;out1[3*i+2]=b.z;
 }
}
extern "C" __global__ void advance_two(
 const float* pos,const bool* alive,const float* f0,const float* f1,const bool* mask,
 const float* low,const float* factor,float* out,bool* out_alive,int n,int D,int H,int W,
 float dt,float half_dt,float inv_spacing) {
 for(int i=blockIdx.x*blockDim.x+threadIdx.x;i<n;i+=blockDim.x*gridDim.x) {
  V3 p={pos[3*i],pos[3*i+1],pos[3*i+2]};bool live=alive[i];
  #pragma unroll
  for(int s=0;s<2;++s) {
   float a=s*.5f;V3 k1=velocity(f0,f1,p,low,factor,D,H,W,1.f-a,a);
   V3 mid={__fadd_rn(p.x,__fmul_rn(half_dt,k1.x)),__fadd_rn(p.y,__fmul_rn(half_dt,k1.y)),__fadd_rn(p.z,__fmul_rn(half_dt,k1.z))};
   float b=a+.25f;V3 k2=velocity(f0,f1,mid,low,factor,D,H,W,1.f-b,b);
   V3 next={__fadd_rn(p.x,__fmul_rn(dt,k2.x)),__fadd_rn(p.y,__fmul_rn(dt,k2.y)),__fadd_rn(p.z,__fmul_rn(dt,k2.z))};
   float cx=floorf(__fmul_rn(__fsub_rn(next.x,low[0]),inv_spacing));
   float cy=floorf(__fmul_rn(__fsub_rn(next.y,low[1]),inv_spacing));
   float cz=floorf(__fmul_rn(__fsub_rn(next.z,low[2]),inv_spacing));
   bool inside=cx>=0 && cx<D && cy>=0 && cy<H && cz>=0 && cz<W;
   bool accepted=inside && mask[((int)cx*H+(int)cy)*W+(int)cz];
   live=live && accepted;
   if(live)p=next;
  }
  out[3*i]=p.x;out[3*i+1]=p.y;out[3*i+2]=p.z;out_alive[i]=live;
 }
}
