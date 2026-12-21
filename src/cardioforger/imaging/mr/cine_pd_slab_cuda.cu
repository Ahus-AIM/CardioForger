// ATen grid sampling order, with temporal interpolation and complex product
// rounded separately at each corner before the original ordered sampling FMAs.
#include <cuda_runtime.h>
#include <math.h>
__device__ __forceinline__ float source(float q,int n) {
 float s=__fmul_rn(__fmaf_rn(__fadd_rn(q,1.f),(float)n,-1.f),.5f);
 return s>2147483648.f || s< -2147483648.f || !isfinite(s) ? -100.f : s;
}
extern "C" __global__ void fused(const float* lower,const float* delta,const float* temporal,const float2* signal,const float* coords,float* out,int R,int S,int H,int W,int D,int Y,int Z) {
 int P=H*W,Q=S*P,N=D*Y*Z;
 for(int i=blockIdx.x*blockDim.x+threadIdx.x;i<R*Q;i+=blockDim.x*gridDim.x) {
  int role=i/Q,p=i%Q;const float* q=coords+3*p;
  float x=source(q[2],D),y=source(q[1],Y),z=source(q[0],Z);
  int ix=__float2int_rd(x),iy=__float2int_rd(y),iz=__float2int_rd(z);
  float wx[2]={__fsub_rn((float)(ix+1),x),__fsub_rn(x,(float)ix)};
  float wy[2]={__fsub_rn((float)(iy+1),y),__fsub_rn(y,(float)iy)};
  float wz[2]={__fsub_rn((float)(iz+1),z),__fsub_rn(z,(float)iz)};
  float re=0.f,im=0.f;
  #pragma unroll
  for(int d=0;d<2;++d) {
   #pragma unroll
   for(int h=0;h<2;++h) {
    #pragma unroll
    for(int w=0;w<2;++w) {
     if(ix+d>=0&&ix+d<D&&iy+h>=0&&iy+h<Y&&iz+w>=0&&iz+w<Z) {
      int j=((ix+d)*Y+iy+h)*Z+iz+w;int k=role*N+j;
      float coef=__fadd_rn(lower[k],__fmul_rn(*temporal,delta[k]));
      float2 v=signal[j];float a=__fmul_rn(coef,v.x),b=__fmul_rn(coef,v.y);
      float weight=__fmul_rn(__fmul_rn(wz[w],wy[h]),wx[d]);
      re=__fmaf_rn(weight,a,re);im=__fmaf_rn(weight,b,im);
     }
    }
   }
  }
  out[i]=re;out[R*Q+i]=im;
 }
}
