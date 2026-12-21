// Conservative bounds cover conventional FP32 K=3 dots with arbitrary
// association/FMA and the subsequent FP32 three-term sum and subtraction.
// Uncertainty always restores the ORIGINAL full Torch E,B shape and strides.
#define FLT_MIN 0x1p-126f
#define FLT_MAX 0x1.fffffep127f
extern "C" __global__ void classify(
 const long long* first,const long long* last,const double* corner,
 const float* inv,long long is0,long long is1,long long is2,
 const int* labels,const bool* tracked,const bool* safe,
 long long n,long long per,int by,int bz,int ny,int nz,double spacing,double tol,
 int* part,unsigned* masks,int* uncertain,int* hit_count) {
 const unsigned lane=threadIdx.x%32;
 for(long long base=(long long)blockIdx.x*blockDim.x;base<n;
     base+=(long long)blockDim.x*gridDim.x) {
  long long tid=base+threadIdx.x;bool hit=false;
  if(tid<n) {
   long long e=tid/per,o=tid%per;
   long long ix=first[3*e]+o/((long long)by*bz);
   long long iy=first[3*e+1]+(o/bz)%by,iz=first[3*e+2]+o%bz;
   if(ix<=last[3*e] && iy<=last[3*e+1] && iz<=last[3*e+2]) {
    bool bad=!safe[e];
    float r[3]={float((double(ix)+.5)*spacing-corner[3*e]),
                float((double(iy)+.5)*spacing-corner[3*e+1]),
                float((double(iz)+.5)*spacing-corner[3*e+2])};
    // CuPy unconditionally appends -ftz=true: inspect source float bits,
    // never an a!=0 FP32 comparison, to recognize subnormal operands.
    // A nonzero exact FP32xFP32 product >=2^-78 has its least bit >=2^-125.
    // This conservative fence excludes nonzero subnormal partial sums in
    // ANY conventional K3 association/FMA, including the lam0 reduction.
    double b[3],err[3];const double u=0x1p-24;
    for(int j=0;j<3;j++) {
     double p[3];
     for(int k=0;k<3;k++) {
      float a=inv[e*is0+j*is1+k*is2];p[k]=double(a)*r[k];
      bad|=!isfinite(a)||!isfinite(r[k]) ||
           ((__float_as_uint(a)&0x7fffffff)>0 && (__float_as_uint(a)&0x7fffffff)<0x00800000) ||
           ((__float_as_uint(r[k])&0x7fffffff)>0 && (__float_as_uint(r[k])&0x7fffffff)<0x00800000) ||
           (p[k]!=0 && fabs(p[k])<0x1p-78);
     }
     double mag=(fabs(p[0])+fabs(p[1]))+fabs(p[2]);
     b[j]=(p[0]+p[1])+p[2];err[j]=4*u*mag+1e-37;
     bad|=!isfinite(b[j])||!isfinite(err[j])||mag>double(FLT_MAX)/4 ||
          (b[j]!=0 && fabs(b[j])<FLT_MIN);
    }
    double l0=1-((b[0]+b[1])+b[2]);
    double le=err[0]+err[1]+err[2]+8*u*(1+fabs(b[0])+fabs(b[1])+fabs(b[2]));
    bool outside=false,inside=true;
    for(int j=0;j<3;j++) {outside|=b[j]+err[j]<-tol;inside&=b[j]-err[j]>=-tol;}
    outside|=l0+le<-tol;inside&=l0-le>=-tol;
    if(bad || (!outside&&!inside)) atomicExch(uncertain,1);
    else if(inside) {atomicMax(part+(ix*ny+iy)*nz+iz,labels[e]);hit=tracked && tracked[e];}
   }
  }
  unsigned bits=__ballot_sync(0xffffffff,hit);
  if(lane==0 && tid<n) {masks[tid/32]=bits;if(bits)atomicAdd(hit_count,__popc(bits));}
 }
}
