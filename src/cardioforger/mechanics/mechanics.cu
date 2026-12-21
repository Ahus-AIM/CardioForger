// SPDX-License-Identifier: GPL-3.0-only
// Tensor/CUDA port of the Usyk and NeoHooke stresses and T4 formulation in
// KIT-IBT/CardioMechanics e8858d781ce12af1fca093a81a0a06522ad738bd.
// Derivatives use forward-mode dual numbers, replacing finite differences.
struct D {
    double v, d[9];
    __device__ D(double x=0):v(x) {for(int i=0;i<9;i++) d[i]=0;}
};
__device__ D operator+(D a,D b){D c(a.v+b.v);for(int i=0;i<9;i++)c.d[i]=a.d[i]+b.d[i];return c;}
__device__ D operator-(D a,D b){D c(a.v-b.v);for(int i=0;i<9;i++)c.d[i]=a.d[i]-b.d[i];return c;}
__device__ D operator*(D a,D b){D c(a.v*b.v);for(int i=0;i<9;i++)c.d[i]=a.d[i]*b.v+a.v*b.d[i];return c;}
__device__ D operator/(D a,D b){D c(a.v/b.v);for(int i=0;i<9;i++)c.d[i]=(a.d[i]-c.v*b.d[i])/b.v;return c;}
__device__ D logd(D a){D c(log(a.v));for(int i=0;i<9;i++)c.d[i]=a.d[i]/a.v;return c;}
__device__ D expd(D a){D c(exp(a.v));for(int i=0;i<9;i++)c.d[i]=a.d[i]*c.v;return c;}
__device__ D sqrtd(D a){D c(sqrt(a.v));for(int i=0;i<9;i++)c.d[i]=a.d[i]/(2*c.v);return c;}
__device__ double logd(double a){return log(a);}
__device__ double expd(double a){return exp(a);}
__device__ double sqrtd(double a){return sqrt(a);}
__device__ double value(D a){return a.v;}
__device__ double value(double a){return a;}
template<typename T> __device__ T det(T* a){return a[0]*(a[4]*a[8]-a[5]*a[7])-a[1]*(a[3]*a[8]-a[5]*a[6])+a[2]*(a[3]*a[7]-a[4]*a[6]);}
template<typename T> __device__ void inverse(T* a,T* b){
 T z=det(a);
 b[0]=(a[4]*a[8]-a[5]*a[7])/z;b[1]=(a[2]*a[7]-a[1]*a[8])/z;b[2]=(a[1]*a[5]-a[2]*a[4])/z;
 b[3]=(a[5]*a[6]-a[3]*a[8])/z;b[4]=(a[0]*a[8]-a[2]*a[6])/z;b[5]=(a[2]*a[3]-a[0]*a[5])/z;
 b[6]=(a[3]*a[7]-a[4]*a[6])/z;b[7]=(a[1]*a[6]-a[0]*a[7])/z;b[8]=(a[0]*a[4]-a[1]*a[3])/z;
}
// One constitutive formula serves dual-number tangents and scalar force/J.
// if constexpr removes derivative seeding, propagation and tangent writes from
// the scalar instantiation. It accepts no allocated tangent output buffer.
template<typename T, bool WithTangent> __device__ void element_impl(
 int n,const double* x,const long long* cells,const double* grad,const double* basis,
 const double* binv,const double* vol,const double* par,const double* tension,const double* tension_gradient,double* force,double* tangent,double* jac){
 int e=blockIdx.x*blockDim.x+threadIdx.x;if(e>=n)return;
 const long long* ids=cells+4*e;const double* g=grad+12*e;const double* b=basis+9*e;const double* bi=binv+9*e;const double* p=par+12*e;
 T f[9],fl[9]={},c[9]={},ci[9],strain[9],s[9],pl[9]={},pg[9]={};
 for(int i=0;i<3;i++)for(int j=0;j<3;j++){int q=3*i+j;double v=0;for(int a=0;a<4;a++)v+=x[3*ids[a]+i]*g[3*a+j];f[q]=T(v);if constexpr(WithTangent)f[q].d[q]=1;}
 for(int i=0;i<3;i++)for(int j=0;j<3;j++)for(int k=0;k<3;k++)for(int l=0;l<3;l++)fl[3*i+j]=fl[3*i+j]+T(b[3*k+i]*bi[3*j+l])*f[3*k+l];
 for(int i=0;i<3;i++)for(int j=0;j<3;j++)for(int k=0;k<3;k++)c[3*i+j]=c[3*i+j]+fl[3*k+i]*fl[3*k+j];
 T J=det(fl);jac[e]=value(J);inverse(c,ci);
 for(int i=0;i<9;i++)strain[i]=T(.5)*(c[i]-T(i%4==0));
 if(p[0]>.5){
  double w[9]={p[3],p[6],p[7],p[6],p[4],p[8],p[7],p[8],p[5]};
  T Q=0;for(int i=0;i<9;i++)Q=Q+T(w[i])*strain[i]*strain[i];
  T aexp=T(p[1])*expd(Q), bulk=T(p[2])*logd(J);
  for(int i=0;i<9;i++)s[i]=aexp*T(w[i])*strain[i]+bulk*ci[i];
 }else{
  T trace=c[0]+c[4]+c[8],bulk=T(p[2])*(J-T(1))*J;
  // p[11] is the exponent on det(C): upstream integer -1/3 -> 0;
  // explicitly selected energy mode uses -1.0/3.0, i.e. J^(-2/3).
  T factor=p[11]==0?T(1):expd(T(2*p[11])*logd(J));
  for(int i=0;i<9;i++)s[i]=T(p[1])*factor*(T(i%4==0)-trace*ci[i]/T(3))+bulk*ci[i];
 }
 T lambda=sqrtd(c[0]),active(tension[e]);
 if constexpr(WithTangent)for(int q=0;q<9;q++)active.d[q]=tension_gradient[e]*lambda.d[q];
 s[0]=s[0]+active/lambda;
 for(int i=0;i<3;i++)for(int j=0;j<3;j++)for(int k=0;k<3;k++)pl[3*i+j]=pl[3*i+j]+fl[3*i+k]*s[3*k+j];
 for(int i=0;i<3;i++)for(int j=0;j<3;j++)for(int k=0;k<3;k++)for(int l=0;l<3;l++)pg[3*i+j]=pg[3*i+j]+T(b[3*i+k]*bi[3*l+j])*pl[3*k+l];
 for(int a=0;a<4;a++)for(int i=0;i<3;i++){
  int row=3*a+i;double v=0;for(int j=0;j<3;j++)v+=value(pg[3*i+j])*g[3*a+j];
  force[e*12+row]=vol[e]*v;
  if constexpr(WithTangent)for(int bb=0;bb<4;bb++)for(int k=0;k<3;k++){
   double value=0;for(int j=0;j<3;j++)for(int l=0;l<3;l++)value+=g[3*a+j]*pg[3*i+j].d[3*k+l]*g[3*bb+l];
   tangent[e*144+row*12+bb*3+k]=vol[e]*value;
  }
 }
}
extern "C" __global__ void element(
 int n,const double* x,const long long* cells,const double* grad,const double* basis,
 const double* binv,const double* vol,const double* par,const double* tension,const double* tension_gradient,double* force,double* tangent,double* jac){
 element_impl<D,true>(n,x,cells,grad,basis,binv,vol,par,tension,tension_gradient,force,tangent,jac);
}
extern "C" __global__ void element_force(
 int n,const double* x,const long long* cells,const double* grad,const double* basis,
 const double* binv,const double* vol,const double* par,const double* tension,double* force,double* jac){
 element_impl<double,false>(n,x,cells,grad,basis,binv,vol,par,tension,nullptr,force,nullptr,jac);
}
extern "C" __global__ void apply_elements(
 int n,const long long* ids,const double* k,const double* v,double* out){
 int e=blockIdx.x*blockDim.x+threadIdx.x;if(e>=n)return;
 for(int a=0;a<12;a++){double z=0;for(int b=0;b<12;b++)z+=k[e*144+a*12+b]*v[3*ids[e*4+b/3]+b%3];atomicAdd(out+3*ids[e*4+a/3]+a%3,z);}
}
// Newton tangent: directional FP32 forward-mode tangent (one derivative direction per
// pass). A vector-mode FP32 dual number would keep nine derivatives of ~70 intermediates
// live (255 registers plus a 1.5 kB stack frame). Here each of the nine passes carries
// one derivative, so the state fits in registers; the constitutive value part is
// recomputed per pass. Constitutive formulas are those of element_impl. Force and J of
// the Newton iteration come from the FP64 element_force kernel.
struct D1 {
    float v, d;
    __device__ D1(double x=0):v((float)x),d(0.f) {}
};
__device__ D1 operator+(D1 a,D1 b){D1 c;c.v=a.v+b.v;c.d=a.d+b.d;return c;}
__device__ D1 operator-(D1 a,D1 b){D1 c;c.v=a.v-b.v;c.d=a.d-b.d;return c;}
__device__ D1 operator*(D1 a,D1 b){D1 c;c.v=a.v*b.v;c.d=a.d*b.v+a.v*b.d;return c;}
__device__ D1 operator/(D1 a,D1 b){D1 c;c.v=a.v/b.v;c.d=(a.d-c.v*b.d)/b.v;return c;}
__device__ D1 logd(D1 a){D1 c;c.v=logf(a.v);c.d=a.d/a.v;return c;}
__device__ D1 expd(D1 a){D1 c;c.v=expf(a.v);c.d=a.d*c.v;return c;}
__device__ D1 sqrtd(D1 a){D1 c;c.v=sqrtf(a.v);c.d=a.d/(2.f*c.v);return c;}

#define DIR_THREADS 64
extern "C" __global__ void __launch_bounds__(DIR_THREADS) element_tangent_f32_dir(
 int n,const double* x,const long long* cells,const double* grad,const double* basis,
 const double* binv,const double* vol,const double* par,const double* tension,const double* tension_gradient,double* tangent){
 __shared__ float transform[81][DIR_THREADS];
 int e=blockIdx.x*blockDim.x+threadIdx.x;if(e>=n)return;
 const int t=threadIdx.x;
 const long long* ids=cells+4*e;const double* g=grad+12*e;const double* b=basis+9*e;const double* bi=binv+9*e;const double* p=par+12*e;
 // T(b[3k+i]*bi[3j+l]) of element_impl, indexed [(3i+j)*9+3k+l]; the same factors map pl to pg.
 for(int i=0;i<3;i++)for(int j=0;j<3;j++)for(int k=0;k<3;k++)for(int l=0;l<3;l++)
  transform[(3*i+j)*9+3*k+l][t]=(float)(b[3*k+i]*bi[3*j+l]);
 double F[9];
 for(int i=0;i<3;i++)for(int j=0;j<3;j++){double v=0;for(int a=0;a<4;a++)v+=x[3*ids[a]+i]*g[3*a+j];F[3*i+j]=v;}
 float gf[12];for(int i=0;i<12;i++)gf[i]=(float)g[i];
 const double ten=tension[e],tg=tension_gradient[e],volume=vol[e];
 const bool usyk=p[0]>.5;
 const double w[9]={p[3],p[6],p[7],p[6],p[4],p[8],p[7],p[8],p[5]};
 for(int k=0;k<3;k++){
  float acc[48];
#pragma unroll
  for(int i=0;i<48;i++)acc[i]=0.f;
  for(int l=0;l<3;l++){
   D1 f[9],fl[9],c[9],ci[9],s[9],pl[9],pg[9];
#pragma unroll
   for(int q=0;q<9;q++){f[q]=D1(F[q]);fl[q]=D1(0);c[q]=D1(0);pl[q]=D1(0);pg[q]=D1(0);}
   f[3*k+l].d=1.f;
   for(int i=0;i<3;i++)for(int j=0;j<3;j++)for(int kk=0;kk<3;kk++)for(int ll=0;ll<3;ll++){
    D1 m;m.v=transform[(3*i+j)*9+3*kk+ll][t];m.d=0.f;fl[3*i+j]=fl[3*i+j]+m*f[3*kk+ll];}
   for(int i=0;i<3;i++)for(int j=0;j<3;j++)for(int kk=0;kk<3;kk++)c[3*i+j]=c[3*i+j]+fl[3*kk+i]*fl[3*kk+j];
   D1 J=det(fl);inverse(c,ci);
   if(usyk){
    D1 strain[9];
    for(int i=0;i<9;i++)strain[i]=D1(.5)*(c[i]-D1(i%4==0));
    D1 Q=0;for(int i=0;i<9;i++)Q=Q+D1(w[i])*strain[i]*strain[i];
    D1 aexp=D1(p[1])*expd(Q), bulk=D1(p[2])*logd(J);
    for(int i=0;i<9;i++)s[i]=aexp*D1(w[i])*strain[i]+bulk*ci[i];
   }else{
    D1 trace=c[0]+c[4]+c[8],bulk=D1(p[2])*(J-D1(1))*J;
    D1 factor=p[11]==0?D1(1):expd(D1(2*p[11])*logd(J));
    for(int i=0;i<9;i++)s[i]=D1(p[1])*factor*(D1(i%4==0)-trace*ci[i]/D1(3))+bulk*ci[i];
   }
   D1 lambda=sqrtd(c[0]),active(ten);
   active.d=tg*lambda.d;
   s[0]=s[0]+active/lambda;
   for(int i=0;i<3;i++)for(int j=0;j<3;j++)for(int kk=0;kk<3;kk++)pl[3*i+j]=pl[3*i+j]+fl[3*i+kk]*s[3*kk+j];
   for(int i=0;i<3;i++)for(int j=0;j<3;j++)for(int kk=0;kk<3;kk++)for(int ll=0;ll<3;ll++){
    D1 m;m.v=transform[(3*kk+ll)*9+3*i+j][t];m.d=0.f;pg[3*i+j]=pg[3*i+j]+m*pl[3*kk+ll];}
#pragma unroll
   for(int a=0;a<4;a++)
#pragma unroll
    for(int i=0;i<3;i++){
     float h=0.f;
#pragma unroll
     for(int j=0;j<3;j++)h+=gf[3*a+j]*pg[3*i+j].d;
#pragma unroll
     for(int bb=0;bb<4;bb++)acc[(3*a+i)*4+bb]+=h*gf[3*bb+l];
    }
  }
#pragma unroll
  for(int r=0;r<12;r++)
#pragma unroll
   for(int bb=0;bb<4;bb++)tangent[e*144+r*12+bb*3+k]=volume*(double)acc[r*4+bb];
 }
}

// Newmark damping = (500 M + 0.005 K) [+ 0.005 C_old] and dynamic tangent
// M / (beta dt^2) + gamma / (beta dt) damping in one pass, with the operations and their
// order of the tensor expressions (torch divides by a host scalar as a multiplication by
// its reciprocal), so results are bitwise identical to them.
extern "C" __global__ void dynamics_terms(
 int n,const double* mass,const double* stiffness,const double* history,
 double inverse_mass_scale,double damping_scale,double* damping,double* dynamic){
 int i=blockIdx.x*blockDim.x+threadIdx.x;if(i>=n)return;
 double d=500.*mass[i]+0.005*stiffness[i];
 if(history)d=d+0.005*history[i];
 damping[i]=d;
 dynamic[i]=mass[i]*inverse_mass_scale+damping_scale*d;
}
