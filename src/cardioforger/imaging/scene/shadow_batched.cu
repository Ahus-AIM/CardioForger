// The original helpers and shadow_impl are prepended by shadow_batched.py.
// Each grid-y slice retains exactly the original one-origin forward arithmetic.
#define BATCH_SHADOW(NAME,TYPE,ADAPTIVE,SHARED) \
extern "C" __global__ void NAME(const double* p,long long n,const double* origins, \
 const double* g,const double* bodies,int nb,const float* field,int nx,int ny,int nz,int samples, \
 const FI* gi,const FI* bi,TYPE* out){ \
 shadow_impl<TYPE,ADAPTIVE,false,SHARED>(p,n,origins+3*blockIdx.y,g,bodies,nb,field,nx,ny,nz,samples,out+n*blockIdx.y,gi,bi); }
BATCH_SHADOW(thorax_shadow_batch_shared_f32,float,true,true)
BATCH_SHADOW(thorax_shadow_batch_shared_f64,double,true,true)
BATCH_SHADOW(thorax_shadow_batch_interval_f32,float,true,false)
BATCH_SHADOW(thorax_shadow_batch_interval_f64,double,true,false)
BATCH_SHADOW(thorax_shadow_batch_fp64_f32,float,false,false)
BATCH_SHADOW(thorax_shadow_batch_fp64_f64,double,false,false)
