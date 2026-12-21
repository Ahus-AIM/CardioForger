// FP64 reductions: 256-thread vector / 1024-thread scalar blocks, no floating atomics.
#define DBL_MIN 0x1p-1022
__device__ double floor_value(double x) { return x<DBL_MIN ? DBL_MIN : x; }
__device__ double block_sum(double value) {
  __shared__ double shared[32];
  for(int d=16;d;d/=2)value+=__shfl_down_sync(0xffffffff,value,d);
  if(threadIdx.x%32==0)shared[threadIdx.x/32]=value;
  __syncthreads();
  value=threadIdx.x<(blockDim.x/32)?shared[threadIdx.x]:0.;
  if(threadIdx.x<32)for(int d=16;d;d/=2)value+=__shfl_down_sync(0xffffffff,value,d);
  __syncthreads();
  return value;
}
extern "C" __global__ void scalar_alpha(const double* product,const double* rz,
 const double* squared,const double* threshold,double* alpha) {
  if(blockIdx.x==0 && threadIdx.x==0)
    alpha[0]=squared[0]>threshold[0]?rz[0]/floor_value(product[0]):0.;
}
extern "C" __global__ void initialize_vector(int n,const double* reaction,const double* rhs,
 const double* applied,const double* inverse,double* x,double* r,double* p,double* parts) {
  int i=blockIdx.x*blockDim.x+threadIdx.x;
  double residual=0.,z=0.,b=0.;
  if(i<n) {residual=rhs[i]-applied[i];z=residual*inverse[i];b=rhs[i];
    x[i]=reaction[i];r[i]=residual;p[i]=z;}
  double rz=block_sum(residual*z),rr=block_sum(residual*residual),bb=block_sum(b*b);
  if(threadIdx.x==0) {parts[blockIdx.x]=rz;parts[gridDim.x+blockIdx.x]=rr;
    parts[2*gridDim.x+blockIdx.x]=bb;}
}
extern "C" __global__ void reduce_initialize(int count,const double* parts,double* rz,
 double* squared,double* threshold,int* iterations,double rtol) {
  double a=0.,b=0.,c=0.;
  for(int i=threadIdx.x;i<count;i+=blockDim.x) {a+=parts[i];b+=parts[count+i];c+=parts[2*count+i];}
  a=block_sum(a);b=block_sum(b);c=block_sum(c);
  if(threadIdx.x==0) {rz[0]=a;squared[0]=b;threshold[0]=c*rtol*rtol;iterations[0]=0;}
}
extern "C" __global__ void update_vectors(int n,const double* p,const double* q,
 const double* inverse,const double* alpha,double* x,double* r,double* z,double* parts) {
  int i=blockIdx.x*blockDim.x+threadIdx.x;double rr=0.,rz=0.;
  if(i<n) {x[i]=x[i]+alpha[0]*p[i];double value=r[i]-alpha[0]*q[i];r[i]=value;
    double preconditioned=value*inverse[i];z[i]=preconditioned;rr=value*value;rz=value*preconditioned;}
  rr=block_sum(rr);rz=block_sum(rz);
  if(threadIdx.x==0) {parts[blockIdx.x]=rz;parts[gridDim.x+blockIdx.x]=rr;}
}
extern "C" __global__ void reduce_update(int count,const double* parts,double* rz,
 double* squared,const double* threshold,double* beta) {
  double a=0.,b=0.;for(int i=threadIdx.x;i<count;i+=blockDim.x) {a+=parts[i];b+=parts[count+i];}
  a=block_sum(a);b=block_sum(b);
  if(threadIdx.x==0) {beta[0]=squared[0]>threshold[0]?a/floor_value(rz[0]):0.;rz[0]=a;squared[0]=b;}
}
extern "C" __global__ void update_direction(int n,const double* z,const double* beta,double* p) {
  int i=blockIdx.x*blockDim.x+threadIdx.x;if(i<n)p[i]=z[i]+beta[0]*p[i];
}
extern "C" __global__ void finish_partial(int n,const double* rhs,const double* applied,double* parts) {
  int i=blockIdx.x*blockDim.x+threadIdx.x;double r=0.,b=0.;
  if(i<n) {r=rhs[i]-applied[i];b=rhs[i];}
  double rr=block_sum(r*r),bb=block_sum(b*b);
  if(threadIdx.x==0) {parts[blockIdx.x]=rr;parts[gridDim.x+blockIdx.x]=bb;}
}
extern "C" __global__ void finish_reduce(int count,const double* parts,double* relative) {
  double a=0.,b=0.;for(int i=threadIdx.x;i<count;i+=blockDim.x) {a+=parts[i];b+=parts[count+i];}
  a=block_sum(a);b=block_sum(b);
  if(threadIdx.x==0)relative[0]=sqrt(a)/floor_value(sqrt(b));
}
