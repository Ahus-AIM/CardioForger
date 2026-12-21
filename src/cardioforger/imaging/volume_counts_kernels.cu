// Integer-only exact counts. Warp equal-label aggregation avoids background atomics.
extern "C" __global__ void label_histogram(
 const int* labels,long long n,int capacity,long long* output) {
 extern __shared__ int histogram[];
 for(int k=threadIdx.x;k<capacity;k+=blockDim.x)histogram[k]=0;
 __syncthreads();
 const int lane=threadIdx.x&31;
 const long long tile=(long long)blockDim.x*16;
 for(long long base=(long long)blockIdx.x*tile;base<n;base+=(long long)gridDim.x*tile) {
  #pragma unroll
  for(int step=0;step<16;step++) {
   long long i=base+(long long)step*blockDim.x+threadIdx.x;
   bool present=i<n;int label=present?labels[i]:-1;
   bool valid=present && label>=0 && label<capacity;
   unsigned active=__ballot_sync(0xffffffff,valid);
   unsigned invalid=__ballot_sync(0xffffffff,present && !valid);
   if(invalid && lane==__ffs(invalid)-1)atomicExch((unsigned long long*)(output+capacity),1ULL);
   if(valid) {
    unsigned same=__match_any_sync(active,label);
    if(lane==__ffs(same)-1)atomicAdd(histogram+label,__popc(same));
   }
  }
 }
 __syncthreads();
 for(int k=threadIdx.x;k<capacity;k+=blockDim.x) {
  int count=histogram[k];
  if(count)atomicAdd((unsigned long long*)(output+k),(unsigned long long)count);
 }
}
