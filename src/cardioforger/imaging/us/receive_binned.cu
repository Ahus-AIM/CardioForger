// Exact point partitioning only; deposition retains the original pair arithmetic.
__device__ int bin_for(const float* q,const float* path,const float* gain,int i,
    float speed,float rate,int bins,int width) {
    if(gain[i]==0.0f)return -1;
    const float x=q[3*i],y=q[3*i+1],z=q[3*i+2];
    const float receive=sqrtf(fmaxf(x*x+y*y+z*z,1e-12f));
    const float sample=(path[i]+receive)/speed*rate;
    return min(max(__float2int_rd(sample/width),0),bins-1);
}
extern "C" __global__ void bin_count(const float* q,const float* path,const float* gain,
    int n,float speed,float rate,int bins,int width,int* count) {
    extern __shared__ int local[];
    for(int i=threadIdx.x;i<bins;i+=blockDim.x)local[i]=0;
    __syncthreads();
    const int p=blockIdx.x*blockDim.x+threadIdx.x;
    if(p<n) {int key=bin_for(q,path,gain,p,speed,rate,bins,width);if(key>=0)atomicAdd(local+key,1);}
    __syncthreads();
    for(int i=threadIdx.x;i<bins;i+=blockDim.x)count[i*gridDim.x+blockIdx.x]=local[i];
}
extern "C" __global__ void bin_emit(const float* q,const float* path,const float* gain,
    int n,float speed,float rate,int bins,int width,const int* offsets,int* order) {
    extern __shared__ int local[];
    for(int i=threadIdx.x;i<bins;i+=blockDim.x)local[i]=0;
    __syncthreads();
    const int p=blockIdx.x*blockDim.x+threadIdx.x;
    if(p<n) {
        int key=bin_for(q,path,gain,p,speed,rate,bins,width);
        if(key>=0)order[offsets[key*gridDim.x+blockIdx.x]+atomicAdd(local+key,1)]=p;
    }
}
// Fused CUDA kernels of the ultrasound engine (wrappers in fused.py).
//
// deposit_impulses: receive-side impulse deposition, one thread per
// (scatterer, element) pair, same float32 arithmetic as the Torch reference in
// engine.py (_deposit_torch), without (scatterer, element) temporaries.
//
// Per pair: receive distance, total path, fractional sample, element directivity
// sinc, receive spreading, path attenuation (centre-frequency or linearised power
// law with a linear split between two neighbouring attenuation classes) and
// four-tap Lagrange (cubic) deposition by atomicAdd. Per-scatterer factors
// (amplitude, transmit gain, elevation lens, z > 0) arrive premultiplied in
// `gain`, so transmit schemes and elevation profiles change without this kernel.

extern "C" __global__ void deposit_impulses_binned(
    const float* __restrict__ points,     // (n, 3) probe coordinates, metres
    const float* __restrict__ path,       // (n,) transmit path length, metres
    const float* __restrict__ gain,       // (n,) premultiplied per-scatterer gain
    const float* __restrict__ element_x,  // (E,) element lateral positions, metres
    float* __restrict__ impulses,         // (classes, E, samples)
    const long long n, const int elements, const int samples, const int classes,
    const float speed, const float rate, const float directivity_scale,
    const float reference_distance, const float alpha, const float slope_sigma,
    const float max_path, const int power_law,
    const float* __restrict__ screen_frequency, const float* __restrict__ screen_phase,
    const float* __restrict__ transmit_delay, const int screen_modes,
    const float screen_scale, const float screen_rms, const float screen_depth,
    const double precise_speed, const double precise_rate,
    const int* offsets, const int* point_index, const int bins, const int blocks,
    const int width, const int halo) {
    const ReceiveParameters parameters={speed,rate,directivity_scale,reference_distance,
        alpha,slope_sigma,max_path,power_law,screen_frequency,screen_phase,transmit_delay,
        screen_modes,screen_scale,screen_rms,screen_depth,precise_speed,precise_rate,classes};
    const long long pairs = n * elements;
    const long long size = (long long)elements * samples;
    const int e=blockIdx.x, bin=blockIdx.y, split=blockIdx.z;
    const int first=offsets[bin*blocks],last=offsets[(bin+1)*blocks];
    if(first==last)return;
    const int span=width+2*halo, origin=bin*width-halo;
    extern __shared__ float histogram[];
    for(int i=threadIdx.x;i<classes*span;i+=blockDim.x)histogram[i]=0.0f;
    __syncthreads();
    for(int cursor=first+split*blockDim.x+threadIdx.x;cursor<last;
        cursor+=gridDim.z*blockDim.x) {
        const long long s=point_index[cursor];
        ReceiveTerms terms;
        if(!receive_terms(points+3*s,path[s],gain[s],element_x[e],s,parameters,terms))continue;
        float* row = impulses + (long long)e * samples;
        for (int tap = 0; tap < 4; ++tap) {
            const long long index = terms.base + tap - 1;
            if (index < 0 || index >= samples) continue;
            const float value = terms.amplitude * terms.weight[tap];
            const long long local=index-origin;
            if(local>=0 && local<span) {
                if(power_law) {
                    atomicAdd(histogram+terms.lower*span+local,value*(1.0f-terms.upper_weight));
                    atomicAdd(histogram+(terms.lower+1)*span+local,value*terms.upper_weight);
                } else atomicAdd(histogram+local,value);
            } else {
                if(power_law) {
                    atomicAdd(row+terms.lower*size+index,value*(1.0f-terms.upper_weight));
                    atomicAdd(row+(terms.lower+1)*size+index,value*terms.upper_weight);
                } else atomicAdd(row+index,value);
            }
        }
    }
    __syncthreads();
    for(int i=threadIdx.x;i<classes*span;i+=blockDim.x) {
        const int c=i/span,index=origin+i%span;
        const float value=histogram[i];
        if(index>=0 && index<samples && value!=0.0f)
            atomicAdd(impulses+c*size+(long long)e*samples+index,value);
    }
}
