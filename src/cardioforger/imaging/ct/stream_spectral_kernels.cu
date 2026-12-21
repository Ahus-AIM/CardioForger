// Primary-only spectral law of the streamed CT basis, one thread per detector pixel.
// Per bin, FP32 air exp(log w - sum_c ratio_c I_c), with that operand order and no FMA;
// sums over bins, exposure samples and slots accumulate in FP64 in a fixed order.
// Integrals are (slots, CHANNELS, pixels); slot = view * samples + sample.
__device__ inline float bin_count(const float* ratios,const float* integral,float logw,float air,int b) {
    float per=ratios[b]*integral[0];
    #pragma unroll
    for(int c=1;c<CHANNELS;c++)per+=ratios[c*BINS+b]*integral[c];
    return air*expf(logw-per);
}
extern "C" __global__ void spectral_counts(const float* integrals,const float* ratios,const float* logw,
    const float* air,double* counts,int views,int samples,int pixels) {
    int pixel=blockIdx.x*blockDim.x+threadIdx.x;
    if(pixel>=pixels)return;
    float weights[BINS];
    #pragma unroll
    for(int b=0;b<BINS;b++)weights[b]=logw[(long long)b*pixels+pixel];
    float a=air[pixel];
    for(int view=0;view<views;view++) {
        double total=0;
        for(int s=0;s<samples;s++) {
            long long slot=(long long)view*samples+s;
            float integral[CHANNELS];
            #pragma unroll
            for(int c=0;c<CHANNELS;c++)integral[c]=integrals[(slot*CHANNELS+c)*pixels+pixel];
            #pragma unroll
            for(int b=0;b<BINS;b++)total+=double(bin_count(ratios,integral,weights[b],a,b));
        }
        counts[(long long)view*pixels+pixel]=total/samples;
    }
}
// Transpose of spectral_counts for a view cotangent g: integral cotangents, per-pixel
// log-weight gradients, and per-block partial ratio gradients reduced in a fixed tree.
extern "C" __global__ void spectral_backward(const float* integrals,const double* gradient,
    const float* ratios,const float* logw,const float* air,float* cotangent,double* logw_gradient,
    double* ratio_partials,int views,int samples,int pixels) {
    int pixel=blockIdx.x*blockDim.x+threadIdx.x;
    bool active=pixel<pixels;
    double logw_sum[BINS],ratio_sum[CHANNELS*BINS];
    #pragma unroll
    for(int b=0;b<BINS;b++)logw_sum[b]=0;
    #pragma unroll
    for(int i=0;i<CHANNELS*BINS;i++)ratio_sum[i]=0;
    if(active) {
        float weights[BINS];
        #pragma unroll
        for(int b=0;b<BINS;b++)weights[b]=logw[(long long)b*pixels+pixel];
        float a=air[pixel];
        for(int view=0;view<views;view++) {
            float g=float(gradient[(long long)view*pixels+pixel])/float(samples);
            for(int s=0;s<samples;s++) {
                long long slot=(long long)view*samples+s;
                float integral[CHANNELS];
                #pragma unroll
                for(int c=0;c<CHANNELS;c++)integral[c]=integrals[(slot*CHANNELS+c)*pixels+pixel];
                double out[CHANNELS];
                #pragma unroll
                for(int c=0;c<CHANNELS;c++)out[c]=0;
                #pragma unroll
                for(int b=0;b<BINS;b++) {
                    double spectral=double(bin_count(ratios,integral,weights[b],a,b)*g);
                    logw_sum[b]+=spectral;
                    #pragma unroll
                    for(int c=0;c<CHANNELS;c++) {
                        out[c]-=double(ratios[c*BINS+b])*spectral;
                        ratio_sum[c*BINS+b]-=spectral*double(integral[c]);
                    }
                }
                #pragma unroll
                for(int c=0;c<CHANNELS;c++)cotangent[(slot*CHANNELS+c)*pixels+pixel]=float(out[c]);
            }
        }
        #pragma unroll
        for(int b=0;b<BINS;b++)logw_gradient[(long long)b*pixels+pixel]=logw_sum[b];
    }
    __shared__ double tree[256];
    #pragma unroll
    for(int i=0;i<CHANNELS*BINS;i++) {
        tree[threadIdx.x]=ratio_sum[i];
        __syncthreads();
        for(int stride=128;stride;stride/=2) {
            if(threadIdx.x<stride)tree[threadIdx.x]+=tree[threadIdx.x+stride];
            __syncthreads();
        }
        if(threadIdx.x==0)ratio_partials[(long long)blockIdx.x*CHANNELS*BINS+i]=tree[0];
        __syncthreads();
    }
}
