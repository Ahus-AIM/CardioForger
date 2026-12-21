// Algebraically identical bSSFP magnitude, avoiding cancellation of 1-E1 and 1-E2.
__device__ float value(const void* p, long long i, int is_double) {
    return is_double ? (float)((const double*)p)[i] : ((const float*)p)[i];
}
extern "C" __global__ void bssfp_magnitude(
    const void* pd, const void* t1, const void* t2, float* out, long long n,
    long long sp, long long s1, long long s2, int dp, int d1, int d2,
    float tr, float te, float one_plus_cos, float one_minus_cos, float sin_a) {
    for (long long i=(long long)blockIdx.x*blockDim.x+threadIdx.x;
         i<n; i+=(long long)blockDim.x*gridDim.x) {
        float m0=value(pd, i*sp, dp), a1=value(t1, i*s1, d1), a2=value(t2, i*s2, d2);
        float a=-expm1f(-tr/a1), b=-expm1f(-tr/a2);
        float denominator=(a*one_plus_cos+b*one_minus_cos)-a*b;
        out[i]=((m0*sin_a)*a/denominator)*expf(-te/a2);
    }
}
