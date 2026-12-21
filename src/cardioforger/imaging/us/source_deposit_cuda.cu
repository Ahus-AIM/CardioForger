// Splat a complex coefficient over its neighbouring kernels and grid samples.
__device__ void splat(float2* density, float2 c, long component,
        long dl, long dh, float df, long al, long ah, float af,
        long ri, long ai, float rf, float fraction,
        long height, long width, long depths, long angles) {
    for (int d = 0; d < 2; ++d) for (int a = 0; a < 2; ++a) {
        float dw = d ? df : 1.f - df, aw = a ? af : 1.f - af;
        long level = (component * depths + (d ? dh : dl)) * angles + (a ? ah : al);
        for (int r = 0; r < 2; ++r) for (int b = 0; b < 2; ++b) {
            float rw = r ? rf : 1.f - rf, bw = b ? fraction : 1.f - fraction;
            float x = c.x * dw * aw * rw * bw, y = c.y * dw * aw * rw * bw;
            long offset = (level * height + ri + r) * width + ai + b;
#if __CUDA_ARCH__ >= 900
            atomicAdd(&density[offset], make_float2(x, y));
#else
            atomicAdd(&density[offset].x, x);
            atomicAdd(&density[offset].y, y);
#endif
        }
    }
}

extern "C" __global__ void deposit(float2* density, const float2* coefficient,
        const long* component, const long* dl, const long* dh, const float* df,
        const long* al, const long* ah, const float* af, const long* ri, const long* ai,
        const float* rf, const float* fraction,
        long n, long height, long width, long depths, long angles) {
    long i = (long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    splat(density, coefficient[i], component[i], dl[i], dh[i], df[i], al[i], ah[i], af[i],
          ri[i], ai[i], rf[i], fraction[i], height, width, depths, angles);
}

// Same clamped intervals as linear_knots. The scanner tables are small.
__device__ long interval(float v, const float* knots, long count, float& fraction) {
    long k = 0;
    while (k + 2 < count && v > knots[k + 1]) ++k;
    fraction = fminf(1.f, fmaxf(0.f, (v - knots[k]) / (knots[k + 1] - knots[k])));
    return k;
}

// A preweighted row can contribute both diffuse and directed pressure.
// Share the phase and interpolation coordinates without expanding the rows.
extern "C" __global__ void weighted(float2* density, const bool* keep,
        const float* r, const float* angle, const float* rb, const float* ab,
        const float* beam, const float* phase, const float* amplitude,
        const float* pressure, const long* kind, const float* factor,
        const float* depth_knots, const float* angle_knots, const float* gains,
        long n, long height, long width, long depths, long angles, long margin) {
    long i = (long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n || !keep[i] || beam[i] == 0.f) return;
    long ri = (long)floorf(rb[i]), ai = (long)floorf(ab[i]);
    float df, af;
    long dl = interval(r[i], depth_knots, depths, df);
    long al = interval(angle[i], angle_knots, angles, af);
    float2 unit = make_float2(cosf(phase[i]), sinf(phase[i]));
    for (int directed = 0; directed < 2; ++directed) {
        float value = (directed ? pressure[i] : amplitude[i]) * beam[i];
        if (value == 0.f) continue;
        long component = directed ? 2 : kind[i];
        float gain = 0.f;
        for (int d = 0; d < 2; ++d) for (int a = 0; a < 2; ++a) {
            long level = (component * depths + dl + d) * angles + al + a;
            gain += gains[level] * (d ? df : 1.f - df) * (a ? af : 1.f - af);
        }
        float scale = expf(gain);
        float2 c = make_float2(unit.x * value * scale * factor[i],
                               unit.y * value * scale * factor[i]);
        splat(density, c, component, dl, dl + 1, df, al, al + 1, af,
              ri, ai + margin, rb[i] - ri, ab[i] - ai, height, width, depths, angles);
    }
}
