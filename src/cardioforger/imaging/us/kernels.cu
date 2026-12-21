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

extern "C" __global__ void deposit_impulses(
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
    const double precise_speed, const double precise_rate) {
    const ReceiveParameters parameters={speed,rate,directivity_scale,reference_distance,
        alpha,slope_sigma,max_path,power_law,screen_frequency,screen_phase,transmit_delay,
        screen_modes,screen_scale,screen_rms,screen_depth,precise_speed,precise_rate,classes};
    const long long pairs = n * elements;
    const long long size = (long long)elements * samples;
    for (long long pair = blockIdx.x * (long long)blockDim.x + threadIdx.x; pair < pairs;
         pair += (long long)gridDim.x * blockDim.x) {
        const long long s = pair / elements;
        const int e = (int)(pair - s * elements);
        ReceiveTerms terms;
        if(!receive_terms(points+3*s,path[s],gain[s],element_x[e],s,parameters,terms))continue;
        float* row = impulses + (long long)e * samples;
        for (int tap = 0; tap < 4; ++tap) {
            const long long index = terms.base + tap - 1;
            if (index < 0 || index >= samples) continue;
            const float value = terms.amplitude * terms.weight[tap];
            if (power_law) {
                atomicAdd(row + terms.lower * size + index, value * (1.0f - terms.upper_weight));
                atomicAdd(row + (terms.lower + 1) * size + index, value * terms.upper_weight);
            } else {
                atomicAdd(row + index, value);
            }
        }
    }
}

// aperture_field: narrowband coherent transmit field magnitude of the aperture
// schemes (transmit.py, _ApertureScheme._field_gain), one thread per scatterer
// summing its elements; same float32 terms as the Torch reference.
extern "C" __global__ void aperture_field(
    const float* __restrict__ points,     // (n, 3) probe coordinates, metres
    const float* __restrict__ element_x,  // (E,) element lateral positions, metres
    const float* __restrict__ delay,      // (E,) transmit delays, seconds
    const float* __restrict__ apod,       // (E,) apodisation weights
    float* __restrict__ out,              // (n,) |field| / scale (z <= 0 gives 0)
    const long long n, const int elements, const float wavenumber, const float speed,
    const float directivity_scale, const float reference_distance, const float scale) {
    for (long long s = blockIdx.x * (long long)blockDim.x + threadIdx.x; s < n;
         s += (long long)gridDim.x * blockDim.x) {
        const float qx = points[3 * s], qy = points[3 * s + 1], qz = points[3 * s + 2];
        float re = 0.0f, im = 0.0f;
        for (int e = 0; e < elements; ++e) {
            const float dx = qx - element_x[e];
            const float r = sqrtf(fmaxf(dx * dx + qy * qy + qz * qz, 1e-12f));
            const float phase = -wavenumber * (speed * delay[e] + r);
            const float x = directivity_scale * dx / r;
            const float pix = 3.14159265358979323846f * x;
            const float directivity = x == 0.0f ? 1.0f : sinf(pix) / pix;
            const float amplitude = apod[e] * directivity * (reference_distance / r);
            float sn, cs;
            sincosf(phase, &sn, &cs);
            re += amplitude * cs;
            im += amplitude * sn;
        }
        out[s] = qz > 0.0f ? sqrtf(re * re + im * im) / scale : 0.0f;
    }
}
