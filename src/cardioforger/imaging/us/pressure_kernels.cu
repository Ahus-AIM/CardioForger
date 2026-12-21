// Two pressure source channels; receive_model.cuh is prepended at load.
extern "C" __global__ void deposit_pressure_impulses(
    const float* __restrict__ points,     // (n, 3) probe coordinates, metres
    const float* __restrict__ path,       // (n,) transmit path length, metres
    const float* __restrict__ gain,       // (n,) premultiplied per-scatterer gain
    const float* __restrict__ vectors,
    const float* __restrict__ incident,
    const float* __restrict__ element_x,  // (E,) element lateral positions, metres
    float* __restrict__ impulses,         // (2, classes, E, samples)
    const long long n, const int elements, const int samples, const int classes,
    const float speed, const float rate, const float directivity_scale,
    const float reference_distance, const float alpha, const float slope_sigma,
    const float max_path, const int power_law, const float reference_wavenumber,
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
        const float* q = points + 3*s;
        const float* w = vectors + 3*s;
        const float* direction = incident + 3*s;
        const float dx = q[0] - element_x[e];
        const float r = sqrtf(fmaxf(dx*dx + q[1]*q[1] + q[2]*q[2], 1e-12f));
        const float projection = (-dx/r)*w[0] + (-q[1]/r)*w[1] + (-q[2]/r)*w[2];
        const float incoming = direction[0]*w[0] + direction[1]*w[1] + direction[2]*w[2];
        const bool visible = (incoming > 0.0f && projection < 0.0f) ||
                             (incoming < 0.0f && projection > 0.0f);
        const float amplitude = terms.amplitude * (visible ? projection : 0.0f);
        float* row = impulses + (long long)e * samples;
        const long long channel_size = (long long)classes * size;
        const int splits = power_law ? 2 : 1;
        for (int split = 0; split < splits; ++split) {
            const int cls = power_law ? terms.lower + split : 0;
            const float class_gain = power_law ? amplitude *
                (split == 0 ? 1.0f - terms.upper_weight : terms.upper_weight) : amplitude;
            const float near_gain = class_gain / (reference_wavenumber * r);
            for (int tap = 0; tap < 4; ++tap) {
                const long long index = terms.base + tap - 1;
                if (index < 0 || index >= samples) continue;
                const long long offset = (long long)cls * size + index;
                atomicAdd(row + offset, near_gain * terms.weight[tap]);
                atomicAdd(row + channel_size + offset, class_gain * terms.weight[tap]);
            }
        }
    }
}
