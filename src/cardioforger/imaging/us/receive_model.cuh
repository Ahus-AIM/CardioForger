// Shared unchanged receive model. Execution backends only change accumulation.
struct ReceiveParameters {
    float speed,rate,directivity_scale,reference_distance,alpha,slope_sigma,max_path;
    int power_law;
    const float *screen_frequency,*screen_phase,*transmit_delay;
    int screen_modes;
    float screen_scale,screen_rms,screen_depth;
    double precise_speed,precise_rate;
    int classes;
};
struct ReceiveTerms {
    long long base;
    float weight[4],amplitude,upper_weight;
    int lower;
};
__device__ __forceinline__ bool receive_terms(
    const float* point,float transmit_path,float g,float element,long long s,
    const ReceiveParameters& p,ReceiveTerms& terms) {
    const float speed=p.speed,rate=p.rate,directivity_scale=p.directivity_scale;
    const float reference_distance=p.reference_distance,alpha=p.alpha,slope_sigma=p.slope_sigma;
    const float max_path=p.max_path,screen_scale=p.screen_scale,screen_rms=p.screen_rms;
    const float screen_depth=p.screen_depth;
    const int power_law=p.power_law,screen_modes=p.screen_modes,classes=p.classes;
    const float *screen_frequency=p.screen_frequency,*screen_phase=p.screen_phase;
    const float *transmit_delay=p.transmit_delay;
    const double precise_speed=p.precise_speed,precise_rate=p.precise_rate;
        if (g == 0.0f) return false;
        const float qx = point[0], qy = point[1], qz = point[2];
        const float dx = qx - element;
        const float receive = sqrtf(fmaxf(dx * dx + qy * qy + qz * qz, 1e-12f));
        const float total = transmit_path + receive;
        float sample;
        if (screen_modes > 0) {
            float delay = 0.0f;
            if (qz > screen_depth) {
                const float crossing = element + dx * (screen_depth / fmaxf(qz, 1e-9f));
                float value = 0.0f;
                for (int mode = 0; mode < screen_modes; ++mode) {
                    value += cosf(screen_frequency[mode] * crossing + screen_phase[mode]);
                }
                const float bound = 3.0f * screen_rms;
                delay = bound * tanhf(value * screen_scale / bound);
            }
            const double precise_dx = (double)qx - (double)element;
            const double precise_receive = sqrt(fmax(precise_dx * precise_dx +
                (double)qy * qy + (double)qz * qz, 1e-12));
            const double arrival = ((double)transmit_path + precise_receive) / precise_speed;
            sample = (float)((arrival + (double)transmit_delay[s] + (double)delay) * precise_rate);
        } else {
            sample = total / speed * rate;
        }
        const float floored = floorf(sample);
        const float u = sample - floored;
        const long long base = (long long)floored;
        const float w[4] = {
            -u * (u - 1.0f) * (u - 2.0f) / 6.0f,
            (u + 1.0f) * (u - 1.0f) * (u - 2.0f) / 2.0f,
            -(u + 1.0f) * u * (u - 2.0f) / 2.0f,
            (u + 1.0f) * u * (u - 1.0f) / 6.0f,
        };
        const float x = directivity_scale * dx / receive;
        const float pix = 3.14159265358979323846f * x;
        const float directivity = x == 0.0f ? 1.0f : sinf(pix) / pix;
        float loss;
        if (power_law) {
            const float spread = slope_sigma * total;
            loss = expf(-alpha * total + 0.5f * spread * spread);
        } else {
            loss = expf(-alpha * total);
        }
        const float amplitude = g * directivity * (reference_distance / receive) * loss;
        int lower = 0;
        float upper_weight = 0.0f;
        if (power_law) {
            const float position = fminf(fmaxf(total / max_path, 0.0f), 1.0f) * (classes - 1);
            lower = min((int)floorf(position), classes - 2);
            upper_weight = position - (float)lower;
        }
    terms.base=base;terms.amplitude=amplitude;terms.lower=lower;terms.upper_weight=upper_weight;
    #pragma unroll
    for(int i=0;i<4;++i)terms.weight[i]=w[i];
    return true;
}
