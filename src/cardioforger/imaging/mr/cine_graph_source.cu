// The eager source evaluates subtraction, multiplication and addition separately.
// Keep their FP32 rounding while reading a device-owned interpolation schedule.
extern "C" __global__ void interpolate_source(
    const float* pd, const float* t1, const float* t2, const float* frequency,
    const float* velocity, const float* excitation,
    float* out_pd, float* out_t1, float* out_t2, float* out_frequency,
    float* out_velocity, float* out_excitation,
    const long long* indices, const float* weights, long long n, int slot, int first, int count_fields) {
    const long long index = indices[slot];
    const float weight = weights[slot];
    for (long long q = (long long)first * n + (long long)blockIdx.x * blockDim.x + threadIdx.x;
         q < (long long)(first + count_fields) * n; q += (long long)blockDim.x * gridDim.x) {
        const float* field;
        float* output;
        long long count = n, offset;
        if (q < n) {
            field = pd; output = out_pd; offset = q;
        } else if (q < 2 * n) {
            field = t1; output = out_t1; offset = q - n;
        } else if (q < 3 * n) {
            field = t2; output = out_t2; offset = q - 2 * n;
        } else if (q < 4 * n) {
            field = frequency; output = out_frequency; offset = q - 3 * n;
        } else if (q < 7 * n) {
            field = velocity; output = out_velocity; offset = q - 4 * n; count = 3 * n;
        } else {
            field = excitation; output = out_excitation; offset = q - 7 * n;
        }
        const float lower = field[index * count + offset];
        const float upper = field[(index + 1) * count + offset];
        output[offset] = __fadd_rn(lower, __fmul_rn(weight, __fsub_rn(upper, lower)));
    }
}


// Materialize the live frequency channel and only those other transport cells
// whose raw FP32 words can produce different values at different source knots.
extern "C" __global__ void interpolate_varying_transport(
    const float* t1, const float* t2, const float* frequency, const float* velocity,
    float* out_t1, float* out_t2, float* out_frequency, float* out_velocity,
    const long long* indices, const float* weights, const long long* varying,
    long long n, long long total, int slot) {
    const long long index = indices[slot];
    const float weight = weights[slot];
    for (long long q = (long long)blockIdx.x * blockDim.x + threadIdx.x;
         q < total; q += (long long)blockDim.x * gridDim.x) {
        const float* field = frequency;
        float* output = out_frequency;
        long long count = n, offset = q;
        if (q >= n) {
            const long long cell = varying[q - n];
            if (cell < n) {
                field = t1; output = out_t1; offset = cell;
            } else if (cell < 2 * n) {
                field = t2; output = out_t2; offset = cell - n;
            } else {
                field = velocity; output = out_velocity; offset = cell - 2 * n; count = 3 * n;
            }
        }
        const float lower = field[index * count + offset];
        const float upper = field[(index + 1) * count + offset];
        output[offset] = __fadd_rn(lower, __fmul_rn(weight, __fsub_rn(upper, lower)));
    }
}
