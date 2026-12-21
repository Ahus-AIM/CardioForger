// Preserve the independently rounded subtraction, multiplication and addition
// of the eager source schedule while sharing one launch and fresh output writes.
extern "C" __global__ void interpolate_transport(
    const float* t1, const float* t2, const float* frequency, const float* velocity,
    float* out_t1, float* out_t2, float* out_frequency, float* out_velocity,
    const float* weight, long long n, long long index) {
    for (long long q = (long long)blockIdx.x * blockDim.x + threadIdx.x;
         q < 6 * n; q += (long long)blockDim.x * gridDim.x) {
        const float* field;
        float* output;
        long long count = n, offset;
        if (q < n) {
            field = t1; output = out_t1; offset = q;
        } else if (q < 2 * n) {
            field = t2; output = out_t2; offset = q - n;
        } else if (q < 3 * n) {
            field = frequency; output = out_frequency; offset = q - 2 * n;
        } else {
            field = velocity; output = out_velocity; offset = q - 3 * n; count = 3 * n;
        }
        const float lower = field[index * count + offset];
        const float upper = field[(index + 1) * count + offset];
        output[offset] = __fadd_rn(lower, __fmul_rn(weight[0], __fsub_rn(upper, lower)));
    }
}
