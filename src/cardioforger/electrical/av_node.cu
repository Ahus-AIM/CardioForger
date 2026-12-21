// One warp, one mutable state vector; CPU oracle and field names in av_node.py.
extern "C" __global__ void av_node_step(
    int n, int nstim, double t, double duration, double amplitude,
    const long long* sensor, const double* weights, const double* voltage,
    const double* p, double* s, const long long* his, double* stimulation,
    const double* cable_voltage, double cutoff) {
    double mean = 0.0;
    for (int k = threadIdx.x; k < n; k += 32) mean += weights[k] * voltage[sensor[k]];
    for (int d = 16; d; d /= 2) mean += __shfl_down_sync(0xffffffff, mean, d);
    if (threadIdx.x == 0) {
        if (!isfinite(t) || !isfinite(mean) || t < s[12] || s[13] != 0 ||
            (s[0] != 0 && !isfinite(s[16]))) {
            s[13] = 1;
        } else {
            bool above = mean > p[0];
            // The previous above flag may use a pre-fork threshold. A new
            // input requires a voltage crossing under the current threshold.
            bool rising = s[0] != 0 && above && s[16] <= p[0];
            s[0] = 1; s[1] = above; s[12] = t; s[16] = mean;
            if (rising) {
                s[2] = t; s[9] += 1;
                double di = t - s[3] - s[4];
                if (p[7] != 0 || di < 0 || isfinite(s[5]) || t < s[7]) {
                    s[11] += 1;
                } else {
                    double delay = p[1] + p[2] * exp(-di / p[3]);
                    double refractory = p[4] + p[5] * (1 - exp(-di / p[6]));
                    s[3] = t; s[4] = refractory; s[5] = t + delay;
                    s[14] = delay; s[10] += 1;
                }
            }
            if (t >= s[5]) {
                s[6] = t; s[7] = t + duration; s[8] = t;
                s[5] = __longlong_as_double(0x7ff0000000000000LL); s[15] += 1;
            }
        }
    }
    __syncthreads();
    double value = s[13] != 0 ? __longlong_as_double(0x7ff8000000000000LL) :
        (s[6] <= t && t < s[7] ? amplitude : 0.0);
    // Self-limiting His stimulus: a node at or above the cut-off has fired and
    // receives no further pulse current (NaN voltage also gets none; it stays NaN).
    for (int k = threadIdx.x; k < nstim; k += 32)
        stimulation[his[k]] = (value != 0.0 && !(cable_voltage[his[k]] < cutoff)) ? 0.0 : value;
}
