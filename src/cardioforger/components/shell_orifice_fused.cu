// Ray-grid orifice of shell_bench.Orifice.area in one kernel (the CUDA path). One thread per
// grid point; the same float32 operations as the Torch loop that stays for CPU and as the test
// reference (each product, sum and quotient rounded separately: compile with --fmad=false;
// the 2-norm form is selected by norm_fma; 0 matches Torch's reduction bitwise). The open
// count is an exact integer sum.
extern "C" __global__ void orifice_open_count(
    const float* __restrict__ points, const int point_count,
    const float* __restrict__ a, const float* __restrict__ b, const float* __restrict__ c,
    const int triangle_count,
    const float* __restrict__ u, const float* __restrict__ d, const float* __restrict__ half,
    const int edge_count, const int norm_fma, int* __restrict__ open_count)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    bool open = false;
    if (i < point_count) {
        const float px = points[2 * i], py = points[2 * i + 1];
        bool blocked = false;
        for (int t = 0; t < triangle_count && !blocked; ++t) {
            const float ax = a[2 * t], ay = a[2 * t + 1];
            const float bx = b[2 * t], by = b[2 * t + 1];
            const float cx = c[2 * t], cy = c[2 * t + 1];
            const float s0 = (bx - ax) * (py - ay) - (by - ay) * (px - ax);
            const float s1 = (cx - bx) * (py - by) - (cy - by) * (px - bx);
            const float s2 = (ax - cx) * (py - cy) - (ay - cy) * (px - cx);
            blocked = (s0 >= 0.f && s1 >= 0.f && s2 >= 0.f) || (s0 <= 0.f && s1 <= 0.f && s2 <= 0.f);
        }
        bool near = false;
        for (int e = 0; e < edge_count && !blocked && !near; ++e) {
            const float ux = u[2 * e], uy = u[2 * e + 1];
            const float dx = d[2 * e], dy = d[2 * e + 1];
            const float num = (px - ux) * dx + (py - uy) * dy;
            float den = dx * dx + dy * dy;
            den = isnan(den) ? den : fmaxf(den, 1e-20f);
            float s = num / den;
            s = isnan(s) ? s : fminf(fmaxf(s, 0.f), 1.f);
            const float rx = (ux + s * dx) - px;
            const float ry = (uy + s * dy) - py;
            const float squared = norm_fma ? fmaf(ry, ry, rx * rx) : rx * rx + ry * ry;
            near = sqrtf(squared) < half[e];
        }
        open = !(blocked || near);
    }
    const unsigned mask = __ballot_sync(0xffffffffu, open);
    if ((threadIdx.x & 31) == 0 && mask) atomicAdd(open_count, __popc(mask));
}
