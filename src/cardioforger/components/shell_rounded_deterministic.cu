// Deterministic accumulation for the fused rounded (native-root) shell substep
// (shell_rounded_device.py). Same contributions and FP32/FP64
// split as shell_rounded_device.cu; only the summation of per-vertex sums changes from
// atomics (order set by the GPU scheduler) to vertex-owned gathers in a fixed order.
//
// Contributions are written to slots instead of being added atomically:
//   static slots  sf[3 * (3 t + c)]        triangle t, corner c (membrane + pressure)
//                 sf[3 * (3 T + 4 h + c)]  hinge h, corner c
//   pair slots    pf[3 * (4 p + s)]        contact pair p (all sets, set 1 first):
//                 s = 0 own vertex, s = 1 + c corner c of the target triangle
//   pair flags    pflag[p]                 pair contributed this substep
// The vertex-owned gathers read them through a static CSR (vertex -> static slots) and
// per-vertex corner lists (vertex -> keys 3 p + c of the pairs whose target triangle has
// the vertex as corner c), rebuilt once per candidate refresh (k_corner_*).
// Compile with --fmad=false (as shell_rounded_device.cu).
#include <cuda_runtime.h>

// Entries per lane whose loads are issued together in the gathers (order unchanged).
#define UNROLL 4

// Per-vertex lists of the contact corner contributions, rebuilt once per candidate refresh:
// entry key 3 p + c (pair p, corner c of its target triangle) in the list of vertex
// tri[3 cand(p) + c]; within a vertex, keys ascend (set-1 pairs first, count1 of them).
// Integer counts are exact; the order is fixed by an in-list rank sort.
extern "C" __global__ void k_corner_count(
    int split, int pairs, int triangles, const int* cand1, const int* cand2, const int* tri,
    int* count, int* count1) {
    for (int p = blockIdx.x * blockDim.x + threadIdx.x; p < pairs; p += gridDim.x * blockDim.x) {
        int t = p < split ? cand1[p] : cand2[p - split];
        if (t < 0 || t >= triangles) continue;
        for (int c = 0; c < 3; ++c) {
            int v = tri[3 * t + c];
            atomicAdd(&count[v + 1], 1);
            if (p < split) atomicAdd(&count1[v], 1);
        }
    }
}

// One block: count[0..nodes] -> inclusive scan (list starts), cursor = starts.
extern "C" __global__ void k_corner_scan(int nodes, int* count, int* cursor) {
    __shared__ int warp_total[32];
    const int threads = blockDim.x;
    const int size = nodes + 1;
    const int chunk = (size + threads - 1) / threads;
    const int lo = threadIdx.x * chunk, hi = min(lo + chunk, size);
    int local = 0;
    for (int i = lo; i < hi; ++i) local += count[i];
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    int inclusive = local;
    for (int offset = 1; offset < 32; offset <<= 1) {
        int other = __shfl_up_sync(0xffffffffu, inclusive, offset);
        if (lane >= offset) inclusive += other;
    }
    if (lane == 31) warp_total[warp] = inclusive;
    __syncthreads();
    if (warp == 0) {
        int warps = (threads + 31) >> 5;
        int value = lane < warps ? warp_total[lane] : 0;
        for (int offset = 1; offset < 32; offset <<= 1) {
            int other = __shfl_up_sync(0xffffffffu, value, offset);
            if (lane >= offset) value += other;
        }
        if (lane < warps) warp_total[lane] = value;
    }
    __syncthreads();
    int running = inclusive - local + (warp ? warp_total[warp - 1] : 0);
    for (int i = lo; i < hi; ++i) {
        running += count[i];
        count[i] = running;
        if (i < nodes) cursor[i] = running;
    }
}

extern "C" __global__ void k_corner_place(
    int split, int pairs, int triangles, const int* cand1, const int* cand2, const int* tri,
    int* cursor, int* unsorted, int* owner) {
    for (int p = blockIdx.x * blockDim.x + threadIdx.x; p < pairs; p += gridDim.x * blockDim.x) {
        int t = p < split ? cand1[p] : cand2[p - split];
        if (t < 0 || t >= triangles) continue;
        for (int c = 0; c < 3; ++c) {
            int v = tri[3 * t + c], slot = atomicAdd(&cursor[v], 1);
            unsorted[slot] = 3 * p + c;
            owner[slot] = v;
        }
    }
}

// One thread per entry: its rank within its vertex list (keys are unique) is its sorted
// position.
extern "C" __global__ void k_corner_sort(
    int nodes, int capacity, const int* __restrict__ start, const int* __restrict__ owner,
    const int* __restrict__ unsorted, int* __restrict__ sorted) {
    const int entries = start[nodes];
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < min(entries, capacity);
         i += gridDim.x * blockDim.x) {
        int v = owner[i], first = start[v], last = start[v + 1], key = unsorted[i], rank = 0;
        for (int j = first; j < last; ++j) rank += unsorted[j] < key;
        sorted[first + rank] = key;
    }
}

// k_wall_velocity (shell_rounded_device.cu) with the core force gathered from the slots
// instead of an atomically accumulated buffer. One warp per vertex: lane-strided FP32
// partial sums over the static slots, the own pairs and the corner list, then a fixed
// shuffle tree; lane 0 finishes the vertex exactly as k_wall_velocity.
extern "C" __global__ void k_wall_velocity_det(
    int count, int nodes, float half_stiffness, double dt, double damping_divisor,
    const float* signed_distance, const float* distance_gradient, const float* area,
    const float* thickness, const unsigned char* fixed, const unsigned char* start_inside,
    const double* start_distance, const float* half_thickness, const double* path_bound,
    const double* mass, const double* v_in, double* velocity, unsigned char* active,
    const int* __restrict__ st_ptr, const int* __restrict__ st_slot,
    const float* __restrict__ sf, int split, int k1, int k2, const float* __restrict__ pf,
    const unsigned char* __restrict__ pflag, const int* __restrict__ corner_start,
    const int* __restrict__ corner_key) {
    const int lane = threadIdx.x & 31;
    const int warps = (gridDim.x * blockDim.x) >> 5;
    for (int q = (blockIdx.x * blockDim.x + threadIdx.x) >> 5; q < count; q += warps) {
        int node = q % nodes;
        float f0 = 0.0f, f1 = 0.0f, f2 = 0.0f;
        for (int e = st_ptr[node] + lane; e < st_ptr[node + 1]; e += 32) {
            const float* s = sf + 3 * (size_t)st_slot[e];
            f0 = f0 + s[0];
            f1 = f1 + s[1];
            f2 = f2 + s[2];
        }
        // Slots of non-contributing pairs hold stale values: loaded with the flag (no
        // dependent load) and skipped by selection, never by arithmetic.
        // Entries lane, lane + 32, ... in ascending order; loads issued UNROLL at a time.
        for (int j = lane; j < k1 + k2; j += 32 * UNROLL) {
            float v[UNROLL][3];
            bool use[UNROLL];
#pragma unroll
            for (int u = 0; u < UNROLL; ++u) {
                int jj = j + 32 * u;
                use[u] = false;
                if (jj < k1 + k2) {
                    int p = jj < k1 ? node * k1 + jj : split + node * k2 + (jj - k1);
                    const float* s = pf + 12 * (size_t)p;
                    v[u][0] = s[0];
                    v[u][1] = s[1];
                    v[u][2] = s[2];
                    use[u] = pflag[p];
                }
            }
#pragma unroll
            for (int u = 0; u < UNROLL; ++u)
                if (use[u]) {
                    f0 = f0 + v[u][0];
                    f1 = f1 + v[u][1];
                    f2 = f2 + v[u][2];
                }
        }
        const int corner_end = corner_start[node + 1];
        for (int e = corner_start[node] + lane; e < corner_end; e += 32 * UNROLL) {
            int key[UNROLL];
#pragma unroll
            for (int u = 0; u < UNROLL; ++u) key[u] = e + 32 * u < corner_end ? corner_key[e + 32 * u] : -1;
            float v[UNROLL][3];
            bool use[UNROLL];
#pragma unroll
            for (int u = 0; u < UNROLL; ++u) {
                use[u] = false;
                if (key[u] >= 0) {
                    int p = key[u] / 3, c = key[u] - 3 * p;
                    const float* s = pf + 12 * (size_t)p + 3 * (1 + c);
                    v[u][0] = s[0];
                    v[u][1] = s[1];
                    v[u][2] = s[2];
                    use[u] = pflag[p];
                }
            }
#pragma unroll
            for (int u = 0; u < UNROLL; ++u)
                if (use[u]) {
                    f0 = f0 + v[u][0];
                    f1 = f1 + v[u][1];
                    f2 = f2 + v[u][2];
                }
        }
        for (int offset = 16; offset > 0; offset >>= 1) {
            f0 = f0 + __shfl_down_sync(0xffffffffu, f0, offset);
            f1 = f1 + __shfl_down_sync(0xffffffffu, f1, offset);
            f2 = f2 + __shfl_down_sync(0xffffffffu, f2, offset);
        }
        if (lane) continue;
        float core[3] = {f0, f1, f2};
        float raw = 0.5f * thickness[node] - signed_distance[q];
        bool inactive = start_inside[q] && start_distance[q] > half_thickness[node] + path_bound[q];
        active[q] = (signed_distance[q] < 0.5f * thickness[node]) && !fixed[node] && !inactive;
        float pen = raw >= 0.0f ? raw : 0.0f;
        if (inactive) pen = 0.0f;
        float g = half_stiffness * (fixed[node] ? 0.0f : 1.0f);
        g = g * area[node];
        g = g * (2.0f * pen);
        if (inactive) g = 0.0f;
        if (!(raw >= 0.0f)) g = 0.0f;
        g = -g;
        double m = mass[node];
        for (int axis = 0; axis < 3; ++axis) {
            float wall = g * distance_gradient[3 * q + axis];
            float force = core[axis] - wall;
            double accel = (double)force / m;
            double value = (v_in[3 * q + axis] + dt * accel) / damping_divisor;
            velocity[3 * q + axis] = fixed[node] ? 0.0 : value;
        }
    }
}

__device__ __forceinline__ float3 sub3(float3 a, float3 b) {
    return make_float3(a.x - b.x, a.y - b.y, a.z - b.z);
}
__device__ __forceinline__ float3 cross3(float3 a, float3 b) {
    return make_float3(a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x);
}
__device__ __forceinline__ float dot3(float3 a, float3 b) { return (a.x * b.x + a.y * b.y) + a.z * b.z; }
__device__ __forceinline__ float3 position(const double* x, int i) {
    return make_float3((float)x[3 * i], (float)x[3 * i + 1], (float)x[3 * i + 2]);
}

// contact_impulses_fp64 (shell_rounded_fast.cu) without the atomic corner reaction: the
// corner reactions -(w_c * impulse) of every contributing pair are stored (reaction[9 p +
// 3 c + axis], iflag marks them) and gathered per vertex by k_contact_apply_det.
// Nonfinite geometry keeps the NaN impulse and contributes NaN to every corner.
extern "C" __global__ void contact_impulses_det(
    int batch, int n, int t, int k, int base, float override_distance, double theta_t,
    double theta_n, const double* x, const double* v, const int* tri, const double* mass,
    const float* vthick, const float* tthick, const int* candidates, double* impulse,
    double* reaction, unsigned char* iflag) {
    const long long total = (long long)batch * n * k;
    for (long long q = (long long)blockIdx.x * blockDim.x + threadIdx.x; q < total;
         q += (long long)gridDim.x * blockDim.x) {
        double* out = impulse + 3 * q;
        out[0] = out[1] = out[2] = 0.0;
        iflag[base + q] = 0;
        int target = candidates[q];
        if (target < 0) continue;
        int b = (int)(q / ((long long)n * k));
        int vertex = (int)((q % ((long long)n * k)) / k);
        int ia = tri[3 * target], ib = tri[3 * target + 1], ic = tri[3 * target + 2];
        const double* xb = x + (size_t)b * 3 * n;
        const double* vb = v + (size_t)b * 3 * n;
        double* r_out = reaction + 9 * (base + q);
        float3 a = position(xb, ia), bb = position(xb, ib), c = position(xb, ic), p = position(xb, vertex);
        if (!(isfinite(a.x) && isfinite(a.y) && isfinite(a.z) && isfinite(bb.x) && isfinite(bb.y) &&
              isfinite(bb.z) && isfinite(c.x) && isfinite(c.y) && isfinite(c.z) && isfinite(p.x) &&
              isfinite(p.y) && isfinite(p.z))) {
            double bad = __longlong_as_double(0x7ff8000000000000ULL);
            out[0] = out[1] = out[2] = bad;
            for (int i = 0; i < 9; ++i) r_out[i] = bad;
            iflag[base + q] = 1;
            continue;
        }
        float3 normal = cross3(sub3(bb, a), sub3(c, a));
        float norm = fmaxf(sqrtf(dot3(normal, normal)), 1e-30f);
        normal = make_float3(normal.x / norm, normal.y / norm, normal.z / norm);
        float distance = dot3(sub3(p, a), normal);
        float3 projection = make_float3(p.x - distance * normal.x, p.y - distance * normal.y,
                                        p.z - distance * normal.z);
        float w0 = dot3(cross3(sub3(bb, projection), sub3(c, projection)), normal);
        float w1 = dot3(cross3(sub3(c, projection), sub3(a, projection)), normal);
        float w2 = dot3(cross3(sub3(a, projection), sub3(bb, projection)), normal);
        if (!(isfinite(normal.x) && isfinite(normal.y) && isfinite(normal.z) && isfinite(w0) &&
              isfinite(w1) && isfinite(w2) && isfinite(distance))) {
            double bad = __longlong_as_double(0x7ff8000000000000ULL);
            out[0] = out[1] = out[2] = bad;
            for (int i = 0; i < 9; ++i) r_out[i] = bad;
            iflag[base + q] = 1;
            continue;
        }
        float reach = override_distance > 0 ? override_distance : 0.5f * (vthick[vertex] + tthick[target]);
        if (!(w0 >= 0 && w1 >= 0 && w2 >= 0 && reach - fabsf(distance) > 0)) continue;
        float sum = fmaxf((w0 + w1) + w2, 1e-30f);
        w0 = w0 / sum;
        w1 = w1 / sum;
        w2 = w2 / sum;
        double weights[3] = {(double)w0, (double)w1, (double)w2};
        double normals[3] = {(double)normal.x, (double)normal.y, (double)normal.z};
        double sm = 1.0 / ((weights[0] * weights[0] / mass[ia] + weights[1] * weights[1] / mass[ib]) +
                           weights[2] * weights[2] / mass[ic]);
        double mv = mass[vertex];
        double reduced = (mv * sm) / (mv + sm);
        double relative[3];
        for (int axis = 0; axis < 3; ++axis) {
            double surface = (weights[0] * vb[3 * ia + axis] + weights[1] * vb[3 * ib + axis]) +
                             weights[2] * vb[3 * ic + axis];
            relative[axis] = surface - vb[3 * vertex + axis];
        }
        double dot = (relative[0] * normals[0] + relative[1] * normals[1]) + relative[2] * normals[2];
        for (int axis = 0; axis < 3; ++axis) {
            double vn = dot * normals[axis];
            double value = reduced * (theta_n * vn + theta_t * (relative[axis] - vn));
            out[axis] = value;
            for (int corner = 0; corner < 3; ++corner)
                r_out[3 * corner + axis] = -(weights[corner] * value);
        }
        iflag[base + q] = 1;
    }
}

// k_contact_apply (shell_rounded_device.cu) with the corner reaction of this candidate
// set gathered per vertex (lane-strided FP64 partials over the set's part of the corner
// list, fixed shuffle tree) instead of read from an atomically accumulated delta buffer.
extern "C" __global__ void k_contact_apply_det(
    int count, int nodes, int k, int project, int second, const unsigned char* fixed,
    const double* mass, const double* __restrict__ impulse,
    const double* __restrict__ reaction, const unsigned char* __restrict__ iflag,
    const int* __restrict__ corner_start, const int* __restrict__ corner_count1,
    const int* __restrict__ corner_key, double* velocity) {
    int lane = threadIdx.x & 31;
    int warps = (gridDim.x * blockDim.x) >> 5;
    for (int q = (blockIdx.x * blockDim.x + threadIdx.x) >> 5; q < count; q += warps) {
        int node = q % nodes;
        double s[3] = {0.0, 0.0, 0.0};
        if (lane < k) {
            const double* row = impulse + ((size_t)q * k + lane) * 3;
            s[0] = row[0];
            s[1] = row[1];
            s[2] = row[2];
        }
        for (int offset = 16; offset > 0; offset >>= 1)
            for (int axis = 0; axis < 3; ++axis) s[axis] += __shfl_down_sync(0xffffffffu, s[axis], offset);
        double r0 = __shfl_sync(0xffffffffu, s[0], 0);
        double r1 = __shfl_sync(0xffffffffu, s[1], 0);
        double r2 = __shfl_sync(0xffffffffu, s[2], 0);
        int lo = corner_start[node], hi = corner_start[node + 1];
        if (second) lo += corner_count1[node];
        else hi = lo + corner_count1[node];
        double d[3] = {0.0, 0.0, 0.0};
        for (int e = lo + lane; e < hi; e += 32 * UNROLL) {
            int key[UNROLL];
#pragma unroll
            for (int u = 0; u < UNROLL; ++u) key[u] = e + 32 * u < hi ? corner_key[e + 32 * u] : -1;
            double v[UNROLL][3];
            bool use[UNROLL];
#pragma unroll
            for (int u = 0; u < UNROLL; ++u) {
                use[u] = false;
                if (key[u] >= 0) {
                    const double* r = reaction + 3 * (size_t)key[u];  // 9 p + 3 c
                    v[u][0] = r[0];
                    v[u][1] = r[1];
                    v[u][2] = r[2];
                    use[u] = iflag[key[u] / 3];
                }
            }
#pragma unroll
            for (int u = 0; u < UNROLL; ++u)
                if (use[u]) {
                    d[0] += v[u][0];
                    d[1] += v[u][1];
                    d[2] += v[u][2];
                }
        }
        for (int offset = 16; offset > 0; offset >>= 1)
            for (int axis = 0; axis < 3; ++axis) d[axis] += __shfl_down_sync(0xffffffffu, d[axis], offset);
        double d0 = __shfl_sync(0xffffffffu, d[0], 0);
        double d1 = __shfl_sync(0xffffffffu, d[1], 0);
        double d2 = __shfl_sync(0xffffffffu, d[2], 0);
        if (lane < 3) {
            int axis = lane;
            double sum = axis == 0 ? r0 : (axis == 1 ? r1 : r2);
            double delta = axis == 0 ? d0 : (axis == 1 ? d1 : d2);
            double m = mass[node];
            double value = velocity[3 * q + axis] + sum / m;
            value = value + delta / m;
            if (project && fixed[node]) value = 0.0;
            velocity[3 * q + axis] = value;
        }
    }
}
