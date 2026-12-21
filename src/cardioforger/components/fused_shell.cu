// Fused explicit substep loop of leaflet_shell.LeafletShell (fixed supports only).
//
// One thread block advances one batch case through `steps` substeps without
// leaving the kernel: positions/velocities (FP64) and force accumulators (FP32)
// live in shared memory, every energy gradient is the closed form of the
// autograd energy in leaflet_shell.py (forces are evaluated in FP32 from FP32
// positions exactly like the Torch path with dtype=float32), and the velocity /
// position update follows LeafletShell.step term by term.
#include <cuda_runtime.h>

struct P {
    // sizes
    int n, t, lap, hinge, chord, edge2, k1, k2, steps, use_mc, use_hinge, use_wall, use_damp_contact, n_prof;
    // scalars
    float c0, c1, c2, qcap, ec, d1, d2, contact_k, contact_distance, wall_reach, wall_k, chord_k;
    float theta_t, theta_n, axis_x, axis_y, axis_z, center_x, center_y, center_z, lock_q, lock_k;
    double dt, damping, edge_visc;
};

__device__ __forceinline__ float3 f3(float a, float b, float c) { return make_float3(a, b, c); }

// piecewise-linear wall radius r(z) along the axis (clamped at the ends).
__device__ __forceinline__ float wall_profile(const float* z, const float* r, int m, float s,
                                                float& slope) {
    slope = 0.0f;
    if (s < z[0]) return r[0];
    for (int k = 1; k < m; ++k) {
        if (s <= z[k]) {
            // Match searchsorted(left) and clamp's inclusive endpoint gradient
            // in leaflet_shell._interp_clamped; outside the table the slope is 0.
            slope = (r[k] - r[k - 1]) / (z[k] - z[k - 1]);
            return r[k - 1] + (r[k] - r[k - 1]) * (s - z[k - 1]) / (z[k] - z[k - 1]);
        }
    }
    return r[m - 1];
}
__device__ __forceinline__ float3 operator+(float3 a, float3 b) { return f3(a.x + b.x, a.y + b.y, a.z + b.z); }
__device__ __forceinline__ float3 operator-(float3 a, float3 b) { return f3(a.x - b.x, a.y - b.y, a.z - b.z); }
__device__ __forceinline__ float3 operator*(float s, float3 a) { return f3(s * a.x, s * a.y, s * a.z); }
__device__ __forceinline__ float dot(float3 a, float3 b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
__device__ __forceinline__ float3 cross(float3 a, float3 b) {
    return f3(a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x);
}
__device__ __forceinline__ void add(float* f, int i, float3 v) {
    atomicAdd(f + 3 * i, v.x); atomicAdd(f + 3 * i + 1, v.y); atomicAdd(f + 3 * i + 2, v.z);
}
__device__ __forceinline__ float3 load(const float* f, int i) { return f3(f[3 * i], f[3 * i + 1], f[3 * i + 2]); }
__device__ __forceinline__ float3 loadx(const double* x, int i) {
    return f3((float)x[3 * i], (float)x[3 * i + 1], (float)x[3 * i + 2]);
}

// Vertex-triangle contact geometry shared by the force and the damping passes.
struct Pair { bool active; float3 n, w; float gap, dist; float3 a, b, c; int ia, ib, ic; };

__device__ Pair contact_pair(const double* x, const int* tri, int vertex, int target,
                             const float* vthick, const float* tthick, float override_distance) {
    Pair r; r.active = false;
    r.ia = tri[3 * target]; r.ib = tri[3 * target + 1]; r.ic = tri[3 * target + 2];
    float3 a = loadx(x, r.ia), b = loadx(x, r.ib), c = loadx(x, r.ic), p = loadx(x, vertex);
    r.a = a; r.b = b; r.c = c;
    float3 n = cross(b - a, c - a);
    float nn = fmaxf(sqrtf(dot(n, n)), 1e-30f);
    n = (1.0f / nn) * n;
    float dist = dot(p - a, n);
    float3 proj = p - dist * n;
    float w0 = dot(cross(b - proj, c - proj), n);
    float w1 = dot(cross(c - proj, a - proj), n);
    float w2 = dot(cross(a - proj, b - proj), n);
    bool inside = (w0 >= 0) && (w1 >= 0) && (w2 >= 0);
    float reach = override_distance > 0 ? override_distance : 0.5f * (vthick[vertex] + tthick[target]);
    float gap = fmaxf(reach - fabsf(dist), 0.0f);
    r.active = inside && gap > 0;
    float s = fmaxf(w0 + w1 + w2, 1e-30f);
    r.w = f3(w0 / s, w1 / s, w2 / s);
    r.n = n; r.gap = gap; r.dist = dist;
    return r;
}

extern "C" __global__ void __launch_bounds__(512) shell_substeps(
    const int* ip, const float* fp, const double* dp, double* xg, double* vg, const double* pressure, const float* factor,
    const double* mass, const unsigned char* fixed, const int* tri, const float* dm_inv,
    const float* volume, const int* lap_i, const int* lap_j, const float* lap_w,
    const float* vertex_area, const float* curvature0, const unsigned char* curvature_mask,
    const float* rigidity, const int* hinge, const float* hinge_weight, const float* hinge_angle0,
    const float* nodal_area, const float* vthick, const float* tthick, const int* cand1,
    const int* cand2, const int* chord_v, const float* chord_anchor, const float* chord_rest,
    const float* chord_kv, const float* prof_z, const float* prof_r, const int* edge_i, const int* edge_j, const double* degree) {
    extern __shared__ double shared[];
    P p;
    {
        int* pi = &p.n;  // the int fields are contiguous and first
        for (int k = 0; k < 14; ++k) pi[k] = ip[k];
        float* pf = &p.c0;
        for (int k = 0; k < 22; ++k) pf[k] = fp[k];
        p.dt = dp[0]; p.damping = dp[1]; p.edge_visc = dp[2];
    }
    const int n = p.n, b = blockIdx.x, tid = threadIdx.x, nt = blockDim.x;
    const int m = (n + 1) & ~1;    // even stride keeps the L/N pair double-aligned
    double* x = shared;            // 3n
    double* v = x + 3 * m;         // 3n
    float* f = (float*)(v + 3 * m);  // 3n forces / velocity deltas
    float* L = f + 3 * m;          // 3n cotangent Laplacian, then lambda
    float* N = L + 3 * m;          // 3n vertex normals, then mu
    double* xb = xg + (size_t)b * 3 * n;
    double* vb = vg + (size_t)b * 3 * n;
    const int* c1 = cand1 + (size_t)b * n * p.k1;
    const int* c2 = cand2 + (size_t)b * n * p.k2;
    for (int i = tid; i < 3 * n; i += nt) { x[i] = xb[i]; v[i] = vb[i]; }
    const float pr = (float)pressure[b];
    const float fac = factor[b];
    const float3 axis = f3(p.axis_x, p.axis_y, p.axis_z), center = f3(p.center_x, p.center_y, p.center_z);
    __syncthreads();
    for (int step = 0; step < p.steps; ++step) {
        for (int i = tid; i < 3 * n; i += nt) { f[i] = 0; L[i] = 0; N[i] = 0; }
        __syncthreads();
        // ---- element forces (force = pressure load - energy gradient)
        for (int e = tid; e < p.t; e += nt) {
            int i0 = tri[3 * e], i1 = tri[3 * e + 1], i2 = tri[3 * e + 2];
            float3 x0 = loadx(x, i0), x1 = loadx(x, i1), x2 = loadx(x, i2);
            float3 e1 = x1 - x0, e2 = x2 - x0;
            float3 face = cross(e1, e2);
            // pressure follower load and vertex-normal accumulation
            float3 load = (pr * 0.5f / 3.0f) * face;
            add(f, i0, load); add(f, i1, load); add(f, i2, load);
            if (p.use_mc) { add(N, i0, face); add(N, i1, face); add(N, i2, face); }
            // membrane: F = [e1 e2] Dm^-1, C = F^T F
            const float* D = dm_inv + 4 * e;
            float3 F0 = D[0] * e1 + D[2] * e2, F1 = D[1] * e1 + D[3] * e2;
            float C00 = dot(F0, F0), C01 = dot(F0, F1), C11 = dot(F1, F1);
            float det = fmaxf(C00 * C11 - C01 * C01, 1e-12f);
            float q = C00 + C11 + 1.0f / det - 3.0f;
            float dw;
            if (q > p.qcap) dw = 0.5f * p.c0 + 0.5f * p.c1 * (p.d1 + p.d2 * (q - p.qcap));
            else dw = 0.5f * p.c0 + p.c1 * p.c2 * q * expf(p.c2 * q * q);
            if (p.lock_k > 0.0f) dw += p.lock_k * fmaxf(q - p.lock_q, 0.0f);
            float scale = dw * volume[e] * fac;
            float inv = (det > 1e-12f) ? 1.0f / (det * det) : 0.0f;
            // S = dW/dC (dC treated as symmetric): I - adj(C)/det^2
            float S00 = scale * (1.0f - C11 * inv), S11 = scale * (1.0f - C00 * inv), S01 = scale * (C01 * inv);
            // dE/dF = 2 F S
            float3 P0 = 2.0f * (S00 * F0 + S01 * F1), P1 = 2.0f * (S01 * F0 + S11 * F1);
            // G = P Dm^-T: column 0 -> x1, column 1 -> x2
            float3 G0 = D[0] * P0 + D[1] * P1, G1 = D[2] * P0 + D[3] * P1;
            add(f, i1, -1.0f * G0); add(f, i2, -1.0f * G1); add(f, i0, G0 + G1);
        }
        if (p.use_mc) {
            for (int e = tid; e < p.lap; e += nt) {
                int i = lap_i[e], j = lap_j[e];
                add(L, i, lap_w[e] * (loadx(x, j) - loadx(x, i)));
            }
        }
        if (p.use_hinge) {
            for (int e = tid; e < p.hinge; e += nt) {
                int ia = hinge[4 * e], ib = hinge[4 * e + 1], ic = hinge[4 * e + 2], id = hinge[4 * e + 3];
                float3 a = loadx(x, ia), bb = loadx(x, ib), c = loadx(x, ic), d = loadx(x, id);
                float3 ed = bb - a;
                float3 n1 = cross(ed, c - a), n2 = cross(d - a, ed);
                float el = sqrtf(dot(ed, ed));
                float3 eh = (1.0f / fmaxf(el, 1e-30f)) * ed;
                float theta = atan2f(dot(cross(n1, n2), eh), dot(n1, n2));
                float delta = theta - hinge_angle0[e];
                float wrapped = atan2f(sinf(delta), cosf(delta));
                float g = 2.0f * hinge_weight[e] * fac * wrapped;  // dE/dtheta
                float n1s = fmaxf(dot(n1, n1), 1e-36f), n2s = fmaxf(dot(n2, n2), 1e-36f);
                float3 tc = (-el / n1s) * n1, td = (-el / n2s) * n2;  // dtheta/dc, dtheta/dd
                float e2l = fmaxf(el * el, 1e-36f);
                float ac = dot(c - a, ed) / e2l, ad = dot(d - a, ed) / e2l;
                float3 ta = -1.0f * ((1.0f - ac) * tc + (1.0f - ad) * td);
                float3 tb = -1.0f * (ac * tc + ad * td);
                add(f, ia, -g * ta); add(f, ib, -g * tb); add(f, ic, -g * tc); add(f, id, -g * td);
            }
        }
        for (int e = tid; e < p.chord; e += nt) {
            int i = chord_v[e];
            float3 r = loadx(x, i) - f3(chord_anchor[3 * e], chord_anchor[3 * e + 1], chord_anchor[3 * e + 2]);
            float len = sqrtf(dot(r, r));
            float stretch = fmaxf(len - chord_rest[e], 0.0f);
            if (stretch > 0) add(f, i, (-chord_kv[e] * stretch / len) * r);
        }
        if (p.use_wall) {
            for (int i = tid; i < n; i += nt) {
                if (fixed[i]) continue;
                float3 r = loadx(x, i) - center;
                float3 radial = r - dot(r, axis) * axis;
                float rl = sqrtf(dot(radial, radial));
                float reach = p.wall_reach, profile_slope = 0.0f;
                if (p.n_prof > 0)
                    reach = wall_profile(prof_z, prof_r, p.n_prof, dot(r, axis), profile_slope) - p.wall_reach;
                float over = fmaxf(rl - reach, 0.0f);
                if (over > 0) {
                    float3 force = (-p.wall_k * nodal_area[i] * over / rl) * radial;
                    // -grad(0.5*k*A*(r-R(z))^2): the sloped wall also pushes axially.
                    if (profile_slope != 0.0f)
                        force = force + (p.wall_k * nodal_area[i] * over * profile_slope) * axis;
                    add(f, i, force);
                }
            }
        }
        // ---- contact penalty, both candidate sets
        for (int set = 0; set < 2; ++set) {
            int k = set == 0 ? p.k1 : p.k2;
            const int* cand = set == 0 ? c1 : c2;
            for (int e = tid; e < n * k; e += nt) {
                int target = cand[e];
                if (target < 0) continue;
                int vertex = e / k;
                Pair c = contact_pair(x, tri, vertex, target, vthick, tthick, p.contact_distance);
                if (!c.active) continue;
                float sgn = c.dist > 0 ? 1.0f : (c.dist < 0 ? -1.0f : 0.0f);
                float mag = p.contact_k * nodal_area[vertex] * c.gap * sgn;  // force = mag * ddist
                float3 nn = cross(c.b - c.a, c.c - c.a);
                float nl = fmaxf(sqrtf(dot(nn, nn)), 1e-30f);
                float3 p0 = loadx(x, vertex);
                float3 tau = (1.0f / nl) * ((p0 - c.a) - c.dist * c.n);
                float3 e1 = c.b - c.a, e2 = c.c - c.a;
                float3 gb = cross(e2, tau), gc = cross(tau, e1);
                add(f, vertex, mag * c.n);
                add(f, c.ib, mag * gb);
                add(f, c.ic, mag * gc);
                add(f, c.ia, mag * (-1.0f * c.n - gb - gc));
            }
        }
        __syncthreads();
        if (p.use_mc) {
            for (int i = tid; i < n; i += nt) {
                float3 Li = load(L, i), Ni = load(N, i);
                float nl = fmaxf(sqrtf(dot(Ni, Ni)), 1e-30f);
                float3 nh = (1.0f / nl) * Ni;
                float A = vertex_area[i];
                float lam = dot(Li, nh);
                float H = lam / A;
                float g = curvature_mask[i] ? rigidity[i] * fac * A * (H - curvature0[i]) : 0.0f;
                float3 lambda = (g / A) * nh;
                float3 mu = (g / (A * nl)) * (Li - lam * nh);
                L[3 * i] = lambda.x; L[3 * i + 1] = lambda.y; L[3 * i + 2] = lambda.z;
                N[3 * i] = mu.x; N[3 * i + 1] = mu.y; N[3 * i + 2] = mu.z;
            }
            __syncthreads();
            for (int e = tid; e < p.lap; e += nt) {
                int i = lap_i[e], j = lap_j[e];
                float3 g = lap_w[e] * load(L, i);
                add(f, j, -1.0f * g); add(f, i, g);
            }
            for (int e = tid; e < p.t; e += nt) {
                int i0 = tri[3 * e], i1 = tri[3 * e + 1], i2 = tri[3 * e + 2];
                float3 x0 = loadx(x, i0), e1 = loadx(x, i1) - x0, e2 = loadx(x, i2) - x0;
                float3 s = load(N, i0) + load(N, i1) + load(N, i2);
                float3 gb = cross(e2, s), gc = cross(s, e1);
                add(f, i1, -1.0f * gb); add(f, i2, -1.0f * gc); add(f, i0, gb + gc);
            }
            __syncthreads();
        }
        // ---- velocity update (semi-implicit Euler, mass-proportional damping)
        for (int i = tid; i < n; i += nt) {
            for (int a = 0; a < 3; ++a) {
                double acc = (double)f[3 * i + a] / mass[i];
                double vi = (v[3 * i + a] + p.dt * acc) / (1.0 + p.dt * p.damping);
                v[3 * i + a] = fixed[i] ? 0.0 : vi;
                f[3 * i + a] = 0.0f;
            }
        }
        __syncthreads();
        // ---- contact friction / normal damping: impulses from the same velocity field
        if (p.use_damp_contact) {
            for (int set = 0; set < 2; ++set) {
                int k = set == 0 ? p.k1 : p.k2;
                if (k == 0) continue;
                const int* cand = set == 0 ? c1 : c2;
                for (int e = tid; e < n * k; e += nt) {
                    int target = cand[e];
                    if (target < 0) continue;
                    int vertex = e / k;
                    Pair c = contact_pair(x, tri, vertex, target, vthick, tthick, p.contact_distance);
                    if (!c.active) continue;
                    double ma = mass[c.ia], mb = mass[c.ib], mc = mass[c.ic], mv = mass[vertex];
                    float3 va = f3((float)v[3 * c.ia], (float)v[3 * c.ia + 1], (float)v[3 * c.ia + 2]);
                    float3 vb2 = f3((float)v[3 * c.ib], (float)v[3 * c.ib + 1], (float)v[3 * c.ib + 2]);
                    float3 vc = f3((float)v[3 * c.ic], (float)v[3 * c.ic + 1], (float)v[3 * c.ic + 2]);
                    float3 vp = f3((float)v[3 * vertex], (float)v[3 * vertex + 1], (float)v[3 * vertex + 2]);
                    float3 sv = c.w.x * va + c.w.y * vb2 + c.w.z * vc;
                    float sm = (float)(1.0 / (c.w.x * c.w.x / ma + c.w.y * c.w.y / mb + c.w.z * c.w.z / mc));
                    float3 rel = sv - vp;
                    float3 nrm = dot(rel, c.n) * c.n;
                    float red = (float)mv * sm / ((float)mv + sm);
                    float3 imp = red * (p.theta_n * nrm + p.theta_t * (rel - nrm));
                    add(f, vertex, (float)(1.0 / mv) * imp);
                    add(f, c.ia, (float)(-c.w.x / ma) * imp);
                    add(f, c.ib, (float)(-c.w.y / mb) * imp);
                    add(f, c.ic, (float)(-c.w.z / mc) * imp);
                }
                __syncthreads();
                // Like LeafletShell.contact_damping: supports reset after the last set.
                bool last = set == 1 || p.k2 == 0;
                for (int i = tid; i < 3 * n; i += nt) {
                    double vi = v[i] + (double)f[i];
                    v[i] = (last && fixed[i / 3]) ? 0.0 : vi;
                    f[i] = 0.0f;
                }
                __syncthreads();
            }
        }
        // ---- edge viscosity: relax toward the neighbour mean (FP64 velocities)
        if (p.edge_visc > 0) {
            double* sum = (double*)L;  // 3n doubles fit in L and N (two float 3n buffers)
            for (int i = tid; i < 3 * n; i += nt) sum[i] = 0.0;
            __syncthreads();
            for (int e = tid; e < p.edge2; e += nt) {
                int i = edge_i[e], j = edge_j[e];
                atomicAdd(sum + 3 * i, v[3 * j]); atomicAdd(sum + 3 * i + 1, v[3 * j + 1]);
                atomicAdd(sum + 3 * i + 2, v[3 * j + 2]);
            }
            __syncthreads();
            for (int i = tid; i < 3 * n; i += nt) {
                double mean = sum[i] / degree[i / 3];
                double vi = v[i] + p.dt * p.edge_visc * (mean - v[i]);
                v[i] = fixed[i / 3] ? 0.0 : vi;
            }
            __syncthreads();
        }
        for (int i = tid; i < 3 * n; i += nt) x[i] += p.dt * v[i];
        __syncthreads();
    }
    for (int i = tid; i < 3 * n; i += nt) { xb[i] = x[i]; vb[i] = v[i]; }
}
