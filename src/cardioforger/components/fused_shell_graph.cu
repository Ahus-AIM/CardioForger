// Multi-kernel explicit substep of leaflet_shell.LeafletShell (fixed supports only).
//
// Nine (or fewer) grid-wide kernels per substep, captured as one CUDA graph for a
// block of substeps: every phase spreads over all SMs. Same closed-form gradients
// and update order as fused_shell.cu (FP32 forces, FP64 state).
#include <cuda_runtime.h>

struct P {
    int n, t, lap, hinge, chord, edge2, k1, k2, steps, use_mc, use_hinge, use_wall, use_damp_contact, n_prof;
    float c0, c1, c2, qcap, ec, d1, d2, contact_k, contact_distance, wall_reach, wall_k, chord_k;
    float theta_t, theta_n, axis_x, axis_y, axis_z, center_x, center_y, center_z, lock_q, lock_k;
    double dt, damping, edge_visc;
};

__device__ __forceinline__ void load_params(P& p, const int* ip, const float* fp, const double* dp) {
    int* pi = &p.n;
    for (int k = 0; k < 14; ++k) pi[k] = ip[k];
    float* pf = &p.c0;
    for (int k = 0; k < 22; ++k) pf[k] = fp[k];
    p.dt = dp[0]; p.damping = dp[1]; p.edge_visc = dp[2];
}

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

// Closest-point parameters (s, t) in [0, 1] of segments p0p1 and q0q1 (Ericson),
// as leaflet_shell._segment_closest.
__device__ __forceinline__ void segment_closest(float3 p0, float3 p1, float3 q0, float3 q1,
                                                float& s, float& t) {
    float3 d1 = p1 - p0, d2 = q1 - q0, r = p0 - q0;
    float a = fmaxf(dot(d1, d1), 1e-30f), e = fmaxf(dot(d2, d2), 1e-30f);
    float b = dot(d1, d2), c = dot(d1, r), f = dot(d2, r);
    float denom = a * e - b * b;
    s = denom > 1e-12f * a * e ? fminf(fmaxf((b * f - c * e) / denom, 0.0f), 1.0f) : 0.0f;
    t = (b * s + f) / e;
    if (t < 0.0f) s = fminf(fmaxf(-c / a, 0.0f), 1.0f);
    else if (t > 1.0f) s = fminf(fmaxf((b - c) / a, 0.0f), 1.0f);
    t = fminf(fmaxf(t, 0.0f), 1.0f);
}

#define GRID_LOOP(i, count) \
    for (long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x; i < (long long)(count); \
         i += (long long)gridDim.x * blockDim.x)

// Phase 1: zero forces; vertex-owned cotangent Laplacian / normal -> lambda, mu.
extern "C" __global__ void k_vertex(const int* ip, const float* fp, const double* dp, int batch,
    const double* x, float* f, float* lam, float* mu, const float* factor,
    const int* lap_ptr, const int* lap_col, const float* lap_wc, const int* vf_ptr,
    const int* vf_tri, const int* tri, const float* vertex_area, const float* curvature0,
    const unsigned char* curvature_mask, const float* rigidity) {
    P p; load_params(p, ip, fp, dp);
    const int n = p.n;
    GRID_LOOP(k, (long long)batch * n) {
        int b = (int)(k / n), i = (int)(k % n);
        float* fb = f + (size_t)b * 3 * n;
        fb[3 * i] = 0; fb[3 * i + 1] = 0; fb[3 * i + 2] = 0;
        if (!p.use_mc) continue;
        const double* xb = x + (size_t)b * 3 * n;
        float3 xi = loadx(xb, i), L = f3(0, 0, 0), N = f3(0, 0, 0);
        for (int e = lap_ptr[i]; e < lap_ptr[i + 1]; ++e) L = L + lap_wc[e] * (loadx(xb, lap_col[e]) - xi);
        for (int e = vf_ptr[i]; e < vf_ptr[i + 1]; ++e) {
            int t = vf_tri[e];
            float3 x0 = loadx(xb, tri[3 * t]);
            N = N + cross(loadx(xb, tri[3 * t + 1]) - x0, loadx(xb, tri[3 * t + 2]) - x0);
        }
        float nl = fmaxf(sqrtf(dot(N, N)), 1e-30f);
        float3 nh = (1.0f / nl) * N;
        float A = vertex_area[i];
        float proj = dot(L, nh);
        float H = proj / A;
        float g = curvature_mask[i] ? rigidity[i] * factor[b] * A * (H - curvature0[i]) : 0.0f;
        float3 l = (g / A) * nh, m = (g / (A * nl)) * (L - proj * nh);
        float* lb = lam + (size_t)b * 3 * n; float* mb = mu + (size_t)b * 3 * n;
        lb[3 * i] = l.x; lb[3 * i + 1] = l.y; lb[3 * i + 2] = l.z;
        mb[3 * i] = m.x; mb[3 * i + 1] = m.y; mb[3 * i + 2] = m.z;
    }
}

// Phase 2: every force term, flattened over one index space per batch case.
extern "C" __global__ void k_forces(const int* ip, const float* fp, const double* dp, int batch,
    const double* x, float* f, const float* lam, const float* mu, const double* pressure,
    const float* factor, const int* tri, const float* dm_inv, const float* volume,
    const int* lap_i, const int* lap_j, const float* lap_w, const int* hinge,
    const float* hinge_weight, const float* hinge_angle0, const unsigned char* fixed,
    const float* nodal_area, const float* vthick, const float* tthick, const int* cand1,
    const int* cand2, const int* chord_v, const float* chord_anchor, const float* chord_rest,
    const float* chord_kv, const float* prof_z, const float* prof_r, int ne, int ke, int nsets,
    const int* edges, const int* ecand, const float* earea, const float* ethick, int npairs,
    const int* chord_pairs, const float* chord_reach) {
    P p; load_params(p, ip, fp, dp);
    const int n = p.n;
    const long long o_lap = p.t, o_hinge = o_lap + (p.use_mc ? p.lap : 0);
    const long long o_chord = o_hinge + (p.use_hinge ? p.hinge : 0);
    const long long o_wall = o_chord + p.chord, o_c1 = o_wall + (p.use_wall ? n : 0);
    const long long o_c2 = o_c1 + (long long)n * p.k1, o_e = o_c2 + (long long)n * p.k2;
    const long long o_cc = o_e + (long long)nsets * ne * ke, total = o_cc + npairs;
    GRID_LOOP(k, (long long)batch * total) {
        int b = (int)(k / total);
        long long e = k % total;
        const double* xb = x + (size_t)b * 3 * n;
        float* fb = f + (size_t)b * 3 * n;
        const float fac = factor[b];
        if (e < o_lap) {
            int i0 = tri[3 * e], i1 = tri[3 * e + 1], i2 = tri[3 * e + 2];
            float3 x0 = loadx(xb, i0), x1 = loadx(xb, i1), x2 = loadx(xb, i2);
            float3 e1 = x1 - x0, e2 = x2 - x0;
            float3 face = cross(e1, e2);
            float3 pload = ((float)pressure[b] * 0.5f / 3.0f) * face;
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
            float S00 = scale * (1.0f - C11 * inv), S11 = scale * (1.0f - C00 * inv), S01 = scale * (C01 * inv);
            float3 P0 = 2.0f * (S00 * F0 + S01 * F1), P1 = 2.0f * (S01 * F0 + S11 * F1);
            float3 G0 = D[0] * P0 + D[1] * P1, G1 = D[2] * P0 + D[3] * P1;
            float3 g0 = pload + G0 + G1, g1 = pload - G0, g2 = pload - G1;
            if (p.use_mc) {
                const float* mb = mu + (size_t)b * 3 * n;
                float3 s = load(mb, i0) + load(mb, i1) + load(mb, i2);
                float3 gb = cross(e2, s), gc = cross(s, e1);
                g1 = g1 - gb; g2 = g2 - gc; g0 = g0 + gb + gc;
            }
            add(fb, i0, g0); add(fb, i1, g1); add(fb, i2, g2);
        } else if (e < o_hinge) {
            long long j = e - o_lap;
            int i = lap_i[j], jj = lap_j[j];
            float3 g = lap_w[j] * load(lam + (size_t)b * 3 * n, i);
            add(fb, jj, -1.0f * g); add(fb, i, g);
        } else if (e < o_chord) {
            long long h = e - o_hinge;
            int ia = hinge[4 * h], ib = hinge[4 * h + 1], ic = hinge[4 * h + 2], id = hinge[4 * h + 3];
            float3 a = loadx(xb, ia), bb = loadx(xb, ib), c = loadx(xb, ic), d = loadx(xb, id);
            float3 ed = bb - a;
            float3 n1 = cross(ed, c - a), n2 = cross(d - a, ed);
            float el = sqrtf(dot(ed, ed));
            float3 eh = (1.0f / fmaxf(el, 1e-30f)) * ed;
            float theta = atan2f(dot(cross(n1, n2), eh), dot(n1, n2));
            float delta = theta - hinge_angle0[h];
            float wrapped = atan2f(sinf(delta), cosf(delta));
            float g = 2.0f * hinge_weight[h] * fac * wrapped;
            float n1s = fmaxf(dot(n1, n1), 1e-36f), n2s = fmaxf(dot(n2, n2), 1e-36f);
            float3 tc = (-el / n1s) * n1, td = (-el / n2s) * n2;
            float e2l = fmaxf(el * el, 1e-36f);
            float ac = dot(c - a, ed) / e2l, ad = dot(d - a, ed) / e2l;
            float3 ta = -1.0f * ((1.0f - ac) * tc + (1.0f - ad) * td);
            float3 tb = -1.0f * (ac * tc + ad * td);
            add(fb, ia, -g * ta); add(fb, ib, -g * tb); add(fb, ic, -g * tc); add(fb, id, -g * td);
        } else if (e < o_wall) {
            long long c = e - o_chord;
            int i = chord_v[c];
            float3 r = loadx(xb, i) - f3(chord_anchor[3 * c], chord_anchor[3 * c + 1], chord_anchor[3 * c + 2]);
            float len = sqrtf(dot(r, r));
            float stretch = fmaxf(len - chord_rest[c], 0.0f);
            if (stretch > 0) add(fb, i, (-chord_kv[c] * stretch / len) * r);
        } else if (e < o_c1) {
            int i = (int)(e - o_wall);
            if (fixed[i]) continue;
            float3 axis = f3(p.axis_x, p.axis_y, p.axis_z), center = f3(p.center_x, p.center_y, p.center_z);
            float3 r = loadx(xb, i) - center;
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
                add(fb, i, force);
            }
        } else if (e >= o_cc) {
            // Chord-leaflet contact: chord segment (vertex -> fixed anchor) vs edge.
            long long j = e - o_cc;
            int c = chord_pairs[2 * j], ed = chord_pairs[2 * j + 1];
            int v = chord_v[c], j0 = edges[2 * ed], j1 = edges[2 * ed + 1];
            float3 p0 = loadx(xb, v);
            float3 p1 = f3(chord_anchor[3 * c], chord_anchor[3 * c + 1], chord_anchor[3 * c + 2]);
            float3 q0 = loadx(xb, j0), q1 = loadx(xb, j1);
            float sp, tq;
            segment_closest(p0, p1, q0, q1, sp, tq);
            float3 d = (p0 + sp * (p1 - p0)) - (q0 + tq * (q1 - q0));
            float dist = sqrtf(dot(d, d) + 1e-30f);
            float gap = chord_reach[j] - dist;
            if (gap <= 0) continue;
            float3 force = (2.0f * p.contact_k * earea[ed] * gap / dist) * d;
            add(fb, v, (1.0f - sp) * force);
            add(fb, j0, -(1.0f - tq) * force); add(fb, j1, -tq * force);
        } else if (e >= o_e) {
            // Opposing-leaflet edge-edge contact (closest points of two segments).
            // ecand layout (set, case, edge, k): one candidate block per contact set.
            long long j = e - o_e, per = (long long)ne * ke;
            int set = (int)(j / per);
            long long r = j % per;
            int target = ecand[((size_t)set * batch + b) * per + r];
            if (target < 0) continue;
            int own = (int)(r / ke);
            int i0 = edges[2 * own], i1 = edges[2 * own + 1];
            int j0 = edges[2 * target], j1 = edges[2 * target + 1];
            float3 p0 = loadx(xb, i0), p1 = loadx(xb, i1), q0 = loadx(xb, j0), q1 = loadx(xb, j1);
            float sp, tq;
            segment_closest(p0, p1, q0, q1, sp, tq);
            float3 d = (p0 + sp * (p1 - p0)) - (q0 + tq * (q1 - q0));
            float dist = sqrtf(dot(d, d) + 1e-30f);
            float reach = p.contact_distance > 0 ? p.contact_distance : 0.5f * (ethick[own] + ethick[target]);
            float gap = reach - dist;
            if (gap <= 0) continue;
            float3 force = (p.contact_k * earea[own] * gap / dist) * d;
            add(fb, i0, (1.0f - sp) * force); add(fb, i1, sp * force);
            add(fb, j0, -(1.0f - tq) * force); add(fb, j1, -tq * force);
        } else {
            bool first = e < o_c2;
            long long j = first ? e - o_c1 : e - o_c2;
            int kk = first ? p.k1 : p.k2;
            const int* cand = first ? cand1 + (size_t)b * n * p.k1 : cand2 + (size_t)b * n * p.k2;
            int target = cand[j];
            if (target < 0) continue;
            int vertex = (int)(j / kk);
            Pair c = contact_pair(xb, tri, vertex, target, vthick, tthick, p.contact_distance);
            if (!c.active) continue;
            float sgn = c.dist > 0 ? 1.0f : (c.dist < 0 ? -1.0f : 0.0f);
            float mag = p.contact_k * nodal_area[vertex] * c.gap * sgn;
            float3 nn = cross(c.b - c.a, c.c - c.a);
            float nl = fmaxf(sqrtf(dot(nn, nn)), 1e-30f);
            float3 p0 = loadx(xb, vertex);
            float3 tau = (1.0f / nl) * ((p0 - c.a) - c.dist * c.n);
            float3 e1 = c.b - c.a, e2 = c.c - c.a;
            float3 gb = cross(e2, tau), gc = cross(tau, e1);
            add(fb, vertex, mag * c.n);
            add(fb, c.ib, mag * gb);
            add(fb, c.ic, mag * gc);
            add(fb, c.ia, mag * (-1.0f * c.n - gb - gc));
        }
    }
}

// Phase 3: semi-implicit Euler velocity with mass-proportional damping.
extern "C" __global__ void k_velocity(const int* ip, const float* fp, const double* dp, int batch,
    double* v, const float* f, float* dv, const double* mass, const unsigned char* fixed) {
    P p; load_params(p, ip, fp, dp);
    GRID_LOOP(k, (long long)batch * 3 * p.n) {
        int i = (int)((k % (3 * p.n)) / 3);
        double vi = (v[k] + p.dt * ((double)f[k] / mass[i])) / (1.0 + p.dt * p.damping);
        v[k] = fixed[i] ? 0.0 : vi;
        dv[k] = 0.0f;
    }
}

// Phase 4: contact friction/normal damping impulses of one candidate set.
extern "C" __global__ void k_damp(const int* ip, const float* fp, const double* dp, int batch,
    int set, const double* x, const double* v, float* dv, const double* mass, const int* tri,
    const float* vthick, const float* tthick, const int* cand1, const int* cand2) {
    P p; load_params(p, ip, fp, dp);
    const int n = p.n, kk = set == 0 ? p.k1 : p.k2;
    GRID_LOOP(k, (long long)batch * n * kk) {
        int b = (int)(k / ((long long)n * kk));
        long long j = k % ((long long)n * kk);
        const int* cand = set == 0 ? cand1 + (size_t)b * n * p.k1 : cand2 + (size_t)b * n * p.k2;
        int target = cand[j];
        if (target < 0) continue;
        int vertex = (int)(j / kk);
        const double* xb = x + (size_t)b * 3 * n;
        const double* vb = v + (size_t)b * 3 * n;
        float* db = dv + (size_t)b * 3 * n;
        Pair c = contact_pair(xb, tri, vertex, target, vthick, tthick, p.contact_distance);
        if (!c.active) continue;
        double ma = mass[c.ia], mb = mass[c.ib], mc = mass[c.ic], mv = mass[vertex];
        float3 va = loadx(vb, c.ia), vbb = loadx(vb, c.ib), vc = loadx(vb, c.ic), vp = loadx(vb, vertex);
        float3 sv = c.w.x * va + c.w.y * vbb + c.w.z * vc;
        float sm = (float)(1.0 / (c.w.x * c.w.x / ma + c.w.y * c.w.y / mb + c.w.z * c.w.z / mc));
        float3 rel = sv - vp;
        float3 nrm = dot(rel, c.n) * c.n;
        float red = (float)mv * sm / ((float)mv + sm);
        float3 imp = red * (p.theta_n * nrm + p.theta_t * (rel - nrm));
        add(db, vertex, (float)(1.0 / mv) * imp);
        add(db, c.ia, (float)(-c.w.x / ma) * imp);
        add(db, c.ib, (float)(-c.w.y / mb) * imp);
        add(db, c.ic, (float)(-c.w.z / mc) * imp);
    }
}

extern "C" __global__ void k_damp_apply(const int* ip, const float* fp, const double* dp, int batch,
    int last, double* v, float* dv, const unsigned char* fixed) {
    P p; load_params(p, ip, fp, dp);
    GRID_LOOP(k, (long long)batch * 3 * p.n) {
        int i = (int)((k % (3 * p.n)) / 3);
        double vi = v[k] + (double)dv[k];
        v[k] = (last && fixed[i]) ? 0.0 : vi;
        dv[k] = 0.0f;
    }
}

// Phase 5: edge viscosity toward the neighbour mean (vertex-owned gather into
// the output buffer), then the position update.
extern "C" __global__ void k_visc_position(const int* ip, const float* fp, const double* dp,
    int batch, double* x, const double* v_in, double* v_out, const int* nb_ptr, const int* nb_col,
    const double* degree, const unsigned char* fixed) {
    P p; load_params(p, ip, fp, dp);
    const int n = p.n;
    GRID_LOOP(k, (long long)batch * n) {
        int b = (int)(k / n), i = (int)(k % n);
        const double* vb = v_in + (size_t)b * 3 * n;
        double* ob = v_out + (size_t)b * 3 * n;
        double* xb = x + (size_t)b * 3 * n;
        for (int a = 0; a < 3; ++a) {
            double vi = vb[3 * i + a];
            if (p.edge_visc > 0) {
                double sum = 0.0;
                for (int e = nb_ptr[i]; e < nb_ptr[i + 1]; ++e) sum += vb[3 * nb_col[e] + a];
                vi = vi + p.dt * p.edge_visc * (sum / degree[i] - vi);
                if (fixed[i]) vi = 0.0;
            }
            ob[3 * i + a] = vi;
            xb[3 * i + a] += p.dt * vi;
        }
    }
}

// Contact broad phase: for every (case, vertex) the k nearest allowed triangles by
// centroid distance (same set as torch topk over the masked cdist), candidates
// farther than `cutoff` (cannot be within contact reach during one replay block)
// are written as -1. One thread per (case, vertex); insertion list in registers.
#define MAX_K 64
extern "C" __global__ void k_candidates(const int* ip, int batch, int k, float cutoff,
    const double* x, const int* tri, const unsigned char* mask, int* out) {
    const int n = ip[0], t = ip[1];
    GRID_LOOP(q, (long long)batch * n) {
        int b = (int)(q / n), i = (int)(q % n);
        const double* xb = x + (size_t)b * 3 * n;
        float3 p = loadx(xb, i);
        float best_d[MAX_K];
        int best_i[MAX_K];
        for (int s = 0; s < k; ++s) { best_d[s] = 3.4e38f; best_i[s] = -1; }
        const unsigned char* row = mask + (size_t)i * t;
        for (int e = 0; e < t; ++e) {
            if (!row[e]) continue;
            float3 c = (1.0f / 3.0f) * (loadx(xb, tri[3 * e]) + loadx(xb, tri[3 * e + 1]) + loadx(xb, tri[3 * e + 2]));
            float3 d = c - p;
            float dist = dot(d, d);
            if (dist >= best_d[k - 1]) continue;
            int s = k - 1;
            while (s > 0 && best_d[s - 1] > dist) { best_d[s] = best_d[s - 1]; best_i[s] = best_i[s - 1]; --s; }
            best_d[s] = dist; best_i[s] = e;
        }
        int* o = out + ((size_t)b * n + i) * k;
        float c2 = cutoff * cutoff;
        for (int s = 0; s < k; ++s) o[s] = (best_i[s] >= 0 && best_d[s] <= c2) ? best_i[s] : -1;
    }
}

extern "C" __global__ void k_centroids(const int* ip, int batch, const double* x, const int* tri,
                                       float* centroid) {
    const int n = ip[0], t = ip[1];
    GRID_LOOP(q, (long long)batch * t) {
        int b = (int)(q / t), e = (int)(q % t);
        const double* xb = x + (size_t)b * 3 * n;
        float3 c = (1.0f / 3.0f) * (loadx(xb, tri[3 * e]) + loadx(xb, tri[3 * e + 1]) + loadx(xb, tri[3 * e + 2]));
        float* o = centroid + 3 * q;
        o[0] = c.x; o[1] = c.y; o[2] = c.z;
    }
}

// Block-per-vertex broad phase (128 threads): coalesced scan of the mask row and
// centroids into per-thread sorted lists, then k rounds of block-wide argmin.
// Ties are broken by the lower triangle index.
#define BP_THREADS 128
#define BP_MAX_K 32
extern "C" __global__ void __launch_bounds__(BP_THREADS) k_candidates_block(const int* ip,
    int batch, int k, float cutoff, const double* x, const float* centroid,
    const unsigned char* mask, int* out) {
    const int n = ip[0], t = ip[1];
    __shared__ float sd[BP_THREADS / 32];
    __shared__ int si[BP_THREADS / 32];
    __shared__ int sw[BP_THREADS / 32];
    for (long long q = blockIdx.x; q < (long long)batch * n; q += gridDim.x) {
        int b = (int)(q / n), i = (int)(q % n);
        float3 p = loadx(x + (size_t)b * 3 * n, i);
        float ld[BP_MAX_K];
        int li[BP_MAX_K];
        for (int s = 0; s < k; ++s) { ld[s] = 3.4e38f; li[s] = 0x7fffffff; }
        const unsigned char* row = mask + (size_t)i * t;
        const float* cb = centroid + (size_t)b * 3 * t;
        for (int e = threadIdx.x; e < t; e += BP_THREADS) {
            if (!row[e]) continue;
            float dx = cb[3 * e] - p.x, dy = cb[3 * e + 1] - p.y, dz = cb[3 * e + 2] - p.z;
            float d = dx * dx + dy * dy + dz * dz;
            if (d >= ld[k - 1]) continue;
            int s = k - 1;
            while (s > 0 && ld[s - 1] > d) { ld[s] = ld[s - 1]; li[s] = li[s - 1]; --s; }
            ld[s] = d; li[s] = e;
        }
        int head = 0;
        int* o = out + ((size_t)b * n + i) * k;
        const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
        for (int round = 0; round < k; ++round) {
            float d = head < k ? ld[head] : 3.4e38f;
            int e = head < k ? li[head] : 0x7fffffff;
            int who = threadIdx.x;
            for (int off = 16; off > 0; off >>= 1) {
                float od = __shfl_down_sync(0xffffffff, d, off);
                int oe = __shfl_down_sync(0xffffffff, e, off);
                int ow = __shfl_down_sync(0xffffffff, who, off);
                if (od < d || (od == d && oe < e)) { d = od; e = oe; who = ow; }
            }
            if (lane == 0) { sd[warp] = d; si[warp] = e; sw[warp] = who; }
            __syncthreads();
            if (threadIdx.x == 0) {
                for (int w = 1; w < BP_THREADS / 32; ++w)
                    if (sd[w] < sd[0] || (sd[w] == sd[0] && si[w] < si[0])) { sd[0] = sd[w]; si[0] = si[w]; sw[0] = sw[w]; }
                o[round] = (sd[0] < 3.4e38f && sd[0] <= cutoff * cutoff) ? si[0] : -1;
            }
            __syncthreads();
            if (threadIdx.x == sw[0] && head < k) ++head;
            __syncthreads();
        }
    }
}

// Edge midpoints for the edge-edge broad phase (k_candidates_block over midpoints):
// double copy as the "vertex" positions and float copy as the "centroids".
extern "C" __global__ void k_edge_mid(int n, int ne, int batch, const double* x,
    const int* edges, double* mid_d, float* mid_f) {
    GRID_LOOP(q, (long long)batch * ne) {
        int b = (int)(q / ne), i = (int)(q % ne);
        const double* xb = x + (size_t)b * 3 * n;
        int a = edges[2 * i], c = edges[2 * i + 1];
        for (int d = 0; d < 3; ++d) {
            double m = 0.5 * (xb[3 * a + d] + xb[3 * c + d]);
            mid_d[3 * q + d] = m;
            mid_f[3 * q + d] = (float)m;
        }
    }
}
