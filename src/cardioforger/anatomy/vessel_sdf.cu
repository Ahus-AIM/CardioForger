// Signed distance of vessel systems through a uniform-grid segment index.
// Segments are sorted by (system, vessel, rank); every cell lists its segments in that order, so a
// run of entries of one vessel is reduced by a hard minimum and the vessels of one system are
// merged by a polynomial smooth minimum with the blend length beta * min(local radii).
extern "C" __global__ void vessel_sdf(
    const float* __restrict__ pts, const int count,
    const float4* __restrict__ seg_a, const float4* __restrict__ seg_b,
    const float2* __restrict__ seg_wall, const int4* __restrict__ seg_meta,
    const int* __restrict__ cell_start, const int* __restrict__ entries,
    const float ox, const float oy, const float oz, const float inv_cell,
    const int nx, const int ny, const int nz,
    const float reach, const float beta, const int systems,
    float* __restrict__ out_d, float* __restrict__ out_w, int* __restrict__ out_seg
) {
    const int index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= count) {
        return;
    }
    const long long base = (long long)index * systems;
    for (int s = 0; s < systems; ++s) {
        out_d[base + s] = reach;
        out_w[base + s] = 0.0f;
        out_seg[base + s] = -1;
    }
    const float px = pts[3 * index] - ox;
    const float py = pts[3 * index + 1] - oy;
    const float pz = pts[3 * index + 2] - oz;
    const int ix = (int)floorf(px * inv_cell);
    const int iy = (int)floorf(py * inv_cell);
    const int iz = (int)floorf(pz * inv_cell);
    if (!(px >= 0.0f && py >= 0.0f && pz >= 0.0f) || ix >= nx || iy >= ny || iz >= nz) {
        return;
    }
    const long long cell = ((long long)ix * ny + iy) * nz + iz;
    const int first = cell_start[cell];
    const int last = cell_start[cell + 1];
    int system = -1, vessel = -1;
    bool have_run = false, have_acc = false;
    float run_d = 0, run_w = 0, run_r = 0, acc_d = 0, acc_w = 0, acc_r = 0;
    int run_s = -1, acc_s = -1;
    for (int e = first; e <= last; ++e) {
        float d = 0, w = 0, r = 0;
        int node = -1, e_system = -2, e_vessel = -2;
        if (e < last) {
            const int k = entries[e];
            const float4 a = seg_a[k];
            const float4 b = seg_b[k];
            const float2 wl = seg_wall[k];
            const int4 meta = seg_meta[k];
            const float abx = b.x - a.x, aby = b.y - a.y, abz = b.z - a.z;
            const float len2 = abx * abx + aby * aby + abz * abz;
            float t = 0.0f;
            if (len2 > 1e-10f) {
                t = ((px - a.x) * abx + (py - a.y) * aby + (pz - a.z) * abz) / len2;
                t = fminf(fmaxf(t, 0.0f), 1.0f);
            }
            const float dx = px - (a.x + t * abx);
            const float dy = py - (a.y + t * aby);
            const float dz = pz - (a.z + t * abz);
            r = a.w + t * (b.w - a.w);
            d = sqrtf(dx * dx + dy * dy + dz * dz) - r;
            w = wl.x + t * (wl.y - wl.x);
            e_system = meta.x;
            e_vessel = meta.y;
            node = meta.z;
        }
        if (e_system != system || e_vessel != vessel) {
            if (have_run) {
                if (!have_acc) {
                    acc_d = run_d; acc_w = run_w; acc_r = run_r; acc_s = run_s;
                    have_acc = true;
                } else {
                    const float kb = beta * fminf(acc_r, run_r);
                    const float h = kb > 1e-6f
                        ? fminf(fmaxf(0.5f + 0.5f * (run_d - acc_d) / kb, 0.0f), 1.0f)
                        : (acc_d <= run_d ? 1.0f : 0.0f);
                    const int pick = acc_d <= run_d ? acc_s : run_s;
                    acc_d = run_d * (1.0f - h) + acc_d * h - kb * h * (1.0f - h);
                    acc_w = run_w * (1.0f - h) + acc_w * h;
                    acc_r = run_r * (1.0f - h) + acc_r * h;
                    acc_s = pick;
                }
            }
            if (e_system != system && have_acc) {
                out_d[base + system] = fminf(acc_d, reach);
                out_w[base + system] = acc_w;
                out_seg[base + system] = acc_s;
                have_acc = false;
            }
            if (e < last) {
                system = e_system; vessel = e_vessel;
                run_d = d; run_w = w; run_r = r; run_s = node;
                have_run = true;
            }
        } else if (d < run_d) {
            run_d = d; run_w = w; run_r = r; run_s = node;
        }
    }
}
