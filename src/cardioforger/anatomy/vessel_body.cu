// Signed lumen distance of a vessel body under a skeleton-driven deformation.
//
// A query point y of the deformed state is mapped back to the reference state by a Gaussian blend
// of the inverse node maps of the nearest deformed centreline nodes (weights exp(-(d_k^2 - d_0^2)
// / h^2), d_0 the nearest node distance, so they are 1 for the nearest node and depend only on how
// much farther the others are). Node k maps the reference point x to y_k + M_k (x - x_k) with M_k
// its linear part; its inverse gives x_k + M_k^-1 (y - y_k), and the cross-section scale s_k
// divides the part perpendicular to the reference tangent. The candidate is stored as the offset
// (x_k - y_k) + (delta - (y - y_k)) from y, so an unmoved node maps a point to itself exactly. The body distance is sampled
// trilinearly (float16 grid, edges replicate) at the blended point and multiplied by the blended
// scale. Nodes are listed per cell of a uniform grid whose cell is at least the cut radius.
#include <cuda_fp16.h>

extern "C" __global__ void body_distance(
    const float* __restrict__ pts, const int count,
    const float* __restrict__ node_y, const float* __restrict__ node_shift,
    const float* __restrict__ node_minv, const float* __restrict__ node_tan,
    const float* __restrict__ node_scale, const float* __restrict__ node_wall,
    const int* __restrict__ cell_start, const int* __restrict__ entries,
    const float ox, const float oy, const float oz, const float inv_cell,
    const int nx, const int ny, const int nz,
    const float cut2, const float inv_h2, const float spread2,
    const __half* __restrict__ sdf, const int sx, const int sy, const int sz,
    const float gx, const float gy, const float gz, const float inv_spacing, const float band,
    float* __restrict__ out_d, float* __restrict__ out_wall, int* __restrict__ out_node,
    float* __restrict__ out_xref
) {
    const int index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= count) {
        return;
    }
    const float px = pts[3 * index], py = pts[3 * index + 1], pz = pts[3 * index + 2];
    out_d[index] = band;
    out_wall[index] = 0.0f;
    out_node[index] = -1;
    if (out_xref) {
        out_xref[3 * index] = px;
        out_xref[3 * index + 1] = py;
        out_xref[3 * index + 2] = pz;
    }
    const int cx = (int)floorf((px - ox) * inv_cell);
    const int cy = (int)floorf((py - oy) * inv_cell);
    const int cz = (int)floorf((pz - oz) * inv_cell);
    int best = -1;
    float best2 = 3.0e38f;
    for (int pass = 0; pass < 2; ++pass) {
        float wsum = 0, ssum = 0, wallsum = 0, xsum = 0, ysum = 0, zsum = 0;
        for (int ddx = -1; ddx <= 1; ++ddx) {
            const int ix = cx + ddx;
            if (ix < 0 || ix >= nx) continue;
            for (int ddy = -1; ddy <= 1; ++ddy) {
                const int iy = cy + ddy;
                if (iy < 0 || iy >= ny) continue;
                for (int ddz = -1; ddz <= 1; ++ddz) {
                    const int iz = cz + ddz;
                    if (iz < 0 || iz >= nz) continue;
                    const long long cell = ((long long)ix * ny + iy) * nz + iz;
                    for (int e = cell_start[cell]; e < cell_start[cell + 1]; ++e) {
                        const int k = entries[e];
                        const float rx = px - node_y[3 * k];
                        const float ry = py - node_y[3 * k + 1];
                        const float rz = pz - node_y[3 * k + 2];
                        const float d2 = rx * rx + ry * ry + rz * rz;
                        if (pass == 0) {
                            if (d2 < best2) {
                                best2 = d2;
                                best = k;
                            }
                            continue;
                        }
                        if (d2 - best2 > spread2) continue;
                        const float w = __expf(-(d2 - best2) * inv_h2);
                        const float* m = node_minv + 9 * k;
                        float dx = m[0] * rx + m[1] * ry + m[2] * rz;
                        float dy = m[3] * rx + m[4] * ry + m[5] * rz;
                        float dz = m[6] * rx + m[7] * ry + m[8] * rz;
                        const float s = node_scale[k];
                        if (s != 1.0f) {
                            const float tx = node_tan[3 * k], ty = node_tan[3 * k + 1],
                                        tz = node_tan[3 * k + 2];
                            const float ax = dx * tx + dy * ty + dz * tz;
                            const float is = 1.0f / s;
                            dx = ax * tx + (dx - ax * tx) * is;
                            dy = ax * ty + (dy - ax * ty) * is;
                            dz = ax * tz + (dz - ax * tz) * is;
                        }
                        wsum += w;
                        ssum += w * s;
                        wallsum += w * node_wall[k];
                        xsum += w * (node_shift[3 * k] + (dx - rx));
                        ysum += w * (node_shift[3 * k + 1] + (dy - ry));
                        zsum += w * (node_shift[3 * k + 2] + (dz - rz));
                    }
                }
            }
        }
        if (pass == 0) {
            if (best < 0 || best2 > cut2) return;
            continue;
        }
        const float inv = 1.0f / wsum;
        const float xr = px + xsum * inv, yr = py + ysum * inv, zr = pz + zsum * inv;
        const float scale = ssum * inv;
        if (out_xref) {
            out_xref[3 * index] = xr;
            out_xref[3 * index + 1] = yr;
            out_xref[3 * index + 2] = zr;
        }
        // trilinear sample, edges replicate
        float ux = fminf(fmaxf((xr - gx) * inv_spacing, 0.0f), (float)(sx - 1));
        float uy = fminf(fmaxf((yr - gy) * inv_spacing, 0.0f), (float)(sy - 1));
        float uz = fminf(fmaxf((zr - gz) * inv_spacing, 0.0f), (float)(sz - 1));
        const int i0 = min((int)floorf(ux), sx - 2);
        const int j0 = min((int)floorf(uy), sy - 2);
        const int k0 = min((int)floorf(uz), sz - 2);
        const float fx = ux - i0, fy = uy - j0, fz = uz - k0;
        float value = 0.0f;
        for (int c = 0; c < 8; ++c) {
            const int a = c & 1, b = (c >> 1) & 1, g = (c >> 2) & 1;
            const float w = (a ? fx : 1.0f - fx) * (b ? fy : 1.0f - fy) * (g ? fz : 1.0f - fz);
            value += w * __half2float(sdf[((long long)(i0 + a) * sy + (j0 + b)) * sz + (k0 + g)]);
        }
        out_d[index] = value >= 0.999f * band ? band : fminf(scale * value, band);
        out_wall[index] = wallsum * inv;
        out_node[index] = best;
    }
}
