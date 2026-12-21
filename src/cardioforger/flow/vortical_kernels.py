"""Fused CUDA kernels for the immersed-boundary operator (float32 solver).

Each kernel replaces a chain of memory-bound torch elementwise passes. The
reference torch arithmetic stays available through ``fused_kernels=False``.
"""

import contextlib

import numpy as np
import torch

_SOURCE = r"""
extern "C" __global__ void project_only(
    float2* __restrict__ transformed, const float2* __restrict__ symbol,
    const float* __restrict__ inverse_laplacian, const long long cells, const float output_scale,
    const unsigned char* __restrict__ active) {
  if (active && !active[0]) return;
  const long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= cells) return;
  const float2 g0 = symbol[i], g1 = symbol[cells + i], g2 = symbol[2 * cells + i];
  float2 t0 = transformed[i], t1 = transformed[cells + i], t2 = transformed[2 * cells + i];
  const float re =
      g0.x * t0.x + g0.y * t0.y + g1.x * t1.x + g1.y * t1.y + g2.x * t2.x + g2.y * t2.y;
  const float im =
      g0.x * t0.y - g0.y * t0.x + g1.x * t1.y - g1.y * t1.x + g2.x * t2.y - g2.y * t2.x;
  const float scale = inverse_laplacian[i];
  const float2 q = make_float2(-re * scale, -im * scale);
  t0.x -= g0.x * q.x - g0.y * q.y; t0.y -= g0.x * q.y + g0.y * q.x;
  t1.x -= g1.x * q.x - g1.y * q.y; t1.y -= g1.x * q.y + g1.y * q.x;
  t2.x -= g2.x * q.x - g2.y * q.y; t2.y -= g2.x * q.y + g2.y * q.x;
  t0.x *= output_scale; t0.y *= output_scale; t1.x *= output_scale; t1.y *= output_scale;
  t2.x *= output_scale; t2.y *= output_scale;
  transformed[i] = t0; transformed[cells + i] = t1; transformed[2 * cells + i] = t2;
}

// project_only that also emits the pressure-impulse spectrum q (scaled like the output). With
// accumulate the impulse is added to the buffer, so repeated projections need one inverse FFT.
extern "C" __global__ void project_impulse(
    float2* __restrict__ transformed, const float2* __restrict__ symbol,
    const float* __restrict__ inverse_laplacian, float2* __restrict__ impulse,
    const long long cells, const float output_scale, const int accumulate) {
  const long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= cells) return;
  const float2 g0 = symbol[i], g1 = symbol[cells + i], g2 = symbol[2 * cells + i];
  float2 t0 = transformed[i], t1 = transformed[cells + i], t2 = transformed[2 * cells + i];
  const float re =
      g0.x * t0.x + g0.y * t0.y + g1.x * t1.x + g1.y * t1.y + g2.x * t2.x + g2.y * t2.y;
  const float im =
      g0.x * t0.y - g0.y * t0.x + g1.x * t1.y - g1.y * t1.x + g2.x * t2.y - g2.y * t2.x;
  const float scale = inverse_laplacian[i];
  const float2 q = make_float2(-re * scale, -im * scale);
  t0.x -= g0.x * q.x - g0.y * q.y; t0.y -= g0.x * q.y + g0.y * q.x;
  t1.x -= g1.x * q.x - g1.y * q.y; t1.y -= g1.x * q.y + g1.y * q.x;
  t2.x -= g2.x * q.x - g2.y * q.y; t2.y -= g2.x * q.y + g2.y * q.x;
  t0.x *= output_scale; t0.y *= output_scale; t1.x *= output_scale; t1.y *= output_scale;
  t2.x *= output_scale; t2.y *= output_scale;
  transformed[i] = t0; transformed[cells + i] = t1; transformed[2 * cells + i] = t2;
  float2 out = make_float2(q.x * output_scale, q.y * output_scale);
  if (accumulate) { const float2 old = impulse[i]; out.x += old.x; out.y += old.y; }
  impulse[i] = out;
}

// out = value + weight * (target - value): the relaxation blend as one pass.
extern "C" __global__ void blend(
    float* __restrict__ out, const float* __restrict__ value, const float* __restrict__ weight,
    const float* __restrict__ target, const long long count) {
  const long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= count) return;
  const float v = value[i];
  out[i] = v + weight[i] * (target[i] - v);
}

extern "C" __global__ void spread(
    float* __restrict__ grid, const float* __restrict__ value, const int* __restrict__ index,
    const float* __restrict__ weight, const int* __restrict__ order, const long long markers,
    const int stencil, const long long cells) {
  const long long t = (long long)blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= 3 * markers * stencil) return;
  const long long n = t / stencil, component = n / markers, marker = n - component * markers;
  atomicAdd(grid + component * cells + index[t], value[order[marker] * 3 + component] * weight[t]);
}

extern "C" __global__ void interpolate8(
    float* __restrict__ out, const float* __restrict__ grid, const int* __restrict__ index,
    const float* __restrict__ weight, const int* __restrict__ order, const long long markers,
    const long long cells) {
  const long long t = (long long)blockIdx.x * blockDim.x + threadIdx.x;
  const long long n = t >> 3, component = n / markers, marker = n - component * markers;
  float v = 0.f;
  if (n < 3 * markers) v = grid[component * cells + index[t]] * weight[t];
  v += __shfl_xor_sync(0xffffffffu, v, 4);
  v += __shfl_xor_sync(0xffffffffu, v, 2);
  v += __shfl_xor_sync(0xffffffffu, v, 1);
  if (n < 3 * markers && (t & 7) == 0) out[order[marker] * 3 + component] = v;
}

extern "C" __global__ void interpolate(
    float* __restrict__ out, const float* __restrict__ grid, const int* __restrict__ index,
    const float* __restrict__ weight, const int* __restrict__ order, const long long markers,
    const int stencil, const long long cells) {
  const long long n = (long long)blockIdx.x * blockDim.x + threadIdx.x;
  if (n >= 3 * markers) return;
  const long long component = n / markers, marker = n - component * markers;
  float sum = 0.f;
  for (int p = 0; p < stencil; ++p)
    sum += grid[component * cells + index[n * stencil + p]] * weight[n * stencil + p];
  out[order[marker] * 3 + component] = sum;
}

__device__ __forceinline__ int wrap(int i, int n) { return i >= n ? i - n : i; }

// Separable CBS4/3 stencil. w[n][axis][0..3] are 1-D weights and b[n][axis] the first raw index
// reduced to [0, shape). Sixteen threads share one (component, marker): thread r owns the
// (i, j) row r = i * ey + j (4x3 or 3x3 rows) and walks k, the fastest stencil axis.
// One thread per stencil point: adjacent lanes write adjacent z cells (36 per component/marker).
extern "C" __global__ void cbs_spread(
    float* __restrict__ grid, const float* __restrict__ value, const float* __restrict__ w,
    const int* __restrict__ b, const int markers, const int cells, const int nx, const int ny,
    const int nz,
    const unsigned char* __restrict__ active) {
  if (active && !active[0]) return;
  const long long t = (long long)blockIdx.x * blockDim.x + threadIdx.x;
  const int n = (int)(t / 36), r = (int)(t - (long long)n * 36);
  if (n >= 3 * markers) return;
  const int component = n / markers, marker = n - component * markers;
  const int ey = component == 1 ? 4 : 3, ez = component == 2 ? 4 : 3;
  const int k = r % ez, ij = r / ez;
  const int i = ij / ey, j = ij - i * ey;
  const float* wn = w + n * 12;
  const float v = value[marker * 3 + component] * (wn[i] * wn[4 + j]);
  const int row = (wrap(b[n * 3] + i, nx) * ny + wrap(b[n * 3 + 1] + j, ny)) * nz;
  atomicAdd(
      grid + (long long)component * cells + row + wrap(b[n * 3 + 2] + k, nz), v * wn[8 + k]);
}

// Deterministic two-stage dot products on the (small) marker-space PCG vectors: fixed-size
// grid-stride partial sums per block, then a fixed-order double reduction fused into the scalar
// kernel that consumes the result. Launched with 256-thread blocks.
__device__ __forceinline__ float block_sum(float v, float* shared) {
  for (int offset = 16; offset > 0; offset >>= 1) v += __shfl_down_sync(0xffffffffu, v, offset);
  if ((threadIdx.x & 31) == 0) shared[threadIdx.x >> 5] = v;
  __syncthreads();
  v = threadIdx.x < (blockDim.x >> 5) ? shared[threadIdx.x] : 0.f;
  if (threadIdx.x < 32)
    for (int offset = 4; offset > 0; offset >>= 1) v += __shfl_down_sync(0xffffffffu, v, offset);
  return v;
}

extern "C" __global__ void dot_partial(
    const float* __restrict__ a, const float* __restrict__ b, float* __restrict__ partial,
    const int count) {
  __shared__ float shared[8];
  float sum = 0.f;
  for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < count; i += gridDim.x * blockDim.x)
    sum += a[i] * b[i];
  sum = block_sum(sum, shared);
  if (threadIdx.x == 0) partial[blockIdx.x] = sum;
}

// partial[2 * block] = sum a*b, partial[2 * block + 1] = sum a*a.
extern "C" __global__ void dot_partial2(
    const float* __restrict__ a, const float* __restrict__ b, float* __restrict__ partial,
    const int count) {
  __shared__ float shared[8];
  float cross = 0.f, square = 0.f;
  for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < count; i += gridDim.x * blockDim.x) {
    const float x = a[i];
    cross += x * b[i];
    square += x * x;
  }
  cross = block_sum(cross, shared);
  __syncthreads();
  square = block_sum(square, shared);
  if (threadIdx.x == 0) { partial[2 * blockIdx.x] = cross; partial[2 * blockIdx.x + 1] = square; }
}

__device__ double reduce_partials(const float* partial, const int blocks, const int stride,
                                  const int offset, double* shared) {
  double sum = 0.0;
  for (int i = threadIdx.x; i < blocks; i += blockDim.x)
    sum += (double)partial[i * stride + offset];
  shared[threadIdx.x] = sum;
  __syncthreads();
  for (int width = blockDim.x >> 1; width > 0; width >>= 1) {
    if (threadIdx.x < width) shared[threadIdx.x] += shared[threadIdx.x + width];
    __syncthreads();
  }
  const double total = shared[0];
  __syncthreads();
  return total;
}

extern "C" __global__ void pcg_scalars(
    const float* inner, const float* partial, const int blocks, unsigned char* active,
    unsigned char* broken, float* alpha) {
  __shared__ double shared[256];
  const float d = (float)reduce_partials(partial, blocks, 1, 0, shared);
  if (threadIdx.x != 0) return;
  const bool healthy = isfinite(d) && d > 0.f;
  if (active[0] && !healthy) broken[0] = 1;
  if (!healthy) active[0] = 0;
  alpha[0] = active[0] ? inner[0] / d : 0.f;
}

// next_inner = r.z and mean_square = r.r / count from the dot_partial2 partial sums.
extern "C" __global__ void pcg_dots(
    const float* partial, const int blocks, float* next_inner, float* mean_square,
    const float count) {
  __shared__ double shared[256];
  const float cross = (float)reduce_partials(partial, blocks, 2, 0, shared);
  const float square = (float)reduce_partials(partial, blocks, 2, 1, shared);
  if (threadIdx.x != 0) return;
  next_inner[0] = cross;
  mean_square[0] = square / count;
}

extern "C" __global__ void pcg_update(
    float* __restrict__ solution, float* __restrict__ residual,
    const float* __restrict__ direction, const float* __restrict__ product,
    const float* alpha, const unsigned char* active, const int count) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= count) return;
  const float a = alpha[0];
  solution[i] += a * direction[i];
  residual[i] -= a * (active[0] ? product[i] : 0.f);
}

extern "C" __global__ void pcg_direction(
    float* __restrict__ direction, const float* __restrict__ preconditioned,
    const float* next_inner, const float* inner, const unsigned char* active, const float tiny,
    const int count) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= count || !active[0]) return;
  direction[i] = preconditioned[i] + (next_inner[0] / fmaxf(inner[0], tiny)) * direction[i];
}

extern "C" __global__ void pcg_finish(
    float* inner, const float* next_inner, float* rms, const float* mean_square,
    int* iterations, unsigned char* active, const float* tolerance) {
  if (active[0]) {
    inner[0] = next_inner[0];
    iterations[0] += 1;
    rms[0] = sqrtf(mean_square[0]);
    active[0] = rms[0] > tolerance[0];
  }
}

extern "C" __global__ void trace_project(
    float* __restrict__ out, const float* __restrict__ in, const float* __restrict__ normal,
    const unsigned char* __restrict__ normal_only, const float* __restrict__ weight,
    const float* __restrict__ add, const float scale, const int markers,
    const unsigned char* __restrict__ active) {
  if (active && !active[0]) return;
  const int m = blockIdx.x * blockDim.x + threadIdx.x;
  if (m >= markers) return;
  const float* v = in + 3 * m;
  const float* n = normal + 3 * m;
  // torch's CUDA sum over three elements accumulates (first + last) + middle.
  const float s = (v[0] * n[0] + v[2] * n[2]) + v[1] * n[1];
  for (int c = 0; c < 3; ++c) {
    const float projected = weight[m] * (normal_only[m] ? n[c] * s : v[c]);
    out[3 * m + c] = add ? projected + scale * add[3 * m + c] : projected;
  }
}

extern "C" __global__ void normal_block(
    float* __restrict__ out, const float* __restrict__ residual, const float* __restrict__ normal,
    const float* __restrict__ length_squared, const float* __restrict__ eigenvalue,
    const unsigned char* __restrict__ normal_only, const float* __restrict__ diagonal,
    const float inverse_regularization, const int markers) {
  const int m = blockIdx.x * blockDim.x + threadIdx.x;
  if (m >= markers) return;
  const float* r = residual + 3 * m;
  const float* n = normal + 3 * m;
  const float s = (r[0] * n[0] + r[2] * n[2]) + r[1] * n[1];
  for (int c = 0; c < 3; ++c) {
    const float normal_component = (n[c] * s) / length_squared[m];
    const float block =
        normal_component / eigenvalue[m] + (r[c] - normal_component) * inverse_regularization;
    out[3 * m + c] = normal_only[m] ? block : r[c] / diagonal[3 * m + c];
  }
}

// ``order`` (cell-sorted tables of a non-periodic transfer; NULL for periodic fixtures): sorted
// row ``marker`` belongs to original marker order[marker]. The arithmetic of each marker is
// unchanged; only which thread handles it (memory locality).
extern "C" __global__ void cbs_interpolate(
    float* __restrict__ out, const float* __restrict__ grid, const float* __restrict__ w,
    const int* __restrict__ b, const int markers, const int cells, const int nx, const int ny,
    const int nz,
    const unsigned char* __restrict__ active, const int* __restrict__ order) {
  if (active && !active[0]) return;
  const int n = blockIdx.x * blockDim.x + threadIdx.x;
  if (n >= 3 * markers) return;
  const int component = n / markers, sorted = n - component * markers;
  const int marker = order ? order[sorted] : sorted;
  const int ex = component == 0 ? 4 : 3, ey = component == 1 ? 4 : 3;
  const int ez = component == 2 ? 4 : 3;
  const float* wn = w + n * 12;
  float total = 0.f;
  for (int i = 0; i < ex; ++i)
    for (int j = 0; j < ey; ++j) {
      const float* source = grid + (long long)component * cells +
                            (wrap(b[n * 3] + i, nx) * ny + wrap(b[n * 3 + 1] + j, ny)) * nz;
      float sum = 0.f;
      for (int k = 0; k < ez; ++k) sum += source[wrap(b[n * 3 + 2] + k, nz)] * wn[8 + k];
      total += sum * (wn[i] * wn[4 + j]);
    }
  out[marker * 3 + component] = total;
}

__device__ __forceinline__ int periodic(int i, int n) {
  return i < 0 ? i + n : (i >= n ? i - n : i);
}

// Scalar projection of the boundary operator: the MAC projection P u = u - G phi with
// phi = L^+ D u solved by one scalar FFT pair. D (forward differences) and G (backward
// differences) are the operators whose Fourier symbols the spectral projection uses, so P is the
// same discrete projection; only the rounding differs.
extern "C" __global__ void mac_divergence(
    float* __restrict__ out, const float* __restrict__ u, const float hx, const float hy,
    const float hz, const int nx, const int ny, const int nz,
    const unsigned char* __restrict__ active) {
  if (active && !active[0]) return;
  const long long cells = (long long)nx * ny * nz;
  const long long t = (long long)blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= cells) return;
  const int k = (int)(t % nz), j = (int)((t / nz) % ny), i = (int)(t / ((long long)nz * ny));
  const float d0 = (u[((long long)periodic(i + 1, nx) * ny + j) * nz + k] - u[t]) / hx;
  const float d1 =
      (u[cells + ((long long)i * ny + periodic(j + 1, ny)) * nz + k] - u[cells + t]) / hy;
  const float d2 = (u[2 * cells + ((long long)i * ny + j) * nz + periodic(k + 1, nz)] -
                    u[2 * cells + t]) / hz;
  out[t] = (d0 + d1) + d2;
}

// In-place q = d * scale for the (cells) complex64 spectrum of the scalar divergence; ``scale``
// is the inverse discrete Laplacian (zero for the mean) times the inverse FFT normalization.
extern "C" __global__ void poisson_scale(
    float2* __restrict__ spectrum, const float* __restrict__ scale, const long long cells,
    const unsigned char* __restrict__ active) {
  if (active && !active[0]) return;
  const long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= cells) return;
  const float s = scale[i];
  float2 value = spectrum[i];
  value.x *= s;
  value.y *= s;
  spectrum[i] = value;
}

__device__ __forceinline__ float mac_projected(
    const float* u, const float* phi, const int c, const int i, const int j, const int k,
    const int nx, const int ny, const int nz, const float h) {
  const long long cells = (long long)nx * ny * nz;
  const long long here = ((long long)i * ny + j) * nz + k;
  const long long back = c == 0 ? ((long long)periodic(i - 1, nx) * ny + j) * nz + k
                       : c == 1 ? ((long long)i * ny + periodic(j - 1, ny)) * nz + k
                                : ((long long)i * ny + j) * nz + periodic(k - 1, nz);
  return u[c * cells + here] - (phi[here] - phi[back]) / h;
}

__device__ __forceinline__ float flow_at(
    const float* v, const int c, int i, int j, int k, const int nx, const int ny, const int nz) {
  return v[(((long long)c * nx + periodic(i, nx)) * ny + periodic(j, ny)) * nz + periodic(k, nz)];
}

// Monotonized-central slope of component c along `axis` at cell (i, j, k).
__device__ __forceinline__ float flow_slope(
    const float* v, const int c, const int axis, int i, int j, int k, const int nx, const int ny,
    const int nz) {
  const int di = axis == 0, dj = axis == 1, dk = axis == 2;
  const float centre = flow_at(v, c, i, j, k, nx, ny, nz);
  const float backward = centre - flow_at(v, c, i - di, j - dj, k - dk, nx, ny, nz);
  const float forward = flow_at(v, c, i + di, j + dj, k + dk, nx, ny, nz) - centre;
  const float centered = (forward + backward) * 0.5f;
  const float magnitude = fminf(fabsf(centered), 2.f * fminf(fabsf(forward), fabsf(backward)));
  const float sign = (float)((0.f < centered) - (centered < 0.f));
  return backward * forward > 0.f ? sign * magnitude : 0.f;
}

// Upwind flux of component c through the +axis face of cell (i, j, k).
__device__ __forceinline__ float flow_flux(
    const float* v, const int c, const int axis, const float slope_here, const float slope_next,
    int i, int j, int k, const int nx, const int ny, const int nz) {
  const int di = axis == 0, dj = axis == 1, dk = axis == 2;
  float advector;
  if (axis == c) {
    advector = (flow_at(v, axis, i, j, k, nx, ny, nz) +
                flow_at(v, axis, i + di, j + dj, k + dk, nx, ny, nz)) * 0.5f;
  } else {
    const int ci = c == 0, cj = c == 1, ck = c == 2;
    advector = (flow_at(v, axis, i + di, j + dj, k + dk, nx, ny, nz) +
                flow_at(v, axis, i + di - ci, j + dj - cj, k + dk - ck, nx, ny, nz)) * 0.5f;
  }
  const float left = flow_at(v, c, i, j, k, nx, ny, nz) + 0.5f * slope_here;
  const float right =
      flow_at(v, c, i + di, j + dj, k + dk, nx, ny, nz) - 0.5f * slope_next;
  return fmaxf(advector, 0.f) * left + fminf(advector, 0.f) * right;
}

// Conservative staggered MUSCL upwind flux divergence of all three components.
extern "C" __global__ void momentum_rhs(
    float* __restrict__ out, const float* __restrict__ v, const float hx, const float hy,
    const float hz, const int nx, const int ny, const int nz) {
  const long long cells = (long long)nx * ny * nz;
  const long long t = (long long)blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= 3 * cells) return;
  const int c = (int)(t / cells);
  const long long cell = t - c * cells;
  const int k = (int)(cell % nz), j = (int)((cell / nz) % ny);
  const int i = (int)(cell / ((long long)nz * ny));
  float result = 0.f;
  for (int axis = 0; axis < 3; ++axis) {
    const int di = axis == 0, dj = axis == 1, dk = axis == 2;
    const float h = axis == 0 ? hx : (axis == 1 ? hy : hz);
    const float s_prev = flow_slope(v, c, axis, i - di, j - dj, k - dk, nx, ny, nz);
    const float s_here = flow_slope(v, c, axis, i, j, k, nx, ny, nz);
    const float s_next = flow_slope(v, c, axis, i + di, j + dj, k + dk, nx, ny, nz);
    const float flux_here = flow_flux(v, c, axis, s_here, s_next, i, j, k, nx, ny, nz);
    const float flux_prev =
        flow_flux(v, c, axis, s_prev, s_here, i - di, j - dj, k - dk, nx, ny, nz);
    result -= (flux_here - flux_prev) / h;
  }
  out[t] = result;
}

__device__ __forceinline__ float cbs_cubic(const float d) {
  return d < 1.f ? 2.f / 3.f - d * d + 0.5f * (d * d * d)
                 : (d < 2.f ? ((2.f - d) * (2.f - d) * (2.f - d)) * (1.f / 6.f) : 0.f);
}

__device__ __forceinline__ float cbs_quadratic(const float d) {
  return d < 0.5f ? 0.75f - d * d
                  : (d < 1.5f ? 0.5f * ((1.5f - d) * (1.5f - d)) : 0.f);
}

// CBS4/3 separable weights (3, markers, 3, 4), wrapped base indices (3, markers, 3), the
// J J^T diagonal (markers, 3) and a validity bitmask: 1 = non-finite position, 2 = margin.
extern "C" __global__ void cbs_setup(
    float* __restrict__ weights, int* __restrict__ bases, float* __restrict__ diagonal,
    int* __restrict__ flags, const float* __restrict__ position, const float ox, const float oy,
    const float oz, const float hx, const float hy, const float hz, const int markers,
    const int nx, const int ny, const int nz, const int* __restrict__ order) {
  const int t = blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= 3 * markers) return;
  // Table row ``slot``; with ``order`` (sorted tables) it holds original marker order[slot].
  // The J J^T diagonal keeps the original marker layout.
  const int c = t / markers, slot = t - c * markers;
  const int m = order ? order[slot] : slot;
  const float origin[3] = {ox, oy, oz}, spacing[3] = {hx, hy, hz};
  const int shape[3] = {nx, ny, nz};
  float sum_square = 1.f;
  for (int a = 0; a < 3; ++a) {
    const float p = position[3 * m + a];
    const float coordinate = (p - origin[a]) / spacing[a];
    if (!isfinite(p)) atomicOr(flags, 1);
    if (coordinate < 2.f || coordinate > (float)shape[a] - 2.f) atomicOr(flags, 2);
    const float point = coordinate - (a == c ? 0.f : 0.5f);
    const int lower = (int)floorf(a == c ? point : point + 0.5f);
    const int extent = a == c ? 4 : 3;
    float squares = 0.f;
    for (int e = 0; e < 4; ++e) {
      float value = 0.f;
      if (e < extent) {
        const float distance = fabsf(point - (float)(lower - 1 + e));
        value = a == c ? cbs_cubic(distance) : cbs_quadratic(distance);
      }
      weights[((c * markers + slot) * 3 + a) * 4 + e] = value;
      squares += value * value;
    }
    sum_square *= squares;
    const int base = (lower - 1) % shape[a];
    bases[(c * markers + slot) * 3 + a] = base < 0 ? base + shape[a] : base;
  }
  diagonal[m * 3 + c] = sum_square;
}

// Sort key of each marker of a non-periodic CBS transfer: the containing cell, clamped into the
// grid, as (8^3 cell block, cell within the block) so that sorted markers walk the grid block
// by block. Same coordinate arithmetic as cbs_setup.
extern "C" __global__ void cbs_sort_key(
    int* __restrict__ key, const float* __restrict__ position, const float ox, const float oy,
    const float oz, const float hx, const float hy, const float hz, const int markers,
    const int nx, const int ny, const int nz) {
  const int m = blockIdx.x * blockDim.x + threadIdx.x;
  if (m >= markers) return;
  const float origin[3] = {ox, oy, oz}, spacing[3] = {hx, hy, hz};
  const int shape[3] = {nx, ny, nz};
  int cell[3];
  for (int a = 0; a < 3; ++a) {
    const float coordinate = (position[3 * m + a] - origin[a]) / spacing[a];
    int value = isfinite(coordinate) ? (int)floorf(fminf(fmaxf(coordinate, 0.f), 1e8f)) : 0;
    cell[a] = value > shape[a] - 1 ? shape[a] - 1 : value;
  }
  const int by = (ny + 7) >> 3, bz = (nz + 7) >> 3;
  const int block = ((cell[0] >> 3) * by + (cell[1] >> 3)) * bz + (cell[2] >> 3);
  key[m] = (block << 9) | ((cell[0] & 7) << 6) | ((cell[1] & 7) << 3) | (cell[2] & 7);
}

// Adjoint CBS spread over cell-sorted markers (non-periodic transfers; cbs_spread serves the
// periodic fixtures). Thread block (component, chunk of ``chunk`` sorted markers). Markers of
// one 8^3 cell block (a run of equal key >> 9) accumulate in a shared box covering all their
// stencils, which is then added to the grid with one global atomic per nonzero box cell. A
// stencil point outside the box (only for invalid or wrapped markers) is added to the grid
// directly. Each stencil contribution is the same product as in cbs_spread; only the order of
// the sums differs (the direct kernel's global atomics have no fixed order either). One thread
// per stencil row (i, j).
template <int C>
__device__ __forceinline__ void cbs_spread_sorted_component(
    float* __restrict__ grid, const float* __restrict__ value, const float* __restrict__ w,
    const int* __restrict__ b, const int* __restrict__ order, const int* __restrict__ key,
    const int markers, const int first, const int last, const int cells, const int nx,
    const int ny, const int nz, float* box, int* run_end, const float* __restrict__ normal,
    const unsigned char* __restrict__ normal_only, const float* __restrict__ weight) {
  constexpr int SX = C == 0 ? 4 : 3, SY = C == 1 ? 4 : 3, SZ = C == 2 ? 4 : 3;
  constexpr int ROWS = SX * SY, EX = SX + 7, EY = SY + 7, EZ = SZ + 7;
  constexpr int BOX = EX * EY * EZ;
  const int blocks_y = (ny + 7) >> 3, blocks_z = (nz + 7) >> 3;
  float* const target = grid + (long long)C * cells;
  int start = first;
  while (start < last) {
    const int run = key[start] >> 9;
    if (threadIdx.x == 0) *run_end = last;
    for (int q = threadIdx.x; q < BOX; q += blockDim.x) box[q] = 0.f;
    __syncthreads();
    for (int i = start + 1 + threadIdx.x; i < last; i += blockDim.x)
      if ((key[i] >> 9) != run) atomicMin(run_end, i);
    __syncthreads();
    const int end = *run_end;
    const int ox = (run / (blocks_y * blocks_z)) * 8 - 1;
    const int oy = ((run / blocks_z) % blocks_y) * 8 - 1, oz = (run % blocks_z) * 8 - 1;
    for (int q = threadIdx.x; q < (end - start) * ROWS; q += blockDim.x) {
      const int local = q / ROWS, ij = q - local * ROWS;
      const int slot = start + local, i = ij / SY, j = ij - (ij / SY) * SY;
      const int n = C * markers + slot;
      const float* wn = w + n * 12;
      const int m = order[slot];
      float traced;
      if (normal) {
        // trace_project of the marker value (same arithmetic), fused into the spread.
        const float* vm = value + 3 * m;
        const float* nm = normal + 3 * m;
        const float s = (vm[0] * nm[0] + vm[2] * nm[2]) + vm[1] * nm[1];
        traced = weight[m] * (normal_only[m] ? nm[C] * s : vm[C]);
      } else {
        traced = value[m * 3 + C];
      }
      const float v = traced * (wn[i] * wn[4 + j]);
      const int gx = b[n * 3] + i, gy = b[n * 3 + 1] + j, gz = b[n * 3 + 2];
      const int lx = gx - ox, ly = gy - oy, lz = gz - oz;
      if (lx >= 0 && lx < EX && ly >= 0 && ly < EY && lz >= 0 && lz + SZ <= EZ) {
        float* row = box + (lx * EY + ly) * EZ + lz;
#pragma unroll
        for (int k = 0; k < SZ; ++k) atomicAdd(row + k, v * wn[8 + k]);
      } else {
        const int row = (wrap(gx, nx) * ny + wrap(gy, ny)) * nz;
        for (int k = 0; k < SZ; ++k) atomicAdd(target + row + wrap(gz + k, nz), v * wn[8 + k]);
      }
    }
    __syncthreads();
    for (int q = threadIdx.x; q < BOX; q += blockDim.x) {
      const float s = box[q];
      if (s != 0.f) {
        const int lz = q % EZ, ly = (q / EZ) % EY, lx = q / (EY * EZ);
        int gx = ox + lx, gy = oy + ly, gz = oz + lz;
        gx = gx < 0 ? gx + nx : (gx >= nx ? gx - nx : gx);
        gy = gy < 0 ? gy + ny : (gy >= ny ? gy - ny : gy);
        gz = gz < 0 ? gz + nz : (gz >= nz ? gz - nz : gz);
        atomicAdd(target + ((long long)gx * ny + gy) * nz + gz, s);
      }
    }
    __syncthreads();
    start = end;
  }
}

// Trace-fused interpolation of sorted CBS tables: one thread per (sorted) marker interpolates its
// three components (the arithmetic of cbs_interpolate; with ``phi`` the interpolated field is the
// scalar projection u - G phi, never formed on the grid) and applies trace_project with the
// optional regularization term.
__device__ __forceinline__ float cbs_component(
    const float* grid, const float* phi, const float* w, const int* b, const int n,
    const int component, const int nx, const int ny, const int nz, const float h) {
  const long long cells = (long long)nx * ny * nz;
  const int ex = component == 0 ? 4 : 3, ey = component == 1 ? 4 : 3;
  const int ez = component == 2 ? 4 : 3;
  const float* wn = w + n * 12;
  float total = 0.f;
  for (int i = 0; i < ex; ++i)
    for (int j = 0; j < ey; ++j) {
      const int gi = wrap(b[n * 3] + i, nx), gj = wrap(b[n * 3 + 1] + j, ny);
      float sum = 0.f;
      if (phi) {
        for (int k = 0; k < ez; ++k)
          sum += mac_projected(grid, phi, component, gi, gj, wrap(b[n * 3 + 2] + k, nz), nx, ny,
                               nz, h) * wn[8 + k];
      } else {
        const float* source = grid + (long long)component * cells + ((long long)gi * ny + gj) * nz;
        for (int k = 0; k < ez; ++k) sum += source[wrap(b[n * 3 + 2] + k, nz)] * wn[8 + k];
      }
      total += sum * (wn[i] * wn[4 + j]);
    }
  return total;
}

extern "C" __global__ void cbs_interpolate_trace(
    float* __restrict__ out, const float* __restrict__ grid, const float* __restrict__ phi,
    const float* __restrict__ w, const int* __restrict__ b, const int* __restrict__ order,
    const int markers, const int nx, const int ny, const int nz, const float hx, const float hy,
    const float hz, const float* __restrict__ normal,
    const unsigned char* __restrict__ normal_only, const float* __restrict__ weight,
    const float* __restrict__ add, const float scale, const unsigned char* __restrict__ active) {
  if (active && !active[0]) return;
  const int slot = blockIdx.x * blockDim.x + threadIdx.x;
  if (slot >= markers) return;
  const int m = order ? order[slot] : slot;
  float v[3];
  v[0] = cbs_component(grid, phi, w, b, slot, 0, nx, ny, nz, hx);
  v[1] = cbs_component(grid, phi, w, b, markers + slot, 1, nx, ny, nz, hy);
  v[2] = cbs_component(grid, phi, w, b, 2 * markers + slot, 2, nx, ny, nz, hz);
  const float* n = normal + 3 * m;
  const float s = (v[0] * n[0] + v[2] * n[2]) + v[1] * n[1];
  for (int c = 0; c < 3; ++c) {
    const float projected = weight[m] * (normal_only[m] ? n[c] * s : v[c]);
    out[3 * m + c] = add ? projected + scale * add[3 * m + c] : projected;
  }
}

// Last-block completion: after a grid's partial sums are written, the block that finishes last
// performs the fixed-order reduction (same arithmetic as the separate scalar kernels).
__device__ __forceinline__ bool last_block(unsigned int* counter) {
  __shared__ bool is_last;
  __syncthreads();
  if (threadIdx.x == 0) {
    __threadfence();
    is_last = atomicAdd(counter, 1u) == gridDim.x - 1;
  }
  __syncthreads();
  if (is_last) __threadfence();
  return is_last;
}

__device__ double reduce_partials_cg(const float* partial, const int blocks, const int stride,
                                     const int offset, double* shared) {
  double sum = 0.0;
  for (int i = threadIdx.x; i < blocks; i += blockDim.x)
    sum += (double)__ldcg(partial + i * stride + offset);
  shared[threadIdx.x] = sum;
  __syncthreads();
  for (int width = blockDim.x >> 1; width > 0; width >>= 1) {
    if (threadIdx.x < width) shared[threadIdx.x] += shared[threadIdx.x + width];
    __syncthreads();
  }
  const double total = shared[0];
  __syncthreads();
  return total;
}

// dot_partial + pcg_scalars.
extern "C" __global__ void pcg_dot_scalars(
    const float* __restrict__ a, const float* __restrict__ bvec, float* partial, const int count,
    const float* inner, unsigned char* active, unsigned char* broken, float* alpha,
    unsigned int* counter) {
  __shared__ float shared[8];
  __shared__ double reduction[256];
  float sum = 0.f;
  for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < count; i += gridDim.x * blockDim.x)
    sum += a[i] * bvec[i];
  sum = block_sum(sum, shared);
  if (threadIdx.x == 0) partial[blockIdx.x] = sum;
  if (!last_block(counter)) return;
  const float d = (float)reduce_partials_cg(partial, gridDim.x, 1, 0, reduction);
  if (threadIdx.x != 0) return;
  const bool healthy = isfinite(d) && d > 0.f;
  if (active[0] && !healthy) broken[0] = 1;
  if (!healthy) active[0] = 0;
  alpha[0] = active[0] ? inner[0] / d : 0.f;
  *counter = 0u;
}

// pcg_update and the cached normal-block preconditioner, one thread per marker.
extern "C" __global__ void pcg_update_precondition(
    float* __restrict__ solution, float* __restrict__ residual,
    const float* __restrict__ direction, const float* __restrict__ product,
    float* __restrict__ preconditioned, const float* alpha, const unsigned char* active,
    const float* __restrict__ normal, const float* __restrict__ length_squared,
    const float* __restrict__ eigenvalue, const unsigned char* __restrict__ normal_only,
    const float* __restrict__ diagonal, const float inverse_regularization, const int markers) {
  const int m = blockIdx.x * blockDim.x + threadIdx.x;
  if (m >= markers) return;
  const float a = alpha[0];
  const bool on = active[0];
  float r[3];
  for (int c = 0; c < 3; ++c) {
    const int i = 3 * m + c;
    solution[i] += a * direction[i];
    r[c] = residual[i] - a * (on ? product[i] : 0.f);
    residual[i] = r[c];
  }
  const float* n = normal + 3 * m;
  const float s = (r[0] * n[0] + r[2] * n[2]) + r[1] * n[1];
  for (int c = 0; c < 3; ++c) {
    const float normal_component = (n[c] * s) / length_squared[m];
    const float block =
        normal_component / eigenvalue[m] + (r[c] - normal_component) * inverse_regularization;
    preconditioned[3 * m + c] = normal_only[m] ? block : r[c] / diagonal[3 * m + c];
  }
}

// dot_partial2 + pcg_dots.
extern "C" __global__ void pcg_dots_fused(
    const float* __restrict__ a, const float* __restrict__ bvec, float* partial, const int count,
    float* next_inner, float* mean_square, unsigned int* counter) {
  __shared__ float shared[8];
  __shared__ double reduction[256];
  float cross = 0.f, square = 0.f;
  for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < count; i += gridDim.x * blockDim.x) {
    const float x = a[i];
    cross += x * bvec[i];
    square += x * x;
  }
  cross = block_sum(cross, shared);
  __syncthreads();
  square = block_sum(square, shared);
  if (threadIdx.x == 0) { partial[2 * blockIdx.x] = cross; partial[2 * blockIdx.x + 1] = square; }
  if (!last_block(counter)) return;
  const float c = (float)reduce_partials_cg(partial, gridDim.x, 2, 0, reduction);
  const float q = (float)reduce_partials_cg(partial, gridDim.x, 2, 1, reduction);
  if (threadIdx.x != 0) return;
  next_inner[0] = c;
  mean_square[0] = q / (float)count;
  *counter = 0u;
}

// pcg_direction + pcg_finish: the last block updates the scalars after every block has read
// the old inner product.
extern "C" __global__ void pcg_direction_finish(
    float* __restrict__ direction, const float* __restrict__ preconditioned,
    const float* next_inner, float* inner, unsigned char* active, const float tiny,
    const int count, float* rms, const float* mean_square, int* iterations,
    const float* tolerance, unsigned int* counter) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < count && active[0])
    direction[i] = preconditioned[i] + (next_inner[0] / fmaxf(inner[0], tiny)) * direction[i];
  if (!last_block(counter)) return;
  if (threadIdx.x != 0) return;
  if (active[0]) {
    inner[0] = next_inner[0];
    iterations[0] += 1;
    rms[0] = sqrtf(mean_square[0]);
    active[0] = rms[0] > tolerance[0];
  }
  *counter = 0u;
}

// +z ray parity of surface_contains on CUDA FP64 inputs. Faces whose conservatively enlarged xy
// box excludes the point are skipped (their FP64 test provably fails); every other face runs the
// reference FP64 arithmetic of surface_contains_reference (compiled without FMA contraction).
extern "C" __global__ void surface_parity(
    int* __restrict__ crossings, const double* __restrict__ points, const int count,
    const double* __restrict__ a, const double* __restrict__ e0, const double* __restrict__ e1,
    const double* __restrict__ det, const unsigned char* __restrict__ usable,
    const float4* __restrict__ box, const int faces, const int point_blocks, const int chunk) {
  // Block (point block, face chunk); crossing counts add atomically (integers, exact).
  __shared__ float4 tile[256];
  const int point_block = blockIdx.x % point_blocks, face_chunk = blockIdx.x / point_blocks;
  const int i = point_block * blockDim.x + threadIdx.x;
  const bool valid = i < count;
  const double px = valid ? points[3 * i] : 0.0, py = valid ? points[3 * i + 1] : 0.0;
  const double pz = valid ? points[3 * i + 2] : 0.0;
  const float fx = (float)px, fy = (float)py;
  const int begin = face_chunk * chunk, stop = min(begin + chunk, faces);
  int hits = 0;
  for (int first = begin; first < stop; first += 256) {
    const int load = first + threadIdx.x;
    tile[threadIdx.x] = load < stop ? box[load] : make_float4(1.f, -1.f, 1.f, -1.f);
    __syncthreads();
    const int end = min(256, stop - first);
    if (valid) {
      for (int q = 0; q < end; ++q) {
        const float4 b = tile[q];
        if (fx < b.x || fx > b.y || fy < b.z || fy > b.w) continue;
        const int f = first + q;
        if (!usable[f]) continue;
        const double dx = px - a[3 * f], dy = py - a[3 * f + 1];
        const double d = det[f];
        const double u = (dx * e1[3 * f + 1] - dy * e1[3 * f]) / d;
        const double v = (e0[3 * f] * dy - e0[3 * f + 1] * dx) / d;
        if (u >= 0.0 && v >= 0.0 && u + v < 1.0) {
          const double height = a[3 * f + 2] + u * e0[3 * f + 2] + v * e1[3 * f + 2];
          if (height > pz) ++hits;
        }
      }
    }
    __syncthreads();
  }
  if (valid && hits) atomicAdd(crossings + i, hits);
}

extern "C" __global__ void cbs_spread_sorted(
    float* __restrict__ grid, const float* __restrict__ value, const float* __restrict__ w,
    const int* __restrict__ b, const int* __restrict__ order, const int* __restrict__ key,
    const int markers, const int chunk, const int chunks, const int cells, const int nx,
    const int ny, const int nz, const unsigned char* __restrict__ active,
    const float* __restrict__ normal, const unsigned char* __restrict__ normal_only,
    const float* __restrict__ weight) {
  if (active && !active[0]) return;
  __shared__ float box[11 * 10 * 10];
  __shared__ int run_end;
  const int component = blockIdx.x / chunks, first = (blockIdx.x - component * chunks) * chunk;
  if (first >= markers) return;
  const int last = min(first + chunk, markers);
  if (component == 0)
    cbs_spread_sorted_component<0>(grid, value, w, b, order, key, markers, first, last, cells,
                                   nx, ny, nz, box, &run_end, normal, normal_only, weight);
  else if (component == 1)
    cbs_spread_sorted_component<1>(grid, value, w, b, order, key, markers, first, last, cells,
                                   nx, ny, nz, box, &run_end, normal, normal_only, weight);
  else
    cbs_spread_sorted_component<2>(grid, value, w, b, order, key, markers, first, last, cells,
                                   nx, ny, nz, box, &run_end, normal, normal_only, weight);
}

// Running maximum of the cell-centre speed |(u_c(i) + u_c(i+1)) / 2| into out[0] (float bits,
// atomicMax; non-negative floats order like unsigned ints). A non-finite cell writes NaN bits,
// above every finite speed. Launched with 256 threads per block.
extern "C" __global__ void cell_speed_max(
    unsigned int* __restrict__ out, const float* __restrict__ v, const int nx, const int ny,
    const int nz) {
  const long long cells = (long long)nx * ny * nz;
  const long long t = (long long)blockIdx.x * blockDim.x + threadIdx.x;
  float speed = 0.f;
  if (t < cells) {
    const int k = (int)(t % nz), j = (int)((t / nz) % ny), i = (int)(t / ((long long)nz * ny));
    const long long ip = (long long)((i + 1 == nx) ? 0 : i + 1) * ny * nz + (long long)j * nz + k;
    const long long jp = (long long)i * ny * nz + (long long)((j + 1 == ny) ? 0 : j + 1) * nz + k;
    const long long kp = (long long)i * ny * nz + (long long)j * nz + ((k + 1 == nz) ? 0 : k + 1);
    const float x = (v[t] + v[ip]) * 0.5f;
    const float y = (v[cells + t] + v[cells + jp]) * 0.5f;
    const float z = (v[2 * cells + t] + v[2 * cells + kp]) * 0.5f;
    speed = sqrtf(x * x + y * y + z * z);
    if (!isfinite(speed)) speed = __int_as_float(0x7fc00000);
  }
  unsigned int bits = __float_as_uint(speed);
  for (int offset = 16; offset > 0; offset >>= 1)
    bits = max(bits, __shfl_down_sync(0xffffffffu, bits, offset));
  __shared__ unsigned int warp_max[8];
  if ((threadIdx.x & 31) == 0) warp_max[threadIdx.x >> 5] = bits;
  __syncthreads();
  if (threadIdx.x == 0) {
    for (int w = 1; w < (int)(blockDim.x >> 5); ++w) bits = max(bits, warp_max[w]);
    atomicMax(out, bits);
  }
}
"""

_modules = {}


def available():
    """True if the CuPy/NVRTC toolchain needed by the fused kernels can be imported."""
    try:
        import cupy  # noqa: F401
    except ImportError:
        return False
    return True


def _kernel(device, name):
    key = device.index
    if key not in _modules:
        import cupy as cp

        with cp.cuda.Device(key):
            module = cp.RawModule(code=_SOURCE, options=("--std=c++17", "--fmad=false"))
            _modules[key] = {
                n: module.get_function(n)
                for n in (
                    "project_only",
                    "project_impulse",
                    "blend",
                    "spread",
                    "interpolate",
                    "interpolate8",
                    "cbs_spread",
                    "cbs_interpolate",
                    "trace_project",
                    "normal_block",
                    "dot_partial",
                    "dot_partial2",
                    "pcg_scalars",
                    "pcg_dots",
                    "pcg_update",
                    "pcg_direction",
                    "pcg_finish",
                    "momentum_rhs",
                    "cbs_setup",
                    "cbs_sort_key",
                    "cbs_spread_sorted",
                    "mac_divergence",
                    "poisson_scale",
                    "cbs_interpolate_trace",
                    "pcg_dot_scalars",
                    "pcg_update_precondition",
                    "pcg_dots_fused",
                    "pcg_direction_finish",
                    "surface_parity",
                    "cell_speed_max",
                )
            }
    return _modules[key][name]


# CuPy views of torch's streams, by (device index, raw stream pointer).
_external_streams = {}


def _launch(device, name, count, *args):
    arguments = tuple(
        np.uint64(a.data_ptr())
        if isinstance(a, torch.Tensor)
        else a
        if isinstance(a, np.generic)
        else np.int64(a)
        for a in args
    )
    _launch_kernel(device, _kernel(device, name), count, arguments)


def _launch_kernel(device, kernel, count, arguments):
    """Launch ``kernel`` (256 threads per block) on torch's current stream of ``device``.

    The stream is a cached CuPy ``ExternalStream`` of torch's raw current-stream pointer, so a
    launch needs no device context switch, torch ``Stream`` object or new ``ExternalStream``
    (host cost per launch 8.3 -> 4.8 us); the kernel, arguments and stream are unchanged.
    ``device`` is a tensor's CUDA device and therefore carries its index."""
    import cupy as cp

    index = device.index
    pointer = torch._C._cuda_getCurrentRawStream(index)
    stream = _external_streams.get((index, pointer))
    if stream is None:
        stream = _external_streams[(index, pointer)] = cp.cuda.ExternalStream(pointer, index)
    grid = ((count + 255) // 256,)
    if cp.cuda.runtime.getDevice() == index:
        kernel.kernel(grid, (256,), arguments, 0, stream)
    else:
        with cp.cuda.Device(index):
            kernel.kernel(grid, (256,), arguments, 0, stream)


# CUDA graph capture error mode of every flow solver graph. "thread_local" instead of torch's
# default "global": CUDA calls of the replay's concurrent export thread (field mask, host
# copies) must not invalidate a capture on the solver thread (cudaErrorStreamCaptureInvalidated).
GRAPH_CAPTURE_MODE = "thread_local"


_skip = None


@contextlib.contextmanager
def skip_inactive(active):
    """Make the heavy PCG-operator kernels launched inside return at once while ``active`` is clear.

    ``active`` is the solver's device latch. The skipped output is stale, so this is only for
    iterations whose product is discarded (masked); unrelated launches pass no latch.
    """
    global _skip
    previous, _skip = _skip, active
    try:
        yield
    finally:
        _skip = previous


def _latch():
    return np.uint64(0) if _skip is None else _skip


def project_only(transformed, symbol, inverse_laplacian, output_scale=1.0):
    """In-place k-space projection of ``transformed`` (3, ...) complex64.

    ``output_scale`` multiplies the projected spectrum, so an unnormalized inverse FFT
    (norm="forward") needs no separate scaling pass.
    """
    cells = transformed[0].numel()
    _launch(
        transformed.device,
        "project_only",
        cells,
        transformed,
        symbol,
        inverse_laplacian,
        cells,
        np.float32(output_scale),
        _latch(),
    )
    return transformed


def project_impulse(
    transformed, symbol, inverse_laplacian, impulse, output_scale, accumulate=False
):
    """In-place projection of ``transformed`` that also writes (or adds) the impulse spectrum.

    Same arithmetic as ``project_only``; ``impulse`` (complex64, one component) receives
    the pressure-impulse spectrum scaled by ``output_scale``.
    """
    cells = transformed[0].numel()
    _launch(
        transformed.device,
        "project_impulse",
        cells,
        transformed,
        symbol,
        inverse_laplacian,
        impulse,
        cells,
        np.float32(output_scale),
        np.int32(accumulate),
    )
    return transformed, impulse


def blend(value, weight, target):
    """``value + weight * (target - value)`` for same-shape contiguous float32 tensors."""
    out = torch.empty_like(value)
    _launch(value.device, "blend", value.numel(), out, value, weight, target, value.numel())
    return out


def tables(index, weight):
    """Kernel tables with markers sorted by their first x-face cell for cache locality.

    Returns (int32 index, weight, int32 order) in (3, markers, stencil) layout;
    ``order[m]`` is the original marker of sorted row ``m``.
    """
    order = torch.argsort(index[0, :, 0])
    return (
        index[:, order].int().contiguous(),
        weight[:, order].contiguous(),
        order.int().contiguous(),
    )


def spread(value, index32, weight, order, count, shape):
    """Adjoint trilinear/B-spline scatter of marker ``value`` (markers, 3)."""
    grid = value.new_zeros((3, count))
    markers, stencil = weight.shape[1], weight.shape[2]
    _launch(
        value.device,
        "spread",
        3 * markers * stencil,
        grid,
        value.contiguous(),
        index32,
        weight,
        order,
        markers,
        stencil,
        count,
    )
    return grid.reshape(3, *shape)


def interpolate(velocity, index32, weight, order, count):
    markers, stencil = weight.shape[1], weight.shape[2]
    out = velocity.new_empty((markers, 3))
    flat = velocity.reshape(3, -1).contiguous()
    if stencil == 8:
        _launch(
            velocity.device,
            "interpolate8",
            24 * markers,
            out,
            flat,
            index32,
            weight,
            order,
            markers,
            count,
        )
    else:
        _launch(
            velocity.device,
            "interpolate",
            3 * markers,
            out,
            flat,
            index32,
            weight,
            order,
            markers,
            stencil,
            count,
        )
    return out


def cbs_spread(value, weights, bases, count, shape):
    grid = value.new_zeros((3, count))
    markers = weights.shape[1]
    _launch(
        value.device,
        "cbs_spread",
        3 * markers * 36,
        grid,
        value.contiguous(),
        weights,
        bases,
        markers,
        count,
        *shape,
        _latch(),
    )
    return grid.reshape(3, *shape)


def cbs_interpolate(velocity, weights, bases, count, shape, order=None):
    """CBS interpolation; ``order`` marks cell-sorted tables (output stays in marker order)."""
    markers = weights.shape[1]
    out = velocity.new_empty((markers, 3))
    _launch(
        velocity.device,
        "cbs_interpolate",
        3 * markers,
        out,
        velocity.reshape(3, -1).contiguous(),
        weights,
        bases,
        markers,
        count,
        *shape,
        _latch(),
        np.uint64(0) if order is None else order,
    )
    return out


SORTED_CHUNK = 128


def cbs_spread_sorted(
    value, weights, bases, order, key, count, shape, chunk=SORTED_CHUNK, trace=None
):
    """Adjoint CBS scatter from cell-sorted tables with shared-memory accumulation per 8^3 block.

    ``value`` (markers, 3) is in the original marker order; ``order``/``key`` come from
    ``cbs_sort``. Same stencil products as ``cbs_spread``; atomic summation order differs.
    ``trace`` = (normal, normal_only, weights) applies trace_project to ``value`` on the fly."""
    grid = value.new_zeros((3, count))
    markers = weights.shape[1]
    if markers:
        chunks = -(-markers // chunk)
        _launch(
            value.device,
            "cbs_spread_sorted",
            3 * chunks * 256,
            grid,
            value.contiguous(),
            weights,
            bases,
            order,
            key,
            np.int32(markers),
            np.int32(chunk),
            np.int32(chunks),
            np.int32(count),
            *(np.int32(n) for n in shape),
            _latch(),
            *((np.uint64(0),) * 3 if trace is None else trace),
        )
    return grid.reshape(3, *shape)


def cbs_sort(position, origin, spacing, shape):
    """Cell-sorted marker order for the CBS tables: (sorted int32 keys, int32 order).

    ``order[slot]`` is the original marker of sorted row ``slot`` (stable, so deterministic)."""
    markers = len(position)
    key = torch.empty(markers, device=position.device, dtype=torch.int32)
    if markers:
        _launch(
            position.device,
            "cbs_sort_key",
            markers,
            key,
            position.contiguous(),
            *origin,
            *spacing,
            markers,
            *shape,
        )
    key, order = torch.sort(key, stable=True)
    return key, order.int()


def trace_project(value, normal, normal_only, weights, add=None, scale=0.0):
    """weights * project(value) [+ scale * add]: n n^T on normal-only rows, identity elsewhere."""
    markers = len(value)
    out = torch.empty_like(value)
    _launch(
        value.device,
        "trace_project",
        markers,
        out,
        value.contiguous(),
        normal,
        normal_only,
        weights,
        np.uint64(0) if add is None else add.contiguous(),
        np.float32(scale),
        markers,
        _latch(),
    )
    return out


def normal_block(
    residual, normal, length_squared, eigenvalue, normal_only, diagonal, regularization
):
    """Cached rank-one normal Jacobi inverse for normal rows, diagonal inverse elsewhere.

    Torch divides by a Python scalar as a multiplication by its float32 reciprocal.
    """
    markers = len(residual)
    out = torch.empty_like(residual)
    _launch(
        residual.device,
        "normal_block",
        markers,
        out,
        residual.contiguous(),
        normal,
        length_squared,
        eigenvalue,
        normal_only,
        diagonal,
        np.float32(1) / np.float32(regularization),
        markers,
    )
    return out


DOT_BLOCKS = 256


def dot_blocks(count):
    """Fixed block count of the PCG dot products for vectors of ``count`` elements."""
    return int(min(DOT_BLOCKS, max(1, -(-count // 1024))))


def pcg_step(solution, residual, direction, product, inner, partial, active, broken, alpha):
    """Breakdown latch, step length and masked solution/residual update of one PCG iteration.

    ``partial`` (float32, dot_blocks(n)) holds the direction.product partial sums."""
    device = solution.device
    blocks = partial.numel()
    _launch(device, "dot_partial", blocks * 256, direction, product, partial, solution.numel())
    _launch(device, "pcg_scalars", 256, inner, partial, np.int32(blocks), active, broken, alpha)
    _launch(
        device,
        "pcg_update",
        solution.numel(),
        solution,
        residual,
        direction,
        product,
        alpha,
        active,
        solution.numel(),
    )


def pcg_dots(residual, preconditioned, partial, next_inner, mean_square):
    """r.z into ``next_inner`` and r.r / n into ``mean_square``; ``partial`` has 2 dot_blocks(n)."""
    device = residual.device
    blocks = partial.numel() // 2
    count = residual.numel()
    _launch(device, "dot_partial2", blocks * 256, residual, preconditioned, partial, count)
    _launch(
        device,
        "pcg_dots",
        256,
        partial,
        np.int32(blocks),
        next_inner,
        mean_square,
        np.float32(count),
    )


def pcg_next(
    direction,
    preconditioned,
    next_inner,
    inner,
    active,
    rms,
    iterations,
    mean_square,
    tiny,
    tolerance,
):
    """Search-direction update and device-side stopping state of one PCG iteration."""
    device = direction.device
    _launch(
        device,
        "pcg_direction",
        direction.numel(),
        direction,
        preconditioned,
        next_inner,
        inner,
        active,
        np.float32(tiny),
        direction.numel(),
    )
    _launch(
        device,
        "pcg_finish",
        1,
        inner,
        next_inner,
        rms,
        mean_square,
        iterations,
        active,
        tolerance,
    )


def momentum_rhs(value, spacing, shape):
    """Staggered MUSCL upwind flux divergence; ``spacing`` holds three float32 scalars."""
    out = torch.empty_like(value)
    _launch(value.device, "momentum_rhs", value.numel(), out, value, *spacing, *shape)
    return out


def cbs_setup(position, origin, spacing, shape, order=None):
    """Separable CBS tables and the J J^T diagonal from marker positions in one kernel.

    ``origin`` and ``spacing`` are three float32 scalars each. Returns
    (weights, bases, diagonal, flags); ``flags`` is a device bitmask to read once.
    With ``order`` (from ``cbs_sort``) the tables are in sorted marker order; the diagonal
    stays in the original order.
    """
    markers = len(position)
    weights = torch.empty((3, markers, 3, 4), device=position.device, dtype=position.dtype)
    bases = torch.empty((3, markers, 3), device=position.device, dtype=torch.int32)
    diagonal = torch.empty((markers, 3), device=position.device, dtype=position.dtype)
    flags = torch.zeros((), device=position.device, dtype=torch.int32)
    _launch(
        position.device,
        "cbs_setup",
        3 * markers,
        weights,
        bases,
        diagonal,
        flags,
        position.contiguous(),
        *origin,
        *spacing,
        markers,
        *shape,
        np.uint64(0) if order is None else order,
    )
    return weights, bases, diagonal, flags


def mac_divergence(value, spacing, shape):
    """Forward-difference MAC divergence of ``value`` (3, nx, ny, nz) as one scalar grid."""
    out = value.new_empty(shape)
    _launch(
        value.device,
        "mac_divergence",
        out.numel(),
        out,
        value.contiguous(),
        *spacing,
        *shape,
        _latch(),
    )
    return out


def poisson_scale(spectrum, scale):
    """In-place ``spectrum *= scale`` (complex64 by float32), walking memory: both tensors must
    be dense with identical strides."""
    if spectrum.stride() != scale.stride() or spectrum.shape != scale.shape:
        raise ValueError("Poisson multiplier must match the spectrum's shape and strides")
    cells = spectrum.numel()
    _launch(spectrum.device, "poisson_scale", cells, spectrum, scale, cells, _latch())
    return spectrum


def cbs_interpolate_trace(
    grid,
    weights,
    bases,
    order,
    shape,
    spacing,
    normal,
    normal_only,
    trace_weights,
    *,
    phi=None,
    add=None,
    scale=0.0,
):
    """trace_project(cbs_interpolate(grid)) [+ scale * add] in one pass, one thread per marker;
    with ``phi`` the interpolated field is grid - G phi (scalar projection)."""
    markers = weights.shape[1]
    out = grid.new_empty((markers, 3))
    _launch(
        grid.device,
        "cbs_interpolate_trace",
        markers,
        out,
        grid.contiguous(),
        np.uint64(0) if phi is None else phi.contiguous(),
        weights,
        bases,
        np.uint64(0) if order is None else order,
        markers,
        *shape,
        *spacing,
        normal,
        normal_only,
        trace_weights,
        np.uint64(0) if add is None else add.contiguous(),
        np.float32(scale),
        _latch(),
    )
    return out


def pcg_step_fused(
    solution, residual, direction, product, inner, partial, active, broken, alpha, counter
):
    """dot(direction, product) and pcg_scalars in one launch (same reduction order)."""
    blocks = partial.numel()
    _launch(
        solution.device,
        "pcg_dot_scalars",
        blocks * 256,
        direction,
        product,
        partial,
        solution.numel(),
        inner,
        active,
        broken,
        alpha,
        counter,
    )


def pcg_update_precondition(
    solution, residual, direction, product, preconditioned, alpha, active, block
):
    """pcg_update and the cached normal-block preconditioner ``block`` in one launch."""
    markers = len(residual)
    _launch(
        residual.device,
        "pcg_update_precondition",
        markers,
        solution,
        residual,
        direction,
        product,
        preconditioned,
        alpha,
        active,
        block.transfer.normal,
        block.length_squared,
        block.eigenvalue,
        block.transfer.normal_only,
        block.diagonal,
        np.float32(1) / np.float32(block.regularization),
        markers,
    )


def pcg_dots_fused(residual, preconditioned, partial, next_inner, mean_square, counter):
    blocks = partial.numel() // 2
    _launch(
        residual.device,
        "pcg_dots_fused",
        blocks * 256,
        residual,
        preconditioned,
        partial,
        residual.numel(),
        next_inner,
        mean_square,
        counter,
    )


def pcg_next_fused(
    direction,
    preconditioned,
    next_inner,
    inner,
    active,
    rms,
    iterations,
    mean_square,
    tiny,
    tolerance,
    counter,
):
    _launch(
        direction.device,
        "pcg_direction_finish",
        direction.numel(),
        direction,
        preconditioned,
        next_inner,
        inner,
        active,
        np.float32(tiny),
        direction.numel(),
        rms,
        mean_square,
        iterations,
        tolerance,
        counter,
    )


def surface_parity(points, faces):
    """``surface_contains`` (+z ray parity) with an exact conservative xy-box prefilter.

    ``points`` (P, 3) and ``faces`` (F, 3, 3) FP64. Faces are skipped only where the reference
    FP64 barycentric test provably fails: the box is enlarged by a bound on that arithmetic's
    rounding error (relative to the face's xy determinant) plus FP32 rounding slack."""
    points = points.contiguous()
    a, b, c = faces[:, 0], faces[:, 1], faces[:, 2]
    e0, e1 = b - a, c - a
    det = e0[:, 0] * e1[:, 1] - e0[:, 1] * e1[:, 0]
    usable = det.abs() > 1e-18
    det = torch.where(usable, det, torch.ones_like(det))
    xy = torch.cat((points[:, :2], a[:, :2], b[:, :2], c[:, :2]))
    reach = (xy.amax(0) - xy.amin(0)).max()  # bounds |p - a| in x and y
    unit = 2.0**-53
    spread = e0[:, :2].abs().sum(1) + e1[:, :2].abs().sum(1)
    delta = 3.01 * unit * reach * spread / det.abs() + 2 * unit
    corners = torch.stack((a[:, :2], a[:, :2] + e0[:, :2], a[:, :2] + e1[:, :2]), 1)
    margin = (
        2
        * (3 * delta[:, None] + 2 * unit)
        * torch.stack((e0[:, 0].abs() + e1[:, 0].abs(), e0[:, 1].abs() + e1[:, 1].abs()), 1)
        + 1e-7
        + 1e-12 * corners.abs().amax(1)
    )
    low = (corners.amin(1) - margin).float()
    high = (corners.amax(1) + margin).float()
    low = torch.nextafter(low, torch.full_like(low, -torch.inf))
    high = torch.nextafter(high, torch.full_like(high, torch.inf))
    never = ~usable | ~torch.isfinite(margin).all(1)
    # Unusable faces never hit; non-finite margins fall back to an always-tested face.
    low = torch.where((~usable)[:, None], torch.full_like(low, torch.inf), low)
    high = torch.where((~usable)[:, None], torch.full_like(high, -torch.inf), high)
    open_ = never & usable
    low = torch.where(open_[:, None], torch.full_like(low, -torch.inf), low)
    high = torch.where(open_[:, None], torch.full_like(high, torch.inf), high)
    box = torch.stack((low[:, 0], high[:, 0], low[:, 1], high[:, 1]), 1).contiguous()
    crossings = torch.zeros(len(points), dtype=torch.int32, device=points.device)
    if len(points) and len(faces):
        point_blocks, chunk = -(-len(points) // 256), 1024
        _launch(
            points.device,
            "surface_parity",
            point_blocks * -(-len(faces) // chunk) * 256,
            crossings,
            points,
            len(points),
            a.contiguous(),
            e0.contiguous(),
            e1.contiguous(),
            det.contiguous(),
            usable.contiguous(),
            box,
            len(faces),
            point_blocks,
            chunk,
        )
    return crossings % 2 == 1


def cell_speed_max(value, out, shape):
    """Raise ``out`` (one int32 holding float32 bits of a non-negative or NaN speed) to the
    maximum cell-center speed of the MAC field ``value`` (3, nx, ny, nz) float32.

    The same cell-center average as ``VorticalFlow.cell_center_velocity_m_s``; the norm's float
    rounding may differ from torch's. The maximum is order independent."""
    _launch(
        value.device,
        "cell_speed_max",
        value[0].numel(),
        out,
        value.contiguous(),
        *(np.int32(n) for n in shape),
    )
    return out
