// Unsmoothed-aggregation AMG kernels. Setup kernels (FP64) refresh numerical values on
// a fixed sparsity; the V-cycle kernels (FP32) have fixed pointers and are CUDA-graph
// capturable. No floating-point atomics: every output is owned by exactly one thread.

// Gather nodal diagonal blocks of a scalar CSR matrix with block size bs.
// Constrained rows/columns of the fine level become identity (free may be null).
extern "C" __global__ void diagonal_blocks(
    int nodes, int bs, const int* offsets, const int* columns, const double* values,
    const bool* free, double* blocks) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= nodes * bs) return;
  const int node = i / bs, a = i % bs, row = i;
  double* out = blocks + (long long)node * bs * bs + a * bs;
  for (int b = 0; b < bs; ++b) out[b] = 0.;
  for (int k = offsets[row]; k < offsets[row + 1]; ++k) {
    const int column = columns[k];
    if (column / bs == node) out[column % bs] += values[k];
  }
  if (free) {
    for (int b = 0; b < bs; ++b) {
      const bool keep = free[row] && free[node * bs + b];
      out[b] = keep ? out[b] : (a == b ? 1. : 0.);
    }
  }
}

// Galerkin product A_c = Q^T A Q, one warp per coarse 6x6 block: lanes split the
// contributing fine entries, then a fixed-order warp reduction (deterministic).
extern "C" __global__ void galerkin(
    int coarse_blocks, int bs, const int* block_row, const int* block_offset,
    const int* row_stride, const int* entry_offsets, const int* entry_rows,
    const int* entry_columns, const int* entry_values, const double* fine_values,
    const double* q, const bool* free, double* coarse_values) {
  const int lane = threadIdx.x % 32;
  const int block = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
  if (block >= coarse_blocks) return;
  double out[36];
#pragma unroll
  for (int k = 0; k < 36; ++k) out[k] = 0.;
  for (int e = entry_offsets[block] + lane; e < entry_offsets[block + 1]; e += 32) {
    const int r = entry_rows[e], c = entry_columns[e];
    if (free && !(free[r] && free[c])) continue;
    const double value = fine_values[entry_values[e]];
    const double* qr = q + (long long)(r / bs) * bs * 6 + (r % bs) * 6;
    const double* qc = q + (long long)(c / bs) * bs * 6 + (c % bs) * 6;
    double right[6];
#pragma unroll
    for (int n = 0; n < 6; ++n) right[n] = qc[n];
#pragma unroll
    for (int m = 0; m < 6; ++m) {
      const double left = qr[m] * value;
#pragma unroll
      for (int n = 0; n < 6; ++n) out[m * 6 + n] += left * right[n];
    }
  }
#pragma unroll
  for (int k = 0; k < 36; ++k)
    for (int delta = 16; delta > 0; delta /= 2)
      out[k] += __shfl_down_sync(0xffffffff, out[k], delta);
  if (lane != 0) return;
  const int base = block_offset[block], stride = row_stride[block];
#pragma unroll
  for (int m = 0; m < 6; ++m)
#pragma unroll
    for (int n = 0; n < 6; ++n) coarse_values[base + m * stride + n] = out[m * 6 + n];
}

// out = b - A x with LANES lanes per row (aligned groups; loop bounds uniform per warp).
// Fine level: constrained rows act as identity.
template <int LANES>
__device__ void residual_rows(
    int rows, const int* offsets, const int* columns, const double* values,
    const bool* free, const double* x, const double* b, double* out) {
  const int lane = threadIdx.x % 32, sub = lane % LANES;
  const int warp = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
  const int row = warp * (32 / LANES) + lane / LANES;
  if (warp * (32 / LANES) >= rows) return;  // whole warp past the end
  const bool valid = row < rows;
  double sum = 0.;
  if (valid && (!free || free[row])) {
    for (int k = offsets[row] + sub; k < offsets[row + 1]; k += LANES) {
      const int column = columns[k];
      sum += (!free || free[column]) ? values[k] * x[column] : 0.;
    }
  }
  for (int delta = LANES / 2; delta > 0; delta /= 2)
    sum += __shfl_down_sync(0xffffffff, sum, delta, LANES);
  if (valid && sub == 0) out[row] = b[row] - ((!free || free[row]) ? sum : x[row]);
}

// residual: 32 lanes per row; residual_narrow: 8 lanes per row (fine level, ~37 entries).
#define RESIDUAL_KERNEL(NAME, LANES)                                                    \
  extern "C" __global__ void NAME(int rows, const int* offsets, const int* columns,    \
                                  const double* values, const bool* free,              \
                                  const double* x, const double* b, double* out) {     \
    residual_rows<LANES>(rows, offsets, columns, values, free, x, b, out);             \
  }
RESIDUAL_KERNEL(residual, 32)
RESIDUAL_KERNEL(residual_narrow, 8)

// x = (accumulate ? x : 0) + weight * D^-1 r (smoother-weight power iteration)
extern "C" __global__ void jacobi(
    int nodes, int bs, const double* inverse, const double* r, const double* weight,
    int accumulate, double* x) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= nodes * bs) return;
  const int node = i / bs, a = i % bs;
  const double* row = inverse + (long long)node * bs * bs + a * bs;
  const double* local = r + (long long)node * bs;
  double sum = 0.;
  for (int b = 0; b < bs; ++b) sum += row[b] * local[b];
  x[i] = (accumulate ? x[i] : 0.) + weight[0] * sum;
}

// ---------------------------------------------------------------------------------
// FP32 V-cycle. Every level matrix is a scalar CSR of dense BSxBS node blocks stored
// row by row: node row i owns scalar rows BS*i+a, each listing BS*deg(i) entries (BS
// per neighbour node, neighbours ascending). Kernels read the level values rounded to
// FP32 and one int32 neighbour index per block instead of one column index per scalar
// entry. G lanes share one node row, one lane per neighbour block, so BS gathered x
// values serve all BS rows of a block. Fused residual + block-Jacobi sweeps write a
// second buffer (Jacobi semantics). Pure FP32 arithmetic, fixed reduction order, no
// atomics. The FP64 Krylov input is rounded inside the first fine sweep and the FP64
// output is written by the last one.

template <int BS>
__device__ __forceinline__ float pick(const float acc[BS], int index) {
  float value = acc[0];
#pragma unroll
  for (int q = 1; q < BS; ++q) value = index == q ? acc[q] : value;
  return value;
}

// Sweep: x_out = x_in + weight D^-1 (b - A x_in); residual: r_out = b - A x_in.
template <int BS, int G, typename OUT>
__device__ __forceinline__ void group_sweep(
    int nodes, const int* noff, const int* nbr, const float* values, const float* inverse,
    const float* weight, const float* x_in, const float* b, OUT* x_out, float* r_out) {
  const int lane = threadIdx.x & 31, sub = lane % G;
  const int node = ((blockIdx.x * blockDim.x + threadIdx.x) >> 5) * (32 / G) + lane / G;
  if (node - lane / G >= nodes) return;  // whole warp past the end
  const bool valid = node < nodes;
  float acc[BS];
#pragma unroll
  for (int a = 0; a < BS; ++a) acc[a] = 0.f;
  if (valid) {
    const int k0 = noff[node], degree = noff[node + 1] - k0;
    const int rowlen = BS * degree;
    const float* v = values + (long long)BS * BS * k0;
    for (int j = sub; j < degree; j += G) {
      const float* xj = x_in + BS * nbr[k0 + j];
      float xc[BS];
#pragma unroll
      for (int c = 0; c < BS; ++c) xc[c] = xj[c];
#pragma unroll
      for (int a = 0; a < BS; ++a) {
        const float* p = v + a * rowlen + BS * j;
        float s = 0.f;
#pragma unroll
        for (int c = 0; c < BS; ++c) s += p[c] * xc[c];
        acc[a] += s;
      }
    }
  }
#pragma unroll
  for (int a = 0; a < BS; ++a)
    for (int d = G / 2; d > 0; d >>= 1) acc[a] += __shfl_xor_sync(0xffffffff, acc[a], d);
  if (!valid || sub >= BS) return;
  const float* local = b + (long long)node * BS;
  const int i = BS * node + sub;
  if (r_out) {
    r_out[i] = local[sub] - pick<BS>(acc, sub);
    return;
  }
  const float* row = inverse + (long long)node * BS * BS + sub * BS;
  float update = 0.f;
#pragma unroll
  for (int c = 0; c < BS; ++c) update += row[c] * (local[c] - acc[c]);
  x_out[i] = (OUT)(x_in[i] + weight[0] * update);
}

#define GROUP_KERNELS(BS, G)                                                                  \
  extern "C" __global__ void sweep_##BS(                                                     \
      int nodes, const int* noff, const int* nbr, const float* values, const float* inverse,  \
      const float* weight, const float* x_in, const float* b, float* x_out) {                 \
    group_sweep<BS, G, float>(nodes, noff, nbr, values, inverse, weight, x_in, b, x_out,      \
                              nullptr);                                                       \
  }                                                                                           \
  extern "C" __global__ void sweep_double_##BS(                                              \
      int nodes, const int* noff, const int* nbr, const float* values, const float* inverse,  \
      const float* weight, const float* x_in, const float* b, double* x_out) {                \
    group_sweep<BS, G, double>(nodes, noff, nbr, values, inverse, weight, x_in, b, x_out,     \
                               nullptr);                                                      \
  }                                                                                           \
  extern "C" __global__ void residual_##BS(                                                  \
      int nodes, const int* noff, const int* nbr, const float* values, const float* x,        \
      const float* b, float* r) {                                                             \
    group_sweep<BS, G, float>(nodes, noff, nbr, values, nullptr, nullptr, x, b, nullptr, r);  \
  }
// Lanes per node row (GROUP_LANES in aggregation_amg.py): fine level (about 12
// neighbour blocks), Galerkin levels.
GROUP_KERNELS(3, 16)
GROUP_KERNELS(6, 32)

// First pre-sweep from a zero guess on the fine level, reading the FP64 Krylov vector:
// b = (float) source; x = weight D^-1 b.
extern "C" __global__ void jacobi_zero_from_double(
    int nodes, const float* inverse, const double* source, const float* weight, float* b,
    float* x) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= 3 * nodes) return;
  const int node = i / 3, a = i - 3 * node;
  const float* row = inverse + (long long)node * 9 + a * 3;
  const double* local = source + (long long)node * 3;
  float sum = 0.f;
#pragma unroll
  for (int c = 0; c < 3; ++c) sum += row[c] * (float)local[c];
  b[i] = (float)source[i];
  x[i] = weight[0] * sum;
}

// b_c[I*6+m] = sum_{i in I} sum_a q[i,a,m] r_f[i*bs+a]; one warp per aggregate. When the
// coarse level is smoothed, also its first sweep from zero: x_c = weight_c D_c^-1 b_c.
extern "C" __global__ void restrict_jacobi(
    int coarse_nodes, int bs, const int* member_offsets, const int* members, const float* q,
    const float* fine, float* coarse_b, const float* coarse_inverse, const float* coarse_weight,
    float* coarse_x) {
  const int lane = threadIdx.x & 31;
  const int aggregate = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
  if (aggregate >= coarse_nodes) return;
  float sum[6] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
  const int begin = member_offsets[aggregate], end = member_offsets[aggregate + 1];
  for (int k = begin * bs + lane; k < end * bs; k += 32) {
    const int node = members[k / bs], a = k % bs;
    const float value = fine[node * bs + a];
    const float* qn = q + (long long)node * bs * 6 + a * 6;
#pragma unroll
    for (int m = 0; m < 6; ++m) sum[m] += qn[m] * value;
  }
#pragma unroll
  for (int m = 0; m < 6; ++m)
    for (int d = 16; d > 0; d >>= 1) sum[m] += __shfl_xor_sync(0xffffffff, sum[m], d);
  if (lane >= 6) return;
  coarse_b[aggregate * 6 + lane] = pick<6>(sum, lane);
  if (!coarse_inverse) return;
  const float* row = coarse_inverse + (long long)aggregate * 36 + lane * 6;
  float value = 0.f;
#pragma unroll
  for (int n = 0; n < 6; ++n) value += row[n] * sum[n];
  coarse_x[aggregate * 6 + lane] = coarse_weight[0] * value;
}

// x_f[i*bs+a] += sum_m q[i,a,m] x_c[agg(i)*6+m]
extern "C" __global__ void prolong_add_f32(
    int nodes, int bs, const int* aggregate, const float* q, const float* coarse,
    float* fine) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= nodes * bs) return;
  const int node = i / bs, a = i % bs;
  const float* qn = q + (long long)node * bs * 6 + a * 6;
  const float* xc = coarse + (long long)aggregate[node] * 6;
  float sum = 0.f;
  for (int m = 0; m < 6; ++m) sum += qn[m] * xc[m];
  fine[i] += sum;
}

// y = M b for the coarsest dense inverse (warp per row).
extern "C" __global__ void dense_apply_f32(int rows, const float* matrix, const float* b,
                                           float* y) {
  const int lane = threadIdx.x % 32;
  const int row = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
  if (row >= rows) return;
  float sum = 0.f;
  for (int k = lane; k < rows; k += 32) sum += matrix[(long long)row * rows + k] * b[k];
  for (int delta = 16; delta > 0; delta /= 2) sum += __shfl_down_sync(0xffffffff, sum, delta);
  if (lane == 0) y[row] = sum;
}
