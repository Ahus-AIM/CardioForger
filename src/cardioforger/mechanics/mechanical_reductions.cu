// FP64 BiCGSTAB iteration with fused multi-block reductions and operator products.
// Every reduction writes one partial per block; the last block to finish sums the
// partials in fixed block order (deterministic) and updates the BiCGSTAB scalars.
// Compile without FMA contraction/fast math.
extern "C" __device__ __cudart_builtin__ void cudaGraphSetConditional(
    unsigned long long handle, unsigned int value);

#define THREADS 256
#define WARPS (THREADS / 32)
#ifndef ROW_LANES
#define ROW_LANES 8  // lanes per CSR row in apply_operator (rows have ~20-40 entries)
#endif
#define GROUPS (32 / ROW_LANES)

__device__ double divide_guarded(double numerator, double denominator) {
  return fabs(denominator) > 1e-100 ? numerator / denominator : 0.;
}

__device__ double group_sum(double value) {
  // Sum over aligned groups of ROW_LANES lanes; the whole warp must call it.
  for (int delta = ROW_LANES / 2; delta > 0; delta /= 2)
    value += __shfl_down_sync(0xffffffff, value, delta, ROW_LANES);
  return value;
}

__device__ double warp_sum(double value) {
  for (int delta = 16; delta > 0; delta /= 2)
    value += __shfl_down_sync(0xffffffff, value, delta);
  return value;
}

// Sum one value per thread over the block, in fixed order. Result valid in thread 0.
__device__ double block_sum(double value, double* shared) {
  const int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
  value = warp_sum(value);
  if (lane == 0) shared[warp] = value;
  __syncthreads();
  double total = 0.;
  if (threadIdx.x == 0)
    for (int w = 0; w < WARPS; ++w) total += shared[w];
  __syncthreads();
  return total;
}

// Returns true in thread 0 of the last block to finish; partial writes are visible.
// Thread 0 must have written this block's partials before calling.
__device__ bool last_block(unsigned int* counter, bool* shared_flag) {
  if (threadIdx.x == 0) {
    __threadfence();
    const unsigned int ticket = atomicAdd(counter, 1u);
    *shared_flag = ticket == gridDim.x - 1;
  }
  __syncthreads();
  return *shared_flag;
}

__device__ double sum_partials(const double* partials, int count) {
  // Fixed-order final sum by the whole last block, then thread 0 combines warps.
  __shared__ double shared[WARPS];
  double value = 0.;
  for (int i = threadIdx.x; i < count; i += THREADS) value += partials[i];
  return block_sum(value, shared);
}

// coefficients[m] = sum_rows factor[row, m] * x[row]; rows of zero factor are skipped.
extern "C" __global__ void __launch_bounds__(THREADS) lowrank_project(
    int nodes, int rank, const double* factor, const unsigned char* node_nonzero,
    const double* x, double* partials, double* coefficients, unsigned int* counter) {
  __shared__ double shared[WARPS][64];
  __shared__ bool is_last;
  const int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
  double acc0 = 0., acc1 = 0.;
  for (int node = blockIdx.x * WARPS + warp; node < nodes; node += gridDim.x * WARPS) {
    if (!node_nonzero[node]) continue;
    for (int c = 0; c < 3; ++c) {
      const int row = 3 * node + c;
      const double value = x[row];
      const double* f = factor + (long long)row * rank;
      if (lane < rank) acc0 += f[lane] * value;
      if (lane + 32 < rank) acc1 += f[lane + 32] * value;
    }
  }
  shared[warp][lane] = acc0;
  shared[warp][lane + 32] = acc1;
  __syncthreads();
  for (int m = threadIdx.x; m < rank; m += THREADS) {
    double total = 0.;
    for (int w = 0; w < WARPS; ++w) total += shared[w][m];
    partials[blockIdx.x * rank + m] = total;
  }
  __threadfence();
  __syncthreads();
  if (!last_block(counter, &is_last)) return;
  for (int m = threadIdx.x; m < rank; m += THREADS) {
    double total = 0.;
    for (int b = 0; b < gridDim.x; ++b) total += partials[b * rank + m];
    coefficients[m] = total;
  }
  if (threadIdx.x == 0) *counter = 0;
}

// out = A_el_masked x + A_b x + F c (A_el_masked = free*A_el*free), ROW_LANES lanes per row, followed by the
// mode-specific dot products and BiCGSTAB scalar update in the last block.
// mode 0: alpha = active ? rho / (shadow . out) : 0
// mode 1: omega = active && ss > threshold ? (out . s) / (out . out) : 0
extern "C" __global__ void __launch_bounds__(THREADS) apply_operator(
    int rows, int rank, const int* el_offsets, const int* el_columns, const double* el_values,
    const int* b_offsets, const int* b_columns, const double* b_values,
    const double* factor, const unsigned char* node_nonzero, const double* coefficients,
    const bool* free, const double* x, double* out, int mode, const double* other,
    double* partials, unsigned int* counter, const double* rho,
    const double* residual_squared, const double* threshold, const double* ss,
    double* scalar_out) {
  __shared__ double shared[WARPS];
  __shared__ bool is_last;
  const int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
  const int sub = lane % ROW_LANES, group = lane / ROW_LANES;
  double dot0 = 0., dot1 = 0.;
  // Loop bounds are uniform per warp (the group shuffles need the whole warp).
  for (int first = (blockIdx.x * WARPS + warp) * GROUPS; first < rows;
       first += gridDim.x * WARPS * GROUPS) {
    const int row = first + group;
    const bool valid = row < rows;
    // el_values are pre-masked by free[row] * free[column] (see the solve prefix).
    double sum = 0.;
    if (valid) {
      for (int i = el_offsets[row] + sub; i < el_offsets[row + 1]; i += ROW_LANES)
        sum += el_values[i] * x[el_columns[i]];
      if (b_offsets)
        for (int i = b_offsets[row] + sub; i < b_offsets[row + 1]; i += ROW_LANES)
          sum += b_values[i] * x[b_columns[i]];
      if (factor && node_nonzero[row / 3]) {
        const double* f = factor + (long long)row * rank;
        for (int k = sub; k < rank; k += ROW_LANES) sum += f[k] * coefficients[k];
      }
    }
    sum = group_sum(sum);
    if (valid && sub == 0) {
      const double value = sum;
      out[row] = value;
      if (mode == 0) {
        dot0 += other[row] * value;
      } else {
        dot0 += value * other[row];
        dot1 += value * value;
      }
    }
  }
  double total0 = block_sum(dot0, shared);
  double total1 = mode == 1 ? block_sum(dot1, shared) : 0.;
  if (threadIdx.x == 0) {
    partials[blockIdx.x] = total0;
    partials[gridDim.x + blockIdx.x] = total1;
  }
  if (!last_block(counter, &is_last)) return;
  const double sum0 = sum_partials(partials, gridDim.x);
  const double sum1 = mode == 1 ? sum_partials(partials + gridDim.x, gridDim.x) : 0.;
  if (threadIdx.x == 0) {
    const bool active = residual_squared[0] > threshold[0];
    if (mode == 0)
      scalar_out[0] = active ? divide_guarded(rho[0], sum0) : 0.;
    else
      scalar_out[0] = active && ss[0] > threshold[0] ? divide_guarded(sum0, sum1) : 0.;
    *counter = 0;
  }
}

extern "C" __global__ void __launch_bounds__(THREADS) direction_precondition(
    int nodes, const double* residual, const double* previous_product,
    const double* inverse, const double* rho, const double* rho_previous,
    const double* alpha, const double* omega, double* direction, double* output) {
  const double beta =
      divide_guarded(rho[0], rho_previous[0]) * divide_guarded(alpha[0], omega[0]);
  for (int node = blockIdx.x * blockDim.x + threadIdx.x; node < nodes;
       node += gridDim.x * blockDim.x) {
    double value[3];
    for (int j = 0; j < 3; ++j) {
      const int i = 3 * node + j;
      value[j] = residual[i] + beta * (direction[i] - omega[0] * previous_product[i]);
      direction[i] = value[j];
    }
    for (int j = 0; j < 3; ++j) {
      const double* row = inverse + 9 * node + 3 * j;
      output[3 * node + j] = (row[0] * value[0] + row[1] * value[1]) + row[2] * value[2];
    }
  }
}

// s = r - alpha v; output = M s; ss = s.s
extern "C" __global__ void __launch_bounds__(THREADS) intermediate_precondition(
    int nodes, const double* residual, const double* product, const double* inverse,
    const double* alpha, double* intermediate, double* output, double* partials,
    unsigned int* counter, double* ss) {
  __shared__ double shared[WARPS];
  __shared__ bool is_last;
  double local = 0.;
  for (int node = blockIdx.x * blockDim.x + threadIdx.x; node < nodes;
       node += gridDim.x * blockDim.x) {
    double value[3];
    for (int j = 0; j < 3; ++j) {
      const int i = 3 * node + j;
      value[j] = residual[i] - alpha[0] * product[i];
      intermediate[i] = value[j];
      local += value[j] * value[j];
    }
    for (int j = 0; j < 3; ++j) {
      const double* row = inverse + 9 * node + 3 * j;
      output[3 * node + j] = (row[0] * value[0] + row[1] * value[1]) + row[2] * value[2];
    }
  }
  const double total = block_sum(local, shared);
  if (threadIdx.x == 0) partials[blockIdx.x] = total;
  if (!last_block(counter, &is_last)) return;
  const double sum = sum_partials(partials, gridDim.x);
  if (threadIdx.x == 0) {
    ss[0] = sum;
    *counter = 0;
  }
}

// x += alpha p + omega s_hat; r = s - omega t; then rho/rr and the loop condition.
extern "C" __global__ void __launch_bounds__(THREADS) update_solution_residual(
    int count, const double* preconditioned, const double* second,
    const double* intermediate, const double* second_product,
    const double* shadow, const double* alpha, const double* omega, double* solution,
    double* residual, double* partials, unsigned int* counter,
    double* rho, double* rho_previous, double* residual_squared, const double* threshold,
    int* iteration, int maximum_iterations, int set_condition, unsigned long long handle) {
  __shared__ double shared[WARPS];
  __shared__ bool is_last;
  double rr = 0., rs = 0.;
  for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < count;
       i += gridDim.x * blockDim.x) {
    solution[i] = (solution[i] + alpha[0] * preconditioned[i]) + omega[0] * second[i];
    const double r = intermediate[i] - omega[0] * second_product[i];
    residual[i] = r;
    rr += r * r;
    rs += shadow[i] * r;
  }
  const double total_rr = block_sum(rr, shared);
  const double total_rs = block_sum(rs, shared);
  if (threadIdx.x == 0) {
    partials[blockIdx.x] = total_rr;
    partials[gridDim.x + blockIdx.x] = total_rs;
  }
  if (!last_block(counter, &is_last)) return;
  const double sum_rr = sum_partials(partials, gridDim.x);
  const double sum_rs = sum_partials(partials + gridDim.x, gridDim.x);
  if (threadIdx.x == 0) {
    rho_previous[0] = rho[0];
    rho[0] = sum_rs;
    residual_squared[0] = sum_rr;
    *counter = 0;
    if (set_condition) {
      ++iteration[0];
      cudaGraphSetConditional(
          handle, iteration[0] < maximum_iterations && sum_rr > threshold[0]);
    }
  }
}

// ---------------------------------------------------------------------------------
// AMG-preconditioned solve (BlockedReductionLinearSolve): the same iteration with less
// work per step. The element and boundary CSR matrices consist of dense 3x3 node blocks
// stored row by row: node row i owns scalar rows 3i+a with 3*deg(i) entries each,
// starting at 9*noff[i] + a*3*deg(i). The operator reads the unchanged FP64 values and
// one int32 neighbour index per block; NODE_LANES lanes share a node row, one block per
// lane step, so the three gathered x values serve all three rows of a block. Explicit
// FP64 fused multiply-adds halve the FP64 pipe work, which limits this kernel on GeForce
// GPUs (the only change in arithmetic: one rounding per product-sum instead of two).

#define NODE_LANES 8  // lanes per node row in apply_operator_group (must divide 32)

// acc[a] += sum over the node's dense 3x3 blocks (one block per lane step).
__device__ __forceinline__ void node_blocks(
    int node, const int* noff, const int* nbr, const double* values, const double* x, int sub,
    double acc[3]) {
  const int k0 = noff[node], degree = noff[node + 1] - k0;
  const int rowlen = 3 * degree;
  const double* v = values + 9LL * k0;
  for (int j = sub; j < degree; j += NODE_LANES) {
    const double* xj = x + 3 * nbr[k0 + j];
    const double x0 = xj[0], x1 = xj[1], x2 = xj[2];
#pragma unroll
    for (int a = 0; a < 3; ++a) {
      const double* p = v + a * rowlen + 3 * j;
      acc[a] = fma(p[2], x2, fma(p[1], x1, fma(p[0], x0, acc[a])));
    }
  }
}

// out = A_el_masked x + A_b x + F c with the mode-specific dot products and BiCGSTAB
// scalar update of apply_operator.
extern "C" __global__ void __launch_bounds__(THREADS) apply_operator_group(
    int nodes, int rank, const int* el_noff, const int* el_nbr, const double* el_values,
    const int* b_noff, const int* b_nbr, const double* b_values,
    const double* factor, const unsigned char* node_nonzero, const double* coefficients,
    const double* x, double* out, int mode, const double* other,
    double* partials, unsigned int* counter, const double* rho,
    const double* residual_squared, const double* threshold, const double* ss,
    double* scalar_out) {
  __shared__ double shared[WARPS];
  __shared__ bool is_last;
  const int lane = threadIdx.x % 32, sub = lane % NODE_LANES;
  const int stride = gridDim.x * (THREADS / NODE_LANES);
  double dot0 = 0., dot1 = 0.;
  // Loop bounds are uniform per warp (the group shuffles need the whole warp).
  for (int first = (blockIdx.x * THREADS + threadIdx.x - lane) / NODE_LANES; first < nodes;
       first += stride) {
    const int node = first + lane / NODE_LANES;
    const bool valid = node < nodes;
    double acc[3] = {0., 0., 0.};
    if (valid) {
      node_blocks(node, el_noff, el_nbr, el_values, x, sub, acc);
      if (b_noff) node_blocks(node, b_noff, b_nbr, b_values, x, sub, acc);
      if (factor && node_nonzero[node]) {
#pragma unroll
        for (int a = 0; a < 3; ++a) {
          const double* f = factor + (long long)(3 * node + a) * rank;
          for (int k = sub; k < rank; k += NODE_LANES) acc[a] = fma(f[k], coefficients[k], acc[a]);
        }
      }
    }
#pragma unroll
    for (int a = 0; a < 3; ++a)
      for (int d = NODE_LANES / 2; d > 0; d >>= 1)
        acc[a] += __shfl_xor_sync(0xffffffff, acc[a], d);
    if (valid && sub < 3) {
      const double value = sub == 0 ? acc[0] : sub == 1 ? acc[1] : acc[2];
      const int row = 3 * node + sub;
      out[row] = value;
      if (mode == 0) {
        dot0 += other[row] * value;
      } else {
        dot0 += value * other[row];
        dot1 += value * value;
      }
    }
  }
  double total0 = block_sum(dot0, shared);
  double total1 = mode == 1 ? block_sum(dot1, shared) : 0.;
  if (threadIdx.x == 0) {
    partials[blockIdx.x] = total0;
    partials[gridDim.x + blockIdx.x] = total1;
  }
  if (!last_block(counter, &is_last)) return;
  const double sum0 = sum_partials(partials, gridDim.x);
  const double sum1 = mode == 1 ? sum_partials(partials + gridDim.x, gridDim.x) : 0.;
  if (threadIdx.x == 0) {
    const bool active = residual_squared[0] > threshold[0];
    if (mode == 0)
      scalar_out[0] = active ? divide_guarded(rho[0], sum0) : 0.;
    else
      scalar_out[0] = active && ss[0] > threshold[0] ? divide_guarded(sum0, sum1) : 0.;
    *counter = 0;
  }
}

// coefficients = F^T x as lowrank_project, with the final per-mode sums spread over the
// last block's warps (lanes over blocks, fixed order) instead of one thread per mode.
extern "C" __global__ void __launch_bounds__(THREADS) lowrank_project_fast(
    int nodes, int rank, const double* factor, const unsigned char* node_nonzero,
    const double* x, double* partials, double* coefficients, unsigned int* counter) {
  __shared__ double shared[WARPS][64];
  __shared__ bool is_last;
  const int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
  double acc0 = 0., acc1 = 0.;
  for (int node = blockIdx.x * WARPS + warp; node < nodes; node += gridDim.x * WARPS) {
    if (!node_nonzero[node]) continue;
    for (int c = 0; c < 3; ++c) {
      const int row = 3 * node + c;
      const double value = x[row];
      const double* f = factor + (long long)row * rank;
      if (lane < rank) acc0 += f[lane] * value;
      if (lane + 32 < rank) acc1 += f[lane + 32] * value;
    }
  }
  shared[warp][lane] = acc0;
  shared[warp][lane + 32] = acc1;
  __syncthreads();
  for (int m = threadIdx.x; m < rank; m += THREADS) {
    double total = 0.;
    for (int w = 0; w < WARPS; ++w) total += shared[w][m];
    partials[blockIdx.x * rank + m] = total;
  }
  __threadfence();
  __syncthreads();
  if (!last_block(counter, &is_last)) return;
  for (int m = warp; m < rank; m += WARPS) {
    double total = 0.;
    for (int b = lane; b < gridDim.x; b += 32) total += partials[b * rank + m];
    total = warp_sum(total);
    if (lane == 0) coefficients[m] = total;
  }
  if (threadIdx.x == 0) *counter = 0;
}

// d = r + beta (d - omega v); the AMG cycle then reads d directly (no identity pass).
extern "C" __global__ void __launch_bounds__(THREADS) direction_update(
    int count, const double* residual, const double* previous_product, const double* rho,
    const double* rho_previous, const double* alpha, const double* omega, double* direction) {
  const double beta =
      divide_guarded(rho[0], rho_previous[0]) * divide_guarded(alpha[0], omega[0]);
  for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < count; i += gridDim.x * blockDim.x)
    direction[i] = residual[i] + beta * (direction[i] - omega[0] * previous_product[i]);
}

// s = r - alpha v; ss = s.s
extern "C" __global__ void __launch_bounds__(THREADS) intermediate_update(
    int count, const double* residual, const double* product, const double* alpha,
    double* intermediate, double* partials, unsigned int* counter, double* ss) {
  __shared__ double shared[WARPS];
  __shared__ bool is_last;
  double local = 0.;
  for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < count; i += gridDim.x * blockDim.x) {
    const double value = residual[i] - alpha[0] * product[i];
    intermediate[i] = value;
    local += value * value;
  }
  const double total = block_sum(local, shared);
  if (threadIdx.x == 0) partials[blockIdx.x] = total;
  if (!last_block(counter, &is_last)) return;
  const double sum = sum_partials(partials, gridDim.x);
  if (threadIdx.x == 0) {
    ss[0] = sum;
    *counter = 0;
  }
}
