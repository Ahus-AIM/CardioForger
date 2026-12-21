// FP32 inner BiCGSTAB of the AMG-preconditioned mechanical solve (mechanical_krylov_fp32.py):
// the blocked iteration with FP32 operator values, FP32 Krylov vectors and FP32 products.
// Reductions: per-thread FP32 sums, block sums in fixed order, block partials and the final
// fixed-order sums in FP64; the BiCGSTAB scalars (rho, alpha, omega, squared norms) stay FP64
// and each kernel rounds them to FP32 once. The right-hand side is normalised to unit 2-norm
// in the prefix and the FP32 solution is scaled back to FP64 in the suffix, where the
// unchanged FP64 true residual and guard decide. Deterministic: no floating-point atomics.
extern "C" __device__ __cudart_builtin__ void cudaGraphSetConditional(
    unsigned long long handle, unsigned int value);

#define THREADS 256
#define WARPS (THREADS / 32)
#define NODE_LANES 8  // lanes per node row of k32_apply (must divide 32)

__device__ __forceinline__ double guarded_ratio(double numerator, double denominator) {
  return fabs(denominator) > 1e-100 ? numerator / denominator : 0.;
}

__device__ __forceinline__ float warp_sum_f(float value) {
  for (int delta = 16; delta > 0; delta /= 2) value += __shfl_down_sync(0xffffffff, value, delta);
  return value;
}

__device__ __forceinline__ double warp_sum_d(double value) {
  for (int delta = 16; delta > 0; delta /= 2) value += __shfl_down_sync(0xffffffff, value, delta);
  return value;
}

// Block sum of one FP32 value per thread in fixed order; result (FP64) valid in thread 0.
__device__ double block_sum_f(float value, double* shared) {
  const int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
  value = warp_sum_f(value);
  if (lane == 0) shared[warp] = (double)value;
  __syncthreads();
  double total = 0.;
  if (threadIdx.x == 0)
    for (int w = 0; w < WARPS; ++w) total += shared[w];
  __syncthreads();
  return total;
}

__device__ double block_sum_d(double value, double* shared) {
  const int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
  value = warp_sum_d(value);
  if (lane == 0) shared[warp] = value;
  __syncthreads();
  double total = 0.;
  if (threadIdx.x == 0)
    for (int w = 0; w < WARPS; ++w) total += shared[w];
  __syncthreads();
  return total;
}

__device__ bool is_last_block(unsigned int* counter, bool* shared_flag) {
  if (threadIdx.x == 0) {
    __threadfence();
    const unsigned int ticket = atomicAdd(counter, 1u);
    *shared_flag = ticket == gridDim.x - 1;
  }
  __syncthreads();
  return *shared_flag;
}

// Fixed-order FP64 sum of block partials by the whole last block (valid in thread 0).
__device__ double sum_partials_d(const double* partials, int count) {
  __shared__ double shared[WARPS];
  double value = 0.;
  for (int i = threadIdx.x; i < count; i += THREADS) value += partials[i];
  return block_sum_d(value, shared);
}

// ------------------------------------------------------------------------------ prefix

// Masked FP32 copy of the element operator, one thread per dense 3x3 node block:
// out = free[row] & free[column] ? (float)value : 0 (the FP64 path's masked values, rounded).
extern "C" __global__ void __launch_bounds__(THREADS) k32_convert_element(
    int blocks, const int* block_node, const int* noff, const int* nbr, const double* values,
    const bool* free, float* out) {
  const int k = blockIdx.x * blockDim.x + threadIdx.x;
  if (k >= blocks) return;
  const int node = block_node[k], k0 = noff[node], degree = noff[node + 1] - k0;
  const int column = nbr[k], j = k - k0;
  const long long base = 9LL * k0 + 3 * j;
#pragma unroll
  for (int a = 0; a < 3; ++a) {
    const bool row_free = free[3 * node + a];
#pragma unroll
    for (int c = 0; c < 3; ++c) {
      const long long index = base + (long long)a * 3 * degree + c;
      out[index] = row_free && free[3 * column + c] ? (float)values[index] : 0.f;
    }
  }
}

extern "C" __global__ void __launch_bounds__(THREADS) k32_convert(
    int count, const double* in, float* out) {
  for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < count; i += gridDim.x * blockDim.x)
    out[i] = (float)in[i];
}

// FP32 low-rank factor and the node_nonzero flags of the FP64 path (warp per node).
extern "C" __global__ void __launch_bounds__(THREADS) k32_convert_factor(
    int nodes, int width, const double* factor, float* out, unsigned char* node_nonzero) {
  const int lane = threadIdx.x % 32;
  const int node = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
  if (node >= nodes) return;
  bool nonzero = false;
  for (int i = lane; i < width; i += 32) {
    const long long index = (long long)node * width + i;
    const double value = factor[index];
    nonzero |= value != 0.;
    out[index] = (float)value;
  }
  nonzero = __any_sync(0xffffffff, nonzero);
  if (lane == 0) node_nonzero[node] = nonzero ? 1 : 0;
}

// scale[0] = ||rhs||, scale[1] = 1 / ||rhs|| (0 for a zero right-hand side).
extern "C" __global__ void __launch_bounds__(THREADS) k32_rhs_norm(
    int count, const double* rhs, double* partials, unsigned int* counter, double* scale) {
  __shared__ double shared[WARPS];
  __shared__ bool is_last;
  double local = 0.;
  for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < count; i += gridDim.x * blockDim.x)
    local += rhs[i] * rhs[i];
  const double total = block_sum_d(local, shared);
  if (threadIdx.x == 0) partials[blockIdx.x] = total;
  if (!is_last_block(counter, &is_last)) return;
  const double sum = sum_partials_d(partials, gridDim.x);
  if (threadIdx.x == 0) {
    const double norm = sqrt(sum);
    scale[0] = norm;
    scale[1] = norm > 0. ? 1. / norm : 0.;
    *counter = 0;
  }
}

// r = shadow = rhs / ||rhs|| (FP32), x = d = v = 0; rho = shadow . r, residual_squared = r . r.
extern "C" __global__ void __launch_bounds__(THREADS) k32_initialize(
    int count, const double* rhs, const double* scale, float* residual, float* shadow,
    float* solution, float* direction, float* product, double* partials, unsigned int* counter,
    double* rho, double* residual_squared) {
  __shared__ double shared[WARPS];
  __shared__ bool is_last;
  const double inverse = scale[1];
  float local = 0.f;
  for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < count; i += gridDim.x * blockDim.x) {
    const float value = (float)(rhs[i] * inverse);
    residual[i] = value;
    shadow[i] = value;
    solution[i] = 0.f;
    direction[i] = 0.f;
    product[i] = 0.f;
    local = fmaf(value, value, local);
  }
  const double total = block_sum_f(local, shared);
  if (threadIdx.x == 0) partials[blockIdx.x] = total;
  if (!is_last_block(counter, &is_last)) return;
  const double sum = sum_partials_d(partials, gridDim.x);
  if (threadIdx.x == 0) {
    rho[0] = sum;
    residual_squared[0] = sum;
    *counter = 0;
  }
}

// ------------------------------------------------------------------------------ iteration

// d = r + beta (d - omega v), beta = (rho / rho_prev) (alpha / omega); then the fine level's
// zero-guess Jacobi sweep x0 = weight D^-1 d (d is the fine right-hand side of the cycle;
// arithmetic of jacobi_zero_from_double). A single-level hierarchy passes no inverse.
extern "C" __global__ void __launch_bounds__(THREADS) k32_direction_jacobi(
    int nodes, const float* residual, const float* previous_product, const double* rho,
    const double* rho_previous, const double* alpha, const double* omega, float* direction,
    const float* inverse, const float* weight, float* x0) {
  const float beta =
      (float)(guarded_ratio(rho[0], rho_previous[0]) * guarded_ratio(alpha[0], omega[0]));
  const float w = (float)omega[0], jw = inverse ? weight[0] : 0.f;
  for (int node = blockIdx.x * blockDim.x + threadIdx.x; node < nodes;
       node += gridDim.x * blockDim.x) {
    float value[3];
#pragma unroll
    for (int a = 0; a < 3; ++a) {
      const int i = 3 * node + a;
      value[a] = residual[i] + beta * (direction[i] - w * previous_product[i]);
      direction[i] = value[a];
    }
    if (!inverse) continue;
    const float* row = inverse + 9LL * node;
#pragma unroll
    for (int a = 0; a < 3; ++a) {
      float sum = 0.f;
#pragma unroll
      for (int c = 0; c < 3; ++c) sum += row[3 * a + c] * value[c];
      x0[3 * node + a] = jw * sum;
    }
  }
}

// s = r - alpha v; ss = s . s; then the fine zero-guess sweep x0 = weight D^-1 s.
extern "C" __global__ void __launch_bounds__(THREADS) k32_intermediate_jacobi(
    int nodes, const float* residual, const float* product, const double* alpha,
    float* intermediate, const float* inverse, const float* weight, float* x0,
    double* partials, unsigned int* counter, double* ss) {
  __shared__ double shared[WARPS];
  __shared__ bool is_last;
  const float a_ = (float)alpha[0], jw = inverse ? weight[0] : 0.f;
  float local = 0.f;
  for (int node = blockIdx.x * blockDim.x + threadIdx.x; node < nodes;
       node += gridDim.x * blockDim.x) {
    float value[3];
#pragma unroll
    for (int a = 0; a < 3; ++a) {
      const int i = 3 * node + a;
      value[a] = residual[i] - a_ * product[i];
      intermediate[i] = value[a];
      local = fmaf(value[a], value[a], local);
    }
    if (!inverse) continue;
    const float* row = inverse + 9LL * node;
#pragma unroll
    for (int a = 0; a < 3; ++a) {
      float sum = 0.f;
#pragma unroll
      for (int c = 0; c < 3; ++c) sum += row[3 * a + c] * value[c];
      x0[3 * node + a] = jw * sum;
    }
  }
  const double total = block_sum_f(local, shared);
  if (threadIdx.x == 0) partials[blockIdx.x] = total;
  if (!is_last_block(counter, &is_last)) return;
  const double sum = sum_partials_d(partials, gridDim.x);
  if (threadIdx.x == 0) {
    ss[0] = sum;
    *counter = 0;
  }
}

// coefficients = F^T x (FP32 factor and vector; FP32 warp sums, FP64 block partials and
// fixed-order final sums). Warp per node; lanes over modes (rank <= 64).
extern "C" __global__ void __launch_bounds__(THREADS) k32_lowrank_project(
    int nodes, int rank, const float* factor, const unsigned char* node_nonzero,
    const float* x, double* partials, float* coefficients, unsigned int* counter) {
  __shared__ float shared[WARPS][64];
  __shared__ bool is_last;
  const int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
  float acc0 = 0.f, acc1 = 0.f;
  for (int node = blockIdx.x * WARPS + warp; node < nodes; node += gridDim.x * WARPS) {
    if (!node_nonzero[node]) continue;
#pragma unroll
    for (int c = 0; c < 3; ++c) {
      const int row = 3 * node + c;
      const float value = x[row];
      const float* f = factor + (long long)row * rank;
      if (lane < rank) acc0 = fmaf(f[lane], value, acc0);
      if (lane + 32 < rank) acc1 = fmaf(f[lane + 32], value, acc1);
    }
  }
  shared[warp][lane] = acc0;
  shared[warp][lane + 32] = acc1;
  __syncthreads();
  for (int m = threadIdx.x; m < rank; m += THREADS) {
    double total = 0.;
    for (int w = 0; w < WARPS; ++w) total += (double)shared[w][m];
    partials[blockIdx.x * rank + m] = total;
  }
  __threadfence();
  __syncthreads();
  if (!is_last_block(counter, &is_last)) return;
  for (int m = warp; m < rank; m += WARPS) {
    double total = 0.;
    for (int b = lane; b < gridDim.x; b += 32) total += partials[b * rank + m];
    total = warp_sum_d(total);
    if (lane == 0) coefficients[m] = (float)total;
  }
  if (threadIdx.x == 0) *counter = 0;
}

// acc[a] += sum over the node's dense 3x3 FP32 blocks (one block per lane step).
__device__ __forceinline__ void node_blocks_f(
    int node, const int* noff, const int* nbr, const float* values, const float* x, int sub,
    float acc[3]) {
  const int k0 = noff[node], degree = noff[node + 1] - k0;
  const int rowlen = 3 * degree;
  const float* v = values + 9LL * k0;
  for (int j = sub; j < degree; j += NODE_LANES) {
    const float* xj = x + 3 * nbr[k0 + j];
    const float x0 = xj[0], x1 = xj[1], x2 = xj[2];
#pragma unroll
    for (int a = 0; a < 3; ++a) {
      const float* p = v + a * rowlen + 3 * j;
      acc[a] = fmaf(p[2], x2, fmaf(p[1], x1, fmaf(p[0], x0, acc[a])));
    }
  }
}

// out = A_el x + A_b x + F c (FP32), then the mode-specific dot products and BiCGSTAB scalar:
// mode 0: alpha = active ? rho / (shadow . out) : 0
// mode 1: omega = active && ss > threshold ? (out . s) / (out . out) : 0
extern "C" __global__ void __launch_bounds__(THREADS) k32_apply(
    int nodes, int rank, const int* el_noff, const int* el_nbr, const float* el_values,
    const int* b_noff, const int* b_nbr, const float* b_values, const float* factor,
    const unsigned char* node_nonzero, const float* coefficients, const float* x, float* out,
    int mode, const float* other, double* partials, unsigned int* counter, const double* rho,
    const double* residual_squared, const double* threshold, const double* ss,
    double* scalar_out) {
  __shared__ double shared[WARPS];
  __shared__ bool is_last;
  const int lane = threadIdx.x % 32, sub = lane % NODE_LANES;
  const int stride = gridDim.x * (THREADS / NODE_LANES);
  float dot0 = 0.f, dot1 = 0.f;
  for (int first = (blockIdx.x * THREADS + threadIdx.x - lane) / NODE_LANES; first < nodes;
       first += stride) {
    const int node = first + lane / NODE_LANES;
    const bool valid = node < nodes;
    float acc[3] = {0.f, 0.f, 0.f};
    if (valid) {
      node_blocks_f(node, el_noff, el_nbr, el_values, x, sub, acc);
      if (b_noff) node_blocks_f(node, b_noff, b_nbr, b_values, x, sub, acc);
      if (factor && node_nonzero[node]) {
#pragma unroll
        for (int a = 0; a < 3; ++a) {
          const float* f = factor + (long long)(3 * node + a) * rank;
          for (int k = sub; k < rank; k += NODE_LANES) acc[a] = fmaf(f[k], coefficients[k], acc[a]);
        }
      }
    }
#pragma unroll
    for (int a = 0; a < 3; ++a)
      for (int d = NODE_LANES / 2; d > 0; d >>= 1)
        acc[a] += __shfl_xor_sync(0xffffffff, acc[a], d);
    if (valid && sub < 3) {
      const float value = sub == 0 ? acc[0] : sub == 1 ? acc[1] : acc[2];
      const int row = 3 * node + sub;
      out[row] = value;
      dot0 = fmaf(other[row], value, dot0);
      if (mode == 1) dot1 = fmaf(value, value, dot1);
    }
  }
  const double total0 = block_sum_f(dot0, shared);
  const double total1 = mode == 1 ? block_sum_f(dot1, shared) : 0.;
  if (threadIdx.x == 0) {
    partials[blockIdx.x] = total0;
    partials[gridDim.x + blockIdx.x] = total1;
  }
  if (!is_last_block(counter, &is_last)) return;
  const double sum0 = sum_partials_d(partials, gridDim.x);
  const double sum1 = mode == 1 ? sum_partials_d(partials + gridDim.x, gridDim.x) : 0.;
  if (threadIdx.x == 0) {
    const bool active = residual_squared[0] > threshold[0];
    if (mode == 0)
      scalar_out[0] = active ? guarded_ratio(rho[0], sum0) : 0.;
    else
      scalar_out[0] = active && ss[0] > threshold[0] ? guarded_ratio(sum0, sum1) : 0.;
    *counter = 0;
  }
}

// x += alpha p + omega s_hat; r = s - omega t; then rho, rr and the loop condition.
extern "C" __global__ void __launch_bounds__(THREADS) k32_update(
    int count, const float* preconditioned, const float* second, const float* intermediate,
    const float* second_product, const float* shadow, const double* alpha, const double* omega,
    float* solution, float* residual, double* partials, unsigned int* counter, double* rho,
    double* rho_previous, double* residual_squared, const double* threshold, int* iteration,
    int maximum_iterations, int set_condition, unsigned long long handle) {
  __shared__ double shared[WARPS];
  __shared__ bool is_last;
  const float a_ = (float)alpha[0], w = (float)omega[0];
  float rr = 0.f, rs = 0.f;
  for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < count; i += gridDim.x * blockDim.x) {
    solution[i] = (solution[i] + a_ * preconditioned[i]) + w * second[i];
    const float r = intermediate[i] - w * second_product[i];
    residual[i] = r;
    rr = fmaf(r, r, rr);
    rs = fmaf(shadow[i], r, rs);
  }
  const double total_rr = block_sum_f(rr, shared);
  const double total_rs = block_sum_f(rs, shared);
  if (threadIdx.x == 0) {
    partials[blockIdx.x] = total_rr;
    partials[gridDim.x + blockIdx.x] = total_rs;
  }
  if (!is_last_block(counter, &is_last)) return;
  const double sum_rr = sum_partials_d(partials, gridDim.x);
  const double sum_rs = sum_partials_d(partials + gridDim.x, gridDim.x);
  if (threadIdx.x == 0) {
    rho_previous[0] = rho[0];
    rho[0] = sum_rs;
    residual_squared[0] = sum_rr;
    *counter = 0;
    if (set_condition) {
      ++iteration[0];
      cudaGraphSetConditional(handle, iteration[0] < maximum_iterations && sum_rr > threshold[0]);
    }
  }
}

// ------------------------------------------------------------------------------ suffix

// Refinement: FP64 solution += ||r|| * x (the normalised FP32 correction).
extern "C" __global__ void __launch_bounds__(THREADS) k32_add_solution(
    int count, const float* x, const double* scale, double* out) {
  const double norm = scale[0];
  for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < count; i += gridDim.x * blockDim.x)
    out[i] += norm * (double)x[i];
}

// FP64 solution = ||rhs|| * x (the normalised FP32 solution).
extern "C" __global__ void __launch_bounds__(THREADS) k32_solution(
    int count, const float* x, const double* scale, double* out) {
  const double norm = scale[0];
  for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < count; i += gridDim.x * blockDim.x)
    out[i] = norm * (double)x[i];
}
