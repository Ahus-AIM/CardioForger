// Execution equivalent of spins.deposit_into; coordinates remain its Torch stencil.
extern "C" __global__ void deposit_bilinear(
    const bool* keep, const long long* c0, const long long* r0,
    const float* fc, const float* fr, const float* signal,
    const void* weight, float* flat, float* count,
    long long n, int ny, int nx, int weighted, int counted) {
  for (long long p = (long long)blockIdx.x * blockDim.x + threadIdx.x;
       p < n; p += (long long)blockDim.x * gridDim.x) {
    float scale = (float)keep[p];
    if (weighted) {
      float w = weighted == 1 ? (float)((const bool*)weight)[p] : ((const float*)weight)[p];
      scale = scale * w;
    }
    for (int dr = 0; dr < 2; ++dr) {
      for (int dc = 0; dc < 2; ++dc) {
        float kernel = (dr ? fr[p] : 1.f - fr[p]) * (dc ? fc[p] : 1.f - fc[p]);
        long long r = r0[p] + dr, c = c0[p] + dc;
        bool ok = r >= 0 && r < ny && c >= 0 && c < nx;
        long long index = min(max(r, (long long)0), (long long)ny - 1) * nx
                      + min(max(c, (long long)0), (long long)nx - 1);
        float w = (kernel * (float)ok) * scale;
        // Preserve IEEE nonfinite products while avoiding zero-valued atomics.
        float re = signal[2*p] * w, im = signal[2*p+1] * w;
        if (re != 0.f) atomicAdd(flat + 2*index, re);
        if (im != 0.f) atomicAdd(flat + 2*index + 1, im);
        if (counted && w != 0.f) atomicAdd(count + index, w);
      }
    }
  }
}

// Separate RF/relaxation products match the Torch operation order, without FMA.
extern "C" __global__ void bloch_rf_relax(
    const float* m, const bool* excited, const float* e1, const float* e2,
    const float* m0, float* out, long long n, int s1, int s2, int s0,
    float ca, float sa) {
  for (long long p = (long long)blockIdx.x * blockDim.x + threadIdx.x;
       p < n; p += (long long)blockDim.x * gridDim.x) {
    float x = m[3*p], y = m[3*p+1], z = m[3*p+2];
    float ry = y * ca - z * sa, rz = y * sa + z * ca;
    if (excited[p]) { y = ry; z = rz; }
    float equilibrium = m0[s0*p];
    out[3*p] = x * e2[s2*p];
    out[3*p+1] = y * e2[s2*p];
    out[3*p+2] = equilibrium + (z - equilibrium) * e1[s1*p];
  }
}

extern "C" __global__ void bloch_relax(
    const float* m, const float* e1, const float* e2, const float* m0,
    float* out, long long n, int s1, int s2, int s0) {
  for (long long p = (long long)blockIdx.x * blockDim.x + threadIdx.x;
       p < n; p += (long long)blockDim.x * gridDim.x) {
    float equilibrium = m0[s0*p];
    out[3*p] = m[3*p] * e2[s2*p];
    out[3*p+1] = m[3*p+1] * e2[s2*p];
    out[3*p+2] = equilibrium + (m[3*p+2] - equilibrium) * e1[s1*p];
  }
}

// Retain Torch's normalized-grid arithmetic and reversed XYZ order without intermediates.
extern "C" __global__ void particle_grid(
    const float* positions, const float* low, const float* factor,
    float* grid, long long n) {
  for (long long i=(long long)blockIdx.x*blockDim.x+threadIdx.x;
       i<3*n; i+=(long long)blockDim.x*gridDim.x) {
    int a=i%3;
    grid[i]=(positions[i-a+(2-a)]-low[2-a])*factor[2-a]-1.f;
  }
}
