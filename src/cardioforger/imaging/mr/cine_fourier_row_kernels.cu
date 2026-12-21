// One block owns 32 columns of one receive channel. Coalesced x loads;
// eight independent y sums meet in shared memory before the readout FFT.
extern "C" __global__ void fourier_row(
    const float2* image, const float2* sensitivities, const float2* weights,
    float2* out, int ny, int nx, int fixed_row, const long long* dynamic_row) {
    __shared__ float2 partial[8][32];
    const int x = blockIdx.x * 32 + threadIdx.x;
    const int row = dynamic_row ? (int)dynamic_row[0] : fixed_row;
    float real = 0.f, imag = 0.f;
    if (x < nx && row >= 0 && row < ny) {
        for (int y=threadIdx.y; y<ny; y+=8) {
            const float2 a = image[y*nx+x];
            const float2 b = sensitivities[(blockIdx.y*ny+y)*nx+x];
            const float2 w = weights[row*ny+y];
            const float pr = a.x*b.x - a.y*b.y;
            const float pi = a.x*b.y + a.y*b.x;
            real += pr*w.x - pi*w.y;
            imag += pr*w.y + pi*w.x;
        }
    }
    partial[threadIdx.y][threadIdx.x] = make_float2(real, imag);
    __syncthreads();
    for (int stride=4; stride>0; stride/=2) {
        if (threadIdx.y < stride) {
            const float2 other = partial[threadIdx.y+stride][threadIdx.x];
            partial[threadIdx.y][threadIdx.x].x += other.x;
            partial[threadIdx.y][threadIdx.x].y += other.y;
        }
        __syncthreads();
    }
    if (threadIdx.y == 0 && x < nx)
        out[blockIdx.y*nx+x] = partial[0][threadIdx.x];
}
