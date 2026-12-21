extern "C" __global__ void positions(
    const double* vertices, const long long* indices, const double* weights,
    double* output, long long count, long long vertex_count) {
    long long j = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= count * 3) return;
    long long n = j / 3;
    int axis = j % 3;
    double value = 0;
    #pragma unroll
    for (int corner = 0; corner < 4; ++corner) {
        long long id = indices[n * 4 + corner];
        if (id < 0) id += vertex_count;
        // Match CUDA advanced indexing's asynchronous rejection of bad indices.
        if (id < 0 || id >= vertex_count) {
            asm volatile("trap;");
            return;
        }
        value += vertices[id * 3 + axis] * weights[n * 4 + corner];
    }
    output[j] = value;
}
