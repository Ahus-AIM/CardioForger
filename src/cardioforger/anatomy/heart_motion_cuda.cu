extern "C" __global__ void gaussian_motion_stencil(
    const float* __restrict__ source, const float* __restrict__ weights,
    float* __restrict__ result, int count, int length, int stride, int radius
) {
    const int index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= count) {
        return;
    }
    const int position = (index / stride) % length;
    float sum = 0.0f;
    for (int offset = -radius; offset <= radius; ++offset) {
        const int neighbor = position + offset;
        const float value = (neighbor >= 0 && neighbor < length)
            ? source[index + offset * stride]
            : 0.0f;
        sum = __fmaf_rn(value, weights[radius + offset], sum);
    }
    result[index] = sum;
}
