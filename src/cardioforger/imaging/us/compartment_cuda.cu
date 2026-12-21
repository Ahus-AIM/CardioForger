__device__ inline double metric(const double* point, const double* center, const double* fiber,
                                double parallel2, double perp2) {
    const double x = point[0] - center[0];
    const double y = point[1] - center[1];
    const double z = point[2] - center[2];
    const double along = (x * fiber[0] + y * fiber[1]) + z * fiber[2];
    const double along2 = along * along;
    const double total2 = (x * x + y * y) + z * z;
    const double across2 = fmax(0.0, total2 - along2);
    return along2 / parallel2 + across2 / perp2;
}

__device__ inline double bound(const double* point, const double* limits) {
    double distance2 = 0.0;
    for (int axis = 0; axis < 3; ++axis) {
        const double distance = fmax(0.0, fmax(limits[axis] - point[axis],
                                                point[axis] - limits[axis + 3]));
        distance2 += distance * distance;
    }
    return distance2;
}

extern "C" __global__ void assign_compartments(
    const double* __restrict__ points,
    const double* __restrict__ centres, const double* __restrict__ fibers,
    const double* __restrict__ boxes,
    const int* __restrict__ nodes, const int* __restrict__ indices,
    const int* __restrict__ seed, int count, int node_count,
    int* __restrict__ result, double parallel, double parallel2, double perp2
) {
    const int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= count) {
        return;
    }
    const double* point = points + 3 * row;
    int winner = seed[row];
    double best = metric(point, centres + 3 * winner, fibers + 3 * winner, parallel2, perp2);
    // The anisotropic score is at least distance squared / parallel squared.
    // Keep the same roundoff allowance as the CPU candidate search.
    double radius = sqrt(best) * parallel + 1e-12;
    double radius2 = radius * radius;
    for (int i = 0; i < node_count;) {
        const int* node = nodes + 3 * i;
        if (bound(point, boxes + 6 * i) > radius2) {
            i = node[2];
            continue;
        }
        for (int j = node[0]; j < node[1]; ++j) {
            const int group = indices[j];
            const double score = metric(point, centres + 3 * group, fibers + 3 * group, parallel2, perp2);
            if (score < best || (score == best && group < winner)) {
                best = score;
                winner = group;
                radius = sqrt(best) * parallel + 1e-12;
                radius2 = radius * radius;
            }
        }
        ++i;
    }
    result[row] = winner;
}
