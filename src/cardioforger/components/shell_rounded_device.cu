// Fused post-force substep of the rounded (native-root) shell executor.
// Same equations and FP32/FP64 split as RoundedGraphRunner._substep with the
// hybrid_fast contact damping; only the launch structure changes (fewer, larger
// per-vertex kernels instead of ~50 elementwise Torch kernels per substep).
// Compile with --fmad=false: every product/sum below is a separate IEEE op in the
// reference's order. Reductions over contact candidates, neighbours and corners are
// sequential (the reference's Torch reductions may associate differently: roundoff).
#include <cuda_runtime.h>

// Wall force + explicit velocity update + support projection; zero both contact deltas.
// Mirrors wall_gradient (shell_rounded_wall.cu) and the Torch velocity update.
extern "C" __global__ void k_wall_velocity(
    int count, int nodes, float half_stiffness, double dt, double damping_divisor,
    const float* signed_distance, const float* distance_gradient, const float* area,
    const float* thickness, const unsigned char* fixed, const unsigned char* start_inside,
    const double* start_distance, const float* half_thickness, const double* path_bound,
    const float* core_force, const double* mass, const double* v_in,
    double* velocity, unsigned char* active, double* delta1, double* delta2) {
    for (int q = blockIdx.x * blockDim.x + threadIdx.x; q < count; q += gridDim.x * blockDim.x) {
        int node = q % nodes;
        float raw = 0.5f * thickness[node] - signed_distance[q];
        bool inactive = start_inside[q] && start_distance[q] > half_thickness[node] + path_bound[q];
        active[q] = (signed_distance[q] < 0.5f * thickness[node]) && !fixed[node] && !inactive;
        float pen = raw >= 0.0f ? raw : 0.0f;
        if (inactive) pen = 0.0f;
        float g = half_stiffness * (fixed[node] ? 0.0f : 1.0f);
        g = g * area[node];
        g = g * (2.0f * pen);
        if (inactive) g = 0.0f;
        if (!(raw >= 0.0f)) g = 0.0f;
        g = -g;
        double m = mass[node];
        for (int axis = 0; axis < 3; ++axis) {
            float wall = g * distance_gradient[3 * q + axis];
            float force = core_force[3 * q + axis] - wall;
            double accel = (double)force / m;
            double value = (v_in[3 * q + axis] + dt * accel) / damping_divisor;
            velocity[3 * q + axis] = fixed[node] ? 0.0 : value;
            delta1[3 * q + axis] = 0.0;
            delta2[3 * q + axis] = 0.0;
        }
    }
}

// velocity += sum_k impulse / m; velocity += delta / m; optional support projection.
// One warp per vertex (k <= 32): lane j holds candidate j, tree reduction by shuffles.
extern "C" __global__ void k_contact_apply(
    int count, int nodes, int k, int project, const unsigned char* fixed, const double* mass,
    const double* impulse, const double* delta, double* velocity) {
    int lane = threadIdx.x & 31;
    int warps = (gridDim.x * blockDim.x) >> 5;
    for (int q = (blockIdx.x * blockDim.x + threadIdx.x) >> 5; q < count; q += warps) {
        int node = q % nodes;
        double s[3] = {0.0, 0.0, 0.0};
        if (lane < k) {
            const double* row = impulse + ((size_t)q * k + lane) * 3;
            s[0] = row[0];
            s[1] = row[1];
            s[2] = row[2];
        }
        for (int offset = 16; offset > 0; offset >>= 1)
            for (int axis = 0; axis < 3; ++axis)
                s[axis] += __shfl_down_sync(0xffffffffu, s[axis], offset);
        double r0 = __shfl_sync(0xffffffffu, s[0], 0);
        double r1 = __shfl_sync(0xffffffffu, s[1], 0);
        double r2 = __shfl_sync(0xffffffffu, s[2], 0);
        if (lane < 3) {
            int axis = lane;
            double sum = axis == 0 ? r0 : (axis == 1 ? r1 : r2);
            double m = mass[node];
            double value = velocity[3 * q + axis] + sum / m;
            value = value + delta[3 * q + axis] / m;
            if (project && fixed[node]) value = 0.0;
            velocity[3 * q + axis] = value;
        }
    }
}

// Edge viscosity (vertex-owned neighbour mean), support projection, root normal
// damping on the substep's closest pairs, support projection, explicit position
// update and the wall coverage path. Reads ``velocity`` of every neighbour; writes
// ``v_out`` and the own vertex of ``x`` / ``path_bound`` only.
extern "C" __global__ void k_visc_root_position(
    int count, int nodes, double viscosity_dt, double theta, double dt,
    const int* nb_ptr, const int* nb_col, const double* degree, const unsigned char* fixed,
    const double* velocity, const unsigned char* active, const long long* faces,
    const float* weights, const float* normal, const long long* wall_triangles,
    const double* wall_velocity, double* x, double* v_out, double* path_bound) {
    // Four lanes per vertex (lane 3 idle), aligned inside a warp.
    int slot = threadIdx.x & 3;
    int axis = slot < 3 ? slot : 0;
    int groups = (gridDim.x * blockDim.x) >> 2;
    for (int q = (blockIdx.x * blockDim.x + threadIdx.x) >> 2; q < count; q += groups) {
        // Uniform per group; a whole warp exits the loop together only when q >= count
        // for all its groups, so shuffles stay inside fully active groups.
        bool valid = q < count;
        int node = valid ? q % nodes : 0;
        int b = valid ? q / nodes : 0;
        double value = 0.0, term = 0.0, position = 0.0, moved = 0.0;
        if (valid) {
            const double* vb = velocity + (size_t)b * 3 * nodes;
            double sum = 0.0;
            for (int e = nb_ptr[node]; e < nb_ptr[node + 1]; ++e) sum += vb[3 * nb_col[e] + axis];
            double mean = sum / degree[node];
            double own = velocity[3 * q + axis];
            value = own + viscosity_dt * (mean - own);
            value = fixed[node] ? 0.0 : value;
            long long face = faces[q];
            double p0 = wall_velocity[3 * wall_triangles[3 * face] + axis] * (double)weights[3 * q];
            double p1 =
                wall_velocity[3 * wall_triangles[3 * face + 1] + axis] * (double)weights[3 * q + 1];
            double p2 =
                wall_velocity[3 * wall_triangles[3 * face + 2] + axis] * (double)weights[3 * q + 2];
            double wv = (p0 + p1) + p2;
            term = slot < 3 ? (value - wv) * (double)normal[3 * q + axis] : 0.0;
        }
        unsigned mask = 0xfu << (threadIdx.x & 28);
        double t0 = __shfl_sync(mask, term, 0, 4);
        double t1 = __shfl_sync(mask, term, 1, 4);
        double t2 = __shfl_sync(mask, term, 2, 4);
        if (valid && slot < 3) {
            double dot = (t0 + t1) + t2;
            double relative = dot * (double)normal[3 * q + axis];
            double masked = active[q] ? relative : 0.0;
            value = value - theta * masked;
            value = fixed[node] ? 0.0 : value;
            position = x[3 * q + axis] + dt * value;
            moved = position - x[3 * q + axis];
        }
        double m0 = __shfl_sync(mask, moved, 0, 4);
        double m1 = __shfl_sync(mask, moved, 1, 4);
        double m2 = __shfl_sync(mask, moved, 2, 4);
        if (valid && slot < 3) {
            x[3 * q + axis] = position;
            v_out[3 * q + axis] = value;
            if (slot == 0) path_bound[q] += sqrt((m0 * m0 + m1 * m1) + m2 * m2);
        }
    }
}
