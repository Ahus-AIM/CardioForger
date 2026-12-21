// Vern7 is not FSAL. The start derivative can still be reused for a retry.
namespace right_shell {
template<int N, class Rhs>
__device__ void solve_vern7(const double* initial, double* out, double target, double max_dt,
                      double rtol, double atol, Rhs rhs, long long* stats) {
    double y[N], trial[N], k[Vern7::stages][N], next[N];
    for (int i = 0; i < N; ++i) y[i] = initial[i];

    int attempts = 0, accepted = 0, rejected = 0, evaluations = 0, status = 0;
    double t = 0, dt = fmin(2e-6, max_dt), previous = 1;
    bool need_start_rate = true;
    while (t < target && attempts < 16384) {
        const double remaining = target - t;
        const double h = fmin(dt, remaining);
        if (!(h > 0) || !(t + h > t) || !isfinite(h)) {
            status = 2;
            break;
        }
        if (need_start_rate) {
            rhs(t, y, k[0]);
            ++evaluations;
            for (int i = 0; i < N; ++i) {
                if (!isfinite(y[i]) || !isfinite(k[0][i])) status = 3;
            }
            if (status) break;
            need_start_rate = false;
        }
        ++attempts;
        cardiac_rk::build_stages<1, Vern7, N, double>(t, h, y, trial, k, rhs);
        evaluations += Vern7::stages - 1;

        double squared = 0;
        bool finite = true;
        for (int i = 0; i < N; ++i) {
            double rate = 0;
            #pragma unroll
            for (int stage = 0; stage < Vern7::stages; ++stage) {
                rate += Vern7::b(stage) * k[stage][i];
            }
            next[i] = y[i] + h * rate;
            double error = 0;
            // Subtract a common derivative to preserve zero error on a
            // constant RHS despite rounded embedded weights summing to zero.
            #pragma unroll
            for (int stage = 1; stage < Vern7::stages; ++stage) {
                error += Vern7::e(stage) * (k[stage][i] - k[0][i]);
            }
            const double scale = atol * rhs.scale(i) + rtol * fmax(fabs(y[i]), fabs(next[i]));
            const double ratio = h * error / scale;
            squared += ratio * ratio;
            finite = finite && isfinite(next[i]) && isfinite(ratio)
                            && isfinite(k[Vern7::stages - 1][i]);
        }
        const double norm = sqrt(squared / N);
        finite = finite && isfinite(norm);
        const bool keep = finite && norm < 1;
        const double inverse = finite ? 1 / norm : 0;
        double factor = .2;
        if (finite) {
            factor = .9 * pow(inverse, .7 / Vern7::order) * pow(previous, -.4 / Vern7::order);
            factor = fmin(keep ? 10. : .9, fmax(keep ? 1. : .2, factor));
        }
        dt = fmin(h * factor, max_dt);
        if (!keep) {
            ++rejected;
            continue;
        }

        ++accepted;
        t = h == remaining ? target : t + h;
        rhs.accepted(t, next);
        for (int i = 0; i < N; ++i) y[i] = next[i];
        need_start_rate = true;
        previous = isfinite(inverse) && inverse != 0 ? inverse : 1;
    }
    if (!status && t < target) status = 1;
    for (int i = 0; i < N; ++i) out[i] = status ? nan("") : y[i];
    stats[0] = attempts;
    stats[1] = accepted;
    stats[2] = rejected;
    stats[3] = status;
    stats[4] = evaluations;
    stats[5] = 0;
}
}  // namespace right_shell
