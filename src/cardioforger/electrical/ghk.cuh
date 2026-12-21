
// Independent analytic GHK policy: all inputs/results and operations are FP64.
__device__ double ghk_analytic(double x, double a, double b, double zF) {
  if (x == 0.0) return zF * (a - b);
  if (fabs(x) <= 1.0)
    return zF * ((a - b) * (x / expm1(x)) + a * x);
  if (x > 0.0)
    return zF * (x * (a - b * exp(-x)) / (-expm1(-x)));
  return zF * (x * (a * exp(x) - b) / expm1(x));
}
