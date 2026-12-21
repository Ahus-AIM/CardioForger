"""Sync-free 3x3 Kabsch rotation on the current Torch CUDA stream.

``torch.linalg.svd`` checks its LAPACK info on the host, so every call drains the
stream. This single-thread kernel returns the same proper rotation
``U diag(1, 1, det(U V^T)) V^T`` of ``H = U S V^T`` without a host read: cyclic
Jacobi eigenvectors of ``H^T H`` give right vectors ``v1, v2`` (largest first),
``v3 = v1 x v2``, ``u1, u2`` by Gram-Schmidt of ``H v1, H v2`` and ``u3 = u1 x u2``.
With proper ``U`` and ``V`` the Kabsch sign correction is implicit, ``R = U V^T``.
Agreement with the LAPACK path is at rounding level (checked in the tests).
"""

import numpy as np
import torch

_SOURCE = r"""
extern "C" __global__ void kabsch3(const double* __restrict__ h, double* __restrict__ r) {
  if (blockIdx.x != 0 || threadIdx.x != 0) return;
  double H[3][3], A[3][3], V[3][3];
  for (int i = 0; i < 3; ++i) for (int j = 0; j < 3; ++j) H[i][j] = h[3 * i + j];
  for (int i = 0; i < 3; ++i)
    for (int j = 0; j < 3; ++j) {
      A[i][j] = H[0][i] * H[0][j] + H[1][i] * H[1][j] + H[2][i] * H[2][j];
      V[i][j] = (i == j) ? 1.0 : 0.0;
    }
  // Cyclic Jacobi on the symmetric A = H^T H (Rutishauser rotations).
  for (int sweep = 0; sweep < 32; ++sweep) {
    double off = A[0][1] * A[0][1] + A[0][2] * A[0][2] + A[1][2] * A[1][2];
    double diag = A[0][0] * A[0][0] + A[1][1] * A[1][1] + A[2][2] * A[2][2];
    if (off <= 1e-34 * diag) break;
    for (int p = 0; p < 2; ++p)
      for (int q = p + 1; q < 3; ++q) {
        double apq = A[p][q];
        if (apq == 0.0) continue;
        double theta = (A[q][q] - A[p][p]) / (2.0 * apq);
        double t = (theta >= 0.0 ? 1.0 : -1.0) / (fabs(theta) + sqrt(theta * theta + 1.0));
        double c = 1.0 / sqrt(t * t + 1.0), s = t * c;
        for (int k = 0; k < 3; ++k) {
          double akp = A[k][p], akq = A[k][q];
          A[k][p] = c * akp - s * akq;
          A[k][q] = s * akp + c * akq;
        }
        for (int k = 0; k < 3; ++k) {
          double apk = A[p][k], aqk = A[q][k];
          A[p][k] = c * apk - s * aqk;
          A[q][k] = s * apk + c * aqk;
        }
        A[p][q] = A[q][p] = 0.0;
        for (int k = 0; k < 3; ++k) {
          double vkp = V[k][p], vkq = V[k][q];
          V[k][p] = c * vkp - s * vkq;
          V[k][q] = s * vkp + c * vkq;
        }
      }
  }
  int order[3] = {0, 1, 2};
  for (int i = 0; i < 2; ++i)
    for (int j = 0; j < 2 - i; ++j)
      if (A[order[j]][order[j]] < A[order[j + 1]][order[j + 1]]) {
        int tmp = order[j]; order[j] = order[j + 1]; order[j + 1] = tmp;
      }
  double v1[3], v2[3], v3[3], u1[3], u2[3], u3[3];
  for (int k = 0; k < 3; ++k) { v1[k] = V[k][order[0]]; v2[k] = V[k][order[1]]; }
  double n1 = sqrt(v1[0] * v1[0] + v1[1] * v1[1] + v1[2] * v1[2]);
  for (int k = 0; k < 3; ++k) v1[k] /= n1;
  double d12 = v1[0] * v2[0] + v1[1] * v2[1] + v1[2] * v2[2];
  for (int k = 0; k < 3; ++k) v2[k] -= d12 * v1[k];
  double n2 = sqrt(v2[0] * v2[0] + v2[1] * v2[1] + v2[2] * v2[2]);
  for (int k = 0; k < 3; ++k) v2[k] /= n2;
  v3[0] = v1[1] * v2[2] - v1[2] * v2[1];
  v3[1] = v1[2] * v2[0] - v1[0] * v2[2];
  v3[2] = v1[0] * v2[1] - v1[1] * v2[0];
  for (int k = 0; k < 3; ++k) {
    u1[k] = H[k][0] * v1[0] + H[k][1] * v1[1] + H[k][2] * v1[2];
    u2[k] = H[k][0] * v2[0] + H[k][1] * v2[1] + H[k][2] * v2[2];
  }
  double m1 = sqrt(u1[0] * u1[0] + u1[1] * u1[1] + u1[2] * u1[2]);
  for (int k = 0; k < 3; ++k) u1[k] /= m1;
  double e12 = u1[0] * u2[0] + u1[1] * u2[1] + u1[2] * u2[2];
  for (int k = 0; k < 3; ++k) u2[k] -= e12 * u1[k];
  double m2 = sqrt(u2[0] * u2[0] + u2[1] * u2[1] + u2[2] * u2[2]);
  if (!(m2 > 1e-300 * m1)) {
    // Rank-one H: any unit vector normal to u1 completes a proper frame.
    int k0 = fabs(u1[0]) < fabs(u1[1]) ? (fabs(u1[0]) < fabs(u1[2]) ? 0 : 2)
                                       : (fabs(u1[1]) < fabs(u1[2]) ? 1 : 2);
    double e[3] = {0.0, 0.0, 0.0};
    e[k0] = 1.0;
    for (int k = 0; k < 3; ++k) u2[k] = e[k] - u1[k0] * u1[k];
    m2 = sqrt(u2[0] * u2[0] + u2[1] * u2[1] + u2[2] * u2[2]);
  }
  for (int k = 0; k < 3; ++k) u2[k] /= m2;
  u3[0] = u1[1] * u2[2] - u1[2] * u2[1];
  u3[1] = u1[2] * u2[0] - u1[0] * u2[2];
  u3[2] = u1[0] * u2[1] - u1[1] * u2[0];
  for (int i = 0; i < 3; ++i)
    for (int j = 0; j < 3; ++j)
      r[3 * i + j] = u1[i] * v1[j] + u2[i] * v2[j] + u3[i] * v3[j];
}
"""

_FUNCTION = {}


def kabsch_rotation(h):
    """Proper rotation ``R`` with ``R = U diag(1, 1, det(U V^T)) V^T`` for ``H = U S V^T``.

    ``h`` is a float64 CUDA tensor of shape (3, 3); the result is a new (3, 3) tensor
    written on the current Torch stream (graph capturable, no host synchronization).
    """
    import cupy

    if h.shape != (3, 3) or h.dtype != torch.float64 or not h.is_cuda:
        raise ValueError("kabsch_rotation expects a float64 CUDA 3x3 matrix")
    h = h.contiguous()
    out = torch.empty_like(h)
    device = h.device
    with (
        cupy.cuda.Device(device.index),
        cupy.cuda.ExternalStream(torch.cuda.current_stream(device).cuda_stream),
    ):
        function = _FUNCTION.get(device.index)
        if function is None:
            module = cupy.RawModule(code=_SOURCE, options=("--std=c++17", "--fmad=false"))
            function = _FUNCTION[device.index] = module.get_function("kabsch3")
        function((1,), (1,), (np.uint64(h.data_ptr()), np.uint64(out.data_ptr())))
    return out
