"""Seeded smooth random fields for anatomical variation and tissue texture (imaging only).

``smooth_field`` is a stationary Gaussian-like field with zero mean and unit variance, built
from random Fourier features: ``n(x) = sqrt(2 / M) sum_k cos(w_k . x + phi_k)`` with
``w_k ~ N(0, I / correlation^2)`` and ``phi_k ~ U(0, 2 pi)``, whose covariance is
``exp(-|dx|^2 / (2 correlation^2))`` in expectation over the features. Evaluate it at reference
(material) positions so the pattern rides the tissue. The features are drawn on the CPU from
the seed, so the same seed gives the same field on every device. More than ``CHUNK`` points
are evaluated in chunks (bounded memory).

``anisotropy = (direction, stretch)`` multiplies the correlation length along a direction by
``stretch``:

- one global unit direction (3,): the points are scaled along it (any ``stretch > 0``);
- a local axis per point, (N, 3) directions or (N, 3, 3) symmetric axis tensors (``f f^T`` or
  an interpolation of such, which blends neighboring directions and ignores the sign of
  ``f``), ``stretch >= 1``: the isotropic features are importance weighted toward the target
  spectrum ``exp(-(L^2 (w.f)^2 + l^2 |w_perp|^2) / 2)`` with
  ``a_k(x) = exp(-(L^2 - l^2) w_k^T A(x) w_k / 4)``, normalized per point by
  ``sqrt(mean_k a_k^2)`` so the variance over feature phases is exactly one. The phases never
  involve the axis, so a direction field that varies in space adds no spurious frequencies.
  About ``M / stretch`` features carry weight, so the default count is
  ``FEATURES * ceil(stretch)``.
"""

import math

import torch

FEATURES = 256
CHUNK = 1 << 16


def _features(seed, count, correlation_m, device):
    generator = torch.Generator().manual_seed(int(seed))
    omega = torch.randn(count, 3, generator=generator, dtype=torch.float64) / correlation_m
    phase = 2 * math.pi * torch.rand(count, generator=generator, dtype=torch.float64)
    return omega.to(device), phase.to(device)


def smooth_field(
    points, *, correlation_m, seed, anisotropy=None, device=None, features=None, backend="auto"
):
    """Field values (N,) float64 at ``points`` (N, 3) metres, on ``device`` (default: theirs)."""
    if not correlation_m > 0:
        raise ValueError("correlation_m must be positive")
    if backend not in ("auto", "torch", "fused"):
        raise ValueError("field backend must be auto, torch or fused")
    points = torch.as_tensor(points, dtype=torch.float64, device=device)
    fused = backend != "torch" and points.is_cuda and not points.requires_grad
    if backend == "fused" and not fused:
        raise ValueError("fused random fields need CUDA points without autograd")
    if anisotropy is not None:
        direction, stretch = anisotropy
        d = torch.as_tensor(direction, dtype=torch.float64, device=points.device)
        if d.requires_grad:
            if backend == "fused":
                raise ValueError("fused random fields do not support axis autograd")
            fused = False
        if d.ndim > 1:
            return _local(points, correlation_m, seed, d, float(stretch), features, fused=fused)
        if not stretch > 0:
            raise ValueError("anisotropy stretch must be positive")
        d = d / d.norm()
        points = points - (1 - 1 / stretch) * (points @ d)[:, None] * d
    count = features or FEATURES
    omega, phase = _features(seed, count, correlation_m, points.device)
    if fused:
        from .fields_cuda import evaluate

        return evaluate(points, omega, phase)
    scale = math.sqrt(2 / count)
    if len(points) <= CHUNK:
        return scale * torch.cos(points @ omega.T + phase).sum(1)
    return torch.cat([scale * torch.cos(b @ omega.T + phase).sum(1) for b in points.split(CHUNK)])


def _local(points, correlation_m, seed, axis, ratio, features, *, fused=False):
    """Per-point axis (see the module docstring)."""
    if not ratio >= 1:
        raise ValueError("a per-point anisotropy needs stretch >= 1")
    if axis.shape not in (points.shape, (len(points), 3, 3)):
        raise ValueError("a per-point anisotropy axis is (N, 3) or (N, 3, 3)")
    count = features or FEATURES * math.ceil(ratio)
    omega, phase = _features(seed, count, correlation_m, points.device)
    scale = math.sqrt(2 / count)
    stretch = (ratio**2 - 1) * correlation_m**2 / 4  # (L^2 - l^2) / 4
    if fused:
        from .fields_cuda import evaluate

        return evaluate(points, omega, phase, axis=axis, stretch=stretch)
    if axis.shape == points.shape:
        axis = axis[:, :, None] * axis[:, None, :]
    outer = omega[:, :, None] * omega[:, None, :]  # (M, 3, 3)
    out = []
    for block, tensor in zip(points.split(CHUNK), axis.split(CHUNK), strict=True):
        weight = torch.exp(-stretch * torch.einsum("nij,mij->nm", tensor, outer))
        norm = weight.square().mean(1).sqrt().clamp(min=1e-300)
        out.append(scale * (weight * torch.cos(block @ omega.T + phase)).sum(1) / norm)
    return torch.cat(out) if out else points.new_zeros(0)
