"""Sync-free Kabsch kernel agrees with the LAPACK SVD rotation (production CUDA path)."""

import math

import pytest
import torch

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")


def _reference(h):
    u, _, vh = torch.linalg.svd(h)
    correction = torch.diag(torch.stack((h.new_ones(()), h.new_ones(()), torch.linalg.det(u @ vh))))
    return u @ correction @ vh


def _cases():
    generator = torch.Generator().manual_seed(7)
    cases = [torch.randn(3, 3, generator=generator, dtype=torch.float64) for _ in range(200)]
    # Near-planar rings (one tiny singular value) with isotropic and anisotropic spread,
    # rotated and slightly deformed, as for a valve annulus.
    angles = torch.linspace(0, 2 * math.pi, 41, dtype=torch.float64)[:-1]
    for scale in (1.0, 1.0 + 1e-9, 1.3, 3.0):
        ring = torch.stack((scale * angles.cos(), angles.sin(), 1e-4 * (3 * angles).sin()), 1)
        for _ in range(20):
            q, _ = torch.linalg.qr(torch.randn(3, 3, generator=generator, dtype=torch.float64))
            moved = ring @ q.T + 1e-3 * torch.randn(
                ring.shape, generator=generator, dtype=torch.float64
            )
            a, b = ring - ring.mean(0), moved - moved.mean(0)
            cases.append(a.T @ b)
            cases.append(-(a.T @ b))  # reflection branch
    return cases


def test_kabsch_kernel_matches_svd_rotation():
    from cardioforger.core.kabsch_device import kabsch_rotation

    worst = 0.0
    for h in _cases():
        h = h.cuda()
        rotation = kabsch_rotation(h)
        reference = _reference(h)
        worst = max(worst, float((rotation - reference).abs().max()))
        assert abs(float(torch.linalg.det(rotation)) - 1) < 1e-13
        eye = torch.eye(3, dtype=torch.float64, device=h.device)
        assert float((rotation @ rotation.T - eye).abs().max()) < 1e-13
    assert worst < 1e-11, worst


def test_kabsch_kernel_does_not_synchronize():
    from cardioforger.core.kabsch_device import kabsch_rotation

    h = torch.randn(3, 3, dtype=torch.float64, device="cuda")
    kabsch_rotation(h)
    torch.cuda.synchronize()
    torch.cuda.set_sync_debug_mode("error")
    try:
        kabsch_rotation(h)
    finally:
        torch.cuda.set_sync_debug_mode(0)
