"""Tensor bSSFP response with the same alternating-RF convention as signal.py.

The analytical transverse solution eliminates the per-voxel 3x3 matrix solve.
No field, excitation or relaxation term is approximated. The positive-term
denominator avoids subtracting nearly equal terms near the off-resonance null.
The existing matrix implementation remains an independent reference.
"""

from functools import lru_cache

import torch


def bssfp_response(
    pd, t1_ms, t2_ms, tr_ms, te_ms, flip_deg, offres_hz, *, dtype=torch.float64, backend="torch"
):
    """Complex echo signal; all seven arguments support broadcasting and gradients.

    Inputs: relative proton density, relaxation/timing in milliseconds, RF flip in degrees, and
    offset in Hz. Output is complex128 by default. Float32 is explicit and must be checked at
    image/gradient level before production use. The model assumes positive T1/T2/TR and TE in [0,
    TR]. ``backend="compiled"`` fuses the real arithmetic on CUDA; its compilation is a separate
    setup cost. The Torch backend retains higher-order autograd and CPU reference execution.
    """
    if dtype not in (torch.float32, torch.float64):
        raise ValueError("bSSFP response requires float32 or float64 arithmetic")
    if backend not in ("torch", "compiled"):
        raise ValueError("bSSFP response backend must be torch or compiled")
    inputs = (pd, t1_ms, t2_ms, tr_ms, te_ms, flip_deg, offres_hz)
    devices = {v.device for v in inputs if isinstance(v, torch.Tensor)}
    if len(devices) > 1:
        raise ValueError("bSSFP tensor inputs must share one device")
    device = next(iter(devices), torch.device("cpu"))
    if backend == "compiled" and device.type != "cuda":
        raise ValueError("compiled bSSFP response requires CUDA")
    pd, t1, t2, tr, te, flip, frequency = (
        torch.as_tensor(value, dtype=dtype, device=device) for value in inputs
    )
    if backend == "compiled":
        values = torch.broadcast_tensors(pd, t1, t2, tr, te, flip, frequency)
        shape = values[0].shape
        # Keep broadcast adjoints outside Inductor's fused response. Otherwise a
        # dynamic graph first compiled for a tiny role table can reuse a serial
        # scalar-reduction schedule for a large texture/voxel population. These
        # fresh copies keep every shared-control derivative and make the compiled
        # forward/backward strictly elementwise, independent of first-call size.
        real, imag = _compiled_response()(*(value.contiguous().reshape(-1) for value in values))
        real, imag = real.reshape(shape), imag.reshape(shape)
    else:
        real, imag = _response_components(pd, t1, t2, tr, te, flip, frequency)
    return torch.complex(real, imag)


@lru_cache(maxsize=1)
def _compiled_response():
    return torch.compile(_response_components, fullgraph=True, dynamic=True)


def _response_components(pd, t1, t2, tr, te, flip, frequency):
    """Pure tensor arithmetic, also suitable for compiler fusion."""
    angle = flip * (torch.pi / 180)
    theta = frequency * tr * (2 * torch.pi * 1e-3)
    phi = frequency * te * (2 * torch.pi * 1e-3)
    u1 = -torch.expm1(-tr / t1)
    u2 = -torch.expm1(-tr / t2)
    e2 = torch.exp(-tr / t2)
    cos_theta_half_sq = torch.cos(theta / 2).square()
    # D = (1-E1 cos(a))(1+E2 cos(theta)) + (cos(a)-E1)E2(cos(theta)+E2). Half-angle form is a sum of
    # nonnegative terms for physical relaxation.
    denominator = torch.cos(angle / 2).square() * u1 * (
        u2.square() + 4 * e2 * cos_theta_half_sq
    ) + torch.sin(angle / 2).square() * (2 - u1) * u2 * (2 - u2)
    scale = pd * u1 * torch.sin(angle) * torch.exp(-te / t2) / denominator
    a = u2 + 2 * e2 * cos_theta_half_sq
    b = e2 * torch.sin(theta)
    cosine, sine = torch.cos(phi), torch.sin(phi)
    return scale * (cosine * a + sine * b), scale * (sine * a - cosine * b)
