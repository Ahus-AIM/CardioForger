"""Fiber transport and the myocardial backscatter anisotropy factor (first order, assumed).

Myocardium scatters least when insonified along the fibers and most across them. A
scatterer carries the reference fiber direction ``f0`` of its element; in a frame the
fiber is carried by the element deformation gradient, ``f = F f0 / |F f0|`` with
``F = sum_i x_i (outer) gradient_i`` (current vertex positions times the reference
shape-function gradients). The amplitude factor is ``g = 10 ** (-(A_dB / 20) cos^2(theta))``
with ``theta`` the angle between ``f`` and the direction ``b`` from the scatterer to the
array center: 1 for perpendicular insonification, ``A_dB`` weaker (amplitude) for parallel.
One insonification direction per scatterer is used, not one per array element.
Everything is batched torch on the tensors' device with no host reads.
"""

import torch

MIN_STRETCH = 1e-12


def transport_fibre(vertices, cells, gradient, fibre):
    """Deformed unit fiber (n, 3) of elements; ``cells`` (n, 4), ``gradient`` (n, 4, 3).

    A zero reference fiber or a collapsed element returns a zero vector (unavailable).
    """
    x = vertices[cells]  # (n, 4, 3)
    deformation = torch.einsum("nij,nik->njk", x, gradient)  # (n, 3, 3) F
    moved = torch.einsum("njk,nk->nj", deformation, fibre)
    valid = torch.isfinite(moved).all(1, keepdim=True)
    moved = torch.where(valid, moved, torch.zeros_like(moved))
    length = moved.norm(dim=1, keepdim=True)
    return torch.where(length > MIN_STRETCH, moved / length.clamp_min(MIN_STRETCH), 0 * moved)


def anisotropy_factor(
    fibre, direction, anisotropy_db, model="cosine_squared", *, strength=1.0, law_mix=None
):
    """Amplitude factor; zero/nonfinite fibers or beam vectors give unity.

    ``model`` is a name, or a boolean tensor selecting the paper law per point.
    ``strength`` scales A, including a differentiable zero. Optional ``law_mix``
    continuously interpolates the cosine-squared and paper losses in dB; zero
    and one select those respective laws. These are explicit tensor controls,
    independent of the serialized material configuration.
    A is the parallel amplitude loss in dB for either law. At A=21.3 the optional
    Yociss/Fei fit is exact: I=-14.2+14.2 sin^6(theta)-7.1 cos^6(theta).
    """
    valid = (
        torch.isfinite(fibre).all(1)
        & torch.isfinite(direction).all(1)
        & (fibre.norm(dim=1) > MIN_STRETCH)
        & (direction.norm(dim=1) > MIN_STRETCH)
    )
    cosine = torch.where(valid, (fibre * direction).sum(1), 0)
    cosine_squared_loss = cosine.square()
    if isinstance(model, str):
        if model == "cosine_squared":
            loss = cosine_squared_loss
        elif model == "yociss_fei_2021":
            c2 = cosine_squared_loss.clamp(0, 1)
            loss = (14.2 - 14.2 * (1 - c2).pow(3) + 7.1 * c2.pow(3)) / 21.3
        else:
            raise ValueError("Unknown backscatter anisotropy model")
    else:
        c2 = cosine_squared_loss.clamp(0, 1)
        paper = (14.2 - 14.2 * (1 - c2).pow(3) + 7.1 * c2.pow(3)) / 21.3
        loss = torch.where(model, paper, cosine_squared_loss)
    if law_mix is not None:
        c2 = cosine_squared_loss.clamp(0, 1)
        paper = (14.2 - 14.2 * (1 - c2).pow(3) + 7.1 * c2.pow(3)) / 21.3
        loss = torch.lerp(cosine_squared_loss, paper, law_mix)
    exponent = -(anisotropy_db / 20) * loss
    if isinstance(strength, torch.Tensor) or strength != 1:
        exponent = exponent * strength
    return 10**exponent


def model_metadata(roles):
    """Explicit law and calibration limits, including disabled/missing-fiber roles."""
    return {
        "roles": {
            name: {
                "model": role.backscatter_anisotropy_model,
                "parallel_loss_db": role.backscatter_anisotropy_db,
            }
            for name, role in roles.items()
        },
        "yociss_fei_2021": {
            "reference": "https://doi.org/10.1117/12.2581962",
            "coefficients_db": [-14.2, 14.2, -7.1],
            "intensity_db": "I=-14.2+14.2 sin^6(theta)-7.1 cos^6(theta)",
            "amplitude": "g=10^((A/21.3)*I/20); A is parallel loss in dB",
            "limits": "21 MHz excised rat myocardium fit; experimental prior at clinical "
            "frequencies (including 3 MHz), not a calibrated human law or full COLE reproduction",
        },
        "direction": "transported F f0; point-to-array-centre angle, not per-element angles",
        "unavailable_fibre": "zero/nonfinite fibres or collapsed transport use unity factor",
    }


def insonification_direction(positions, origin):
    """Unit vectors from scatterer ``positions`` (n, 3) toward the array center ``origin``."""
    delta = origin - positions
    return delta / delta.norm(dim=1, keepdim=True).clamp_min(MIN_STRETCH)
