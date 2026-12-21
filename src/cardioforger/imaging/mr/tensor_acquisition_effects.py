"""Tensor receive/excitation/B0 effects for a fresh prepared-scene evaluation.

All physical values are tensor arguments. Geometry counts, FFT padding, profile
kind and the coil's polarization helper-axis branch are explicit static identities.
No raster/field values or autograd graphs are cached by these helpers.
"""

import torch
import torch.nn.functional as F

from cardioforger.imaging.mr.coils import (
    SEGMENTS,
    SOFTENING_M,
    compress_receive_shading,
)
from cardioforger.imaging.mr.effects import GAMMA_HZ_PER_T
from cardioforger.imaging.mr.tensor_acquisition import (
    _like,
    grid_coordinates,
    sample_points,
)


def _coil_quadrature(points, ring, tangents):
    r = points[None, :, None] - ring[:, None]
    distance = r.square().sum(-1) + SOFTENING_M**2
    return (
        torch.cross(tangents[:, None].expand_as(r), r, dim=-1) / distance[..., None].pow(1.5)
    ).sum(2)


def _loop_field(points, ring, tangents):
    if not (
        torch.is_grad_enabled()
        and points.is_cuda
        and any(value.requires_grad for value in (points, ring, tangents))
        and not torch.compiler.is_compiling()
        and not torch.jit.is_tracing()
        and not torch._C._are_functorch_transforms_active()
        and points.device.index == torch.cuda.current_device()
        and not torch.cuda.is_current_stream_capturing()
    ):
        # no autograd: the same per-pixel arithmetic in blocks, so the (coil, pixel, segment, 3)
        # tensor of a large matrix does not have to exist at once (identical values)
        pixels = max(1, 4096 * 8 * SEGMENTS // (ring.shape[0] * ring.shape[1]))
        return torch.cat(
            [_coil_quadrature(chunk, ring, tangents) for chunk in points.split(pixels)], dim=1
        )

    from torch.utils.checkpoint import checkpoint

    # The coil/segment arithmetic is independent for each receive pixel.
    # Recompute at most 4096 pixels of the standard eight-coil field at a time.
    pixels = max(1, 4096 * 8 * SEGMENTS // (ring.shape[0] * ring.shape[1]))
    return torch.cat(
        [
            checkpoint(
                _coil_quadrature,
                chunk,
                ring,
                tangents,
                preserve_rng_state=False,
                use_reentrant=False,
            )
            for chunk in points.split(pixels)
        ],
        dim=1,
    )


def coil_sensitivities(
    points_m,
    centre_m,
    axes,
    *,
    count,
    geometry="gaussian",
    ring_radius_m=0.16,
    ring_start_deg=0.0,
    sigma_m=0.1,
    loop_radius_m=0.06,
    b0_axis=(0.0, 0.0, 1.0),
    helper_axis=(1.0, 0.0, 0.0),
    shading_correction=0.0,
    dtype=torch.complex64,
):
    """Analytic receive profiles (C,H,W), preserving ``mr.coils`` equations.

    ``axes[3,3]`` are readout/phase/normal row vectors. Inputs must describe an
    orthonormal frame; changing pose/radius/start/sigma/loop/B0 stays in the graph.
    The polarization helper branch is fixed: prepare x unless |b0.x|>0.9, then y,
    as in the reference. A trainable B0 must not cross that branch within a plan.
    Coil count and geometry are discrete; uniform profiles ignore all geometry.
    """
    if points_m.ndim != 3 or points_m.shape[-1] != 3 or count < 1:
        raise ValueError("points (H,W,3) and positive coil count required")
    points = points_m.double()
    axes = _like(axes, points)
    centre = _like(centre_m, points)
    if geometry == "uniform":
        return torch.ones((count, *points.shape[:2]), dtype=dtype, device=points.device)
    angles = torch.arange(count, device=points.device, dtype=points.dtype) * (2 * torch.pi / count)
    angles = angles + torch.deg2rad(_like(ring_start_deg, points))
    cosine, sine = torch.cos(angles)[:, None], torch.sin(angles)[:, None]
    radial = cosine * axes[0] + sine * axes[1]
    positions = centre + _like(ring_radius_m, points) * radial
    if geometry == "gaussian":
        delta = points[None] - positions[:, None, None]
        profiles = torch.exp(-delta.square().sum(-1) / (2 * _like(sigma_m, points).square()))
        profiles = profiles.to(torch.complex128)
    elif geometry == "loop":
        tangent = -sine * axes[0] + cosine * axes[1]
        psi = torch.arange(SEGMENTS, device=points.device, dtype=points.dtype) * (
            2 * torch.pi / SEGMENTS
        )
        cospsi, sinpsi = torch.cos(psi)[None, :, None], torch.sin(psi)[None, :, None]
        radius = _like(loop_radius_m, points)
        ring = positions[:, None] + radius * (cospsi * tangent[:, None] + sinpsi * axes[2])
        dl = (-sinpsi * tangent[:, None] + cospsi * axes[2]) * (radius * 2 * torch.pi / SEGMENTS)
        field = _loop_field(points.reshape(-1, 3), ring, dl)
        b0 = _like(b0_axis, points)
        b0 = b0 / b0.norm()
        e1 = torch.cross(b0, _like(helper_axis, points), dim=0)
        e1 = e1 / e1.norm()
        e2 = torch.cross(b0, e1, dim=0)
        profiles = torch.complex(field @ e1, -(field @ e2)) / (2**0.5)
        profiles = profiles.reshape(count, *points.shape[:2])
    else:
        raise ValueError("coil geometry must be uniform, gaussian or loop")
    ny, nx = points.shape[:2]
    reference = profiles.abs().square().sum(0).sqrt()[ny // 2, nx // 2]
    return compress_receive_shading(profiles / reference, shading_correction).to(dtype)


def prescribed_field_hz(
    points_m,
    centre_m,
    axes,
    *,
    offset_hz=0.0,
    linear_hz_per_m=(0.0, 0.0, 0.0),
    quadratic_hz_per_m2=(0.0, 0.0, 0.0),
    field_map=None,
    map_origin_m=None,
    map_spacing_m=None,
):
    """Plane-polynomial B0 plus optional trilinear world-aligned field map.

    ``map_origin_m`` denotes the center of map cell zero, matching ``FieldModel``.
    Every coefficient, map value and coordinate supports derivatives.
    """
    points = points_m.double()
    rel = (points - _like(centre_m, points)) @ _like(axes, points).T
    result = (
        _like(offset_hz, points)
        + (rel * _like(linear_hz_per_m, points)).sum(-1)
        + (rel.square() * _like(quadratic_hz_per_m2, points)).sum(-1)
    )
    if field_map is not None:
        if map_origin_m is None or map_spacing_m is None:
            raise ValueError("field map requires origin and spacing")
        origin = _like(map_origin_m, points) - 0.5 * _like(map_spacing_m, points)
        coords = grid_coordinates(points, origin, map_spacing_m, field_map.shape)
        result = result + sample_points(field_map, coords).double()
    return result.to(points_m.dtype)


def excitation_flip_deg(
    points_m,
    centre_m,
    axes,
    thickness_m,
    flip_deg,
    *,
    b1_scale=1.0,
    linear_per_m=(0.0, 0.0, 0.0),
    minimum=0.5,
    maximum=1.5,
    slice_profile="box",
    b1_map_relative=None,
    map_origin_m=None,
    map_spacing_m=None,
):
    """Bounded B1 and peak-normalized RF box/cosine profile, without T2* factors.

    An optional world-aligned, dimensionless B1 map multiplies the analytic B1
    before the existing clamp/profile. Its origin is the center of cell zero;
    spacing is scalar or xyz. Outside the map, B1 is neutral (one), with linear
    blending at edge cells. No map normalization or fitted values are cached.
    """
    points = points_m.double()
    rel = (points - _like(centre_m, points)) @ _like(axes, points).T
    b1 = _like(b1_scale, points) + (rel * _like(linear_per_m, points)).sum(-1)
    if b1_map_relative is not None:
        if map_origin_m is None or map_spacing_m is None:
            raise ValueError("B1 map requires origin and spacing")
        b1 = b1 * calibration_map(
            points, b1_map_relative, map_origin_m, map_spacing_m, exterior=1.0
        )
    b1 = b1.clamp(min=_like(minimum, points), max=_like(maximum, points))
    if slice_profile == "cosine":
        w = rel[..., 2] / _like(thickness_m, points)
        b1 = b1 * torch.where(w.abs() < 0.5, torch.cos(torch.pi * w).square(), 0.0)
    elif slice_profile != "box":
        raise ValueError("slice_profile must be box or cosine")
    return (_like(flip_deg, points) * b1).to(points_m.dtype)


def calibration_map(points_m, values, origin_m, spacing_m, *, exterior=0.0):
    """Live trilinear world map with a declared constant exterior value.

    ``values`` is real/complex (...,X,Y,Z), ``origin_m`` is cell zero's world center, and
    ``spacing_m`` is a positive scalar or xyz vector. Axis-aligned world maps
    follow the B0-map convention; maps on rotated lattices must be resampled by
    the caller through a differentiable transform. Metadata remains in-graph.
    """
    origin = _like(origin_m, points_m) - 0.5 * _like(spacing_m, points_m)
    coords = grid_coordinates(points_m, origin, spacing_m, values.shape[-3:])
    return sample_points(values - exterior, coords) + exterior


def chemical_shift_hz(chemical_shift_ppm, field_t):
    """Role-resolved single-peak chemical shift; no spatial displacement model."""
    return chemical_shift_ppm * 1e-6 * GAMMA_HZ_PER_T * field_t


def dipole_field_hz(chi_ppm, spacing_m, field_t, b0_axis, *, padding_factor=2):
    """Tensor Lorentz dipole FFT, preserving reference padding and DC conventions.

    Scalar isotropic spacing cancels from the normalized dipole, but remains an
    input for the explicit physical grid description. B0 is normalized in-graph.
    Nonuniform spacing, padding and orientation require their own grid contract.
    """
    if chi_ppm.ndim != 3 or padding_factor < 1:
        raise ValueError("3D susceptibility and padding_factor >=1 required")
    points = chi_ppm.double()
    axis = _like(b0_axis, points)
    axis = axis / axis.norm()
    shape = tuple(n * padding_factor for n in chi_ppm.shape)
    low = tuple((p - n) // 2 for p, n in zip(shape, chi_ppm.shape, strict=True))
    crop = tuple(slice(start, start + n) for start, n in zip(low, chi_ppm.shape, strict=True))
    pad = tuple(
        v
        for n, p, start in reversed(list(zip(chi_ppm.shape, shape, low, strict=True)))
        for v in (start, p - n - start)
    )
    padded = F.pad(chi_ppm * 1e-6, pad)
    # Use FP64 for the normalized dipole so small changes of a trainable B0 do
    # not disappear in FP32 scalar promotion. This retains the original equation;
    # reference FP32 frequency rounding is covered by the 1e-6 execution check.
    frequencies = [
        torch.fft.fftfreq(n, device=chi_ppm.device, dtype=torch.float64) / _like(spacing_m, points)
        for n in shape
    ]
    k = torch.meshgrid(*frequencies, indexing="ij")
    k2 = sum(component.square() for component in k)
    projection = sum(component * axis[index] for index, component in enumerate(k))
    kernel = torch.where(k2 > 0, 1 / 3 - projection.square() / k2.clamp_min(1e-30), 0.0)
    field = torch.fft.ifftn(torch.fft.fftn(padded) * kernel).real
    return (field[crop] * (GAMMA_HZ_PER_T * field_t)).to(chi_ppm.dtype)


def susceptibility_volume(
    chi_ppm, spacing_m, field_t, b0_axis, *, coarse_factor=2, padding_factor=2
):
    """Zero-pad high edges then equal-volume pool before dipole FFT, as SceneField."""
    if coarse_factor < 1:
        raise ValueError("coarse_factor must be positive")
    pad = tuple(value for n in reversed(chi_ppm.shape) for value in (0, (-n) % coarse_factor))
    coarse = F.avg_pool3d(F.pad(chi_ppm[None, None], pad), coarse_factor, coarse_factor)[0, 0]
    return dipole_field_hz(
        coarse, spacing_m * coarse_factor, field_t, b0_axis, padding_factor=padding_factor
    )
