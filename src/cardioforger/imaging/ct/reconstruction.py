"""FDK cone-beam reconstruction (flat detector, circular orbit) in torch.

Formulation in isocenter-plane units (``u_iso = u * SID / SDD``): cosine
pre-weight ``SID / sqrt(SID^2 + u_iso^2 + v_iso^2)``, row-wise ramp convolution
with the Kak-Slaney band-limited kernel (optionally Hann-windowed), then
backprojection weighted by ``(SID / l)^2`` with ``l`` the voxel depth from the
source, times ``d_angle / 2`` (full 2*pi orbit). Projections not selected by
gating are omitted without re-weighting the remaining ones.

Redundancy weighting is pluggable: ``weights`` is ``"none"`` (full scan, each ray measured
twice, factor ``d_angle / 2``), ``"parker"`` (short scan, 180 degrees plus fan; Parker 1982
weights summing to one over conjugate rays, factor ``d_angle``) or any callable registered
in ``WEIGHTS`` with the signature ``(angles, selected, acquisition, gamma) ->
(weights or None, factor)``. Weights multiply the line integrals before the ramp filter.
Other schemes (Noo, Wesarg) can be added there. There is no sparse-view compensation.
"""

import math
from functools import lru_cache

import numpy as np
import torch
import torch.nn.functional as F

from cardioforger.imaging.ct.projector import detector_coordinates


@lru_cache(maxsize=8)
def _ramp_kernel_response(length, pitch, window, device):
    n = torch.arange(-(length // 2), length - length // 2, dtype=torch.float64, device=device)
    kernel = torch.zeros_like(n)
    kernel[n == 0] = 1.0 / (4 * pitch**2)
    odd = (n % 2) != 0
    kernel[odd] = -1.0 / (math.pi**2 * n[odd] ** 2 * pitch**2)
    response = torch.fft.fft(torch.fft.ifftshift(kernel)).real * pitch
    if window == "hann":
        freq = torch.fft.fftfreq(length, d=pitch, dtype=torch.float64, device=device)
        response = response * 0.5 * (1 + torch.cos(math.pi * freq / freq.abs().max()))
    elif window != "ram-lak":
        raise ValueError("window must be 'ram-lak' or 'hann'")
    response.requires_grad_(False)
    return response


def ramp_kernel_response(length, pitch, window, device):
    """Frequency response of the sampled ramp kernel on ``length`` points (zero padded).

    Treat as read-only: one projection stack filters every view with the same response.
    """
    return _ramp_kernel_response(length, pitch, window, torch.device(device))


def _beta_relative(angles, selected, step):
    """Angles measured from the start of the contiguous selected arc, and the arc length."""
    chosen = np.sort(np.mod(angles[selected], 2 * np.pi))
    if len(chosen) < 2:
        raise ValueError("Too few projections selected for a short scan")
    gaps = np.diff(np.append(chosen, chosen[0] + 2 * np.pi))
    first = int(np.argmax(gaps) + 1) % len(chosen)  # the arc starts after the widest gap
    if np.sort(gaps)[-1] <= 1.5 * step and len(chosen) > 1:  # no gap: a complete circle
        raise ValueError(
            "Parker weighting needs a short scan; the selection covers the whole circle"
        )
    start = chosen[first]
    relative = np.mod(angles - start, 2 * np.pi)
    ordered = np.sort(relative[selected])
    if (np.diff(ordered) > 1.5 * step).any():
        raise ValueError("Selected projections are not one contiguous arc; Parker is not valid")
    return relative, float(ordered[-1] - ordered[0])


def no_weights(angles, selected, acquisition, gamma):
    """Full-scan behavior: no redundancy weights, each ray counted twice (factor 1/2)."""
    return None, 0.5


def parker_weight(beta, g, delta):
    """Parker weight at arc angle ``beta`` and fan angle ``g`` (tensors), half fan ``delta``."""
    needed = np.pi + 2 * delta
    eps = 1e-12
    rise = torch.sin(np.pi / 4 * beta / (delta - g).clamp(min=eps)) ** 2
    fall = torch.sin(np.pi / 4 * (needed - beta) / (delta + g).clamp(min=eps)) ** 2
    weight = torch.ones_like(rise)
    weight = torch.where(beta < 2 * (delta - g), rise, weight)
    return torch.where(beta > np.pi - 2 * g, fall, weight)


def parker_weights(angles, selected, acquisition, gamma):
    """Parker (1982) short-scan weights for a flat detector, shape (projections, columns).

    With ``beta`` the angle from the arc start and ``g = -gamma`` the fan angle in the usual
    orientation (conjugate rays are ``(beta, g)`` and ``(beta + pi + 2 g, -g)``):
    ``sin^2(pi/4 beta/(d - g))`` for ``beta < 2 (d - g)``, ``1`` up to ``pi - 2 g`` and
    ``sin^2(pi/4 (pi + 2d - beta)/(d + g))`` beyond; ``d`` is the half fan angle. The
    selection must be one contiguous arc of ``pi + 2 d`` (within one angular step); otherwise
    it is rejected, as are complete circles and over-scans.
    """
    step = acquisition.angular_step_rad
    delta = acquisition.fan_half_angle_rad
    relative, span = _beta_relative(np.asarray(angles), np.asarray(selected), step)
    needed = np.pi + 2 * delta
    if span + step < needed - 1e-6 or span + step > needed + 1.5 * step:
        raise ValueError(
            f"Selected arc {math.degrees(span + step):.2f} deg is not a short scan of "
            f"{math.degrees(needed):.2f} deg (180 deg plus fan)"
        )
    beta = torch.as_tensor(relative, dtype=torch.float64, device=gamma.device)[:, None]
    weight = parker_weight(beta, -gamma[None, :], delta)
    mask = torch.as_tensor(np.asarray(selected), device=gamma.device)[:, None]
    return torch.where(mask, weight, torch.zeros_like(weight)), 1.0


WEIGHTS = {"none": no_weights, "parker": parker_weights}


def execution_precision(projections, acquisition, grid, requested):
    """Resolve renderer policy; unsupported fast inputs retain the original Torch path.

    FP32 coordinates/naive accumulation are tested on CUDA SM89/SM120. Native-owned FP32/FP64 inputs
    and an axis-aligned ROI inside the source orbit exclude unsupported storage, capture and
    singular camera geometry. Explicit mixed/float64 retain their existing CUDA execution selection.
    """
    if requested not in ("auto", "float32", "mixed", "float64"):
        raise ValueError("FDK precision must be auto, float32, mixed or float64")
    if not projections.is_cuda or projections.requires_grad:
        return "torch"
    if requested in ("mixed", "float64"):
        return requested
    if not (
        type(projections) is torch.Tensor
        and projections.dtype in (torch.float32, torch.float64)
        and projections.layout == torch.strided
        and not projections.is_conj()
        and not projections.is_neg()
        and not projections.is_inference()
        and not torch.is_inference_mode_enabled()
        and projections.untyped_storage().resizable()
        and grid.axis_aligned
        and all(0 < n <= np.iinfo(np.int32).max for n in grid.shape)
        and 0 < acquisition.detector_rows <= np.iinfo(np.int32).max
        and 0 < acquisition.detector_cols <= np.iinfo(np.int32).max
    ):
        return "torch"
    with torch.cuda.device(projections.device):
        if torch.cuda.get_device_capability() not in ((8, 9), (12, 0)):
            return "torch"
        if torch.cuda.is_current_stream_capturing():
            return "torch"
    far = [
        max(
            abs(grid.origin_m[i] + grid.spacing_m * 0.5 - acquisition.isocenter_m[i]),
            abs(
                grid.origin_m[i]
                + grid.spacing_m * (grid.shape[i] - 0.5)
                - acquisition.isocenter_m[i]
            ),
        )
        for i in (0, 1)
    ]
    if not math.hypot(*far) < acquisition.source_to_isocenter_m:
        return "torch"
    return "float32"


def detector_cosine_weight(acquisition, device):
    scale = acquisition.source_to_isocenter_m / acquisition.source_to_detector_m
    u, v = detector_coordinates(acquisition, device)
    u_iso, v_iso = u * scale, v * scale
    sid = acquisition.source_to_isocenter_m
    return sid / torch.sqrt(sid**2 + u_iso[None, :] ** 2 + v_iso[:, None] ** 2)


def filter_projection(projection, acquisition, window="ram-lak", column_weights=None):
    cols = projection.shape[-1]
    scale = acquisition.source_to_isocenter_m / acquisition.source_to_detector_m
    padded = 1 << (2 * cols - 1).bit_length()
    response = ramp_kernel_response(
        padded, acquisition.detector_pitch_m[0] * scale, window, projection.device
    )
    weighted = projection * detector_cosine_weight(acquisition, projection.device)
    if column_weights is not None:
        weighted = weighted * column_weights[..., None, :]
    spectrum = torch.fft.fft(F.pad(weighted.double(), (0, padded - cols)), dim=-1)
    return torch.fft.ifft(spectrum * response[None, :], dim=-1).real[..., :cols]


def fdk(
    projections,
    acquisition,
    grid,
    window="ram-lak",
    selected=None,
    voxel_budget=1 << 22,
    weights="none",
    *,
    backend="auto",
    precision="mixed",
):
    """Reconstruct mu (1/m) on ``grid`` from (N, rows, cols) projections.

    CUDA uses direct bilinear interpolation with shared column geometry. ``backend="torch"`` retains
    the original implementation; CPU and autograd also use it. The native mixed path keeps double
    detector-coordinate fractions and uses FP32 interpolation with compensated FP32 accumulation.
    ``precision="float32"`` uses the FP32 detector coordinates and naive FP32 accumulation, without
    a compensation volume. Unsupported fast inputs, CPU, autograd and ``backend="torch"`` retain
    original Torch semantics. ``precision="float64"`` retains the all-double native path. Filtering,
    projection order and final float32 output are unchanged; the Torch path always retains its
    original float64 arithmetic.

    ``backend="native_grad"`` explicitly selects native execution with a
    memory-bounded matched first-order projection derivative. It recomputes
    geometry in backward and retains no per-view voxel grids. Acquisition/grid
    geometry and redundancy weights must remain fixed; graph capture and
    unsupported native precision domains raise instead of using a fallback.
    """
    if precision not in ("float32", "mixed", "float64"):
        raise ValueError("FDK precision must be float32, mixed or float64")
    if backend not in ("auto", "torch", "fused", "native_grad"):
        raise ValueError("FDK backend must be auto, torch, fused or native_grad")
    if backend == "native_grad":
        from cardioforger.imaging.ct.reconstruction_autograd import (
            fdk as differentiable_fdk,
        )

        return differentiable_fdk(
            projections, acquisition, grid, window, selected, voxel_budget, weights, precision
        )
    if backend == "fused" and not projections.is_cuda:
        raise ValueError("fused FDK execution requires CUDA")
    grid.require_axis_aligned("FDK reconstruction")
    mode = (
        "torch"
        if backend == "torch"
        else execution_precision(projections, acquisition, grid, precision)
    )
    fused = mode != "torch"
    device = projections.device
    if projections.shape != (
        acquisition.projections,
        acquisition.detector_rows,
        acquisition.detector_cols,
    ):
        raise ValueError("Projection stack does not match the acquisition")
    selected = (
        torch.ones(acquisition.projections, dtype=torch.bool)
        if selected is None
        else torch.as_tensor(selected, dtype=torch.bool).cpu()
    )
    nx, ny, nz = grid.shape
    axes = [grid.centres_1d(i, device) for i in range(3)]
    iso = torch.tensor(acquisition.isocenter_m, dtype=torch.float64, device=device)
    sdd = acquisition.source_to_detector_m
    pu, pv = acquisition.detector_pitch_m
    cols, rows = acquisition.detector_cols, acquisition.detector_rows
    d_angle = float(acquisition.angular_step_rad)
    if isinstance(weights, str) and weights not in WEIGHTS:
        raise ValueError(f"weights must be one of {tuple(WEIGHTS)}")
    weight_fn = WEIGHTS[weights] if isinstance(weights, str) else weights
    u_det, _ = detector_coordinates(acquisition, device)
    gamma = torch.atan(u_det / sdd)
    angles = acquisition.angles_rad
    column_weights, factor = weight_fn(angles, selected.numpy(), acquisition, gamma)
    sid = acquisition.source_to_isocenter_m
    mixed = fused and precision == "mixed"
    fast = fused and precision == "float32"
    result = torch.zeros(
        grid.shape, dtype=torch.float32 if mixed or fast else torch.float64, device=device
    )
    correction = torch.zeros_like(result) if mixed else None
    slab = max(1, voxel_budget // (ny * nz))
    gx = axes[0][:, None, None] - iso[0]
    gy = axes[1][None, :, None] - iso[1]
    gz = axes[2][None, None, :] - iso[2]
    if fused:
        from cardioforger.imaging.ct.reconstruction_cuda import (
            backproject_batch,
            finish,
            view_batches,
        )

        # Every view batch reads ``projections`` on the caller's current stream; keep
        # its storage out of the allocator's reuse until that stream has consumed it.
        projections.record_stream(torch.cuda.current_stream(device))
        relative_axes = (gx[:, 0, 0], gy[0, :, 0], gz[0, 0, :])
        if fast:
            relative_axes = (*relative_axes[:2], relative_axes[2].float())
        for views, directions in view_batches(acquisition, grid, selected, device):
            filtered = filter_projection(
                projections.index_select(0, views).double(),
                acquisition,
                window,
                None if column_weights is None else column_weights.index_select(0, views),
            )
            backproject_batch(
                filtered, relative_axes, acquisition, directions, result, precision, correction
            )
        return finish(result, d_angle, factor)
    for index in range(acquisition.projections):
        if not bool(selected[index]):
            continue
        filtered = filter_projection(
            projections[index].double(),
            acquisition,
            window=window,
            column_weights=None if column_weights is None else column_weights[index],
        )
        c, s = math.cos(angles[index]), math.sin(angles[index])
        filtered = filtered[None, None]
        for first in range(0, nx, slab):
            x = gx[first : first + slab]
            depth = sid - (x * c + gy * s)
            tangential = -x * s + gy * c
            u = tangential * sdd / depth  # detector-plane coordinate
            v = gz * sdd / depth
            sample = torch.stack(
                (
                    ((u / pu + (cols - 1) / 2 + 0.5) / cols * 2 - 1).expand(len(x), ny, nz),
                    ((v / pv + (rows - 1) / 2 + 0.5) / rows * 2 - 1).expand(len(x), ny, nz),
                ),
                dim=-1,
            )
            values = F.grid_sample(
                filtered,
                sample.reshape(1, len(x) * ny, nz, 2),
                mode="bilinear",
                padding_mode="zeros",
                align_corners=False,
            ).reshape(len(x), ny, nz)
            result[first : first + slab] += values * (sid / depth) ** 2
    return (result * d_angle * factor).to(torch.float32)
