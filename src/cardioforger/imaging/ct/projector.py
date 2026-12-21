"""Ray-driven cone-beam line integrals of a linear-attenuation volume.

Fixed-step ray marching with trilinear sampling (Joseph-type, not exact Siddon):
the integral is the sum of sampled mu times the step. The step is a fraction of
the voxel spacing, so the discretization error is that of trilinear interpolation
of the volume. Outside the volume mu is zero (air). Sources rotate about the
isocenter around +z; the flat detector is centered on the central ray.
"""

import math

import torch
import torch.nn.functional as F

STEP_FRACTION = 0.5


def source_geometry(acquisition, angle, device):
    """Source position, detector center, detector axes (u tangential, v along z)."""
    iso = torch.tensor(acquisition.isocenter_m, dtype=torch.float64, device=device)
    direction = torch.tensor([math.cos(angle), math.sin(angle), 0.0], dtype=torch.float64)
    direction = direction.to(device)
    u_axis = torch.tensor([-math.sin(angle), math.cos(angle), 0.0], dtype=torch.float64)
    u_axis = u_axis.to(device)
    v_axis = torch.tensor([0.0, 0.0, 1.0], dtype=torch.float64, device=device)
    source = iso + acquisition.source_to_isocenter_m * direction
    centre = source - acquisition.source_to_detector_m * direction
    return source, centre, u_axis, v_axis


def detector_coordinates(acquisition, device):
    """Pixel-center (u, v) in metres at the detector, shapes (cols,) and (rows,)."""
    cols, rows = acquisition.detector_cols, acquisition.detector_rows
    pu, pv = acquisition.detector_pitch_m
    u = (torch.arange(cols, dtype=torch.float64, device=device) - (cols - 1) / 2) * pu
    v = (torch.arange(rows, dtype=torch.float64, device=device) - (rows - 1) / 2) * pv
    return u, v


def project(
    volume,
    grid,
    acquisition,
    angle,
    ray_budget=1 << 22,
    sample_grid=None,
    z_range_m=None,
    *,
    backend="torch",
):
    """Line integrals (rows, cols) in 1/m * m = dimensionless for ``volume`` in 1/m.

    ``volume`` may also be a stack (channels, nx, ny, nz) (for example one volume per energy
    bin): the rays and sample positions are shared and the result is (channels, rows, cols).
    The channel count enters the per-chunk ray budget, so memory stays bounded.

    Slabs: ``sample_grid`` (the full grid) fixes the ray sample positions while ``volume``
    covers only ``grid`` (a z-slab of it, with overlap); samples whose z lies outside
    ``z_range_m`` = (low, high) (None = unbounded) contribute nothing. Summing the slabs'
    results gives the full-grid integral when each slab's range is covered by its volume
    with at least one voxel of overlap (same samples, same trilinear neighbors).

    ``backend="fused"`` selects the bounded CUDA ray marcher and its matched
    first-order volume transpose; fixed geometry is recomputed during backward.
    ``"torch"`` keeps the original explicit reference and is the default.
    """
    if backend not in ("torch", "fused", "auto"):
        raise ValueError("CT projector backend must be torch, fused or auto")
    if backend == "fused" or (backend == "auto" and volume.is_cuda):
        from cardioforger.imaging.ct.projector_cuda import project as native_project

        return native_project(volume, grid, acquisition, angle, sample_grid, z_range_m)
    grid.require_axis_aligned("The CT projector")
    sample_grid = grid if sample_grid is None else sample_grid
    device = volume.device
    source, centre, u_axis, v_axis = source_geometry(acquisition, angle, device)
    u, v = detector_coordinates(acquisition, device)
    pixels = centre + u[None, :, None] * u_axis + v[:, None, None] * v_axis
    rays = pixels - source
    length = rays.norm(dim=-1, keepdim=True)
    unit = rays / length
    low = torch.tensor(sample_grid.origin_m, dtype=torch.float64, device=device)
    size = (
        torch.tensor(sample_grid.shape, dtype=torch.float64, device=device) * sample_grid.spacing_m
    )
    reach = float((size / 2).norm()) + sample_grid.spacing_m
    middle = low + size / 2
    distance = float((middle - source).norm())
    start = max(distance - reach, 0.0)
    step = STEP_FRACTION * sample_grid.spacing_m
    if sample_grid is not grid:  # values come from the slab volume
        low = torch.tensor(grid.origin_m, dtype=torch.float64, device=device)
        size = torch.tensor(grid.shape, dtype=torch.float64, device=device) * grid.spacing_m
    steps = math.ceil((distance + reach - start) / step)
    depth = start + (torch.arange(steps, dtype=torch.float64, device=device) + 0.5) * step
    flat_unit = unit.reshape(-1, 3)
    stacked = volume.dim() == 4
    channels = volume.shape[0] if stacked else 1
    total = torch.zeros(channels, len(flat_unit), dtype=torch.float64, device=device)
    scale = 2.0 / size  # normalized coordinates run -1..1 across the grid
    # (1, channels, nx, ny, nz) -> D=x, H=y, W=z
    vol = volume.to(torch.float32)[None] if stacked else volume.to(torch.float32)[None, None]
    start_index = 0
    chunk = max(1, ray_budget // (steps * channels))
    while start_index < len(flat_unit):
        sel = slice(start_index, start_index + chunk)
        points = source + depth[None, :, None] * flat_unit[sel, None, :]
        normal = (points - low) * scale - 1.0
        grid_xyz = normal.flip(-1).to(torch.float32)  # (z, y, x) order for grid_sample
        sampled = F.grid_sample(
            vol,
            grid_xyz[None, :, :, None, :],
            mode="bilinear",
            padding_mode="zeros",
            align_corners=False,
        )
        sampled = sampled.reshape(channels, -1, steps)
        if z_range_m is not None:
            z = points[..., 2]
            keep = torch.ones_like(z, dtype=torch.bool)
            if z_range_m[0] is not None:
                keep &= z >= z_range_m[0]
            if z_range_m[1] is not None:
                keep &= z < z_range_m[1]
            # Slab partial sums accumulate in float64 so that the sum of the slabs carries
            # no more rounding than the single-volume float32 ray sum.
            sampled = sampled.double() * keep[None]
        total[:, sel] = sampled.sum(-1).double() * step
        start_index += chunk
    result = total.reshape(channels, acquisition.detector_rows, acquisition.detector_cols)
    return result if stacked else result[0]
