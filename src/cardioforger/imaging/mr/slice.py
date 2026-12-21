"""Oblique slab sampling of a float volume (trilinear, zeros outside the grid)."""

import torch
import torch.nn.functional as F


def slab_points(grid, plane, protocol, device):
    """Sample positions (S, ny, nx, 3) in metres for the S sub-planes of the slab."""
    ny, nx = protocol.matrix
    fov_phase, fov_read = protocol.fov_m
    unit = {"dtype": torch.float64, "device": device}
    centre = torch.tensor(plane.center_m, **unit)
    readout = torch.tensor(plane.readout_axis, **unit)
    normal = torch.tensor(plane.normal, **unit)
    phase = torch.tensor(plane.phase_axis, **unit)
    u = (torch.arange(nx, **unit) - (nx - 1) / 2) * (fov_read / nx)
    v = (torch.arange(ny, **unit) - (ny - 1) / 2) * (fov_phase / ny)
    count = protocol.slice_subsamples
    w = ((torch.arange(count, **unit) + 0.5) / count - 0.5) * protocol.slice_thickness_m
    return (
        centre
        + w[:, None, None, None] * normal
        + v[None, :, None, None] * phase
        + u[None, None, :, None] * readout
    )


def sample_slab(volume, grid, plane, protocol, device):
    """Mean over the box slice profile of ``volume`` (nx, ny, nz) -> image (ny, nx).

    Uses the same normalized convention as ``ct/projector.py``: coordinates run -1..1
    across the grid (align_corners=False) in grid coordinates (rotated for an oriented
    grid) and are passed to ``grid_sample`` in (z, y, x)
    order for a volume indexed [x, y, z].
    """
    coords = _coordinates(grid, plane, protocol, device)
    return _sample(volume, coords, device)


def _coordinates(grid, plane, protocol, device):
    points = slab_points(grid, plane, protocol, device)
    size = torch.tensor(grid.shape, dtype=torch.float64, device=device) * grid.spacing_m
    normal = grid.to_grid(points) * (2.0 / size) - 1.0  # grid coordinates R^T (p - origin)
    coords = normal.flip(-1).to(torch.float32)[None]  # (1, S, ny, nx, 3)
    return coords


def _sample(volume, coords, device):
    sampled = F.grid_sample(
        volume.to(device=device, dtype=torch.float32)[None, None],
        coords,
        mode="bilinear",
        padding_mode="zeros",
        align_corners=False,
    )
    return sampled[0, 0].mean(0)


class SlabSampler:
    """One acquisition's immutable FP64-derived coordinates, stored as FP32.

    The owner must build a new sampler for a changed grid, plane, protocol or device.
    ``sample_slab`` retains the uncached reference.
    """

    def __init__(self, grid, plane, protocol, device):
        self.device = device
        self.coords = _coordinates(grid, plane, protocol, device)

    def __call__(self, volume):
        return _sample(volume, self.coords, self.device)
