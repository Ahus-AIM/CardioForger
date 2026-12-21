"""Blood velocity on the imaging grid and the first-order MR flow factors (Eulerian).

``velocity_volume`` resamples a saved cell-centered :class:`~frames.FlowField` onto a
``VoxelGrid``; ``apply_flow_factors`` multiplies a static signal volume by two declared,
illustrative factors where a velocity exists. The factors are deliberately separate from the
signal volume so a Lagrangian blood-spin model can bypass them.
"""

import torch
import torch.nn.functional as F

from cardioforger.imaging.frames import FlowField
from cardioforger.imaging.volume import VoxelGrid

FLOW_FACTOR_FORMULAS = {
    "inflow": (
        "S' = S + (fresh - S) f, f = clamp(|v_n| t_inflow / slice_thickness, 0, 1), "
        "fresh = pd sin(a) of blood, v_n = v . plane normal; illustrative replacement of "
        "t_inflow seconds of the transient approach to steady state, not a Bloch solution"
    ),
    "dephasing": (
        "S'' = S' exp(-(dv / v_dephase)^2), dv = |grad v|_F * raster spacing (in-voxel "
        "velocity spread from the resampled field; finite differences along the grid axes, the "
        "Frobenius norm is invariant to their orientation); v_dephase is an assumed scale, "
        "not derived "
        "from gradient waveforms"
    ),
}


def velocity_volume(flow_field: FlowField, grid: VoxelGrid, device):
    """Resample a cell-centered flow field onto ``grid``.

    Returns ``(velocity, has_flow)``: float32 ``(3, nx, ny, nz)`` m/s and a boolean
    ``(nx, ny, nz)``. ``has_flow`` is the fluid mask of the nearest source cell (voxels
    farther than one source cell from the saved block are False); velocity is trilinear in the
    cell-centered field (already zero outside the mask, so it tapers toward the mask edge) and
    exactly zero where ``has_flow`` is False. The field is sampled at the grid's world voxel
    centers (``origin + R (i + 0.5) * spacing``); the velocity vectors stay in world coordinates
    whatever the grid orientation.
    """
    unit = {"dtype": torch.float64, "device": device}
    shape = flow_field.fluid_mask.shape
    if min(shape) < 2:
        raise ValueError("A flow field needs at least two cells along every axis")
    spacing = flow_field.spacing_m
    axes, ranges = [], []
    for axis in range(3):
        centres = grid.centres_1d(axis, device)
        low = flow_field.origin_m[axis] - spacing
        high = flow_field.origin_m[axis] + shape[axis] * spacing
        inside = torch.nonzero((centres >= low) & (centres <= high)).flatten()
        if len(inside) == 0:
            ranges.append(None)
            continue
        ranges.append(slice(int(inside[0]), int(inside[-1]) + 1))
        axes.append(centres[ranges[-1]])
    if not grid.axis_aligned:
        return _velocity_oriented(flow_field, grid, device)
    velocity = torch.zeros((3, *grid.shape), dtype=torch.float32, device=device)
    has_flow = torch.zeros(grid.shape, dtype=torch.bool, device=device)
    if any(r is None for r in ranges):
        return velocity, has_flow
    normalised = []
    for axis, centres in enumerate(axes):
        origin = torch.tensor(flow_field.origin_m[axis], **unit)
        normalised.append(2.0 * (centres - origin) / (spacing * (shape[axis] - 1)) - 1.0)
    mesh = torch.stack(torch.meshgrid(*normalised, indexing="ij"), dim=-1)
    coords = mesh.flip(-1).to(torch.float32)[None]  # (1, nx, ny, nz, 3): z, y, x order
    source = torch.tensor(flow_field.velocity_m_s, device=device, dtype=torch.float32)[None]
    mask = torch.tensor(flow_field.fluid_mask, device=device, dtype=torch.float32)[None, None]
    sampled = F.grid_sample(
        source, coords, mode="bilinear", padding_mode="zeros", align_corners=True
    )[0]
    inside_flow = (
        F.grid_sample(mask, coords, mode="nearest", padding_mode="zeros", align_corners=True)[0, 0]
        > 0.5
    )
    region = tuple(ranges)
    velocity[(slice(None), *region)] = sampled * inside_flow
    has_flow[region] = inside_flow
    return velocity, has_flow


def _velocity_oriented(flow_field, grid, device):
    """``velocity_volume`` for a rotated grid: same sampling at the world voxel centers."""
    shape = flow_field.fluid_mask.shape
    spacing = flow_field.spacing_m
    origin = torch.tensor(flow_field.origin_m, dtype=torch.float64, device=device)
    extent = torch.tensor(shape, dtype=torch.float64, device=device) * spacing
    centres = grid.world_centres(device)  # (nx, ny, nz, 3) world, x y z order
    inside = ((centres >= origin - spacing) & (centres <= origin + extent)).all(-1)
    normalised = (
        2.0 * (centres - origin) / (spacing * (torch.tensor(shape, device=device) - 1)) - 1.0
    )
    coords = normalised.flip(-1).to(torch.float32)[None]
    source = torch.tensor(flow_field.velocity_m_s, device=device, dtype=torch.float32)[None]
    mask = torch.tensor(flow_field.fluid_mask, device=device, dtype=torch.float32)[None, None]
    sampled = F.grid_sample(
        source, coords, mode="bilinear", padding_mode="zeros", align_corners=True
    )[0]
    nearest = (
        F.grid_sample(mask, coords, mode="nearest", padding_mode="zeros", align_corners=True)[0, 0]
        > 0.5
    )
    has_flow = nearest & inside
    return sampled * has_flow, has_flow


def apply_flow_factors(
    signal_volume, velocity_volume, has_flow, plane_normal, protocol, *, spacing_m, fresh_signal
):
    """Inflow replacement and intravoxel dephasing of ``signal_volume`` where ``has_flow``.

    ``signal_volume`` (nx, ny, nz) is the static signal; ``velocity_volume`` (3, nx, ny, nz)
    m/s; ``plane_normal`` the slice normal (through-plane component v_n); ``protocol.flow``
    holds ``t_inflow_s`` and ``v_dephase_m_s`` (illustrative assumptions);
    ``spacing_m`` is the raster spacing that scales the gradient to an in-voxel spread;
    ``fresh_signal`` is the fully recovered inflowing signal pd sin(a) of blood. Voxels
    outside ``has_flow`` are returned unchanged. ``velocity_volume`` vectors are world vectors
    and the finite differences run along the (possibly rotated) grid axes; the Frobenius norm of
    the velocity gradient is invariant under that rotation of the derivative index, so the spread
    does not depend on the grid orientation beyond truncation error. The gradient is taken on
    the resampled field,
    so the step at the edge of the flow domain also counts as a spread there (a documented
    limit). Pure tensor operations on ``signal_volume``'s device.
    """
    flow = protocol.flow
    if flow is None:
        raise ValueError("The protocol has no flow block")
    device = signal_volume.device
    velocity = velocity_volume.to(device=device, dtype=torch.float32)
    normal = torch.as_tensor(plane_normal, dtype=torch.float32, device=device)
    v_n = torch.einsum("c,cxyz->xyz", normal, velocity)
    inflow = (v_n.abs() * (flow.t_inflow_s / protocol.slice_thickness_m)).clamp(0.0, 1.0)
    replaced = signal_volume + (fresh_signal - signal_volume) * inflow
    squared = torch.zeros_like(signal_volume)
    for component in range(3):
        for gradient in torch.gradient(velocity[component], spacing=spacing_m):
            squared += gradient**2
    spread = spacing_m * torch.sqrt(squared)
    dephased = replaced * torch.exp(-((spread / flow.v_dephase_m_s) ** 2))
    return torch.where(has_flow.to(device), dephased, signal_volume)
