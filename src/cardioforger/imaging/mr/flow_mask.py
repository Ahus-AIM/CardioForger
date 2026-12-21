"""Saved-flow mask for MR consumers that do not use Eulerian vector velocity.

Saved FlowField loading, validation and identity are unchanged. The oriented mask
expressions match flow._velocity_oriented; the full sampler remains reference.
"""

import torch
import torch.nn.functional as F

from cardioforger.imaging import flow
from cardioforger.imaging.frames import FlowField


def mask_volume(field, grid, device):
    # Other implementations/axis-aligned consumers retain the full reference.
    if not isinstance(field, FlowField) or grid.axis_aligned:
        return flow.velocity_volume(field, grid, device)[1]
    shape = field.fluid_mask.shape
    if min(shape) < 2:
        raise ValueError("A flow field needs at least two cells along every axis")
    # Verbatim mask-producing slice of _velocity_oriented. No math/dtype changes.
    spacing = field.spacing_m
    origin = torch.tensor(field.origin_m, dtype=torch.float64, device=device)
    extent = torch.tensor(shape, dtype=torch.float64, device=device) * spacing
    centres = grid.world_centres(device)
    inside = ((centres >= origin - spacing) & (centres <= origin + extent)).all(-1)
    normalised = (
        2.0 * (centres - origin) / (spacing * (torch.tensor(shape, device=device) - 1)) - 1.0
    )
    coords = normalised.flip(-1).to(torch.float32)[None]
    mask = torch.tensor(field.fluid_mask, device=device, dtype=torch.float32)[None, None]
    nearest = (
        F.grid_sample(mask, coords, mode="nearest", padding_mode="zeros", align_corners=True)[0, 0]
        > 0.5
    )
    return nearest & inside
