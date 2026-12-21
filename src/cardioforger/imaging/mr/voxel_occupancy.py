"""Finite-voxel quadrature of existing vascular primitives, in world metres."""

from itertools import product

import numpy as np
import torch


def segment_voxel_distances(centres, start, end, spacing_m, rotation):
    """64 Gauss-Legendre samples per voxel; segment ownership stays fixed.

    This integrates geometry before material mixing. It does not turn a thin
    vessel intersecting a voxel center into one voxel of pure blood. End-cap
    distance matches the existing finite-segment/spherical-end convention.
    """
    offset, weight = voxel_quadrature(centres, spacing_m, rotation)
    axis = end - start
    length2 = axis.square().sum(-1).clamp_min(1e-20)
    relative = centres[:, None] + offset - start[:, None]
    fraction = (relative * axis[:, None]).sum(-1) / length2[:, None]
    distance = (relative - fraction.clamp(0, 1)[..., None] * axis[:, None]).norm(dim=-1)
    return distance, weight


def voxel_quadrature(centres, spacing_m, rotation):
    """World offsets and normalized weights for a finite acquisition voxel."""
    nodes, weights = np.polynomial.legendre.leggauss(4)
    tuples = list(product(range(4), repeat=3))
    offset = centres.new_tensor([[nodes[k] / 2 for k in index] for index in tuples])
    weight = centres.new_tensor([np.prod([weights[k] / 2 for k in index]) for index in tuples])
    offset = (
        offset * spacing_m @ torch.as_tensor(rotation, device=centres.device, dtype=centres.dtype).T
    )
    return offset, weight


def voxel_fraction(distances, weights, radius, width):
    """Smooth physical interface integrated over a finite voxel; differentiable."""
    return (torch.sigmoid((radius[:, None] - distances) / width) * weights).sum(-1)
