"""Finite-voxel vessel geometry, area and continuous radius derivatives."""

import numpy as np
import torch

from cardioforger.imaging.mr.voxel_occupancy import (
    segment_voxel_distances,
    voxel_fraction,
)


def test_unresolved_cylinder_does_not_fill_whole_voxel():
    centre = torch.zeros(1, 3, dtype=torch.float64)
    start, end = centre.clone(), centre.clone()
    start[:, 2], end[:, 2] = -0.01, 0.01
    distances, weights = segment_voxel_distances(centre, start, end, 0.0015, np.eye(3))
    radius = torch.tensor([0.00035], dtype=torch.float64, requires_grad=True)
    fraction = voxel_fraction(distances, weights, radius, 0.000075)
    expected = np.pi * (0.00035 / 0.0015) ** 2
    assert 0.5 * expected < fraction < 1.5 * expected
    assert fraction < 0.3
    assert torch.autograd.gradcheck(
        lambda r: voxel_fraction(distances, weights, r, 0.000075), (radius,)
    )


def test_quadrature_preserves_area_under_translation_and_rotation():
    spacing = 0.00075
    xy = torch.cartesian_prod(torch.arange(-12, 13), torch.arange(-12, 13)).double() * spacing
    centres = torch.cat((xy, torch.zeros(len(xy), 1)), 1)
    for shift in (0.0, 0.00021):
        start = centres.new_tensor([shift, -shift, -0.02]).expand_as(centres)
        end = centres.new_tensor([shift, -shift, 0.02]).expand_as(centres)
        distances, weights = segment_voxel_distances(centres, start, end, spacing, np.eye(3))
        radius = centres.new_full((len(centres),), 0.002)
        area = voxel_fraction(distances, weights, radius, 0.00005).sum() * spacing**2
        np.testing.assert_allclose(area, np.pi * 0.002**2, rtol=0.025)
