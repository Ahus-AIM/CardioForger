"""Fused thin-surface occupancy against its torch reference."""

import os

import numpy as np
import pytest


def rectangle(x0, x1, z):
    return np.array([[x0, -0.0045, z], [x1, -0.0045, z], [x1, 0.0045, z], [x0, 0.0045, z]])


def test_existing_fused_occupancy_matches_reference_for_bounded_thickness_queries():
    import torch

    from cardioforger.imaging.scene.shell_leaflets import thin_surface_contains

    device = os.environ.get("CARDIAC_CONNECTIVITY_TEST_DEVICE")
    if not device:
        pytest.skip("Explicit owned CUDA device required for offline occupancy parity")
    points = torch.tensor(
        [[0, 0, z] for z in [-0.001, -0.0004, -0.0002, 0, 0.0002, 0.0004, 0.001]],
        dtype=torch.float64,
    )
    vertices = torch.tensor(rectangle(-0.0045, 0.0045, 0), dtype=torch.float64)
    faces = torch.tensor([[0, 1, 2], [0, 2, 3]])
    h = torch.tensor([0.00035, 0.000525], dtype=torch.float64)
    reference = thin_surface_contains(points, vertices[faces], h, backend="torch")
    actual = thin_surface_contains(
        points.to(device), vertices[faces].to(device), h.to(device), backend="fused"
    )
    np.testing.assert_array_equal(actual.cpu().numpy(), reference.numpy())
