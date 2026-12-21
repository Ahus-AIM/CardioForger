"""Affine attachment, material protection, and explicit unsupported-modality check."""

from types import SimpleNamespace

import numpy as np
import pytest
import torch

from cardioforger.imaging.scene.native_partition import NativePartitionLayer
from cardioforger.imaging.volume import VoxelGrid


def layer():
    parts = SimpleNamespace(
        cells=torch.tensor([[0, 1, 2, 3]]), labels=torch.tensor([30]), mesh_identity="test"
    )
    spec = {
        "schema": 1,
        "provenance": "test",
        "mesh_identity": "test",
        "source_cells": [0],
        "barycentric_tets": [np.eye(4).tolist()],
    }
    return NativePartitionLayer(parts, spec)


def test_partition_moves_with_affine_mesh_and_protects_nonmyocardium():
    part = layer()
    xyz = np.array([[0.0, 0, 0], [2, 0, 0], [0, 2, 0], [0, 0, 2]])
    grid = VoxelGrid((0.0, 0, 0), 0.25, (10, 10, 10))
    source = torch.full(grid.shape, 30, dtype=torch.int32)
    source[0, 0, 0] = 101
    painted, _ = part.paint(source, grid, SimpleNamespace(positions_m=xyz))
    assert painted[0, 0, 0] == 101
    assert painted[1, 1, 1] == 2001
    assert painted[9, 9, 9] == 30
    moved, _ = part.paint(source, grid, SimpleNamespace(positions_m=xyz + np.array([1, 0, 0])))
    assert moved[1, 1, 1] == 30
    assert moved[5, 1, 1] == 2001
    assert source[1, 1, 1] == 30


def test_partition_refuses_unqualified_ultrasound():
    with pytest.raises(ValueError, match="CT/MR-only"):
        layer().scatterers(1.0, 0)
