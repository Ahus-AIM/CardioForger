"""Shared categorical projection preserves every Joseph basis and component."""

import math

import pytest
import torch
from test_imaging_ct_projector_cuda import acquisition

from cardioforger.imaging.ct.basis_projector_cuda import project_basis
from cardioforger.imaging.ct.projector import project
from cardioforger.imaging.volume import VoxelGrid

CUDA = pytest.mark.skipif(not torch.cuda.is_available(), reason="Shared CT basis needs CUDA")


@CUDA
@pytest.mark.parametrize("channels", [5, 25])
@pytest.mark.parametrize("split", [False, True])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_shared_basis_matches_each_reference_component(channels, split, dtype):
    grid = VoxelGrid((-0.027, -0.019, -0.013), 0.004, (13, 11, 9))
    sample_grid = grid
    if split:
        grid = VoxelGrid((-0.027, -0.019, -0.005), 0.004, (13, 11, 7))
    generator = torch.Generator(device="cuda:0").manual_seed(18)
    labels = torch.randint(
        channels - 1, grid.shape, dtype=torch.int32, device="cuda:0", generator=generator
    )
    lookup = torch.arange(channels - 1, dtype=torch.int32, device="cuda:0")
    texture = torch.randn((1, *grid.shape), device="cuda:0", generator=generator)
    angles = (0.0, math.pi / 2, 1.1)
    slots = torch.tensor([2, 0, 3], device="cuda:0")
    acq = acquisition()
    output = torch.zeros(
        (4, channels, acq.detector_rows, acq.detector_cols), device="cuda:0", dtype=dtype
    )
    fields = torch.cat((torch.stack([(labels == i).float() for i in range(channels - 1)]), texture))
    z_range = (None, 0.0037) if split else None
    project_basis(
        labels, texture, lookup, grid, sample_grid, acq, angles, slots, output, z_range_m=z_range
    )
    expected = torch.zeros_like(output)
    for slot, angle in zip(slots, angles, strict=True):
        expected[slot] = project(
            fields, grid, acq, angle, sample_grid=sample_grid, z_range_m=z_range, backend="fused"
        ).to(dtype)
    torch.testing.assert_close(output, expected, rtol=0, atol=0)
    # A second call adds to existing storage (slab/cache accumulation semantics).
    project_basis(
        labels, texture, lookup, grid, sample_grid, acq, angles, slots, output, z_range_m=z_range
    )
    torch.testing.assert_close(output, expected + expected, rtol=0, atol=0)


@CUDA
def test_shared_basis_stream_lifetime_and_no_texture():
    grid = VoxelGrid((-0.02,) * 3, 0.004, (10, 10, 10))
    acq = acquisition()
    stream = torch.cuda.Stream()
    with torch.cuda.stream(stream):
        labels = torch.zeros(grid.shape, device="cuda:0", dtype=torch.int32)
        texture = torch.empty((0, *grid.shape), device="cuda:0")
        lookup = torch.tensor([0], device="cuda:0", dtype=torch.int32)
        output = torch.zeros((1, 1, acq.detector_rows, acq.detector_cols), device="cuda:0")
        project_basis(
            labels,
            texture,
            lookup,
            grid,
            grid,
            acq,
            [0.41],
            torch.tensor([0], device="cuda:0"),
            output,
        )
        del labels, texture, lookup
    stream.synchronize()
    expected = project(torch.ones(grid.shape, device="cuda:0"), grid, acq, 0.41, backend="fused")
    torch.testing.assert_close(output[0, 0], expected.float(), rtol=0, atol=0)
