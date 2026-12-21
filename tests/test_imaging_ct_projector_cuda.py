"""Native Joseph projection retains the discrete reference and matched volume VJP."""

import pytest
import torch

from cardioforger.imaging.ct.acquisition import CTAcquisition
from cardioforger.imaging.ct.projector import project
from cardioforger.imaging.volume import VoxelGrid

CUDA = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA Joseph projector control")


def acquisition():
    return CTAcquisition(
        0.6,
        1.1,
        (0.003, -0.002, 0.001),
        7,
        11,
        (0.007, 0.008),
        5,
        0.3,
        0.0,
        120,
        1e5,
        False,
        "independent native Joseph transpose test",
    )


@CUDA
@pytest.mark.parametrize("channels", [1, 3])
@pytest.mark.parametrize("split", [False, True])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_native_projection_matches_reference_and_matched_volume_vjp(channels, split, dtype):
    generator = torch.Generator(device="cuda:0").manual_seed(182)
    grid = VoxelGrid((-0.027, -0.019, -0.013), 0.004, (13, 11, 9))
    acq = acquisition()
    shape = grid.shape if channels == 1 else (channels, *grid.shape)
    volume = (
        torch.rand(shape, generator=generator, device="cuda:0", dtype=dtype) + 0.1
    ).requires_grad_()
    z_range = (None, 0.0037) if split else None
    reference = project(volume, grid, acq, 0.41, z_range_m=z_range)
    actual = project(volume, grid, acq, 0.41, z_range_m=z_range, backend="fused")
    assert torch.allclose(actual, reference, rtol=1e-6, atol=1e-10)
    cotangent = torch.randn(actual.shape, device="cuda:0", dtype=torch.float64, generator=generator)
    expected_grad = torch.autograd.grad(reference, volume, cotangent)[0]
    native_grad = torch.autograd.grad(actual, volume, cotangent)[0]
    relative = (native_grad - expected_grad).norm() / expected_grad.norm()
    assert float(relative) <= 1e-5
    # Independent operator dot product: random signed fields and detector cotangents.
    direction = torch.randn(shape, generator=generator, device="cuda:0")
    lhs = (
        project(direction, grid, acq, 0.41, z_range_m=z_range, backend="fused") * cotangent
    ).sum()
    rhs = (direction.double() * native_grad.double()).sum()
    assert torch.allclose(lhs, rhs, rtol=1e-5, atol=1e-8)
    epsilon = 0.01
    positive = project(
        volume.detach() + epsilon * direction,
        grid,
        acq,
        0.41,
        z_range_m=z_range,
        backend="fused",
    )
    negative = project(
        volume.detach() - epsilon * direction,
        grid,
        acq,
        0.41,
        z_range_m=z_range,
        backend="fused",
    )
    difference = ((positive - negative) * cotangent).sum() / (2 * epsilon)
    assert torch.allclose(difference, rhs, rtol=1e-3, atol=1e-7)


@CUDA
def test_native_slab_sum_and_gradient_use_full_grid_sample_positions():
    generator = torch.Generator(device="cuda:0").manual_seed(92)
    grid = VoxelGrid((-0.02, -0.02, -0.02), 0.004, (10, 10, 10))
    acq = acquisition()
    volume = torch.rand(grid.shape, generator=generator, device="cuda:0", requires_grad=True)
    whole = project(volume, grid, acq, 0.73, backend="fused")
    low_grid = VoxelGrid(grid.origin_m, grid.spacing_m, (10, 10, 7))
    high_grid = VoxelGrid((-0.02, -0.02, -0.008), grid.spacing_m, (10, 10, 7))
    low = project(
        volume[:, :, :7],
        low_grid,
        acq,
        0.73,
        sample_grid=grid,
        z_range_m=(None, 0.0),
        backend="fused",
    )
    high = project(
        volume[:, :, 3:],
        high_grid,
        acq,
        0.73,
        sample_grid=grid,
        z_range_m=(0.0, None),
        backend="fused",
    )
    assert torch.allclose(low + high, whole, rtol=1e-6, atol=1e-9)
    expected = torch.autograd.grad(whole.sum(), volume)[0]
    actual = torch.autograd.grad((low + high).sum(), volume)[0]
    assert torch.allclose(actual, expected, rtol=1e-5, atol=1e-8)


@CUDA
def test_native_projection_retains_no_tensors_and_honors_current_stream():
    grid = VoxelGrid((-0.02,) * 3, 0.004, (10, 10, 10))
    acq = acquisition()
    volume = torch.rand(grid.shape, device="cuda:0", requires_grad=True)
    saved = []
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with (
        torch.cuda.stream(stream),
        torch.autograd.graph.saved_tensors_hooks(
            lambda value: saved.append(value.numel() * value.element_size()) or value,
            lambda value: value,
        ),
    ):
        actual = project(volume, grid, acq, 0.5, backend="fused")
        actual.sum().backward()
    stream.synchronize()
    assert saved == []
    reference = project(volume, grid, acq, 0.5)
    assert torch.allclose(actual, reference, rtol=1e-6, atol=1e-10)
    assert torch.isfinite(volume.grad).all()


def test_native_projection_requires_cuda_and_valid_backend():
    volume = torch.zeros((2, 2, 2))
    grid = VoxelGrid((0.0,) * 3, 0.01, volume.shape)
    with pytest.raises(ValueError, match="requires CUDA"):
        project(volume, grid, acquisition(), 0.0, backend="fused")
    with pytest.raises(ValueError, match="projector backend"):
        project(volume, grid, acquisition(), 0.0, backend="invalid")


def test_native_atomic_backward_honors_torch_deterministic_policy():
    from cardioforger.imaging.ct.projector_cuda import check_atomic_backward

    enabled = torch.are_deterministic_algorithms_enabled()
    warn_only = torch.is_deterministic_algorithms_warn_only_enabled()
    try:
        torch.use_deterministic_algorithms(True)
        with pytest.raises(RuntimeError, match="nondeterministic"):
            check_atomic_backward()
        torch.use_deterministic_algorithms(True, warn_only=True)
        with pytest.warns(RuntimeWarning, match="nondeterministic"):
            check_atomic_backward()
    finally:
        torch.use_deterministic_algorithms(enabled, warn_only=warn_only)


@CUDA
@pytest.mark.parametrize("z", [-0.05, -0.008, 0.03])
@pytest.mark.parametrize("angle", [0.0, 1.57, 3.41])
def test_thin_slabs_keep_full_grid_lattice_and_zero_padding_halo(z, angle):
    sample_grid = VoxelGrid((-0.06,) * 3, 0.002, (60, 60, 60))
    slab = VoxelGrid((-0.025, -0.021, z), 0.002, (23, 19, 5))
    volume = torch.linspace(-1, 2, 23 * 19 * 5, device="cuda:0").reshape(slab.shape)
    reference = project(volume, slab, acquisition(), angle, sample_grid=sample_grid)
    actual = project(volume, slab, acquisition(), angle, sample_grid=sample_grid, backend="fused")
    torch.testing.assert_close(actual, reference, rtol=1e-6, atol=1e-10)
