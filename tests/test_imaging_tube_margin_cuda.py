"""Streamed tube pairs preserve the existing CUDA field and painting decisions."""

import numpy as np
import pytest
import torch
from imaging_support import devices

from cardioforger.imaging.scene import tubes
from cardioforger.imaging.volume import VoxelGrid


def geometry(device):
    angle = np.linspace(0, 2.0, 9)
    points = np.stack(
        [0.03 + 0.02 * np.sin(angle), 0.03 + 0.02 * (1 - np.cos(angle)), 0.01 * angle + 0.01],
        1,
    )
    return (
        torch.tensor(points, dtype=torch.float64, device=device),
        torch.linspace(0.004, 0.002, len(points), dtype=torch.float64, device=device),
    )


@pytest.mark.parametrize("device", devices())
@pytest.mark.parametrize("budget", [17, 50000])
def test_curved_clipped_field_keeps_original_float_bits(device, budget):
    poly, radius = geometry(device)
    args = (poly, radius, 0.001, (70, 80, 40), 0.002)
    lo, actual = tubes.tube_margin(*args, pair_budget=budget)
    expected_lo, expected = tubes.tube_margin(*args, pair_budget=budget, backend="torch")
    assert lo == expected_lo
    assert torch.equal(actual.view(torch.int32), expected.view(torch.int32))
    assert torch.equal(poly, geometry(device)[0])


@pytest.mark.parametrize("device", devices())
def test_strided_geometry_and_float32_radii_keep_original_bits(device):
    poly, radius = geometry(device)
    poly = poly.T.contiguous().T
    radius = torch.stack([radius.float(), radius.float()], 1)[:, 0]
    assert not poly.is_contiguous() and not radius.is_contiguous()
    args = (poly, radius, 0.001, (70, 80, 40), 0.002)
    lo, actual = tubes.tube_margin(*args)
    expected_lo, expected = tubes.tube_margin(*args, backend="torch")
    assert lo == expected_lo
    assert torch.equal(actual.view(torch.int32), expected.view(torch.int32))


@pytest.mark.parametrize("device", devices())
def test_overlapping_plaque_lumen_wall_counts_and_protection(device):
    poly, radius = geometry(device)
    grid = VoxelGrid((0, 0, 0), 0.001, (70, 80, 40))
    part = torch.zeros(grid.shape, dtype=torch.int32, device=device)
    part[30:35] = 9
    original = part.clone()
    items = [
        tubes.PaintItem(poly, radius, 0.002, 1, 2, 3, 0.0008),
        tubes.PaintItem(poly + 0.0003, radius * 0.8, 0.002, 4, 5),
    ]
    args = (part, grid, items, (0,), (0, 2, 5), device)
    actual, counts = tubes.paint_tubes(*args)
    expected, expected_counts = tubes.paint_tubes(*args, margin_backend="torch")
    assert counts == expected_counts
    assert torch.equal(actual, expected)
    assert torch.equal(part, original)
    assert torch.equal(actual[original == 9], original[original == 9])


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA tube arithmetic guards")
@pytest.mark.parametrize("tiny,spacing,reach", [(1e-22, 1e-22, 2e-22), (1e-40, 0.001, 0.002)])
def test_underflow_domain_requires_original_torch(tiny, spacing, reach):
    from cardioforger.imaging.scene.tube_cuda import fill_margin

    poly = torch.tensor([[0, 0, 0], [tiny, tiny, tiny]], dtype=torch.float64, device="cuda:0")
    radius = torch.full((2,), tiny, dtype=torch.float64, device="cuda:0")
    args = (poly, radius, spacing, (3, 4, 5), reach)
    assert not fill_margin(tubes._margin_setup(*args), args[2])
    lo, actual = tubes.tube_margin(*args)
    expected_lo, expected = tubes.tube_margin(*args, backend="torch")
    assert lo == expected_lo
    assert torch.equal(actual.view(torch.int32), expected.view(torch.int32))


@pytest.mark.parametrize("device", devices())
def test_empty_box_and_zero_length_segment(device):
    poly = torch.tensor([[0.01, 0.01, 0.01]] * 2, device=device, dtype=torch.float64)
    radius = torch.full((2,), 0.002, device=device, dtype=torch.float64)
    args = (poly, radius, 0.001, (20, 20, 20), 0.001)
    lo, actual = tubes.tube_margin(*args)
    expected_lo, expected = tubes.tube_margin(*args, backend="torch")
    assert lo == expected_lo
    assert torch.equal(actual.view(torch.int32), expected.view(torch.int32))
    shifted = (poly + 1, *args[1:])
    assert tubes.tube_margin(*shifted) is None
    assert tubes.tube_margin(*shifted, backend="torch") is None


@pytest.mark.parametrize("device", devices())
def test_autograd_keeps_the_original_path(device, monkeypatch):
    from cardioforger.imaging.scene import tube_cuda

    def unexpected(*args):
        raise AssertionError("autograd must not enter the native margin")

    monkeypatch.setattr(tube_cuda, "fill_margin", unexpected)
    poly, radius = geometry(device)
    poly.requires_grad_()
    lo, actual = tubes.tube_margin(poly, radius, 0.001, (70, 80, 40), 0.002)
    expected_lo, expected = tubes.tube_margin(
        poly, radius, 0.001, (70, 80, 40), 0.002, backend="torch"
    )
    assert lo == expected_lo
    assert actual.requires_grad
    assert torch.equal(actual, expected)


def test_reference_and_backend_errors():
    poly, radius = geometry("cpu")
    args = (poly, radius, 0.001, (70, 80, 40), 0.002)
    with pytest.raises(ValueError, match="backend"):
        tubes.tube_margin(*args, backend="missing")
    with pytest.raises(ValueError, match="CUDA"):
        tubes.tube_margin(*args, backend="fused")


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA tube stream ownership")
def test_nondefault_stream_reads_its_current_geometry():
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        poly, radius = geometry("cuda:0")
        poly = poly + torch.tensor([0.001, -0.002, 0.003], device=poly.device)
        args = (poly, radius, 0.001, (70, 80, 40), 0.002)
        lo, actual = tubes.tube_margin(*args)
        expected_lo, expected = tubes.tube_margin(*args, backend="torch")
        assert lo == expected_lo
        assert torch.equal(actual.view(torch.int32), expected.view(torch.int32))
    stream.synchronize()


@pytest.mark.skipif(torch.cuda.device_count() < 2, reason="needs two CUDA devices")
def test_margin_uses_geometry_device_without_changing_current_device():
    current = torch.cuda.current_device()
    target = (current + 1) % torch.cuda.device_count()
    poly, radius = geometry(f"cuda:{target}")
    poly = poly.T.contiguous().T
    radius = torch.stack([radius.float(), radius.float()], 1)[:, 0]
    args = (poly, radius, 0.001, (70, 80, 40), 0.002)
    lo, actual = tubes.tube_margin(*args)
    expected_lo, expected = tubes.tube_margin(*args, backend="torch")
    assert lo == expected_lo
    assert torch.equal(actual.view(torch.int32), expected.view(torch.int32))
    assert torch.cuda.current_device() == current
