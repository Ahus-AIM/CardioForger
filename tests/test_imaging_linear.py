import pytest
import torch
from imaging_support import devices

from cardioforger.imaging.linear import rows_matmul


@pytest.mark.parametrize("device", devices())
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_rows_matmul_matches_the_matrix_product(device, dtype):
    generator = torch.Generator().manual_seed(0)
    points = torch.randn(1000, 3, dtype=torch.float64, generator=generator).to(device, dtype)
    matrix = torch.linalg.qr(torch.randn(3, 3, dtype=torch.float64, generator=generator))[0]
    matrix = matrix.to(device, dtype)
    out = rows_matmul(points, matrix)
    assert out.dtype == dtype and out.shape == points.shape
    tolerance = 4 * torch.finfo(dtype).eps * points.abs().max()
    assert (out - points @ matrix).abs().max() <= tolerance
    batched = rows_matmul(points.reshape(10, 100, 3), matrix)
    assert torch.equal(batched.reshape(-1, 3), out)
