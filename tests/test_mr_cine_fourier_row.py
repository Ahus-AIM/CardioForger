"""Complex row-only acquisition against independent full two-dimensional FFTs."""

import pytest
import torch

from cardioforger.imaging.mr.cine_fourier_row import FourierRowReadout


def tensors(matrix, channels, dtype, device="cpu"):
    generator = torch.Generator(device="cpu").manual_seed(4103)
    image = torch.randn(matrix, dtype=dtype, generator=generator).to(device)
    maps = torch.randn((channels, *matrix), dtype=dtype, generator=generator).to(device)
    return image, maps


def error(actual, expected):
    difference = (actual - expected).abs().double()
    return (
        (difference.max() / expected.abs().max()).item(),
        (difference.square().sum() / expected.abs().double().square().sum()).sqrt().item(),
    )


@pytest.mark.parametrize("matrix,channels", [((7, 9), 1), ((16, 12), 3), ((32, 32), 8)])
@pytest.mark.parametrize("dtype", [torch.complex64, torch.complex128])
def test_every_complex_row_matches_independent_fft(matrix, channels, dtype):
    image, maps = tensors(matrix, channels, dtype)
    reader = FourierRowReadout(matrix, device="cpu", dtype=dtype)
    actual = torch.stack([reader(image, maps, row) for row in range(matrix[0])], -2)
    expected = torch.fft.fft2(image[None] * maps, norm="ortho")
    maximum, rms = error(actual, expected)
    limit = 1e-6 if dtype == torch.complex64 else 5e-14
    assert maximum <= limit and rms <= limit, (maximum, rms)
    assert actual.dtype == expected.dtype
    assert actual.shape == expected.shape
    one = reader(image, maps, matrix[0] // 2)
    assert one.untyped_storage().nbytes() == one.numel() * one.element_size()


def test_coherent_cancellation_and_large_dynamic_range():
    matrix = (64, 48)
    image, maps = tensors(matrix, 4, torch.complex64)
    # Include a strong coherent component and weak spatial variation. Comparing
    # the whole complex acquisition keeps canceled rows in the error census.
    image = image * 1e-4 + 1e4 * (1 + 1j)
    maps[0] = 1
    reader = FourierRowReadout(matrix, device="cpu")
    actual = torch.stack([reader(image, maps, row) for row in range(matrix[0])], -2)
    expected = torch.fft.fft2(image[None] * maps, norm="ortho")
    maximum, rms = error(actual, expected)
    assert maximum <= 1e-6 and rms <= 1e-6, (maximum, rms)


def test_live_image_receive_gradients_and_noncontiguous_views():
    image, maps = tensors((9, 7), 2, torch.complex128)
    image = image.T.detach().requires_grad_()
    maps = maps.transpose(-1, -2).detach().requires_grad_()
    reader = FourierRowReadout((7, 9), device="cpu", dtype=torch.complex128)
    row = torch.tensor(3, dtype=torch.int64)
    result = reader(image, maps, row)
    reference = torch.fft.fft2(image[None] * maps, norm="ortho")[:, 3]
    weights = torch.arange(1, 10, dtype=torch.float64)
    loss = (result.real * weights + result.imag.square()).sum()
    expected_loss = (reference.real * weights + reference.imag.square()).sum()
    actual = torch.autograd.grad(loss, (image, maps), create_graph=True)
    expected = torch.autograd.grad(expected_loss, (image, maps), create_graph=True)
    for a, b in zip(actual, expected, strict=True):
        torch.testing.assert_close(a, b, atol=1e-12, rtol=1e-12)
    # A second call must use live maps rather than a cached image/receive product.
    changed = reader(image * 0.7, maps * (1 + 0.3j), 3)
    torch.testing.assert_close(changed, reference * 0.7 * (1 + 0.3j), atol=1e-12, rtol=1e-12)
    second = torch.autograd.grad(actual[0].abs().square().sum(), maps)[0]
    assert torch.isfinite(second).all()


def test_bad_metadata_rejected():
    reader = FourierRowReadout((4, 6), device="cpu")
    image, maps = tensors((4, 6), 1, torch.complex64)
    with pytest.raises(ValueError, match="outside"):
        reader(image, maps, 4)
    with pytest.raises(ValueError, match="int64"):
        reader(image, maps, torch.tensor(1.0))
    with pytest.raises(ValueError, match="dimensions"):
        reader(image, maps[:, :, :-1], 0)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_cuda_native_rows_current_stream_and_capture():
    device = "cuda:0"
    image, maps = tensors((256, 256), 8, torch.complex64, device)
    reader = FourierRowReadout(image.shape, device=device)
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream), torch.no_grad():
        actual = torch.stack([reader(image, maps, row) for row in (0, 3, 127, 128, 255)], -2)
        expected = torch.fft.fft2(image[None] * maps, norm="ortho")[:, (0, 3, 127, 128, 255)]
        row = torch.tensor([3], device=device, dtype=torch.int64)
        reader(image, maps, row)  # Compile kernels and prepare the FFT before capture.
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            captured = reader(image, maps, row)
        graph.replay()
        before = captured.clone()
        row.fill_(127)
        graph.replay()
        after = captured.clone()
        image.mul_(0.6 + 0.2j)
        maps.mul_(0.7 - 0.1j)
        graph.replay()
        changed = captured.clone()
    stream.synchronize()
    maximum, rms = error(actual, expected)
    assert maximum <= 1e-6 and rms <= 1e-6, (maximum, rms)
    torch.testing.assert_close(before, expected[:, 1], atol=2e-6, rtol=1e-6)
    torch.testing.assert_close(after, expected[:, 2], atol=2e-6, rtol=1e-6)
    torch.testing.assert_close(changed, after * (0.6 + 0.2j) * (0.7 - 0.1j), atol=2e-6, rtol=1e-6)
