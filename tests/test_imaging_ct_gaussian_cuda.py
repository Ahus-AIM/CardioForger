"""Independent forward, padding-transpose and live Gaussian-width controls."""

import math

import pytest
import torch

from cardioforger.imaging.ct import tensor_effects
from cardioforger.imaging.ct.tensor_controls import gaussian_radius

CUDA = pytest.mark.skipif(
    not torch.cuda.is_available(), reason="Native FP64 CT Gaussian needs CUDA"
)


def blur(image, sigma, backend, *, padding="constant", pitch=(1.0, 1.0), multiplier=1):
    with tensor_effects.gaussian_execution(backend):
        return tensor_effects._gaussian_blur(
            image, sigma, padding=padding, pitch=pitch, multiplier=multiplier
        )


@CUDA
@pytest.mark.parametrize("padding", ["constant", "replicate"])
@pytest.mark.parametrize("shape", [(2, 7, 13), (1, 1), (1, 9), (8, 1), (2, 3, 1, 7)])
@pytest.mark.parametrize("width", [0.0, 0.4, 2.37, 20.0, 26.4])
def test_forward_and_both_vjps_match_reference_including_large_edge_support(padding, shape, width):
    generator = torch.Generator(device="cuda:0").manual_seed(629)
    image = torch.randn(shape, generator=generator, device="cuda:0", dtype=torch.float64)
    image.requires_grad_()
    sigma = torch.tensor(width, device="cuda:0", dtype=torch.float64, requires_grad=True)
    weight = torch.randn(shape, generator=generator, device="cuda:0", dtype=torch.float64)
    actual, expected = (blur(image, sigma, name, padding=padding) for name in ("cuda", "torch"))
    torch.testing.assert_close(actual, expected, rtol=2e-11, atol=2e-11)
    got = torch.autograd.grad(actual, (image, sigma), weight)
    reference = torch.autograd.grad(expected, (image, sigma), weight)
    for a, b in zip(got, reference, strict=True):
        torch.testing.assert_close(a, b, rtol=2e-10, atol=2e-11)
        assert torch.isfinite(a).all()


@CUDA
@pytest.mark.parametrize("padding", ["constant", "replicate"])
def test_anisotropic_physical_width_and_broad_component_chain_rule(padding):
    image = torch.arange(2 * 11 * 17, device="cuda:0", dtype=torch.float64).reshape(2, 11, 17)
    image = image.sin().requires_grad_()
    sigma = torch.tensor(0.0237, device="cuda:0", dtype=torch.float64, requires_grad=True)
    direction = image.detach().cos()
    weight = torch.linspace(-0.2, 0.8, image.numel(), device="cuda:0").reshape_as(image).double()

    def objective(values, width):
        return (
            blur(values, width, "cuda", padding=padding, pitch=(0.002, 0.003), multiplier=2)
            * weight
        ).sum()

    gx, gs = torch.autograd.grad(objective(image, sigma), (image, sigma))
    epsilon = 1e-6
    expected = (
        objective(image.detach() + epsilon * direction, sigma.detach() + epsilon * 0.01)
        - objective(image.detach() - epsilon * direction, sigma.detach() - epsilon * 0.01)
    ) / (2 * epsilon)
    torch.testing.assert_close((gx * direction).sum() + gs * 0.01, expected, rtol=2e-6, atol=1e-8)


@CUDA
def test_original_three_sigma_tails_and_normalization_are_retained():
    image = torch.zeros((131, 131), device="cuda:0", dtype=torch.float64)
    image[65, 65] = 1
    for sigma in (10.0, 20.0):
        width = torch.tensor(sigma, device="cuda:0", dtype=torch.float64)
        result = blur(image, width, "cuda")
        radius = gaussian_radius(width)
        assert radius == 3 * sigma
        assert result[65, 65 + radius + 1] == 0
        torch.testing.assert_close(
            result.sum(), torch.ones((), device="cuda:0", dtype=torch.float64)
        )
        assert float(result[65, 65 + radius] / result[65, 65]) == pytest.approx(
            math.exp(-4.5), rel=1e-12
        )


@CUDA
def test_native_repeated_graphs_noncontiguous_input_and_current_stream():
    stream = torch.cuda.Stream()
    with torch.cuda.stream(stream):
        image = torch.arange(3 * 17 * 23, device="cuda:0", dtype=torch.float64).reshape(3, 17, 23)
        image = image.transpose(-1, -2).requires_grad_()
        sigma = torch.tensor(1.37, device="cuda:0", dtype=torch.float64, requires_grad=True)
        for _ in range(2):
            actual = blur(image, sigma, "cuda", padding="replicate")
            expected = blur(image, sigma, "torch", padding="replicate")
            torch.testing.assert_close(actual, expected, rtol=1e-12, atol=1e-10)
            grads = torch.autograd.grad(actual.square().mean(), (image, sigma))
            assert all(torch.isfinite(g).all() for g in grads)
    stream.synchronize()


@CUDA
def test_support_boundary_uses_original_same_stencil_derivative():
    image = torch.arange(143, device="cuda:0", dtype=torch.float64).sin().reshape(11, 13)
    sigma = torch.tensor(1.0, device="cuda:0", dtype=torch.float64, requires_grad=True)

    def objective(s):
        return blur(image, s, "cuda").square().sum()

    value = objective(sigma)
    (gradient,) = torch.autograd.grad(value, sigma)
    step = 1e-5
    finite = (
        3 * value.detach()
        - 4 * objective(sigma.detach() - step)
        + objective(sigma.detach() - 2 * step)
    ) / (2 * step)
    torch.testing.assert_close(gradient, finite, rtol=1e-6, atol=1e-8)


@CUDA
def test_auto_keeps_out_of_tile_domain_on_original_torch_path():
    for dtype, width in [(torch.float32, 30.0), (torch.float64, 30.0)]:
        image = torch.arange(35, device="cuda:0", dtype=dtype).reshape(5, 7)
        sigma = torch.tensor(width, device="cuda:0", dtype=dtype)
        torch.testing.assert_close(
            blur(image, sigma, "auto"), blur(image, sigma, "torch"), rtol=0, atol=0
        )
        with pytest.raises(ValueError, match="tile domain"):
            blur(image, sigma, "cuda")


@CUDA
@pytest.mark.parametrize("padding", ["constant", "replicate"])
@pytest.mark.parametrize("shape", [(3, 17, 131), (1, 1), (1, 9), (8, 1)])
@pytest.mark.parametrize("width", [0.0, 0.4, 2.37, 20.0])
def test_fp32_forward_and_vjps_against_fp64(padding, shape, width):
    generator = torch.Generator(device="cuda:0").manual_seed(629)
    image = torch.randn(shape, generator=generator, device="cuda:0", dtype=torch.float64)
    image.requires_grad_()
    sigma = torch.tensor(width, device="cuda:0", dtype=torch.float64, requires_grad=True)
    weight = torch.randn(shape, generator=generator, device="cuda:0", dtype=torch.float64)
    reference = blur(image, sigma, "cuda", padding=padding)
    with tensor_effects.gaussian_precision("float32"):
        actual = blur(image, sigma, "cuda", padding=padding)
    assert actual.dtype == image.dtype
    got = torch.autograd.grad(actual, (image, sigma), weight)
    expected = torch.autograd.grad(reference, (image, sigma), weight)
    for a, b in zip((actual, *got), (reference, *expected), strict=True):
        scale = max(float(b.detach().abs().max()), 1.0)
        torch.testing.assert_close(a, b, rtol=0, atol=1e-6 * scale)


@CUDA
def test_fp32_native_preserves_support_current_stream_and_dtype():
    stream = torch.cuda.Stream()
    with torch.cuda.stream(stream):
        image = torch.zeros((131, 131), device="cuda:0", dtype=torch.float32)
        image[65, 65] = 1
        sigma = torch.tensor(20.0, device="cuda:0", dtype=torch.float64, requires_grad=True)
        result = blur(image.t(), sigma, "auto")
        assert result.dtype == torch.float32
        assert result[65, 126] == 0
        assert float(result.detach().sum()) == pytest.approx(1.0, abs=1e-6)
        assert float(result.detach()[65, 125] / result.detach()[65, 65]) == pytest.approx(
            math.exp(-4.5), rel=1e-6
        )
        assert torch.isfinite(torch.autograd.grad(result.square().sum(), sigma)[0])
    stream.synchronize()


def test_execution_scope_is_nested_restored_and_cpu_reference_remains_available():
    image, sigma = torch.ones(5, 7, dtype=torch.float64), torch.tensor(0.4, dtype=torch.float64)
    expected = blur(image, sigma, "torch", padding="replicate")
    with tensor_effects.gaussian_execution("torch"):
        with (
            tensor_effects.gaussian_execution("cuda"),
            pytest.raises(ValueError, match="tile domain"),
        ):
            tensor_effects._gaussian_blur(image, sigma)
        torch.testing.assert_close(tensor_effects._gaussian_blur(image, sigma), expected)
    torch.testing.assert_close(tensor_effects._gaussian_blur(image, sigma), expected)
    with (
        pytest.raises(ValueError, match="auto, torch or cuda"),
        tensor_effects.gaussian_execution("invalid"),
    ):
        pass


@CUDA
def test_fp32_table_reuse_keeps_width_gradients_and_tracks_mutations():
    image = torch.arange(143, device="cuda:0", dtype=torch.float64).sin().reshape(11, 13)
    sigma = torch.tensor(0.4, device="cuda:0", dtype=torch.float64, requires_grad=True)
    with tensor_effects.gaussian_precision("float32"):
        for width in (0.4, 2.37, 0.4):
            with torch.no_grad():
                sigma.fill_(width)
            actual = sum(blur(image * factor, sigma, "cuda").square().sum() for factor in (1, 2))
            with tensor_effects.gaussian_precision("float64"):
                expected = sum(
                    blur(image * factor, sigma, "cuda").square().sum() for factor in (1, 2)
                )
            a = torch.autograd.grad(actual, sigma)[0]
            b = torch.autograd.grad(expected, sigma)[0]
            torch.testing.assert_close(a, b, rtol=1e-6, atol=1e-6)
    with torch.inference_mode(), tensor_effects.gaussian_precision("float32"):
        width = torch.tensor(0.4, device="cuda:0", dtype=torch.float64)
        first = blur(image, width, "cuda")
        width.fill_(2.37)
        second = blur(image, width, "cuda")
        assert not torch.equal(first, second)


@CUDA
def test_fp32_table_scope_preserves_independent_stream_execution():
    image = (
        torch.arange(3 * 17 * 131, device="cuda:0", dtype=torch.float64).sin().reshape(3, 17, 131)
    )
    sigma = torch.tensor(2.37, device="cuda:0", dtype=torch.float64, requires_grad=True)
    streams = [torch.cuda.Stream(), torch.cuda.Stream()]
    for stream in streams:
        stream.wait_stream(torch.cuda.current_stream())
    with tensor_effects.gaussian_precision("float32"):
        outputs = []
        for stream in streams:
            with torch.cuda.stream(stream):
                value = blur(image, sigma, "cuda").square().sum()
                outputs.append((value, torch.autograd.grad(value, sigma)[0]))
        for stream in streams:
            stream.synchronize()
    for a, b in zip(*outputs, strict=True):
        torch.testing.assert_close(a, b, rtol=0, atol=0)
