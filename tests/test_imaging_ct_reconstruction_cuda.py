"""Direct FDK geometry reuse preserves the original detector samples and sums."""

import pytest
import torch

from cardioforger.imaging.ct.acquisition import CTAcquisition
from cardioforger.imaging.ct.reconstruction import fdk
from cardioforger.imaging.volume import VoxelGrid

CUDA = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA FDK reconstruction control")


def acquisition(rows=7, cols=19):
    return CTAcquisition(
        0.6,
        1.2,
        (0.0, 0.0, 0.0),
        rows,
        cols,
        (0.02, 0.03),
        7,
        0.3,
        0.0,
        120,
        1e5,
        False,
        "explicit reconstruction numerical control",
    )


@CUDA
@pytest.mark.parametrize(
    "shape,detector", [((7, 9, 11), (3, 5)), ((20, 23, 27), (7, 19)), ((1, 1, 1), (1, 1))]
)
@pytest.mark.parametrize("gated", [False, True])
@pytest.mark.parametrize("precision", ["mixed", "float64"])
def test_native_fdk_matches_reference_with_strided_filter_output(shape, detector, gated, precision):
    acq = acquisition(*detector)
    generator = torch.Generator(device="cuda:0").manual_seed(456)
    projections = torch.randn(
        (7, *detector), dtype=torch.float64, device="cuda:0", generator=generator
    )
    before = projections.clone()
    grid = VoxelGrid((-0.2, -0.2, -0.2), 0.02, shape)
    selected = [True, False, True, True, False, True, True] if gated else None
    stream = torch.cuda.Stream(device="cuda:0")
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        expected = fdk(projections, acq, grid, selected=selected, backend="torch")
        actual = fdk(
            projections, acq, grid, selected=selected, backend="fused", precision=precision
        )
        automatic = fdk(projections, acq, grid, selected=selected, precision=precision)
    stream.synchronize()
    difference = (actual - expected).double()
    peak = max(float(expected.abs().max()), 1e-30)
    rms = max(float(expected.double().square().mean().sqrt()), 1e-30)
    assert float(difference.abs().max()) / peak <= 1e-6
    assert float(difference.square().mean().sqrt()) / rms <= 1e-6
    assert torch.equal(actual, automatic)
    assert actual.dtype == torch.float32 and actual.is_contiguous()
    assert torch.equal(projections, before)


@CUDA
def test_fdk_autograd_uses_unchanged_torch_reference():
    acq = acquisition(3, 5)
    projections = torch.randn((7, 3, 5), dtype=torch.float64, device="cuda:0", requires_grad=True)
    grid = VoxelGrid((-0.02, -0.02, -0.02), 0.01, (3, 3, 3))
    expected = fdk(projections, acq, grid, backend="torch")
    actual = fdk(projections, acq, grid)
    assert torch.equal(actual, expected)
    grad = torch.autograd.grad(actual.sum(), projections, retain_graph=True)[0]
    reference_grad = torch.autograd.grad(expected.sum(), projections)[0]
    assert torch.equal(grad, reference_grad)


def test_fdk_execution_validation():
    acq = acquisition(3, 5)
    projections = torch.ones((7, 3, 5), dtype=torch.float64)
    grid = VoxelGrid((-0.02, -0.02, -0.02), 0.01, (3, 3, 3))
    with pytest.raises(ValueError, match="FDK precision"):
        fdk(projections, acq, grid, precision="invalid")
    with pytest.raises(ValueError, match="FDK backend"):
        fdk(projections, acq, grid, backend="invalid")
    with pytest.raises(ValueError, match="requires CUDA"):
        fdk(projections, acq, grid, backend="fused")


@CUDA
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_native_final_scale_preserves_separate_rounding(dtype):
    from cardioforger.imaging.ct.reconstruction_cuda import finish

    generator = torch.Generator(device="cuda:0").manual_seed(903)
    values = torch.randn(1024, dtype=dtype, device="cuda:0", generator=generator)
    original = values.clone()
    angle, factor = 0.013112524931237, 0.5
    expected = (original * angle * factor).float()
    actual = finish(values, angle, factor)
    assert torch.equal(actual, expected)
    if dtype == torch.float64:
        assert torch.equal(values, original)
    else:
        assert actual.data_ptr() == values.data_ptr()


@CUDA
@pytest.mark.parametrize("gated", [False, True])
def test_float32_precision_keeps_detector_geometry_and_projections(gated):
    from cardioforger.imaging.ct.acquisition import mu_to_hu

    acq = acquisition(7, 19)
    projections = torch.ones((7, 7, 19), dtype=torch.float64, device="cuda:0") * 0.1
    before = projections.clone()
    grid = VoxelGrid((-0.04, -0.04, -0.04), 0.01, (7, 9, 11))
    selected = [True, False, True, True, False, True, True] if gated else None
    reference = mu_to_hu(fdk(projections, acq, grid, selected=selected, backend="torch"), 120)
    actual = mu_to_hu(fdk(projections, acq, grid, selected=selected, precision="float32"), 120)
    difference = (actual - reference).double()
    assert float(difference.abs().max()) <= 0.05
    assert float(difference.square().mean().sqrt()) <= 0.001
    assert torch.equal(projections, before)
    assert actual.dtype == torch.float32 and actual.is_contiguous()
    # Existing strict low-level default remains exactly the compensated path.
    assert torch.equal(fdk(projections, acq, grid), fdk(projections, acq, grid, precision="mixed"))


@pytest.mark.parametrize("device", ["cpu", "cuda:0"])
def test_float32_autograd_retains_original_reference(device):
    if device != "cpu" and not torch.cuda.is_available():
        pytest.skip("CUDA FDK fallback")
    acq = acquisition(3, 5)
    values = torch.linspace(0.0, 0.1, 105, dtype=torch.float64, device=device).reshape(7, 3, 5)
    projections = values.clone().requires_grad_()
    grid = VoxelGrid((-0.02, -0.02, -0.02), 0.01, (3, 3, 3))
    expected = fdk(projections, acq, grid, backend="torch")
    actual = fdk(projections, acq, grid, precision="float32")
    assert torch.equal(actual, expected)
    actual_grad = torch.autograd.grad(actual.sum(), projections, retain_graph=True)[0]
    expected_grad = torch.autograd.grad(expected.sum(), projections)[0]
    assert torch.equal(actual_grad, expected_grad)


@CUDA
def test_float32_unsupported_execution_uses_torch(monkeypatch):
    from cardioforger.imaging.ct import reconstruction, reconstruction_cuda

    acq = acquisition(3, 5)
    projections = torch.ones((7, 3, 5), dtype=torch.float64, device="cuda:0") * 0.1
    grid = VoxelGrid((-0.02, -0.02, -0.02), 0.01, (3, 3, 3))
    expected = fdk(projections, acq, grid, backend="torch")

    def unexpected(*args, **kwargs):
        pytest.fail("Unsupported fast execution reached native backprojection")

    monkeypatch.setattr(reconstruction_cuda, "backproject", unexpected)
    with torch.inference_mode():
        assert torch.equal(fdk(projections, acq, grid, precision="float32"), expected)
    imported = torch.from_dlpack(projections)
    assert reconstruction.execution_precision(imported, acq, grid, "auto") == "torch"
    assert torch.equal(fdk(imported, acq, grid, precision="float32"), expected)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)
    assert torch.equal(fdk(projections, acq, grid, precision="float32"), expected)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda: (7, 5))
    assert torch.equal(fdk(projections, acq, grid, precision="float32"), expected)


@CUDA
def test_float32_singular_orbit_domain_retains_reference(monkeypatch):
    from cardioforger.imaging.ct import reconstruction_cuda

    acq = acquisition(3, 5)
    projections = torch.ones((7, 3, 5), dtype=torch.float64, device="cuda:0")
    grid = VoxelGrid((1.0, 0.0, 0.0), 0.01, (3, 3, 3))
    expected = fdk(projections, acq, grid, backend="torch")

    def unexpected(*args, **kwargs):
        pytest.fail("Unsupported source-orbit ROI reached fast backprojection")

    monkeypatch.setattr(reconstruction_cuda, "backproject", unexpected)
    assert torch.equal(fdk(projections, acq, grid, precision="float32"), expected)


@CUDA
def test_float32_does_not_allocate_compensation_volume(monkeypatch):
    from cardioforger.imaging.ct import reconstruction

    acq = acquisition(3, 5)
    projections = torch.ones((7, 3, 5), dtype=torch.float64, device="cuda:0") * 0.1
    grid = VoxelGrid((-0.02, -0.02, -0.02), 0.01, (3, 3, 3))
    original = reconstruction.torch.zeros_like
    compensation = []

    def tracked(value, *args, **kwargs):
        if tuple(value.shape) == grid.shape:
            compensation.append(True)
        return original(value, *args, **kwargs)

    monkeypatch.setattr(reconstruction.torch, "zeros_like", tracked)
    fdk(projections, acq, grid, precision="float32")
    assert compensation == []
    fdk(projections, acq, grid, precision="mixed")
    assert compensation == [True]


@CUDA
def test_float32_current_stream_and_projection_input_lifetime(monkeypatch):
    from cardioforger.imaging.ct import reconstruction

    acq = acquisition(3, 5)
    host = torch.linspace(0.01, 0.1, 105, dtype=torch.float64).reshape(7, 3, 5)
    grid = VoxelGrid((-0.02, -0.02, -0.02), 0.01, (3, 3, 3))
    expected = fdk(host.to("cuda:0"), acq, grid, precision="float32")
    torch.cuda.synchronize()
    producer, consumer = torch.cuda.Stream(), torch.cuda.Stream()
    original = reconstruction.filter_projection
    calls = []

    def delayed(*args, **kwargs):
        calls.append(True)
        if len(calls) == acq.projections:
            torch.cuda._sleep(10_000_000)
        return original(*args, **kwargs)

    monkeypatch.setattr(reconstruction, "filter_projection", delayed)
    with torch.cuda.stream(producer):
        projections = host.to("cuda:0")
    consumer.wait_stream(producer)
    with torch.cuda.stream(consumer):
        actual = fdk(projections, acq, grid, precision="float32")
    del projections
    with torch.cuda.stream(producer):
        pressure = [
            torch.full((7, 3, 5), 1e7, dtype=torch.float64, device="cuda:0") for _ in range(64)
        ]
    consumer.synchronize()
    assert torch.equal(actual, expected)
    del pressure


@pytest.mark.skipif(torch.cuda.device_count() < 2, reason="Two visible CUDA devices required")
def test_fast_fdk_device_guard_preserves_other_current_device():
    import cupy

    from cardioforger.imaging.ct import reconstruction

    acq = acquisition(3, 5)
    grid = VoxelGrid((-0.02, -0.02, -0.02), 0.01, (3, 3, 3))
    with torch.cuda.device(0), cupy.cuda.Device(0):
        projections = torch.ones((7, 3, 5), dtype=torch.float64, device="cuda:1") * 0.1
        assert reconstruction.execution_precision(projections, acq, grid, "auto") == "float32"
        actual = fdk(projections, acq, grid, precision="float32")
        assert actual.device.index == 1
        assert torch.cuda.current_device() == cupy.cuda.runtime.getDevice() == 0


def test_renderer_precision_policy_validation():
    from cardioforger.imaging.renderers import CTRenderer

    assert CTRenderer(0.001, ((0.0,) * 3, (0.01,) * 3), seed=1).fdk_precision == "auto"
    with pytest.raises(ValueError, match="FDK precision"):
        CTRenderer(0.001, ((0.0,) * 3, (0.01,) * 3), seed=1, fdk_precision="invalid")


@pytest.mark.parametrize("window", ["ram-lak", "hann"])
def test_ramp_filter_transpose_reverses_weights_and_crop(window):
    from cardioforger.imaging.ct.reconstruction import filter_projection
    from cardioforger.imaging.ct.reconstruction_autograd import filter_transpose

    acq = acquisition(3, 5)
    generator = torch.Generator().manual_seed(43)
    x = torch.randn((3, 5), dtype=torch.float64, generator=generator)
    y = torch.randn((3, 5), dtype=torch.float64, generator=generator)
    weights = torch.rand(5, dtype=torch.float64, generator=generator)
    lhs = (filter_projection(x, acq, window, weights) * y).sum()
    rhs = (x * filter_transpose(y, acq, window, weights)).sum()
    assert torch.allclose(lhs, rhs, rtol=1e-12, atol=1e-12)


@CUDA
@pytest.mark.parametrize("precision", ["float32", "mixed", "float64"])
@pytest.mark.parametrize("window", ["ram-lak", "hann"])
def test_native_grad_fdk_matches_reference_vjp_and_directional_derivative(precision, window):
    acq = acquisition(5, 11)
    grid = VoxelGrid((-0.037, -0.029, -0.017), 0.01, (7, 6, 5))
    generator = torch.Generator(device="cuda:0").manual_seed(357)
    projections = torch.randn(
        (7, 5, 11), dtype=torch.float64, device="cuda:0", generator=generator
    ).requires_grad_()
    selected = [True, False, True, True, False, True, True]
    output = fdk(
        projections, acq, grid, window, selected, backend="native_grad", precision=precision
    )
    expected = fdk(
        projections.detach(), acq, grid, window, selected, backend="fused", precision=precision
    )
    assert torch.equal(output, expected)
    reference = fdk(projections, acq, grid, window, selected, backend="torch")
    cotangent = torch.randn(grid.shape, device="cuda:0", generator=generator)
    gradient = torch.autograd.grad(output, projections, cotangent)[0]
    reference_gradient = torch.autograd.grad(reference, projections, cotangent)[0]
    assert float((gradient - reference_gradient).norm() / reference_gradient.norm()) < 1e-5
    direction = torch.randn(
        projections.shape, device="cuda:0", dtype=torch.float64, generator=generator
    )
    lhs = (
        fdk(
            direction, acq, grid, window, selected, backend="native_grad", precision=precision
        ).double()
        * cotangent
    ).sum()
    rhs = (direction * gradient).sum()
    assert torch.allclose(lhs, rhs, rtol=1e-5, atol=1e-6)
    # Independent central finite difference of the scalar weighted reconstructed image.
    epsilon = 0.01
    positive = fdk(
        projections.detach() + epsilon * direction,
        acq,
        grid,
        window,
        selected,
        backend="native_grad",
        precision=precision,
    )
    negative = fdk(
        projections.detach() - epsilon * direction,
        acq,
        grid,
        window,
        selected,
        backend="native_grad",
        precision=precision,
    )
    difference = ((positive.double() - negative.double()) * cotangent).sum() / (2 * epsilon)
    assert torch.allclose(difference, rhs, rtol=1e-3, atol=1e-4)
    assert torch.equal(
        gradient[~torch.tensor(selected, device="cuda:0")],
        torch.zeros_like(gradient[~torch.tensor(selected, device="cuda:0")]),
    )


@CUDA
def test_native_grad_fdk_saves_no_per_view_volume_and_reuses_fresh_graphs():
    acq = acquisition(3, 5)
    grid = VoxelGrid((-0.02,) * 3, 0.01, (5, 5, 5))
    original = torch.rand((7, 3, 5), device="cuda:0", dtype=torch.float64)
    gradients = []
    for _ in range(2):
        saved = []
        projections = original.clone().requires_grad_()
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with (
            torch.cuda.stream(stream),
            torch.autograd.graph.saved_tensors_hooks(
                lambda value, saved=saved: saved.append(value.numel()) or value,
                lambda value: value,
            ),
        ):
            # Isolate storage/graph reuse from FP32 atomic reduction order.
            # Every precision's adjoint and finite differences are checked above.
            output = fdk(projections, acq, grid, backend="native_grad", precision="float64")
            output.sum().backward()
        stream.synchronize()
        gradients.append(projections.grad)
        assert saved == []
    assert torch.allclose(gradients[0], gradients[1], rtol=1e-6, atol=1e-7)


def test_fdk_hann_window_is_applied_before_backprojection():
    acq = acquisition(3, 5)
    grid = VoxelGrid((-0.02,) * 3, 0.01, (3, 3, 3))
    projections = torch.zeros((7, 3, 5), dtype=torch.float64)
    projections[:, :, 2] = 0.1
    hann = fdk(projections, acq, grid, window="hann", backend="torch")
    ramp = fdk(projections, acq, grid, window="ram-lak", backend="torch")
    assert not torch.allclose(hann, ramp, rtol=0.01, atol=1e-5)
    assert hann.abs().max() < ramp.abs().max()


@CUDA
@pytest.mark.parametrize("precision", ["mixed", "float64"])
def test_native_grad_short_scan_parker_weighting_matches_reference(precision):
    import dataclasses

    acq = dataclasses.replace(acquisition(5, 11), scan="short", projections=13)
    grid = VoxelGrid((-0.02,) * 3, 0.01, (5, 5, 5))
    generator = torch.Generator(device="cuda:0").manual_seed(900)
    projections = torch.rand(
        (13, 5, 11), dtype=torch.float64, device="cuda:0", generator=generator
    ).requires_grad_()
    actual = fdk(
        projections, acq, grid, weights="parker", backend="native_grad", precision=precision
    )
    reference = fdk(projections, acq, grid, weights="parker", backend="torch")
    cotangent = torch.randn(grid.shape, device="cuda:0", generator=generator)
    gradient = torch.autograd.grad(actual, projections, cotangent)[0]
    expected = torch.autograd.grad(reference, projections, cotangent)[0]
    assert float((gradient - expected).norm() / expected.norm()) < 1e-5


@pytest.mark.parametrize("window", ["ram-lak", "hann"])
def test_batched_filter_transpose_matches_independent_view_filters(window):
    from cardioforger.imaging.ct.reconstruction_autograd import filter_transpose

    acq = acquisition(3, 5)
    gen = torch.Generator().manual_seed(147)
    detectors = torch.randn(11, 3, 5, dtype=torch.float64, generator=gen)
    weights = torch.rand(11, 5, dtype=torch.float64, generator=gen)
    expected = torch.stack(
        [
            filter_transpose(view, acq, window, weight)
            for view, weight in zip(detectors, weights, strict=True)
        ]
    )
    actual = filter_transpose(detectors, acq, window, weights)
    torch.testing.assert_close(actual, expected, rtol=1e-12, atol=1e-12)
