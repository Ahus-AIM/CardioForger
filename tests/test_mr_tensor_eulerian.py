"""Exact Eulerian stencil/adjoint controls; these fixtures do not calibrate flow."""

import pytest
import torch

from cardioforger.imaging import flow as original_flow
from cardioforger.imaging.mr.tensor_eulerian import (
    _difference,
    _spread,
    _spread_transpose,
    _transpose_difference,
    eulerian_flow,
    eulerian_flow_factors,
)


def random(shape, seed=1, dtype=torch.float64, device="cpu"):
    return torch.randn(
        shape,
        generator=torch.Generator(device=device).manual_seed(seed),
        dtype=dtype,
        device=device,
    )


def fixture(shape=(4, 5, 6), *, batch=(), dtype=torch.float64, device="cpu"):
    signal = random((*batch, *shape), dtype=dtype, device=device) * 0.01 + 0.3
    velocity = random((*batch, 3, *shape), 2, dtype, device) * 0.015 + 0.08
    mask = random((*batch, *shape), 3, dtype, device) > -0.3
    controls = {
        "plane_normal": torch.tensor([0.1, 0.2, 0.97], dtype=dtype, device=device),
        "slice_thickness_m": torch.tensor(0.008, dtype=dtype, device=device),
        "t_inflow_s": torch.tensor(0.002, dtype=dtype, device=device),
        "v_dephase_m_s": torch.tensor(0.3, dtype=dtype, device=device),
        "fresh_signal": torch.tensor(0.7, dtype=dtype, device=device),
        "encoding_axis": torch.tensor([0.2, -0.1, 0.9], dtype=dtype, device=device),
        "venc_m_s": torch.tensor(0.8, dtype=dtype, device=device),
    }
    return signal, velocity, mask, controls


def assert_relative(actual, expected, limit=1e-6):
    error = actual - expected
    scale = expected.abs().max()
    rms = expected.abs().square().mean().sqrt()
    if scale == 0:
        assert error.abs().max() <= limit
    else:
        assert error.abs().max() / scale <= limit
        assert error.abs().square().mean().sqrt() / rms <= limit


@pytest.mark.parametrize("shape", [(2, 2, 2), (2, 3, 5), (4, 5, 6)])
@pytest.mark.parametrize("axis", [-3, -2, -1])
def test_difference_and_gather_transpose_match_independent_torch(shape, axis):
    field = random(shape).requires_grad_()
    weight = random(shape, 2)
    result = _difference(field, axis)
    expected = torch.gradient(field, dim=(axis,))[0]
    torch.testing.assert_close(result, expected, rtol=0, atol=0)
    derivative = torch.autograd.grad((expected * weight).sum(), field)[0]
    torch.testing.assert_close(
        _transpose_difference(weight, axis), derivative, rtol=1e-14, atol=1e-14
    )
    torch.testing.assert_close(
        (result * weight).sum(),
        (field * _transpose_difference(weight, axis)).sum(),
        rtol=1e-14,
        atol=1e-14,
    )


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize("complex_signal", [False, True])
@pytest.mark.parametrize("batch", [(), (2,), (2, 2)])
def test_optimized_torch_stencil_matches_per_frame_reference_values_and_all_gradients(
    dtype, complex_signal, batch
):
    signal, velocity, mask, controls = fixture(batch=batch, dtype=dtype)
    if complex_signal:
        signal = torch.complex(signal, signal * 0.2 + 0.04)
    outputs, gradients = [], []
    for backend in ("torch", "stencil"):
        s, v = signal.clone().requires_grad_(), velocity.clone().requires_grad_()
        c = {key: value.clone().requires_grad_() for key, value in controls.items()}
        reference_signal, encoded = eulerian_flow(s, v, mask, backend=backend, **c)
        weight = torch.linspace(0.3, 1.1, s.numel(), dtype=dtype).reshape(s.shape)
        loss = (
            (reference_signal.abs().square() * weight).sum()
            + (encoded.real * weight).sum() * 0.2
            + encoded.imag.square().sum() * 0.3
        )
        outputs.append((reference_signal, encoded))
        gradients.append(torch.autograd.grad(loss, (s, v, *c.values())))
    for actual, expected in zip(outputs[1], outputs[0], strict=True):
        assert_relative(actual, expected)
    for actual, expected in zip(gradients[1], gradients[0], strict=True):
        assert torch.isfinite(actual).all()
        assert_relative(actual, expected)
    assert all(gradient.abs().max() > 0 for gradient in gradients[1])


@pytest.mark.parametrize("mode", ["stationary", "constant", "shear", "saturated"])
def test_stationary_constant_sheared_and_saturated_flows_are_finite(mode):
    signal, velocity, mask, controls = fixture()
    velocity.zero_()
    if mode == "constant":
        velocity[2] = 0.1
    elif mode == "shear":
        velocity[2] = torch.linspace(0.01, 0.2, velocity.shape[-3])[:, None, None]
    elif mode == "saturated":
        velocity[2] = 10
    velocity.requires_grad_()
    controls = {key: value.requires_grad_() for key, value in controls.items()}
    actual = eulerian_flow(signal, velocity, mask, backend="stencil", **controls)
    expected = eulerian_flow(signal, velocity, mask, backend="torch", **controls)
    for result, original in zip(actual, expected, strict=True):
        torch.testing.assert_close(result, original, rtol=1e-12, atol=1e-12)
    gradient = torch.autograd.grad(
        actual[0].square().sum() + actual[1].imag.square().sum(), (velocity, *controls.values())
    )
    assert all(torch.isfinite(g).all() for g in gradient)
    if mode == "stationary":
        assert torch.equal(gradient[0], torch.zeros_like(velocity))


def test_spread_explicit_transpose_and_second_derivative():
    velocity = random((3, 2, 3, 4)).requires_grad_() * 0.03
    weight = random((2, 3, 4), 2)
    expected = sum(g.square() for component in velocity for g in torch.gradient(component))
    torch.testing.assert_close(_spread(velocity), expected, rtol=0, atol=0)
    gradient = torch.autograd.grad((expected * weight).sum(), velocity)[0]
    torch.testing.assert_close(
        _spread_transpose(velocity, weight), gradient, rtol=1e-14, atol=1e-14
    )
    signal, _, mask, controls = fixture((2, 3, 4))

    def function(x):
        return eulerian_flow(signal, x, mask, backend="stencil", **controls)[0]

    assert torch.autograd.gradcheck(function, (velocity,), eps=1e-6, atol=1e-6, rtol=1e-5)
    assert torch.autograd.gradgradcheck(function, (velocity,), eps=1e-6, atol=1e-6, rtol=1e-5)


def test_original_file_renderer_real_law_parity_and_complex_phase_retention():
    from types import SimpleNamespace

    signal, velocity, mask, controls = fixture(dtype=torch.float32)
    normal = controls["plane_normal"]
    protocol = SimpleNamespace(
        flow=SimpleNamespace(
            t_inflow_s=controls["t_inflow_s"], v_dephase_m_s=controls["v_dephase_m_s"]
        ),
        slice_thickness_m=controls["slice_thickness_m"],
    )
    expected = original_flow.apply_flow_factors(
        signal,
        velocity,
        mask,
        normal,
        protocol,
        spacing_m=0.002,
        fresh_signal=controls["fresh_signal"],
    )
    magnitude_controls = {
        key: value
        for key, value in controls.items()
        if key not in ("plane_normal", "encoding_axis", "venc_m_s")
    }
    actual = eulerian_flow_factors(
        signal, velocity, mask, normal, backend="stencil", spacing_m=0.002, **magnitude_controls
    )
    assert_relative(actual, expected)
    phase = torch.linspace(-2, 2, signal.numel()).reshape(signal.shape)
    complex_signal = signal * torch.exp(1j * phase)
    output, _ = eulerian_flow(complex_signal, velocity, mask, backend="stencil", **controls)
    torch.testing.assert_close(
        output / complex_signal,
        torch.complex(actual / signal, torch.zeros_like(signal)),
        rtol=1e-6,
        atol=1e-6,
    )


def test_outside_mask_neighbor_stencil_derivative_and_all_partial_controls_fd():
    signal, velocity, _, controls = fixture((3, 4, 5))
    mask = torch.zeros_like(signal, dtype=torch.bool)
    mask[1, 1, 1] = True
    v = velocity.requires_grad_()
    result, encoded = eulerian_flow(signal, v, mask, backend="stencil", **controls)
    gradient = torch.autograd.grad(result[1, 1, 1], v)[0]
    assert gradient[:, ~mask].abs().max() > 0  # neighbors affect active-cell spread
    torch.testing.assert_close(result[~mask], signal[~mask], rtol=0, atol=0)
    torch.testing.assert_close(encoded[~mask], signal[~mask].to(encoded.dtype), rtol=0, atol=0)
    x = torch.zeros(8, dtype=torch.float64, requires_grad=True)

    def loss(value):
        c = controls.copy()
        c["plane_normal"] = c["plane_normal"] + value[1] * torch.tensor([0.1, -0.2, 0.05])
        c["slice_thickness_m"] = c["slice_thickness_m"] + value[2] * 0.001
        c["t_inflow_s"] = c["t_inflow_s"] + value[3] * 0.001
        c["v_dephase_m_s"] = c["v_dephase_m_s"] + value[4] * 0.1
        c["fresh_signal"] = c["fresh_signal"] + value[5] * 0.1
        c["encoding_axis"] = c["encoding_axis"] + value[6] * torch.tensor([0.2, 0.1, -0.05])
        c["venc_m_s"] = c["venc_m_s"] + value[7] * 0.1
        output, phase_image = eulerian_flow(
            signal, velocity * (1 + value[0] * 0.1), mask, backend="stencil", **c
        )
        return output.square().sum() + phase_image.imag.square().sum()

    derivatives = torch.autograd.grad(loss(x), x)[0]
    assert (derivatives.abs() > 1e-8).all()
    for index in range(len(x)):
        direction = torch.eye(len(x), dtype=x.dtype)[index]
        step = 1e-5
        finite = (loss(x + step * direction) - loss(x - step * direction)) / (2 * step)
        torch.testing.assert_close(derivatives[index], finite, rtol=1e-5, atol=1e-8)


def test_input_immutability_and_repeated_fresh_graphs():
    signal, velocity, mask, controls = fixture()
    snapshots = [signal.clone(), velocity.clone(), mask.clone()]
    for value in (0.0, 0.03):
        v = (velocity + value).requires_grad_()
        result, encoded = eulerian_flow(signal, v, mask, backend="stencil", **controls)
        torch.autograd.grad(result.square().sum() + encoded.abs().square().sum(), v)
    for actual, expected in zip((signal, velocity, mask), snapshots, strict=True):
        assert torch.equal(actual, expected)


def test_batched_axes_and_spatial_fresh_signal_controls():
    signal, velocity, mask, controls = fixture(batch=(2,))
    controls["plane_normal"] = controls["plane_normal"].expand(2, 3).clone()
    controls["encoding_axis"] = controls["encoding_axis"].expand(2, 3).clone()
    controls["fresh_signal"] = (signal * 0.1 + 0.6).requires_grad_()
    controls["slice_thickness_m"] = torch.tensor([0.008, 0.009])[:, None, None, None]
    original = eulerian_flow(signal, velocity, mask, backend="torch", **controls)
    actual = eulerian_flow(signal, velocity, mask, backend="stencil", **controls)
    for candidate, expected in zip(actual, original, strict=True):
        torch.testing.assert_close(candidate, expected, rtol=1e-12, atol=1e-12)
    gradient = torch.autograd.grad(actual[0].square().sum(), controls["fresh_signal"])[0]
    assert torch.isfinite(gradient).all() and gradient.abs().max() > 0


def test_invalid_inputs_fail_explicitly():
    signal, velocity, mask, controls = fixture()
    with pytest.raises(ValueError, match="CUDA"):
        eulerian_flow(signal, velocity, mask, backend="compiled", **controls)
    with pytest.raises(ValueError, match="backend"):
        eulerian_flow(signal, velocity, mask, backend="unknown", **controls)
    with pytest.raises(ValueError, match="velocity"):
        eulerian_flow(signal, velocity[:2], mask, **controls)
    with pytest.raises(ValueError, match="mask"):
        eulerian_flow(signal, velocity, mask.float(), **controls)
    controls.pop("venc_m_s")
    with pytest.raises(ValueError, match="together"):
        eulerian_flow(signal, velocity, mask, **controls)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize("complex_signal", [False, True])
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable")
def test_cuda_compiled_stream_parity_and_all_fresh_gradients(dtype, complex_signal):
    producer, consumer = torch.cuda.Stream(), torch.cuda.Stream()
    with torch.cuda.stream(producer):
        signal, velocity, mask, controls = fixture(
            (4, 5, 6), batch=(2,), dtype=dtype, device="cuda:0"
        )
        if complex_signal:
            signal = torch.complex(signal, signal * 0.2 + 0.04)
    consumer.wait_stream(producer)
    with torch.cuda.stream(consumer):
        values, gradients = [], []
        for backend in ("torch", "compiled"):
            s, v = signal.clone().requires_grad_(), velocity.clone().requires_grad_()
            c = {key: value.clone().requires_grad_() for key, value in controls.items()}
            output = eulerian_flow(s, v, mask, backend=backend, **c)
            values.append(output)
            gradients.append(
                torch.autograd.grad(
                    output[0].abs().square().sum() + output[1].imag.square().sum(),
                    (s, v, *c.values()),
                )
            )
    consumer.synchronize()
    for actual, expected in zip(values[1], values[0], strict=True):
        assert_relative(actual, expected)
    for actual, expected in zip(gradients[1], gradients[0], strict=True):
        assert torch.isfinite(actual).all()
        assert_relative(actual, expected)


def test_complex_zero_and_subnormal_signal_keeps_original_float32_floor_adjoint():
    from cardioforger.imaging.mr.tensor_flow import eulerian_flow_factors as reference

    _, velocity, mask, controls = fixture((2, 2, 2))
    magnitude = torch.tensor(
        [0.0, 1e-45, 1e-40, 1e-35, 0.1, 0.2, 0.3, 0.4], dtype=torch.float64
    ).reshape(2, 2, 2)
    signal = torch.complex(magnitude, magnitude * 0.2)
    mask[:] = True
    values, gradients = [], []
    for implementation in ("original", "stencil"):
        live = signal.clone().requires_grad_()
        if implementation == "original":
            absolute = live.abs()
            scaled = reference(
                absolute,
                velocity,
                mask,
                controls["plane_normal"],
                spacing_m=1.0,
                slice_thickness_m=controls["slice_thickness_m"],
                t_inflow_s=controls["t_inflow_s"],
                v_dephase_m_s=controls["v_dephase_m_s"],
                fresh_signal=controls["fresh_signal"],
            )
            output = live * (scaled / absolute.clamp_min(torch.finfo(torch.float32).tiny))
        else:
            output = eulerian_flow(live, velocity, mask, backend=implementation, **controls)[0]
        values.append(output)
        gradients.append(torch.autograd.grad(output.real.sum(), live)[0])
    torch.testing.assert_close(values[1], values[0], rtol=1e-14, atol=1e-30)
    torch.testing.assert_close(gradients[1], gradients[0], rtol=1e-14, atol=1e-14)
    assert torch.isfinite(gradients[1]).all()


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize("mask_kind", ["empty", "full", "sparse"])
@pytest.mark.parametrize("shape", [(2, 2, 2), (3, 4, 5)])
@pytest.mark.parametrize("complex_signal", [False, True])
def test_prepared_sparse_all_outputs_and_gradients_match_original(
    mask_kind, shape, complex_signal, dtype
):
    from cardioforger.imaging.mr.tensor_eulerian import PreparedEulerian

    signal, velocity, mask, controls = fixture(shape, batch=(2,), dtype=dtype)
    if complex_signal:
        signal = torch.complex(signal, signal * 0.2 + 0.04)
    mask.zero_() if mask_kind == "empty" else mask.fill_(True)
    if mask_kind == "sparse":
        mask.zero_()
        mask[0, 0, 0, 0] = True
        mask[1, -1, -1, -1] = True
    prepared = PreparedEulerian(mask)
    original, gradients = [], []
    for execution in ("original", "sparse"):
        s, v = signal.clone().requires_grad_(), velocity.clone().requires_grad_()
        c = {key: value.clone().requires_grad_() for key, value in controls.items()}
        result = (
            eulerian_flow(s, v, mask, backend="torch", **c)
            if execution == "original"
            else prepared(s, v, has_flow=mask.clone(), **c)
        )
        weight = torch.linspace(0.2, 1.1, s.numel(), dtype=s.real.dtype).reshape(s.shape)
        loss = (
            (result[0].abs().square() * weight).sum()
            + (result[1].real * weight).sum() * 0.1
            + result[1].imag.square().sum()
        )
        original.append(result)
        gradients.append(torch.autograd.grad(loss, (s, v, *c.values())))
    for candidate, reference in zip(original[1], original[0], strict=True):
        assert_relative(candidate, reference)
    for candidate, reference in zip(gradients[1], gradients[0], strict=True):
        assert torch.isfinite(candidate).all()
        assert_relative(candidate, reference)


def test_prepared_sparse_retains_outside_mask_neighbor_and_control_finite_differences():
    from cardioforger.imaging.mr.tensor_eulerian import PreparedEulerian

    signal, velocity, mask, controls = fixture((3, 4, 5))
    mask.zero_()
    mask[1, 1, 1] = True
    prepared = PreparedEulerian(mask)
    velocity.requires_grad_()
    c = {key: value.clone().requires_grad_() for key, value in controls.items()}
    result = prepared(signal, velocity, **c)
    gradients = torch.autograd.grad(
        result[0][1, 1, 1] + result[1].imag.square().sum(), (velocity, *c.values())
    )
    assert gradients[0][:, ~mask].abs().max() > 0
    inputs = (velocity, *c.values())
    directions = [
        random(value.shape, index + 4, value.dtype) * 0.1 for index, value in enumerate(inputs)
    ]
    directions[2] *= 0.01  # thickness remains positive at the finite-difference step
    directions[3] *= 0.01  # inflow remains positive

    def loss(values):
        live = dict(zip(c, values[1:], strict=True))
        reference, encoded = prepared(signal, values[0], **live)
        return reference[1, 1, 1] + encoded.imag.square().sum()

    step = 1e-6
    for index, direction in enumerate(directions):
        plus, minus = list(inputs), list(inputs)
        plus[index] = inputs[index] + step * direction
        minus[index] = inputs[index] - step * direction
        finite = (loss(plus) - loss(minus)) / (2 * step)
        expected = (gradients[index] * direction).sum()
        assert expected.abs() > 1e-10
        torch.testing.assert_close(finite, expected, rtol=1e-5, atol=1e-8)


def test_prepared_sparse_spatial_fresh_signal_and_batched_axes():
    from cardioforger.imaging.mr.tensor_eulerian import PreparedEulerian

    signal, velocity, mask, controls = fixture((3, 4, 5), batch=(2, 2))
    mask &= random(mask.shape, 23) > 0.8
    prepared = PreparedEulerian(mask)
    controls["plane_normal"] = controls["plane_normal"].expand(2, 2, 3).clone()
    controls["encoding_axis"] = controls["encoding_axis"].expand(2, 2, 3).clone()
    controls["fresh_signal"] = signal * 0.2 + 0.7
    controls["t_inflow_s"] = torch.tensor([0.002, 0.003], dtype=signal.dtype)[
        None, :, None, None, None
    ]
    results, gradients = [], []
    for execution in ("reference", "sparse"):
        c = {key: value.clone().requires_grad_() for key, value in controls.items()}
        result = (
            eulerian_flow(signal, velocity, mask, backend="torch", **c)
            if execution == "reference"
            else prepared(signal, velocity, **c)
        )
        results.append(result)
        gradients.append(
            torch.autograd.grad(
                result[0].square().sum() + result[1].imag.square().sum(), tuple(c.values())
            )
        )
    for candidate, expected in zip(results[1], results[0], strict=True):
        torch.testing.assert_close(candidate, expected, rtol=1e-14, atol=1e-14)
    for candidate, expected in zip(gradients[1], gradients[0], strict=True):
        torch.testing.assert_close(candidate, expected, rtol=1e-13, atol=1e-13)


@pytest.mark.parametrize("device", ["cpu", "cuda:0"])
def test_prepared_sparse_mutated_or_new_mask_requires_repreparation(device):
    from cardioforger.imaging.mr.tensor_eulerian import PreparedEulerian

    if device.startswith("cuda") and not torch.cuda.is_available():
        pytest.skip("CUDA unavailable for recoverable fresh-mask validation")
    signal, velocity, mask, controls = fixture(device=device)
    prepared = PreparedEulerian(mask)
    changed = ~mask
    with pytest.raises(RuntimeError, match="mask values changed"):
        prepared(signal, velocity, has_flow=changed, **controls)
    recovered = prepared(signal, velocity, has_flow=mask.clone(), **controls)
    assert all(bool(torch.isfinite(value).all()) for value in recovered)
    if device.startswith("cuda"):
        torch.cuda.synchronize(device)
    mask.logical_not_()
    with pytest.raises(RuntimeError, match="topology changed"):
        prepared(signal, velocity, **controls)
    prepared = PreparedEulerian(mask)
    prepared.neighbor_index.add_(0)
    with pytest.raises(RuntimeError, match="topology changed"):
        prepared(signal, velocity, **controls)
    prepared = PreparedEulerian(mask)
    prepared.active = prepared.active.clone()
    with pytest.raises(RuntimeError, match="topology changed"):
        prepared(signal, velocity, **controls)


def test_prepared_sparse_fresh_graphs_and_input_versions_preserved():
    from cardioforger.imaging.mr.tensor_eulerian import PreparedEulerian

    signal, velocity, mask, controls = fixture()
    signal = torch.complex(signal, signal * 0.2)
    prepared = PreparedEulerian(mask)
    originals = tuple(value.clone() for value in (signal, velocity, mask))
    for scale in (1.0, 1.1):
        v = (velocity * scale).requires_grad_()
        result = prepared(signal, v, **controls)
        gradient = torch.autograd.grad(
            result[0].abs().square().sum() + result[1].imag.square().sum(), v
        )[0]
        assert torch.isfinite(gradient).all() and gradient.abs().max() > 0
    for value, original in zip((signal, velocity, mask), originals, strict=True):
        assert torch.equal(value, original)


def test_prepared_sparse_keeps_original_zero_subnormal_complex_chain_outside_mask():
    from cardioforger.imaging.mr.tensor_eulerian import PreparedEulerian

    signal, velocity, mask, controls = fixture((2, 2, 2))
    signal = (
        torch.tensor([0, 1e-45, 1e-40, 1e-35, 0.1, 0.2, 0.3, 0.4], dtype=signal.dtype)
        .reshape(signal.shape)
        .to(torch.complex128)
    )
    mask.zero_()
    prepared = PreparedEulerian(mask)
    results, gradients = [], []
    for execution in ("reference", "sparse"):
        live = signal.clone().requires_grad_()
        result = (
            eulerian_flow(live, velocity, mask, backend="torch", **controls)
            if execution == "reference"
            else prepared(live, velocity, **controls)
        )
        results.append(result)
        gradients.append(torch.autograd.grad(result[0].real.sum() + result[1].imag.sum(), live)[0])
    for actual, expected in zip(results[1], results[0], strict=True):
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    torch.testing.assert_close(gradients[1], gradients[0], rtol=0, atol=0)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize("mask_kind", ["empty", "full", "sparse"])
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable")
def test_prepared_sparse_cuda_stream_full_adjoint_parity(dtype, mask_kind):
    from cardioforger.imaging.mr.tensor_eulerian import PreparedEulerian

    producer, consumer = torch.cuda.Stream(), torch.cuda.Stream()
    with torch.cuda.stream(producer):
        signal, velocity, mask, controls = fixture(
            (3, 4, 5), batch=(2,), dtype=dtype, device="cuda:0"
        )
        signal = torch.complex(signal, signal * 0.2 + 0.04)
        mask.zero_() if mask_kind == "empty" else mask.fill_(True)
        if mask_kind == "sparse":
            mask.zero_()
            mask[0, 0, 0, 0] = True
            mask[1, -1, -1, -1] = True
        prepared = PreparedEulerian(mask, backend="compiled")
    consumer.wait_stream(producer)
    with torch.cuda.stream(consumer):
        results, gradients = [], []
        for implementation in ("reference", "sparse"):
            s, v = signal.clone().requires_grad_(), velocity.clone().requires_grad_()
            c = {key: value.clone().requires_grad_() for key, value in controls.items()}
            result = (
                eulerian_flow(s, v, mask, backend="torch", **c)
                if implementation == "reference"
                else prepared(s, v, **c)
            )
            results.append(result)
            gradients.append(
                torch.autograd.grad(
                    result[0].real.square().sum() + result[1].imag.square().sum(),
                    (s, v, *c.values()),
                )
            )
    consumer.synchronize()
    for actual, expected in zip(results[1], results[0], strict=True):
        assert_relative(actual, expected)
    for actual, expected in zip(gradients[1], gradients[0], strict=True):
        assert torch.isfinite(actual).all()
        assert_relative(actual, expected)


@pytest.mark.parametrize(
    "device",
    [
        "cpu",
        pytest.param(
            "cuda:0",
            marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable"),
        ),
    ],
)
@pytest.mark.parametrize("spatial", ["none", "fresh", "inflow", "dephase"])
@pytest.mark.parametrize("complex_signal", [False, True])
def test_mixed_control_precision_direct_original_objects(spatial, complex_signal, device):
    from cardioforger.imaging.mr.pc import voxel_phase
    from cardioforger.imaging.mr.tensor_eulerian import PreparedEulerian
    from cardioforger.imaging.mr.tensor_flow import (
        eulerian_flow_factors as direct_original,
    )

    signal, velocity, mask, controls = fixture((3, 4, 5), dtype=torch.float32, device=device)
    if complex_signal:
        signal = torch.complex(signal, signal * 0.2 + 0.04)
    # These are the actual original control objects. In particular .05 is
    # squared in FP64 before weak promotion into the FP32 velocity-spread field.
    for key in ("slice_thickness_m", "t_inflow_s", "v_dephase_m_s", "fresh_signal", "venc_m_s"):
        controls[key] = controls[key].double()
    controls["v_dephase_m_s"] = torch.tensor(0.05, dtype=torch.float64, device=device)
    controls["encoding_axis"] = controls["encoding_axis"].double()
    if spatial != "none":
        key = {"fresh": "fresh_signal", "inflow": "t_inflow_s", "dephase": "v_dephase_m_s"}[spatial]
        controls[key] = controls[key].expand(signal.shape).clone()
    prepared = PreparedEulerian(mask)
    outputs, gradients = [], []
    executions = ("direct", "torch", "stencil", "sparse")
    if device != "cpu":
        executions += ("compiled", "sparse_compiled")
    for execution in executions:
        s, v = signal.clone().requires_grad_(), velocity.clone().requires_grad_()
        c = {key: value.clone().requires_grad_() for key, value in controls.items()}
        if execution == "direct":
            magnitude = s.abs() if s.is_complex() else s
            scaled = direct_original(
                magnitude,
                v,
                mask,
                c["plane_normal"],
                spacing_m=1.0,
                slice_thickness_m=c["slice_thickness_m"],
                t_inflow_s=c["t_inflow_s"],
                v_dephase_m_s=c["v_dephase_m_s"],
                fresh_signal=c["fresh_signal"],
            )
            output = (
                s * (scaled / magnitude.clamp_min(torch.finfo(torch.float32).tiny))
                if s.is_complex()
                else scaled
            )
            phase = voxel_phase(v, c["encoding_axis"], c["venc_m_s"]) * mask
            result = output, output * torch.complex(torch.cos(phase), torch.sin(phase))
        elif execution.startswith("sparse"):
            result = prepared(
                s, v, backend="compiled" if execution == "sparse_compiled" else "stencil", **c
            )
        else:
            result = eulerian_flow(s, v, mask, backend=execution, **c)
        outputs.append(result)
        loss = (
            result[0].abs().square().sum()
            + result[1].real.sum() * 0.2
            + result[1].imag.square().sum()
        )
        gradients.append(torch.autograd.grad(loss, (s, v, *c.values())))
    for index in range(1, len(outputs)):
        for actual, expected in zip(outputs[index], outputs[0], strict=True):
            assert actual.dtype == expected.dtype
            assert_relative(actual, expected)
        for actual, expected in zip(gradients[index], gradients[0], strict=True):
            assert torch.isfinite(actual).all()
            assert_relative(actual, expected)
