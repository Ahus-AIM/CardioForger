"""Independent matrix/Bloch checks for the fast differentiable MR signal."""

import pytest
import torch

from cardioforger.imaging.mr.signal import bssfp_off_resonance
from cardioforger.imaging.mr.tensor_signal import bssfp_response

DEVICES = ["cpu"] + (["cuda:0"] if torch.cuda.is_available() else [])


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("flip", [0.0, 0.001, 5.0, 60.0, 90.0, 179.9, 180.0])
def test_complex_response_matches_matrix_across_passbands_and_nulls(device, flip):
    # Includes clinical-prior relaxation ranges, repeated band nulls and fat shifts.
    t1 = torch.linspace(150, 3000, 17, device=device, dtype=torch.float64)[:, None]
    t2 = torch.linspace(5, 600, 17, device=device, dtype=torch.float64)[:, None]
    frequency = torch.tensor(
        [-1440, -333.333333333, -217.15, -166.666666667, -40, 0, 40, 166.666666667, 900],
        device=device,
        dtype=torch.float64,
    )[None]
    reference = bssfp_off_resonance(0.83, t1, t2, 3.0, 1.1, flip, frequency)
    value = bssfp_response(0.83, t1, t2, 3.0, 1.1, flip, frequency)
    torch.testing.assert_close(value, reference, rtol=2e-10, atol=3e-13)


@pytest.mark.parametrize("device", DEVICES)
def test_all_seven_derivatives_match_matrix_and_finite_differences(device):
    values = (0.8, 1441.0, 290.0, 3.0, 1.5, 60.0, 135.0)
    inputs = tuple(
        torch.tensor(v, device=device, dtype=torch.float64, requires_grad=True) for v in values
    )
    weight = torch.tensor(0.7 + 0.4j, device=device, dtype=torch.complex128)
    response = bssfp_response(*inputs)
    reference = bssfp_off_resonance(*inputs)
    grads = torch.autograd.grad((response * weight).real, inputs)
    refs = torch.autograd.grad((reference * weight).real, inputs)
    for value, ref in zip(grads, refs, strict=True):
        torch.testing.assert_close(value, ref, rtol=2e-9, atol=2e-12)
    assert torch.autograd.gradcheck(bssfp_response, inputs, eps=1e-5, atol=1e-7, rtol=1e-5)
    assert torch.autograd.gradgradcheck(bssfp_response, inputs, eps=1e-4, atol=1e-7, rtol=1e-4)


@pytest.mark.parametrize("device", DEVICES)
def test_broadcast_timing_parameters_strides_and_zero_density_gradients(device):
    storage = torch.tensor(
        [[0.0, 1400.0, 200.0], [0.8, 900.0, 60.0]], device=device, dtype=torch.float64
    )
    pd, t1, t2 = (x.requires_grad_() for x in storage.unbind(1))
    tr = torch.tensor([[2.0], [3.0]], device=device, dtype=torch.float64, requires_grad=True)
    value = bssfp_response(pd, t1, t2, tr, tr / 3, 45.0, -217.0)
    assert value.shape == (2, 2)
    assert torch.equal(value[:, 0], torch.zeros_like(value[:, 0]))
    gradients = torch.autograd.grad(value.real.sum(), (pd, t1, t2, tr))
    assert all(torch.isfinite(g).all() for g in gradients)
    assert gradients[0][0] != 0  # zero PD must not erase the derivative w.r.t. PD


@pytest.mark.parametrize("device", DEVICES)
def test_fp32_is_explicit_and_retains_forward_and_gradient_screen(device):
    reference_args = tuple(
        torch.tensor(v, dtype=torch.float64, device=device, requires_grad=True)
        for v in (0.8, 1441.0, 290.0, 3.0, 1.5, 60.0, 125.0)
    )
    candidate_args = tuple(v.detach().clone().requires_grad_() for v in reference_args)
    ref = bssfp_response(*reference_args)
    got = bssfp_response(*candidate_args, dtype=torch.float32)
    assert ref.dtype == torch.complex128 and got.dtype == torch.complex64
    torch.testing.assert_close(got.to(torch.complex128), ref, rtol=1e-6, atol=1e-8)
    for a, b in zip(
        torch.autograd.grad(got.real, candidate_args),
        torch.autograd.grad(ref.real, reference_args),
        strict=True,
    ):
        torch.testing.assert_close(a, b, rtol=1e-5, atol=1e-9)


def test_empty_and_invalid_dtype():
    assert bssfp_response(torch.empty(0), 900.0, 60.0, 3.0, 1.5, 60.0, 0.0).numel() == 0
    with pytest.raises(ValueError, match="arithmetic"):
        bssfp_response(1.0, 900.0, 60.0, 3.0, 1.5, 60.0, 0.0, dtype=torch.float16)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="compiled tensor MR requires CUDA")
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_compiled_signal_current_stream_and_all_live_gradient_inputs(dtype):
    stream = torch.cuda.Stream()
    with torch.cuda.stream(stream):
        frequency = torch.linspace(
            -155.0, 155.0, 1027, device="cuda:0", dtype=torch.float64
        ).requires_grad_()
        scalars = tuple(
            torch.tensor(v, device="cuda:0", dtype=torch.float64, requires_grad=True)
            for v in (0.8, 1441.0, 290.0, 3.0, 1.5, 60.0)
        )
        inputs = (*scalars, frequency)
        compiled = bssfp_response(*inputs, backend="compiled", dtype=dtype)
        reference = bssfp_response(*inputs, dtype=dtype)
        gradients = torch.autograd.grad((compiled.real + 0.3 * compiled.imag).sum(), inputs)
        expected = torch.autograd.grad((reference.real + 0.3 * reference.imag).sum(), inputs)
        done = torch.cuda.Event()
        done.record()
    done.synchronize()
    tolerance = 1e-6 if dtype == torch.float32 else 1e-10
    torch.testing.assert_close(compiled, reference, rtol=tolerance, atol=tolerance * 0.01)
    for value, ref in zip(gradients, expected, strict=True):
        assert torch.isfinite(value).all()
        assert (value - ref).abs().max() <= tolerance * ref.abs().max().clamp_min(1e-12)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="compiled tensor MR requires CUDA")
def test_compiled_tiny_then_large_strided_populations_keep_broadcast_adjoints():
    for shape in ((18,), (77087,), (7, 13)):
        table = torch.tensor([0.8, 1100, 70], device="cuda:0", dtype=torch.float64)
        tissue = table.expand(*shape, 3).clone().requires_grad_()
        scan = torch.tensor(
            [3, 1.5, 63, 117], device="cuda:0", dtype=torch.float64, requires_grad=True
        )
        inputs = (*tissue.unbind(-1), *scan.unbind())
        actual = bssfp_response(*inputs, backend="compiled")
        expected = bssfp_response(*inputs)
        torch.testing.assert_close(actual, expected, rtol=1e-10, atol=1e-12)
        got = torch.autograd.grad((actual.real + 0.3 * actual.imag).sum(), (tissue, scan))
        ref = torch.autograd.grad((expected.real + 0.3 * expected.imag).sum(), (tissue, scan))
        for a, b in zip(got, ref, strict=True):
            torch.testing.assert_close(a, b, rtol=1e-10, atol=1e-10)
