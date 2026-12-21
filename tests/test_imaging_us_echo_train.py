"""Independent Torch oracle for ordered causal echo forward and transpose."""

from types import SimpleNamespace

import pytest
import torch

from cardioforger.imaging.us.propagation import reverberate


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA ordered FIR qualification")
@pytest.mark.parametrize("values", [(0.3, 0.4, 0.7), (0.0, 0.0, 1.0), (0.5, 1.0, 0.0)])
@pytest.mark.parametrize("step,samples", [(1, 67), (7, 33), (80, 33)])
def test_ordered_echo_matches_torch_source_and_all_scalar_gradients(values, step, samples):
    device = "cuda:0"
    controls = tuple(
        torch.tensor(value, dtype=torch.float64, device=device, requires_grad=True)
        for value in values
    )
    config = SimpleNamespace(
        strength=controls[0], decay=controls[1], harmonic_ratio=controls[2], delay_s=step, echoes=8
    )
    source = torch.randn(2, 3, samples, device=device, requires_grad=True)
    source.data[..., 0] = 1e-39  # subnormal operands must not be flushed
    actual = reverberate(source, config, 1, harmonic=2)
    expected = reverberate(source, config, 1, harmonic=2, execution="torch")
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    weights = torch.randn_like(actual)
    a = torch.autograd.grad(actual, (source, *controls), weights, retain_graph=True)
    b = torch.autograd.grad(expected, (source, *controls), weights, allow_unused=True)
    for first, second in zip(a, b, strict=True):
        if second is None:
            assert first == 0
        else:
            torch.testing.assert_close(first, second, rtol=2e-6, atol=2e-6)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA ordered FIR qualification")
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64, torch.complex64])
def test_fixed_controls_noncontiguous_fallback_and_truncated_tail(dtype):
    config = SimpleNamespace(strength=0.7, decay=0.3, harmonic_ratio=0.5, delay_s=3, echoes=8)
    base = torch.randn(4, 19, device="cuda:0").to(dtype)
    for source in (base, base[:, ::2]):
        actual = reverberate(source, config, 1)
        expected = reverberate(source, config, 1, execution="torch")
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    tail = torch.zeros_like(base)
    tail[:, -1] = 1
    assert torch.equal(reverberate(tail, config, 1), tail)
