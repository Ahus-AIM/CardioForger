"""Ordered echo fusion preserves every FP32 bit, including subnormals."""

from types import SimpleNamespace

import pytest
import torch

from cardioforger.imaging.us.echo_vjp import cuda_echo_gains, ordered_echo_vjp


def test_echo_cuda_helper_keeps_cpu_reference_available():
    source = torch.zeros(2, 64)
    assert not ordered_echo_vjp(source, source.clone(), torch.ones(4), 7)
    assert cuda_echo_gains(SimpleNamespace(strength=0.2, decay=0.4, echoes=4), 1) is None


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA exact ordered echo transpose")
@pytest.mark.parametrize("samples,echoes", [(19, 1), (19, 4), (64, 8)])
@pytest.mark.parametrize("strength,decay", [(0.2, 0.4), (0.0, 0.0), (0.5, 1.0), (0.5, 0.0)])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_ordered_echo_matches_torch_bits_at_boundaries_and_zero_controls(
    samples, echoes, strength, decay, dtype
):
    device = f"cuda:{min(1, torch.cuda.device_count() - 1)}"
    source = torch.randn(2, 3, 2, samples, device=device)
    config = SimpleNamespace(
        strength=torch.tensor(strength, device=device, dtype=dtype),
        decay=torch.tensor(decay, device=device, dtype=dtype),
        echoes=echoes,
        harmonic_ratio=0.7,
    )
    gains = cuda_echo_gains(config, 1)
    expected = source.clone()
    for echo in range(1, echoes + 1):
        offset = echo * 7
        if offset >= samples:
            break
        expected[..., :-offset] += (
            config.strength * (1 - config.decay) * config.decay ** (echo - 1) * source[..., offset:]
        )
    out = torch.empty_like(source)
    assert ordered_echo_vjp(source, out, gains, 7)
    torch.testing.assert_close(out.view(torch.int32), expected.view(torch.int32), rtol=0, atol=0)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA echo subnormal/fallback behavior")
def test_ordered_echo_preserves_subnormals_and_rejects_unsupported_storage():
    device = f"cuda:{min(1, torch.cuda.device_count() - 1)}"
    config = SimpleNamespace(
        strength=torch.tensor(0.2, device=device, dtype=torch.float64),
        decay=torch.tensor(0.4, device=device, dtype=torch.float64),
        echoes=4,
        harmonic_ratio=0.7,
    )
    gains = cuda_echo_gains(config, 2)
    for scale in (1e-35, 1e-42):
        source = torch.randn(2, 3, 2, 64, device=device) * scale
        expected = source.clone()
        strength = config.strength * config.harmonic_ratio
        for echo in range(1, 5):
            expected[..., : -echo * 7] += (
                strength * (1 - config.decay) * config.decay ** (echo - 1) * source[..., echo * 7 :]
            )
        out = torch.empty_like(source)
        assert ordered_echo_vjp(source, out, gains, 7)
        torch.testing.assert_close(
            out.view(torch.int32), expected.view(torch.int32), rtol=0, atol=0
        )
    assert not ordered_echo_vjp(source.double(), out.double(), gains, 7)
    assert not ordered_echo_vjp(source, source, gains, 7)
    assert not ordered_echo_vjp(source, out, gains, 0)
    noncontiguous = torch.empty(2, 6, 2, 64, device=device)[:, ::2]
    assert not ordered_echo_vjp(source, noncontiguous, gains, 7)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA finite echo offset bounds")
def test_echo_offsets_beyond_row_do_not_wrap_or_access_other_rows():
    device = f"cuda:{min(1, torch.cuda.device_count() - 1)}"
    source = torch.randn(2, 64, device=device)
    output = torch.empty_like(source)
    gains = torch.ones(8, device=device)
    assert ordered_echo_vjp(source, output, gains, (2**31 - 1) // 8)
    torch.testing.assert_close(output.view(torch.int32), source.view(torch.int32), rtol=0, atol=0)
