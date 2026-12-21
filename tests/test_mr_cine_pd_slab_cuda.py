"""Fused inference sampling preserves the independent Torch volume operator."""

import pytest
import torch

from cardioforger.imaging.mr.cine_pd_slab_cuda import sample
from cardioforger.imaging.mr.tensor_acquisition import sample_slab


def inputs(device, *, roles=3, planes=3, coordinate_dtype=torch.float32):
    generator = torch.Generator().manual_seed(98463)
    shape = (7, 9, 5)
    lower = torch.randn((roles, *shape), generator=generator).to(device)
    difference = torch.randn(lower.shape, generator=generator).to(device)
    signal = torch.complex(
        torch.randn(shape, generator=generator), torch.randn(shape, generator=generator)
    ).to(device)
    coords = torch.rand((planes, 11, 13, 3), generator=generator) * 2.8 - 1.4
    coords[0, 0, :5] = torch.tensor(
        [[-1, -1, -1], [1, 1, 1], [0, 0, 0], [-1.2, 0, 1], [1.2, 1.2, 1.2]]
    )
    return (
        lower,
        difference,
        torch.tensor(0.173, device=device),
        signal,
        coords.to(device=device, dtype=coordinate_dtype),
    )


def test_cpu_and_grad_enabled_calls_use_original_path():
    values = inputs("cpu")
    with torch.no_grad():
        assert sample(*values) is None
    assert sample(*values) is None


@pytest.mark.parametrize("roles,planes", [(1, 1), (3, 3), (17, 8)])
@pytest.mark.parametrize("coordinate_dtype", [torch.float32, torch.float64])
def test_cuda_sampler_matches_independent_volume_interpolation(roles, planes, coordinate_dtype):
    if not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    values = inputs("cuda:0", roles=roles, planes=planes, coordinate_dtype=coordinate_dtype)
    lower, difference, _, signal, coords = values
    with torch.no_grad():
        for number in (0, 0.173, 1):
            weight = lower.new_tensor(number)
            actual = sample(lower, difference, weight, signal, coords)
            if actual is None:
                pytest.skip("Qualified Torch/toolchain/CUDA policy unavailable")
            expected = sample_slab((lower + weight * difference) * signal[None], coords)
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)


def test_cuda_sampler_preserves_differentiable_and_view_fallbacks():
    if not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    values = inputs("cuda:0")
    assert sample(*values) is None  # Autograd enabled, including nonleaf inputs.
    with torch.no_grad():
        for index in range(5):
            changed = list(values)
            changed[index] = changed[index].detach().requires_grad_()
            assert sample(*changed) is None
        lower, difference, weight, signal, coords = values
        assert sample(lower.double(), difference.double(), weight.double(), signal, coords) is None
        assert sample(lower, difference, weight, signal.conj(), coords) is None
        assert sample(lower, difference, weight, signal, torch._neg_view(coords)) is None
        assert sample(lower, difference, weight, signal, coords.transpose(1, 2)) is None
