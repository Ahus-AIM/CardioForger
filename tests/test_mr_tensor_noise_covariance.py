"""Receiver covariance law and fresh factor adjoints, independent of calibration data."""

import pytest
import torch

from cardioforger.imaging.mr.tensor_acquisition import (
    acquire,
    fixed_noise,
    mix_receiver_noise,
)


def test_receiver_factor_empirical_complex_covariance():
    noise = fixed_noise((1, 2, 1, 1, 100_000), seed=21, dtype=torch.float64)
    factor = torch.tensor([[1, 0], [0.2 + 0.3j, 0.7]], dtype=torch.complex128)
    samples = mix_receiver_noise(noise, factor).reshape(2, -1) * 0.2
    empirical = samples @ samples.mH / samples.shape[-1]
    expected = 2 * 0.2**2 * factor @ factor.mH
    torch.testing.assert_close(empirical, expected, rtol=0.03, atol=0.001)
    torch.testing.assert_close(
        mix_receiver_noise(noise, torch.eye(2, dtype=torch.float64)), noise, rtol=0, atol=0
    )


def test_receiver_factor_complex_gradcheck_through_acquisition():
    images = torch.ones((1, 1, 2, 3), dtype=torch.float64)
    frame_index = torch.zeros((1, 2), dtype=torch.long)
    sensitivities = torch.ones((2, 2, 3), dtype=torch.complex128)
    noise = fixed_noise((1, 2, 1, 2, 3), seed=12, dtype=torch.float64)
    factor = torch.tensor([[1, 0], [0.2 + 0.3j, 0.7]], dtype=torch.complex128, requires_grad=True)

    def evaluate(value):
        return acquire(
            images,
            frame_index,
            sensitivities=sensitivities,
            noise=noise,
            sigma=0.2,
            noise_factor=value,
        ).kspace

    assert torch.autograd.gradcheck(evaluate, (factor,))
    before = evaluate(factor)
    changed = evaluate(factor * 1.1)
    assert not torch.equal(before, changed)


def test_receiver_factor_mutation_and_invalid_inputs_fail_recoverably():
    noise = fixed_noise((1, 2, 1, 2, 3), seed=1)
    factor = torch.eye(2, requires_grad=True)
    output = mix_receiver_noise(noise, factor).abs().square().sum()
    with torch.no_grad():
        factor.add_(0.1)
    with pytest.raises(RuntimeError, match="modified by an inplace operation"):
        output.backward()
    for invalid in (
        torch.ones(3, 3),
        torch.full((2, 2), float("nan")),
        torch.ones(2, 2, dtype=torch.long),
    ):
        with pytest.raises(ValueError, match="noise_factor"):
            mix_receiver_noise(noise, invalid)
    # A failed validation must leave the device usable for the next acquisition.
    torch.testing.assert_close(mix_receiver_noise(noise, torch.eye(2)), noise)
    with pytest.raises(ValueError, match="fixed independent noise"):
        acquire(
            torch.ones(1, 1, 2, 3),
            torch.zeros((1, 2), dtype=torch.long),
            noise_factor=torch.ones(1, 1),
        )
