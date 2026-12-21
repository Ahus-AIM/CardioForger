import math

import torch

from cardioforger.imaging.mr.gradient_phase import (
    GAMMA_RAD_PER_T_S,
    balanced_cartesian_gradient_events,
    gradient_phase_rad,
    rectangular_gradient_moments,
)


def test_balanced_bipolar_stationary_and_constant_velocity():
    amplitude = torch.tensor([[0.01, 0, 0], [-0.01, 0, 0]], dtype=torch.float64, requires_grad=True)
    m0, m1 = rectangular_gradient_moments(amplitude, [0, 0.001], [0.001, 0.002])
    torch.testing.assert_close(m0, torch.zeros(3, dtype=torch.float64))
    torch.testing.assert_close(m1, torch.tensor([-1e-8, 0, 0], dtype=torch.float64))
    position = torch.tensor([0.1, 0.2, 0.3], dtype=torch.float64)
    stationary = gradient_phase_rad(position, torch.zeros_like(position), m0, m1)
    assert stationary == 0
    velocity = torch.tensor([0.5, 0, 0], dtype=torch.float64)
    phase = gradient_phase_rad(position, velocity, m0, m1)
    assert math.isclose(phase.item(), -GAMMA_RAD_PER_T_S * 5e-9)
    phase.backward()
    assert torch.isfinite(amplitude.grad).all()
    assert amplitude.grad.abs().sum() > 0


def test_cartesian_train_balances_and_has_echo_phase_encoding():
    amplitudes, starts, ends = balanced_cartesian_gradient_events(
        torch.tensor(100.0, dtype=torch.float64), 640.0
    )
    m0, _ = rectangular_gradient_moments(amplitudes, starts, ends)
    torch.testing.assert_close(m0, torch.zeros(3, dtype=torch.float64), atol=1e-20, rtol=0)
    use = starts < 0.0015
    echo_m0, _ = rectangular_gradient_moments(
        amplitudes[use], starts[use], ends[use].clamp_max(0.0015)
    )
    torch.testing.assert_close(
        echo_m0 * GAMMA_RAD_PER_T_S,
        torch.tensor([0.0, 2 * math.pi * 100, 0.0], dtype=torch.float64),
    )
