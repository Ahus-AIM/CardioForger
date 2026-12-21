"""Continuous material derivatives with fixed sampling and role ownership."""

import numpy as np
import pytest
import torch
from test_imaging_us import small_protocol

from cardioforger.imaging.us.anisotropy import anisotropy_factor
from cardioforger.imaging.us.engine import USEngine
from cardioforger.imaging.us.realism_scattering import variance_multiplier as reference
from cardioforger.imaging.us.tensor_materials import (
    role_amplitudes,
    variance_multiplier,
)


@pytest.mark.parametrize("value", [0.0, 0.4, 1.0, 2.0])
def test_fixed_conditional_variance_matches_reference_and_material_derivative(value):
    rng = np.random.default_rng(318)
    fine = np.exp(rng.normal(size=60) * 0.3)
    coarse = np.exp(rng.normal(size=60) * 0.2)
    variance = rng.gamma(0.5, 2, size=60)
    fields = [torch.tensor(x) for x in (fine, coarse, variance)]
    strength = torch.tensor(value, dtype=torch.float64, requires_grad=True)
    ratio = variance_multiplier(*fields, strength)
    np.testing.assert_allclose(ratio.detach().numpy(), reference(fine, coarse, variance, value))
    weights = torch.linspace(-0.7, 1.3, len(fine))
    gradient = torch.autograd.grad((ratio * weights).sum(), strength)[0]
    # At the two homotopy boundaries the model uses the interpolation derivative.
    step = 1e-3
    lower, upper = (value - step, value + step)
    denominator = 2 * step
    if value == 1:
        upper, denominator = value, step
    if value == 0:
        lower, denominator = value, step
    difference = (
        (variance_multiplier(*fields, upper) - variance_multiplier(*fields, lower)) * weights
    ).sum() / denominator
    if value == 1:
        z = np.sum(coarse**2 * variance) / np.sum((coarse * fine) ** 2)
        relative = variance / (z * fine**2)
        difference = torch.tensor(0.5 * (relative - 1) / np.sqrt(relative)) @ weights.double()
    torch.testing.assert_close(gradient.float(), difference.float(), rtol=3e-3, atol=3e-3)
    expected_power = np.sum((coarse * fine) ** 2)
    actual_power = np.sum((coarse * fine * ratio.detach().numpy()) ** 2)
    assert actual_power == pytest.approx(expected_power, rel=1e-6)


def test_role_scale_zero_has_derivative_and_fixed_rows():
    amplitude = torch.tensor([2.0, -3, 0.5, 4.0])
    roles = torch.tensor([0, 1, 0, 2])
    strength = torch.tensor([0.0, 0.5, 1.0], requires_grad=True)
    actual = role_amplitudes(amplitude, roles, strength)
    assert actual.tolist() == [0.0, -1.5, 0.0, 4.0]
    actual.sum().backward()
    assert strength.grad.tolist() == [2.5, -3.0, 4.0]
    with pytest.raises(ValueError, match="within"):
        role_amplitudes(amplitude, roles - 1, strength)


def test_fibre_strength_and_continuous_law_match_independent_db_formula():
    fibre = torch.tensor([[1.0, 0, 0], [0.0, 1, 0]], dtype=torch.float64)
    direction = torch.tensor([[0.6, 0, 0.8], [0.0, 0.8, 0.6]], dtype=torch.float64)
    db = torch.tensor([12.0, 21.3], dtype=torch.float64, requires_grad=True)
    strength = torch.tensor(0.0, dtype=torch.float64, requires_grad=True)
    mix = torch.tensor(0.3, dtype=torch.float64, requires_grad=True)
    assert torch.autograd.gradcheck(
        lambda d, s, w: anisotropy_factor(fibre, direction, d, strength=s, law_mix=w),
        (db, strength, mix),
    )
    factor = anisotropy_factor(fibre, direction, db, strength=strength, law_mix=mix)
    assert torch.equal(factor, torch.ones_like(factor))
    derivative = torch.autograd.grad(factor.sum(), strength)[0]
    assert derivative < 0
    c2 = np.array([0.36, 0.64])
    paper = (14.2 - 14.2 * (1 - c2) ** 3 + 7.1 * c2**3) / 21.3
    expected = 10 ** (-np.array([12, 21.3]) / 20 * (c2 + 0.3 * (paper - c2)))
    np.testing.assert_allclose(
        anisotropy_factor(fibre, direction, db.detach(), law_mix=mix.detach()).numpy(), expected
    )


def test_material_controls_through_complete_fixed_exposure_image():
    protocol = small_protocol(
        elements=5,
        transmits=1,
        lines=5,
        samples_axial=16,
        depth_m=0.06,
        scheme="plane_wave",
        elevation_profile="uniform",
    )
    engine = USEngine(protocol, "cpu", deposit="torch")
    positions = torch.tensor([[0.001, 0, 0.0297], [-0.002, 0, 0.0423]])
    amplitude = torch.tensor([0.7, -0.4])
    roles = torch.tensor([0, 1])
    fibre = torch.tensor([[0.6, 0.0, 0.8], [0.0, 0.8, 0.6]])
    direction = -positions / positions.norm(dim=1, keepdim=True)

    def image(controls, exposure):
        source = role_amplitudes(amplitude, roles, controls[:2])
        source = source * anisotropy_factor(
            fibre, direction, 12.0, strength=controls[2], law_mix=controls[3]
        )
        envelope = engine.envelope(engine.image(positions, source))
        return engine.bmode(envelope, exposure)

    controls = torch.tensor([0.8, 0.7, 0.6, 0.4], requires_grad=True)
    with torch.no_grad():
        source = role_amplitudes(amplitude, roles, controls[:2])
        envelope = engine.envelope(engine.image(positions, source))
        exposure = engine.exposure_reference(envelope)
    initial = image(controls, exposure)
    weights = torch.linspace(0.3, 1.3, initial.numel()).reshape(initial.shape)

    def loss(values):
        return (image(values, exposure) * weights).square().mean()

    gradient = torch.autograd.grad(loss(controls), controls)[0]
    assert torch.isfinite(gradient).all() and bool((gradient.abs() > 1e-6).all())
    step = 0.002
    differences = [
        (loss(controls + step * axis) - loss(controls - step * axis)) / (2 * step)
        for axis in torch.eye(4)
    ]
    torch.testing.assert_close(gradient, torch.stack(differences), rtol=5e-3, atol=5e-5)
