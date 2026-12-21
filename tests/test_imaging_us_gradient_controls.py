"""Supported scalar source controls must not silently detach at zero."""

import pytest
import torch

from cardioforger.imaging.us.pressure_boundary import mix_pressure_boundary
from cardioforger.imaging.us.realism_paths import ThoraxShadowPaths
from cardioforger.imaging.us.realism_scattering import validate_strength


@pytest.mark.parametrize("value", [0.0, 0.4, 1.4])
def test_pressure_strength_gradient_and_legacy_values(value):
    a = torch.tensor([0.3, 0.7], dtype=torch.float64)
    vectors = torch.tensor([[1.0, 2.0, 3.0], [2.0, 1.0, -1.0]], dtype=torch.float64)
    mask = torch.tensor([True, False])
    strength = torch.tensor(value, dtype=torch.float64, requires_grad=True)
    scalar, vector = mix_pressure_boundary(a, vectors, mask, strength)
    ref_scalar, ref_vector = mix_pressure_boundary(a, vectors, mask, value)
    assert torch.equal(scalar, ref_scalar)
    assert torch.equal(vector, torch.zeros_like(vectors) if ref_vector is None else ref_vector)
    (scalar.sum() + vector.sum()).backward()
    assert strength.grad == pytest.approx(6 - (0.3 if value < 1 else 0))


def test_numpy_construction_control_rejects_silent_gradient_loss():
    with pytest.raises(NotImplementedError, match="assembled tensor"):
        validate_strength(torch.tensor(1.0, requires_grad=True), "myocardial_compartments")


def test_shadow_provider_tracks_element_tensor_gradients_and_mutations():
    class Layer:
        def shadowing(self, points, origin, *args, **kwargs):
            return torch.exp(-(points - origin).square().sum(1)).float()

    provider = ThoraxShadowPaths(Layer(), [0, 0, 0], torch.eye(3), 0.0, 1.0, {}, 0.0)
    q = torch.tensor([[0.1, 0.03, 0.06]], dtype=torch.float64)
    x = torch.tensor([-0.02, 0.04], dtype=torch.float64, requires_grad=True)
    first = provider(q, x)
    first.sum().backward()
    assert torch.isfinite(x.grad).all() and bool((x.grad != 0).all())
    with torch.no_grad():
        original = provider(q, x)
        x.add_(0.01)
        changed = provider(q, x)
    assert not torch.equal(original, changed)
    assert torch.equal(original[:, 0], changed[:, 0])
