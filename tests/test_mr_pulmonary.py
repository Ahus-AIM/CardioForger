"""Conservation, reversal and differentiation of the imaging-only surrogate."""

import numpy as np
import pytest
import torch

from cardioforger.imaging.mr.pulmonary import (
    PulmonarySpec,
    PulmonaryWaveforms,
    forest_coefficients,
)


def test_forest_conserves_junction_and_segment_storage():
    # arterial and venous bifurcations with unequal daughter calibre
    parent = np.array([-1, 0, 1, 1, -1, 4, 5, 5])
    cls = np.array([0, 0, 0, 0, 1, 1, 1, 1])
    radius = np.array([0.01, 0.01, 0.005, 0.007] * 2)
    length = np.array([0, 0.02, 0.03, 0.025] * 2)
    w, v, prefix = forest_coefficients(parent, radius, length, cls)
    slope, q = np.array([0.3, -0.2]), np.array([1e-4, -8e-5])
    qin = w * q[cls] - prefix * slope[cls]
    qout = qin - v * slope[cls]
    np.testing.assert_allclose(qin - qout, v * slope[cls], atol=1e-18)
    for i in [0, 1, 4, 5]:
        np.testing.assert_allclose(qout[i], qin[parent == i].sum(), atol=1e-18)
    for c in [0, 1]:
        terminals = np.array([2, 3]) + c * 4
        np.testing.assert_allclose(
            q[c] - qout[terminals].sum(), (v * (cls == c)).sum() * slope[c], atol=1e-18
        )


def waveforms():
    return PulmonaryWaveforms(
        {
            "time_s": [0.0, 0.5, 1.0],
            "pressure_mmhg": [[10.0, 5.0], [20.0, 7.0], [12.0, 6.0]],
            "root_flow_m3_s": [[1e-5, -1e-5], [2e-4, 5e-5], [1e-5, 2e-5]],
            "reference_pressure_mmhg": [12.0, 6.0],
        },
        "cpu",
    )


def controls():
    return {
        "delay_s": torch.tensor([0.01, 0.02]),
        "flow_scale": torch.tensor(1.0),
        "distensibility_per_mmhg": torch.tensor([0.01, 0.02]),
        "excursion_limit": torch.tensor(0.25),
        "external_pressure_offset_mmhg": torch.zeros(2),
    }


def test_area_derivative_and_flow_reversal():
    w, c = waveforms(), controls()
    area, derivative, q = w.sample(0.2, c)
    eps = 0.0001
    fd = (w.sample(0.2 + eps, c)[0] - w.sample(0.2 - eps, c)[0]) / (2 * eps)
    torch.testing.assert_close(derivative, fd, atol=4e-4, rtol=0.003)
    assert bool((area > 0.75).all() & (area < 1.25).all())
    assert w.sample(0.03, c)[2][1] < 0
    assert q[1] > 0


@pytest.mark.parametrize(
    "key", ["distensibility_per_mmhg", "delay_s", "flow_scale", "external_pressure_offset_mmhg"]
)
def test_live_controls_have_correct_gradients(key):
    w, c = waveforms(), controls()
    c = {k: v.double().requires_grad_(True) for k, v in c.items()}

    def objective(value):
        d = dict(c)
        d[key] = value
        a, _, q = w.sample(0.24, d)
        return a.sum() + 1e4 * q.sum()

    x = c[key]
    loss = objective(x)
    grad = torch.autograd.grad(loss, x)[0]
    eps = 1e-4
    fd = (objective(x + eps) - objective(x - eps)) / (2 * eps)
    torch.testing.assert_close(grad.sum(), fd, atol=2e-3, rtol=2e-3)
    assert torch.isfinite(grad).all() and grad.abs().sum() > 0


def test_time_extrapolation_and_invalid_controls_are_rejected():
    with pytest.raises(ValueError, match="support"):
        waveforms().sample(1.2, controls())
    with pytest.raises(ValueError):
        PulmonarySpec("tree", "wave", excursion_limit=0.8)
    with pytest.raises(ValueError):
        forest_coefficients([-1, 2], [0.01, 0.01], [0, 0.1], [0, 1])


def test_sparse_overlay_preserves_unowned_fields_and_velocity():
    from types import SimpleNamespace

    from cardioforger.imaging.mr.pulmonary import PulmonaryRaster

    model = object.__new__(PulmonaryRaster)
    model.spec = PulmonarySpec("tree", "wave")
    model.job = SimpleNamespace(device="cpu")
    model.index = torch.tensor([1, 2])
    model.segment = torch.tensor([0, 0])
    model.distance = torch.tensor([0.009, 0.011])
    model.voxel_distance = model.distance[:, None]
    model.voxel_weight = torch.ones(1)
    model.direction = torch.tensor([[1.0, 0.0, 0.0]])
    model.state = lambda time, c: {"radius": torch.tensor([0.01]), "q_mid": torch.tensor([1e-5])}
    fields = torch.ones(2, 2, 2, 5, dtype=torch.float64)
    velocity = torch.randn(3, 2, 2, 2)
    mask = torch.zeros(2, 2, 2, dtype=torch.bool)
    materials = torch.tensor(
        [[1.0, 1500.0, 100.0, 0.0, 0.0], [0.1, 1000.0, 40.0, 0.0, 6.0]], dtype=torch.float64
    )
    output, v, m = model.fields(0.2, fields, materials, {"blood": 0, "lung": 1}, velocity, mask)
    untouched = torch.tensor([0, 3, 4, 5, 6, 7])
    assert torch.equal(output.reshape(-1, 5)[untouched], fields.reshape(-1, 5)[untouched])
    assert torch.equal(v.reshape(3, -1)[:, untouched], velocity.reshape(3, -1)[:, untouched])
    assert torch.equal(m.flatten()[untouched], mask.flatten()[untouched])
    assert output.reshape(-1, 5)[1, 0] > output.reshape(-1, 5)[2, 0]
    assert v.reshape(3, -1)[0, 1] > 0 and v.reshape(3, -1)[0, 2] == 0
    c = model.controls()
    c["interface_width_m"] *= 2
    with pytest.raises(ValueError, match="controls"):
        model.validate_controls(c)
    c = model.controls()
    c["profile_exponent"] *= -1
    with pytest.raises(ValueError, match="controls"):
        model.validate_controls(c)


def test_lung_mask_cannot_override_systemic_blood_ownership():
    from cardioforger.anatomy.vessel_ownership import source_territory

    names = {
        63: "lung",
        307: "blood: aorta lumen",
        308: "blood: pulmonary artery lumen",
        309: "blood: pulmonary vein lumen",
        310: "blood: IVC lumen",
        311: "blood: SVC + right brachiocephalic vein lumen",
    }
    roles = {
        63: "Lung L",
        307: "left_blood",
        308: "right_blood",
        309: "left_blood",
        310: "right_blood",
        311: "right_blood",
    }
    allowed, cls = source_territory(np.array(list(names)), names, roles)
    assert allowed.tolist() == [True, False, True, True, False, False]
    assert cls.tolist() == [-1, -1, 0, 1, -1, -1]


def test_nearest_venous_branch_cannot_replace_known_artery():
    from cardioforger.imaging.mr.pulmonary import segment_candidates

    samples = np.array([[0.0, 0.0, 0.0], [0.0001, 0.0, 0.0]])
    result = segment_candidates(
        samples,
        np.array([0, 1]),
        np.array([0, 1]),
        samples[1:].repeat(3, axis=0),
        np.array([0, 1, -1]),
    )
    assert result[0].tolist() == [0, 0]
    assert result[1].tolist() == [1, 1]
    assert result[2, 0] == 1
