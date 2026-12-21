"""Independent forward reference, dipole asymptotics and clinical lead algebra."""

from dataclasses import replace

import numpy as np
import pytest
import torch

from cardioforger.ecg import ECGConfig, ECGProjector, twelve_leads
from cardioforger.ecg.leads import electrode_to_independent
from cardioforger.ecg.prepare import assemble_weights, direct_recovery, save_prepared


def fixture():
    points = np.array([[0, 0, 0], [0.01, 0, 0], [0, 0.01, 0], [0, 0, 0.01]])
    electrodes = (
        (-0.3, 0.02, 0.3),
        (0.3, 0.02, 0.3),
        (0.2, 0.02, -0.4),
        (-0.03, 0.2, 0.06),
        (0.03, 0.2, 0.06),
        (0.07, 0.19, 0.04),
        (0.11, 0.18, 0.02),
        (0.16, 0.14, 0.02),
        (0.22, 0.08, 0.02),
    )
    config = ECGConfig(
        electrodes,
        (0.2, 0.08, 0.08),
        0.2,
        "test XYZ",
        "explicit test geometry",
        "explicit test sigma",
    )
    return points, np.array([[0, 1, 2, 3]]), np.diag([0.2, 0.08, 0.08]), config


def test_lead_polarity_identities_and_common_electrode_gauge():
    potential = np.array([1.0, 3.0, 5.0, 2.0, 4.0, 6.0, 8.0, 10.0, 12.0])
    independent = electrode_to_independent() @ potential
    leads = twelve_leads(independent)
    assert leads[0] == 2 and leads[1] == 4 and leads[2] == 2
    np.testing.assert_allclose(leads[3:6], [-3, 0, 3])
    assert independent[2] == pytest.approx(-1)
    np.testing.assert_allclose(independent, electrode_to_independent() @ (potential + 20))
    torch.testing.assert_close(twelve_leads(torch.tensor(independent)), torch.tensor(leads))


def test_assembled_weights_against_independent_element_integral(tmp_path):
    points, cells, sigma, config = fixture()
    config = replace(config, quadrature="duffy6")
    weights = assemble_weights(points, cells, sigma, config)
    voltage = np.array([-0.08, -0.06, 0.01, 0.02])
    direct = direct_recovery(
        points, cells, sigma, voltage, np.asarray(config.electrodes_m), config.bath_s_per_m
    )
    np.testing.assert_allclose(
        weights @ voltage, electrode_to_independent() @ direct, rtol=1e-11, atol=1e-15
    )
    save_prepared(tmp_path / "ecg", weights, config, provenance={"fixture": "independent"})
    projector = ECGProjector(tmp_path / "ecg")
    actual = projector.project(torch.tensor(voltage))
    torch.testing.assert_close(actual, torch.tensor(weights @ voltage), rtol=1e-11, atol=1e-15)
    assert torch.equal(projector.project(torch.ones(4) * 0.1), torch.zeros(8, dtype=torch.float64))
    torch.testing.assert_close(
        projector.project(torch.tensor(voltage + 0.4)), actual, rtol=1e-11, atol=1e-15
    )
    torch.testing.assert_close(projector.project(torch.tensor(voltage * 2)), actual * 2)


def test_uniform_linear_offset_and_common_rigid_transform():
    points, cells, sigma, config = fixture()
    weights = assemble_weights(points, cells, sigma, config)
    np.testing.assert_allclose(weights @ np.ones(4), 0, atol=1e-16)
    rotation = np.array([[0, -1, 0], [1, 0, 0], [0, 0, 1.0]])
    shift = np.array([0.3, -0.1, 0.2])
    moved = replace(
        config, electrodes_m=tuple(map(tuple, np.asarray(config.electrodes_m) @ rotation.T + shift))
    )
    actual = assemble_weights(
        points @ rotation.T + shift, cells, rotation @ sigma @ rotation.T, moved
    )
    np.testing.assert_allclose(actual, weights, rtol=1e-12, atol=1e-15)


def test_primary_current_dipole_sign_and_inverse_square_far_field():
    points, cells, sigma, config = fixture()
    voltage = points[:, 0]  # positive gradVm along x gives primary current along -x.
    electrode = np.array([[10.0, 0, 0], [20.0, 0, 0]])
    phi = direct_recovery(points, cells, sigma, voltage, electrode, config.bath_s_per_m)
    assert (phi < 0).all()
    assert phi[0] / phi[1] == pytest.approx(4, rel=0.002)
    volume = abs(np.linalg.det(points[1:] - points[0])) / 6
    expected = -sigma[0, 0] * volume / (4 * np.pi * config.bath_s_per_m * 10**2)
    assert phi[0] == pytest.approx(expected, rel=0.002)


def test_quadrature_refinement_and_near_source_rejection():
    points, cells, sigma, config = fixture()
    electrode = np.asarray(config.electrodes_m)
    voltage = np.array([0.0, 0.01, 0.02, 0.03])
    reference = electrode_to_independent() @ direct_recovery(
        points, cells, sigma, voltage, electrode, 0.2
    )
    errors = [
        np.linalg.norm(
            assemble_weights(points, cells, sigma, replace(config, quadrature=rule)) @ voltage
            - reference
        )
        for rule in ("centroid", "tetra4", "duffy6")
    ]
    assert errors[2] < errors[1] < errors[0]
    inside = list(config.electrodes_m)
    inside[0] = tuple(points.mean(0))
    with pytest.raises(ValueError, match="inside/on/near"):
        assemble_weights(points, cells, sigma, replace(config, electrodes_m=tuple(inside)))
    with pytest.raises(ValueError, match="positive definite"):
        assemble_weights(points, cells, -sigma, config)


def test_prepared_cache_integrity_and_source_voltage_nonmutation(tmp_path):
    points, cells, sigma, config = fixture()
    weights = assemble_weights(points, cells, sigma, config)
    save_prepared(tmp_path / "ecg", weights, config, provenance={})
    projector = ECGProjector(tmp_path / "ecg")
    voltage = torch.arange(4, dtype=torch.float64)
    before = voltage.clone()
    a = projector.project(voltage)
    voltage.add_(1)
    torch.testing.assert_close(projector.project(voltage), a)
    assert torch.equal(voltage, before + 1)
    weights[0, 0] += 1
    np.save(tmp_path / "ecg" / "weights.npy", weights)
    with pytest.raises(ValueError, match="Stale/truncated"):
        ECGProjector(tmp_path / "ecg")
