"""Ideal energy windows retain units, photon conservation and fresh gradients."""

import dataclasses

import numpy as np
import pytest
import torch
from test_imaging_ct_tensor_renderer import setup

from cardioforger.imaging.ct import spectrum, tensor_effects
from cardioforger.imaging.ct.acquisition import DetectorModel
from cardioforger.imaging.ct.effects import ExposureModel, FluenceProfile, ScatterModel
from cardioforger.imaging.ct.spectral import (
    CALCIUM_MASS_FRACTION,
    energy_response,
    hydroxyapatite_mass_attenuation,
    ideal_window_counts,
)
from cardioforger.imaging.ct.tensor_controls import CTScannerControls


def ideal_setup():
    renderer, prepared, frames = setup(noise=True)
    acq = dataclasses.replace(
        prepared.acquisition,
        detector=DetectorModel(),
        scatter=ScatterModel(),
        fluence_profile=FluenceProfile(),
        exposure=ExposureModel(),
        water_correction=False,
    )
    prepared = dataclasses.replace(prepared, acquisition=acq)
    return renderer.prepare_tensor(prepared, frames)


def test_ha_stoichiometry_and_nist_mixture():
    assert 0.398 < CALCIUM_MASS_FRACTION < 0.400
    # 60-keV elemental mass-weighted mixture, independent scalar reference.
    masses = np.array([400.78, 185.842571988, 415.974, 2.016])
    expected = (masses * [0.6578, 0.3494, 0.1907, 0.3260]).sum() / masses.sum()
    assert hydroxyapatite_mass_attenuation([60])[0] == pytest.approx(expected, rel=1e-12)
    with pytest.raises(ValueError):
        hydroxyapatite_mass_attenuation([float("nan")])


def test_zero_attenuation_conserves_photons_and_distinguishes_energy_weighting():
    geo = ideal_setup()
    model = tensor_effects.build_spectrum(
        geo.prepared.acquisition, iodine=True, device="cpu", energy_edges_kev=(20, 40, 60, 80, 120)
    )
    response, eid = energy_response(model, (20, 40, 60, 80, 120))
    attenuation = torch.zeros((len(model.weights), 1, 3, 7), dtype=torch.float64)
    result = ideal_window_counts(attenuation, response, 1000.0)
    torch.testing.assert_close(result.sum(0), torch.full((1, 3, 7), 1000.0, dtype=torch.float64))
    torch.testing.assert_close(eid.sum(0), torch.ones((3, 7), dtype=torch.float64))
    assert not torch.allclose(response.sum(0), eid)


def test_existing_integrating_projection_unchanged_and_fresh_calcium_gradients():
    geo = ideal_setup()
    before = geo.render(reconstruct=False)
    for concentration in (20.0, 50.0):
        ca = torch.tensor(concentration, dtype=torch.float64, requires_grad=True)
        eta = torch.tensor(0.9, dtype=torch.float64, requires_grad=True)
        after = geo.render_spectral(
            edges_kev=(20, 40, 60, 80, 120),
            hydroxyapatite_mg_ml_by_role={"myocardium": ca},
            efficiency=eta,
        )
        assert after.expected_counts.shape[:2] == (4, geo.prepared.acquisition.projections)
        gradient = torch.autograd.grad(after.expected_counts.sum(), (ca, eta))
        assert gradient[0] < 0 and gradient[1] > 0

        def value(x):
            return geo.render_spectral(
                edges_kev=(20, 40, 60, 80, 120),
                hydroxyapatite_mg_ml_by_role={"myocardium": x},
                efficiency=0.9,
            ).expected_counts.sum()

        fd = (value(concentration + 0.001) - value(concentration - 0.001)) / 0.002
        torch.testing.assert_close(gradient[0], fd, rtol=1e-6, atol=1e-5)
    zero = geo.render_spectral(edges_kev=(20, 40, 60, 80, 120))
    torch.testing.assert_close(
        zero.integrating_line_integrals, before.line_integrals, rtol=1e-10, atol=1e-12
    )
    assert "not decomposition" in zero.metadata["mono_source"]


def test_invalid_windows_unknown_mineral_and_sampled_gradient_policy():
    geo = ideal_setup()
    for edges in [(20, 60, 60, 120), (25, 60, 120), (20, 130)]:
        with pytest.raises(ValueError):
            geo.render_spectral(edges_kev=edges)
    with pytest.raises(ValueError):
        geo.render_spectral(hydroxyapatite_mg_ml_by_role={"unknown": 1})
    with pytest.raises(ValueError, match="trainable rates"):
        geo.render_spectral(observation=True, efficiency=torch.tensor(0.8, requires_grad=True))
    with pytest.raises(ValueError, match="scatter/blur"):
        geo.render_spectral(scanner_controls=CTScannerControls(blur_sigma_px=torch.tensor(0.4)))
    with pytest.raises(ValueError, match="real"):
        geo.render_spectral(efficiency=torch.tensor(0.5 + 0.2j))
    a = geo.render_spectral(observation=True, seed=5)
    b = geo.render_spectral(observation=True, seed=5)
    assert torch.equal(a.counts, b.counts)
    assert a.metadata["sampled_observation"]


def test_default_spectrum_is_identical_without_extra_quadrature():
    a = spectrum.build_spectrum(120, iodine=True)
    b = spectrum.build_spectrum(120, iodine=True, extra_edges_kev=())
    assert np.array_equal(a.weights, b.weights)


def test_supported_spectral_controls_match_finite_differences():
    from cardioforger.imaging.ct.tensor_controls import CTMaterialControls

    geo = ideal_setup()

    def objective(values):
        result = geo.render_spectral(
            edges_kev=(20, 40, 60, 80, 120),
            material_controls=CTMaterialControls(iodine_mg_ml_by_role={"myocardium": values[0]}),
            hydroxyapatite_mg_ml_by_role={"myocardium": values[1]},
            scanner_controls=CTScannerControls(
                filtration_mm_al=values[2], photons_per_ray=values[3]
            ),
            efficiency=values[4],
        )
        return result.expected_counts[0].mean() + 0.3 * result.expected_counts[-1].mean()

    values = torch.tensor([3.0, 20.0, 6.0, 1e5, 0.8], dtype=torch.float64, requires_grad=True)
    gradient = torch.autograd.grad(objective(values), values)[0]
    for k, step in enumerate((0.01, 0.001, 0.001, 1.0, 0.0001)):
        plus = values.detach().clone()
        minus = plus.clone()
        plus[k] += step
        minus[k] -= step
        finite = (objective(plus) - objective(minus)) / (2 * step)
        torch.testing.assert_close(gradient[k], finite, rtol=1e-3, atol=1e-6)
