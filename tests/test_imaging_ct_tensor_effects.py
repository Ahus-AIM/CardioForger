"""Independent parity and physical derivative controls for tensor CT effects."""

import dataclasses

import pytest
import torch
from test_imaging_ct_realism import acquisition

from cardioforger.imaging.ct import effects, noise, spectrum, tensor_effects
from cardioforger.imaging.ct.acquisition import DetectorModel
from cardioforger.imaging.ct.tensor_controls import CTScannerControls


def _acquisition(**changes):
    return acquisition(
        spectrum="poly",
        detector_rows=4,
        detector_cols=5,
        detector_pitch_m=(0.01, 0.012),
        **changes,
    )


def _leaf(value):
    return torch.tensor(value, dtype=torch.float64, requires_grad=True)


def _finite_difference(function, value, step=1e-4, *, rtol=2e-4, atol=2e-6):
    leaf = _leaf(value)
    analytic = torch.autograd.grad(function(leaf), leaf)[0]
    with torch.no_grad():
        expected = (function(leaf + step) - function(leaf - step)) / (2 * step)
    torch.testing.assert_close(analytic, expected, rtol=rtol, atol=atol)
    assert analytic.isfinite()
    return analytic


@pytest.mark.parametrize("spatial", [False, True])
@pytest.mark.parametrize("iodine", [False, True])
def test_tensor_spectrum_and_batched_projection_match_frozen_reference(spatial, iodine):
    acq = _acquisition(
        fluence_profile=effects.FluenceProfile(4, 1) if spatial else effects.FluenceProfile()
    )
    model = tensor_effects.build_spectrum(acq, iodine=iodine, device="cpu")
    reference = spectrum.build_spectrum(
        acq.kvp, acq.spectrum_bins, acq.filtration_mm_al, iodine=iodine
    )
    torch.testing.assert_close(
        model.weights, torch.tensor(reference.weights), rtol=2e-14, atol=1e-15
    )
    torch.testing.assert_close(
        model.water_ratio, torch.tensor(reference.water_ratio), rtol=2e-14, atol=1e-15
    )
    generator = torch.Generator().manual_seed(7)
    basis = torch.rand(3 if iodine else 2, 2, 3, 4, 5, dtype=torch.float64, generator=generator)
    result, air = tensor_effects.spectral_projection(basis, model, acq)
    profile = effects.spectral_profile(acq, reference, "cpu")
    weights = torch.tensor(reference.weights)[:, None, None] * profile
    transmission = weights.sum(0)
    weights = weights / transmission
    for first in range(2):
        for second in range(3):
            per_bin = spectrum.line_integrals_per_bin(basis[:, first, second], reference)
            expected = -torch.logsumexp(torch.log(weights) - per_bin, dim=0)
            torch.testing.assert_close(result[first, second], expected, rtol=2e-14, atol=1e-14)
    torch.testing.assert_close(air, acq.photons_per_ray * transmission, rtol=2e-14, atol=1e-10)


def test_tensor_scatter_batches_and_declared_zero_strength_has_derivative():
    acq = _acquisition(scatter=effects.ScatterModel(0.1, 0.013, 0.1))
    p = torch.linspace(0.1, 3, 40, dtype=torch.float64).reshape(2, 4, 5)
    primary = 1e5 * torch.exp(-p)
    result = tensor_effects.scatter_counts(primary, 1e5, p, acq)
    expected = torch.stack(
        [effects.scatter_counts(item, 1e5, pi, acq) for item, pi in zip(primary, p, strict=True)]
    )
    torch.testing.assert_close(result, expected, rtol=1e-13, atol=1e-10)
    zero = _leaf(0)
    off = tensor_effects.scatter_counts(
        primary, 1e5, p, acq, CTScannerControls(scatter_strength=zero)
    )
    torch.testing.assert_close(off, primary, rtol=0, atol=0)
    derivative = torch.autograd.grad(off.sum(), zero)[0]
    assert derivative > 0
    torch.testing.assert_close(derivative, ((result - primary) / 0.1).sum(), rtol=1e-13, atol=1e-8)


@pytest.mark.parametrize(
    "name,value",
    [
        ("scatter_strength", 0.12),
        ("scatter_sigma_m", 0.013),
        ("scatter_thickness_scale_m", 0.11),
    ],
)
def test_scatter_parameter_derivatives(name, value):
    acq = _acquisition(scatter=effects.ScatterModel(0.1, 0.013, 0.1))
    p = torch.linspace(0.1, 3, 40, dtype=torch.float64).reshape(2, 4, 5)
    weight = torch.linspace(0.2, 1, 40, dtype=torch.float64).reshape_as(p)

    def function(control):
        result = tensor_effects.scatter_counts(
            1e5 * torch.exp(-p), 1e5, p, acq, CTScannerControls(**{name: control})
        )
        return (weight * result).mean()

    _finite_difference(function, value, step=1e-6, rtol=3e-6, atol=2e-5)


def test_detector_expectation_and_exact_sampled_observation_match_reference():
    acq = _acquisition(noise=True, detector=DetectorModel(0.41, 2))
    expected = torch.linspace(100, 1000, 40, dtype=torch.float64).reshape(2, 4, 5)
    air = torch.linspace(1500, 1700, 20, dtype=torch.float64).reshape(4, 5)
    p = -torch.log(expected / air)
    observed = tensor_effects.apply_detector(expected, air, acq, seed=19, observation=True)
    reference = noise.apply_detector(p, acq, 19, expected_counts=expected, air_reference=air)
    torch.testing.assert_close(observed, reference, rtol=0, atol=0)
    quiet = dataclasses.replace(acq, noise=False, detector=DetectorModel(0.41, 0))
    reference = noise.apply_detector(p, quiet, 19, expected_counts=expected, air_reference=air)
    result = tensor_effects.apply_detector(expected, air, acq, seed=19)
    torch.testing.assert_close(result, reference, rtol=1e-14, atol=1e-14)
    with pytest.raises(ValueError, match="pathwise"):
        tensor_effects.apply_detector(expected.requires_grad_(), air, acq, observation=True)


def test_detector_blur_derivative_zero_width_limit_and_electronic_expectation():
    acq = _acquisition(detector=DetectorModel(0.41))
    counts = torch.linspace(50, 1000, 40, dtype=torch.float64).reshape(2, 4, 5)
    weight = torch.linspace(0.1, 1, 40, dtype=torch.float64).reshape_as(counts)

    def function(sigma):
        return (
            tensor_effects.apply_detector(counts, 1000, acq, CTScannerControls(blur_sigma_px=sigma))
            * weight
        ).sum()

    _finite_difference(function, 0.41, step=1e-5, rtol=1e-6)
    zero = _leaf(0)
    result = function(zero)
    assert torch.autograd.grad(result, zero)[0].isfinite()
    electron = _leaf(2)
    expected = tensor_effects.apply_detector(
        counts, 1000, acq, CTScannerControls(electronic_noise_counts=electron)
    )
    assert torch.autograd.grad(expected.sum(), electron)[0] == 0


def test_explicit_legacy_detector_floor_preserves_fractional_photon_policy():
    acq = _acquisition(photons_per_ray=0.25, detector=DetectorModel(0.4))
    p = torch.linspace(0.1, 2, 40, dtype=torch.float64).reshape(2, 4, 5)
    expected = acq.photons_per_ray * torch.exp(-p.float())
    # Original non-count-domain detector clamps to one even without noise.
    reference = noise.apply_detector(p, acq, 3)
    legacy = tensor_effects.apply_detector(expected, acq.photons_per_ray, acq, floor_counts=1)
    torch.testing.assert_close(legacy.double(), reference, rtol=0, atol=0)
    # Explicit count-domain deterministic data preserve fractional photons.
    fractional = tensor_effects.apply_detector(expected, acq.photons_per_ray, acq)
    assert (fractional > 0).all()
    assert (legacy < 0).all()
    for invalid in (0, -1, float("nan"), float("inf"), torch.tensor(1.0)):
        with pytest.raises(ValueError, match="count floor"):
            tensor_effects.apply_detector(expected, acq.photons_per_ray, acq, floor_counts=invalid)


@pytest.mark.parametrize("spatial", [False, True])
def test_water_inverse_forward_matches_reference(spatial):
    acq = _acquisition(
        fluence_profile=effects.FluenceProfile(4, 1) if spatial else effects.FluenceProfile()
    )
    model = tensor_effects.build_spectrum(acq, device="cpu")
    values = torch.linspace(0, 23, 40, dtype=torch.float64).reshape(2, 4, 5)
    reference = (
        spectrum.SpatialWaterLinearisation(model.reference, model.profile_weights)
        if spatial
        else spectrum.WaterLinearisation(model.reference, acq.kvp)
    )
    result = tensor_effects.water_linearise(values, model, acq)
    torch.testing.assert_close(result, reference(values), rtol=2e-13, atol=1e-11)


@pytest.mark.parametrize(
    "name,value",
    [
        ("filtration_mm_al", 5.5),
        ("bowtie_mm_al", 3.8),
        ("heel_mm_al", 0.9),
    ],
)
def test_spectral_and_implicit_water_control_derivatives(name, value):
    acq = _acquisition(fluence_profile=effects.FluenceProfile(4, 1))
    basis = torch.stack(
        [
            torch.linspace(0.1, 4, 40, dtype=torch.float64).reshape(2, 4, 5),
            torch.linspace(0.01, 0.8, 40, dtype=torch.float64).reshape(2, 4, 5),
            torch.linspace(0.005, 0.2, 40, dtype=torch.float64).reshape(2, 4, 5),
        ]
    )

    def function(control):
        controls = CTScannerControls(**{name: control})
        model = tensor_effects.build_spectrum(acq, controls, iodine=True, device="cpu")
        projected, air = tensor_effects.spectral_projection(basis, model, acq, controls)
        corrected = tensor_effects.water_linearise(projected, model, acq, controls)
        return corrected.square().mean() + air.mean() / 1e5

    _finite_difference(function, value, step=0.003, rtol=3e-4, atol=1e-5)


def test_spatial_inverse_input_derivative_is_implicit_slope():
    acq = _acquisition(fluence_profile=effects.FluenceProfile(4, 1))
    model = tensor_effects.build_spectrum(acq, device="cpu")
    values = torch.linspace(0.1, 8, 40, dtype=torch.float64).reshape(2, 4, 5).requires_grad_()
    result = tensor_effects.water_linearise(values, model, acq)
    derivative = torch.autograd.grad(result.sum(), values)[0]
    probability = torch.softmax(
        torch.log(model.profile_weights)[None]
        - result[:, None] * model.water_ratio[None, :, None, None],
        dim=1,
    )
    expected = 1 / (probability * model.water_ratio[None, :, None, None]).sum(1)
    torch.testing.assert_close(derivative, expected, rtol=1e-13, atol=1e-13)


def test_declared_zero_fluence_retains_its_derivative():
    acq = _acquisition()
    zero = _leaf(0)
    controls = CTScannerControls(bowtie_mm_al=zero)
    model = tensor_effects.build_spectrum(acq, controls, device="cpu")
    assert model.spatial
    assert torch.autograd.grad(model.air_transmission.sum(), zero)[0] < 0


@pytest.mark.parametrize("spatial", [False, True])
def test_water_inverse_keeps_finite_gradient_when_spectral_weights_underflow(spatial):
    acq = _acquisition(
        fluence_profile=effects.FluenceProfile(4, 1) if spatial else effects.FluenceProfile()
    )
    filtration = _leaf(10000)
    controls = CTScannerControls(filtration_mm_al=filtration)
    model = tensor_effects.build_spectrum(acq, controls, device="cpu")
    assert (model.profile_weights == 0).any()
    target = torch.full((1, 4, 5), 2.0, dtype=torch.float64)
    corrected = tensor_effects.water_linearise(target, model, acq)
    derivative = torch.autograd.grad(corrected.sum(), filtration)[0]
    assert corrected.isfinite().all() and derivative.isfinite()


def test_controls_reject_non_scalar_nonfinite_and_unphysical_values():
    acq = _acquisition()
    for value in (torch.ones(2), torch.tensor(float("nan")), torch.tensor(-1)):
        with pytest.raises(ValueError):
            tensor_effects.build_spectrum(
                acq, CTScannerControls(filtration_mm_al=value), device="cpu"
            )


def test_electronic_variance_has_scale_derivative():
    acq = _acquisition(noise=True, detector=DetectorModel(0.4, 3))
    sigma = _leaf(3)
    variance = tensor_effects.electronic_variance(
        acq, CTScannerControls(electronic_noise_counts=sigma), device="cpu"
    )
    assert variance == 9
    assert torch.autograd.grad(variance, sigma)[0] == 6


@pytest.mark.skipif(
    not torch.cuda.is_available(), reason="CUDA tensor-physics qualification requires a CUDA device"
)
def test_cuda_full_effect_chain_and_implicit_control_gradient():
    from cardioforger.imaging.ct.tensor_controls import control_scope

    acq = _acquisition(
        fluence_profile=effects.FluenceProfile(4, 1),
        scatter=effects.ScatterModel(0.1, 0.013, 0.1),
        noise=True,
        detector=DetectorModel(0.41, 2),
    )
    basis_cpu = torch.linspace(0.02, 0.8, 120, dtype=torch.float64).reshape(3, 2, 4, 5)

    def evaluate(basis, control):
        with control_scope():
            controls = CTScannerControls(filtration_mm_al=control)
            model = tensor_effects.build_spectrum(acq, controls, iodine=True, device=basis.device)
            p, air = tensor_effects.spectral_projection(basis, model, acq, controls)
            counts = tensor_effects.scatter_counts(air * torch.exp(-p), air, p, acq, controls)
            measured = tensor_effects.apply_detector(counts, air, acq, controls)
            corrected = tensor_effects.water_linearise(measured, model, acq, controls)
            observed = None
            if not control.requires_grad:
                observed = tensor_effects.apply_detector(
                    counts, air, acq, controls, seed=19, observation=True
                )
            return corrected, observed

    cpu = evaluate(basis_cpu, torch.tensor(5.5, dtype=torch.float64))
    cuda = evaluate(basis_cpu.cuda(), torch.tensor(5.5, dtype=torch.float64, device="cuda:0"))
    torch.testing.assert_close(cuda[0].cpu(), cpu[0], rtol=1e-10, atol=1e-10)
    assert cuda[1].is_cuda and cuda[1].isfinite().all()
    parameter = torch.tensor(5.5, dtype=torch.float64, device="cuda:0", requires_grad=True)
    loss = evaluate(basis_cpu.cuda(), parameter)[0].square().mean()
    derivative = torch.autograd.grad(loss, parameter)[0]
    with torch.no_grad():
        plus = evaluate(basis_cpu.cuda(), parameter + 0.003)[0].square().mean()
        minus = evaluate(basis_cpu.cuda(), parameter - 0.003)[0].square().mean()
    torch.testing.assert_close(derivative, (plus - minus) / 0.006, rtol=5e-4, atol=2e-5)


@pytest.mark.parametrize(
    "device",
    [
        "cpu",
        pytest.param(
            "cuda:0",
            marks=pytest.mark.skipif(
                not torch.cuda.is_available(), reason="Conditional CT detector requires CUDA"
            ),
        ),
    ],
)
def test_conditional_detector_keeps_draw_law_and_rejects_upstream_gradients(device):
    acq = _acquisition(noise=True, detector=DetectorModel(0.41, 2))
    counts = torch.linspace(100, 1000, 40, dtype=torch.float64, device=device).reshape(2, 4, 5)
    sigma = torch.tensor(0.0, device=device, dtype=torch.float64, requires_grad=True)
    controls = CTScannerControls(electronic_noise_counts=sigma)
    actual = tensor_effects.apply_detector(
        counts, 2000, acq, controls, observation=True, conditional=True, seed=19
    )
    reference = noise.apply_detector(
        -torch.log(counts / 2000),
        dataclasses.replace(acq, detector=DetectorModel(0.41, 0)),
        19,
        expected_counts=counts,
        air_reference=torch.full((4, 5), 2000.0, device=device),
    )
    torch.testing.assert_close(actual, reference, rtol=1e-6, atol=1e-6)
    assert torch.autograd.grad(actual.sum(), sigma)[0] != 0
    for expected, air, control in (
        (counts.detach().requires_grad_(), 2000, controls),
        (counts, torch.tensor(2000.0, device=device, requires_grad=True), controls),
        (counts, 2000, CTScannerControls(photons_per_ray=_leaf(1e5))),
    ):
        with pytest.raises(ValueError, match="pathwise"):
            tensor_effects.apply_detector(
                expected, air, acq, control, observation=True, conditional=True
            )
    with pytest.raises(ValueError, match="require sampled"):
        tensor_effects.apply_detector(counts, 2000, acq, conditional=True)
