"""CT realism: short scan, Parker weights, dual source, spectrum, detector, bolus curves."""

import dataclasses
import json
import math

import numpy as np
import pytest
import torch
from imaging_support import devices

from cardioforger.imaging.ct import (
    gating,
    noise,
    projector,
    reconstruction,
    spectrum,
)
from cardioforger.imaging.ct.acquisition import (
    CTAcquisition,
    DetectorModel,
    hu_to_mu_per_m,
    load_acquisition,
    mu_water_per_m,
)
from cardioforger.imaging.materials import (
    CTContrast,
    CTMaterials,
    default_config_path,
)
from cardioforger.imaging.volume import VoxelGrid


def acquisition(**changes):
    values = {
        "source_to_isocenter_m": 0.5,
        "source_to_detector_m": 1.0,
        "isocenter_m": (0.0, 0.0, 0.0),
        "detector_rows": 16,
        "detector_cols": 48,
        "detector_pitch_m": (0.004, 0.004),
        "projections": 90,
        "rotation_time_s": 0.9,
        "start_time_s": 0.0,
        "kvp": 120,
        "photons_per_ray": 1e5,
        "noise": False,
        "provenance": "synthetic test geometry",
    }
    values.update(changes)
    return CTAcquisition(**values)


def ball(grid, radius, mu, device, centre=(0.0, 0.0, 0.0)):
    axes = [grid.centres_1d(i, device) for i in range(3)]
    x, y, z = torch.meshgrid(*axes, indexing="ij")
    r2 = (x - centre[0]) ** 2 + (y - centre[1]) ** 2 + (z - centre[2]) ** 2
    return (r2 <= radius**2).float() * mu


# ---- acquisition schema ------------------------------------------------------------------


def test_old_acquisition_files_are_valid_and_keep_their_identity():
    path = default_config_path("ct_acquisition_default.json")
    acq, _ = load_acquisition(path)
    assert (acq.scan, acq.sources, acq.spectrum) == ("full", 1, "mono")
    assert acq.detector.ideal
    assert set(acq.to_dict()) == {k for k in json.loads(path.read_text()) if k != "provenance"} | {
        "provenance"
    }
    new = acquisition(scan="short", sources=2, spectrum="poly")
    assert new.identity() != acquisition().identity()
    assert {"scan", "sources", "spectrum"} <= set(new.to_dict())
    again = CTAcquisition.from_dict(new.to_dict())
    assert again == new
    noisy = acquisition(noise=True, detector=DetectorModel(0.5, 3.0))
    assert CTAcquisition.from_dict(noisy.to_dict()) == noisy


def test_new_blocks_are_validated():
    for bad in (
        {"scan": "half"},
        {"sources": 3},
        {"sources": 2, "projections": 91},
        {"source_offset_deg": 90.0},  # needs two sources
        {"sources": 2, "source_offset_deg": 0.0},
        {"spectrum": "dual"},
        {"spectrum_bins": 1},
        {"spectrum_bins": 2.5},
        {"filtration_mm_al": -1.0},
        {"water_correction": 1},
        {"detector": DetectorModel(0.0, 2.0)},  # electronic noise needs noise = true
        {"detector": {"blur_sigma_px": 1.0}},
    ):
        with pytest.raises(ValueError):
            acquisition(**bad)
    with pytest.raises(ValueError):
        DetectorModel(-0.1, 0.0)
    with pytest.raises(ValueError, match="unknown"):
        CTAcquisition.from_dict({**acquisition().to_dict(), "detector": {"blur": 1.0}})


def test_full_scan_angles_and_times_are_unchanged():
    acq = acquisition()
    assert np.array_equal(acq.angles_rad, 2 * np.pi * np.arange(90) / 90)
    assert np.array_equal(acq.times_s, 0.9 * np.arange(90) / 90)
    assert acq.scan_duration_s == pytest.approx(0.9)


def test_short_scan_arc_and_time_are_proportional():
    acq = acquisition(scan="short", projections=100, start_angle_rad=0.3, start_time_s=2.0)
    fan = 2 * math.atan(48 * 0.004 / 2 / 1.0)
    assert acq.arc_rad == pytest.approx(np.pi + fan)
    angles = acq.angles_rad
    assert angles[0] == pytest.approx(0.3)
    assert angles[-1] == pytest.approx(0.3 + acq.arc_rad * 99 / 100)
    assert acq.scan_duration_s == pytest.approx(0.9 * (np.pi + fan) / (2 * np.pi))
    assert acq.times_s[0] == 2.0
    assert acq.times_s[-1] == pytest.approx(2.0 + acq.scan_duration_s * 99 / 100)


def test_dual_source_angles_and_times():
    single = acquisition(scan="short", projections=100)
    dual = acquisition(scan="short", projections=100, sources=2)
    assert dual.source_index.tolist() == [0, 1] * 50
    assert dual.sweep_rad == pytest.approx(single.arc_rad / 2)
    # Same instant for both sources; the second is offset by one sweep (contiguous coverage),
    # so the union of angles is exactly the single-source short scan.
    assert np.array_equal(dual.times_s[0::2], dual.times_s[1::2])
    assert dual.angles_rad[1] - dual.angles_rad[0] == pytest.approx(dual.sweep_rad)
    assert np.sort(dual.angles_rad) == pytest.approx(single.angles_rad)
    assert dual.scan_duration_s == pytest.approx(single.scan_duration_s / 2)
    assert dual.times_s.max() < single.times_s.max()
    offset = acquisition(scan="short", projections=100, sources=2, source_offset_deg=90.0)
    assert offset.angles_rad[1] - offset.angles_rad[0] == pytest.approx(np.pi / 2)


# ---- Parker weighting and short-scan reconstruction ------------------------------------


def test_parker_weights_sum_to_one_over_conjugate_rays():
    delta = 0.2
    rng = np.random.default_rng(1)
    gamma = torch.tensor(rng.uniform(-delta, delta, 4000))
    beta = torch.tensor(rng.uniform(0, np.pi + 2 * delta, 4000))
    conjugate = beta + np.pi + 2 * gamma  # (beta, g) <-> (beta + pi + 2g, -g)
    inside = conjugate <= np.pi + 2 * delta
    w = reconstruction.parker_weight(beta, gamma, delta)
    w2 = reconstruction.parker_weight(conjugate, -gamma, delta)
    assert torch.allclose((w + w2)[inside], torch.ones(int(inside.sum()), dtype=torch.float64))
    assert float(w.min()) >= 0 and float(w.max()) <= 1


def test_parker_weights_of_a_short_scan_are_valid_and_selection_is_checked():
    acq = acquisition(scan="short", projections=100)
    gamma = torch.atan(projector.detector_coordinates(acq, "cpu")[0] / acq.source_to_detector_m)
    weights, factor = reconstruction.parker_weights(
        acq.angles_rad, np.ones(100, dtype=bool), acq, gamma
    )
    assert factor == 1.0 and weights.shape == (100, 48)
    assert float(weights.min()) >= 0 and float(weights.max()) <= 1
    assert weights[0].max() < 0.05 and weights[-1, 24] < 0.3  # the arc ends taper to zero
    # Too short, split in two arcs, and a complete circle are all refused.
    short_only = np.zeros(100, dtype=bool)
    short_only[:60] = True
    with pytest.raises(ValueError, match="not a short scan"):
        reconstruction.parker_weights(acq.angles_rad, short_only, acq, gamma)
    split = np.ones(100, dtype=bool)
    split[40:50] = False
    with pytest.raises(ValueError, match="contiguous"):
        reconstruction.parker_weights(acq.angles_rad, split, acq, gamma)
    full = acquisition()
    with pytest.raises(ValueError, match="whole circle"):
        reconstruction.parker_weights(full.angles_rad, np.ones(90, dtype=bool), full, gamma)
    with pytest.raises(ValueError, match="weights must be"):
        reconstruction.fdk(
            torch.zeros(90, 16, 48),
            full,
            VoxelGrid.from_bounds(((-0.02,) * 3, (0.02,) * 3), 0.01),
            weights="noo",
        )


@pytest.mark.parametrize("device", devices())
def test_short_scan_with_parker_matches_the_full_scan(device):
    grid = VoxelGrid.from_bounds(((-0.05,) * 3, (0.05,) * 3), 0.0025)
    mu = hu_to_mu_per_m(300, 120)
    volume = ball(grid, 0.025, mu, device)
    full = acquisition(detector_cols=64, detector_rows=40, projections=120)
    short = acquisition(detector_cols=64, detector_rows=40, projections=70, scan="short")
    stack_full = torch.stack(
        [projector.project(volume, grid, full, float(a)) for a in full.angles_rad]
    )
    stack_short = torch.stack(
        [projector.project(volume, grid, short, float(a)) for a in short.angles_rad]
    )
    reference = reconstruction.fdk(stack_full, full, grid)
    result = reconstruction.fdk(stack_short, short, grid, weights="parker")
    axes = [grid.centres_1d(i, device) for i in range(3)]
    x, y, z = torch.meshgrid(*axes, indexing="ij")
    core = (x**2 + y**2 + z**2) <= 0.015**2
    outside = (x**2 + y**2 + z**2) >= 0.035**2
    # Stated tolerances: core mean within 3 % of the full-scan result and 6 % of the truth;
    # the voxelwise RMS difference over the core is below 6 % of mu (coarse 2.5 mm grid,
    # about 2.6 degree angular step).
    assert float(result[core].mean()) == pytest.approx(float(reference[core].mean()), rel=0.03)
    assert float(result[core].mean()) == pytest.approx(mu, rel=0.06)
    assert float((result - reference)[core].pow(2).mean().sqrt()) < 0.06 * mu
    assert abs(float(result[outside].mean())) < 0.06 * mu
    # Without Parker weights the same short scan is clearly wrong.
    naive = reconstruction.fdk(stack_short, short, grid)
    assert abs(float(naive[core].mean()) - mu) > 0.1 * mu


@pytest.mark.parametrize("device", devices())
def test_full_scan_is_bit_identical_with_the_weighting_plumbing(device):
    grid = VoxelGrid.from_bounds(((-0.04,) * 3, (0.04,) * 3), 0.004)
    acq = acquisition(projections=40, detector_rows=12, detector_cols=32)
    volume = ball(grid, 0.02, 20.0, device)
    stack = torch.stack([projector.project(volume, grid, acq, float(a)) for a in acq.angles_rad])
    default = reconstruction.fdk(stack, acq, grid)
    assert torch.equal(default, reconstruction.fdk(stack, acq, grid, weights="none"))
    unit = lambda angles, selected, a, gamma: (  # noqa: E731
        torch.ones(len(angles), len(gamma), dtype=torch.float64, device=gamma.device),
        0.5,
    )
    assert torch.equal(default, reconstruction.fdk(stack, acq, grid, weights=unit))
    # The older normalization d_angle / 2 with d_angle = 2 pi / N.
    assert float(acq.angular_step_rad) == 2 * math.pi / acq.projections


@pytest.mark.parametrize("device", devices())
def test_dual_source_matches_single_source_at_the_same_angles(device):
    grid = VoxelGrid.from_bounds(((-0.04,) * 3, (0.04,) * 3), 0.004)
    volume = ball(grid, 0.02, 20.0, device, centre=(0.008, 0.0, 0.0))
    single = acquisition(scan="short", projections=60, detector_rows=12, detector_cols=32)
    dual = dataclasses.replace(single, sources=2)
    stack_single = torch.stack(
        [projector.project(volume, grid, single, float(a)) for a in single.angles_rad]
    )
    stack_dual = torch.stack(
        [projector.project(volume, grid, dual, float(a)) for a in dual.angles_rad]
    )
    order = np.argsort(dual.angles_rad)
    assert torch.allclose(stack_dual[torch.as_tensor(order)], stack_single, atol=1e-9)
    # Reconstructions from the interleaved dual-source stack and the single-source stack agree.
    a = reconstruction.fdk(stack_single, single, grid, weights="parker")
    b = reconstruction.fdk(stack_dual, dual, grid, weights="parker")
    assert float((a - b).abs().max()) < 1e-4 * float(a.abs().max())


# ---- prospective gating ----------------------------------------------------------------


def test_prospective_window_places_the_start_at_the_phase_of_the_containing_beat():
    acq = acquisition(scan="short", rotation_time_s=0.28, start_time_s=20.9)
    peaks = [20.84, 21.64, 22.44]
    window = gating.prospective_window(acq, peaks, 0.75)
    assert window.start_s == pytest.approx(21.44)
    assert window.beat_start_s == 20.84 and window.beat_end_s == 21.64
    assert window.end_s == pytest.approx(21.44 + acq.scan_duration_s)
    assert window.phase_end == pytest.approx((window.end_s - 20.84) / 0.8)
    later = gating.prospective_window(acq, peaks, 0.25, beat_time_s=21.7)
    assert later.start_s == pytest.approx(21.64 + 0.2)
    phase = gating.cardiac_phase([window.start_s + 1e-9], peaks)
    assert phase[0] == pytest.approx(0.75, abs=1e-6)
    with pytest.raises(ValueError, match="next R peak"):
        gating.prospective_window(acq, peaks, 0.95)
    with pytest.raises(ValueError, match="inside any R-R"):
        gating.prospective_window(acq, peaks, 0.5, beat_time_s=30.0)
    with pytest.raises(ValueError):
        gating.prospective_window(acq, [20.84], 0.5)
    with pytest.raises(ValueError):
        gating.prospective_window(acq, peaks, 1.0)
    # Retrospective gating is unchanged.
    assert gating.retrospective_window([21.5], peaks, (0.7, 0.9)).tolist() == [True]


# ---- spectrum and beam hardening -------------------------------------------------------


@pytest.mark.parametrize("kvp", (80, 100, 120, 140))
def test_spectrum_is_normalised_and_ordered_by_voltage(kvp):
    model = spectrum.build_spectrum(kvp, bins=10)
    assert model.weights.sum() == pytest.approx(1.0)
    assert (model.weights > 0).all() and len(model.energies_kev) == 10
    assert model.energies_kev[-1] < kvp
    assert 40 < model.effective_energy_kev < 90
    mean = float((model.weights * model.energies_kev).sum())
    assert (
        mean
        > float(
            (
                spectrum.build_spectrum(80, 10).weights
                * spectrum.build_spectrum(80, 10).energies_kev
            ).sum()
        )
        - 1e-9
    )
    assert spectrum.build_spectrum(kvp, 20).effective_energy_kev == pytest.approx(
        model.effective_energy_kev, rel=0.03
    )
    harder = spectrum.build_spectrum(kvp, 10, filtration_mm_al=12.0)
    assert harder.effective_energy_kev > model.effective_energy_kev


def test_decomposition_reproduces_the_prior_hu_at_the_effective_energy():
    model = spectrum.build_spectrum(120)
    for hu in (-800, -100, 0, 45, 100, 350, 700):
        water, bone = spectrum.split_hu(hu, 120)
        assert water + bone == pytest.approx(hu_to_mu_per_m(hu, 120))
        assert bone >= 0
        # Spectrum-weighted attenuation of the mixture equals the prior (ratios average to 1).
        mixture = water * (model.weights @ model.water_ratio) + bone * (
            model.weights @ model.bone_ratio
        )
        assert mixture == pytest.approx(hu_to_mu_per_m(hu, 120))
    assert spectrum.split_hu(60, 120)[1] == 0 and spectrum.split_hu(700, 120)[1] > 0


def _water_cylinder_stack(grid, acq, model, device, bone=False):
    axes = [grid.centres_1d(i, device) for i in range(3)]
    x, y, _z = torch.meshgrid(*axes, indexing="ij")
    water = ((x**2 + y**2) <= 0.07**2).float() * mu_water_per_m(120)
    bone_mu = torch.zeros_like(water)
    if bone:
        insert = ((x - 0.025) ** 2 + y**2) <= 0.012**2
        water = torch.where(insert, torch.zeros_like(water), water)
        bone_mu = insert.float() * (hu_to_mu_per_m(1000, 120) - spectrum.split_hu(100, 120)[0])
        water = water + insert.float() * spectrum.split_hu(100, 120)[0]
    return water, bone_mu


@pytest.mark.parametrize("device", devices())
def test_polychromatic_water_matches_the_monochromatic_line_integral(device):
    grid = VoxelGrid.from_bounds(((-0.08, -0.08, -0.01), (0.08, 0.08, 0.01)), 0.004)
    acq = acquisition(detector_rows=4, detector_cols=48, spectrum="poly")
    model = spectrum.build_spectrum(120, acq.spectrum_bins)
    water, bone = _water_cylinder_stack(grid, acq, model, device)
    mono = projector.project(water, grid, acq, 0.0)
    poly = spectrum.polychromatic_line_integrals(water, bone, grid, acq, 0.0, model)
    mask = mono > 0.05
    # Uncorrected: hardening lowers the line integral of long water paths a little ...
    assert (poly[mask] <= mono[mask] + 1e-9).all()
    assert float((poly[mask] / mono[mask]).min()) > 0.80
    assert float(poly.max()) < float(mono.max())
    # ... and thin paths are calibrated to the monochromatic value (effective energy).
    thin = (mono > 0.0) & (mono < 0.5)
    if thin.any():
        assert torch.allclose(poly[thin], mono[thin], rtol=0.03)
    # After water linearization the response is monochromatic within 1 %.
    corrected = spectrum.WaterLinearisation(model, 120)(poly)
    assert torch.allclose(corrected[mask], mono[mask], rtol=0.01)


@pytest.mark.parametrize("device", devices())
def test_batched_bin_projection_equals_the_basis_expansion(device):
    grid = VoxelGrid.from_bounds(((-0.05,) * 3, (0.05,) * 3), 0.005)
    acq = acquisition(detector_rows=6, detector_cols=24)
    model = spectrum.build_spectrum(100, 6)
    basis = torch.stack(
        (ball(grid, 0.03, 20.0, device), ball(grid, 0.015, 15.0, device, (0.01, 0, 0)))
    )
    stacked = projector.project(basis, grid, acq, 0.4, ray_budget=1 << 14)  # forces chunking
    assert stacked.shape == (2, 6, 24)
    assert torch.allclose(stacked[0], projector.project(basis[0], grid, acq, 0.4), atol=1e-6)
    per_bin_volumes = torch.stack(
        [
            float(model.water_ratio[e]) * basis[0] + float(model.bone_ratio[e]) * basis[1]
            for e in range(6)
        ]
    )
    direct = projector.project(per_bin_volumes, grid, acq, 0.4, ray_budget=1 << 14)
    expanded = spectrum.line_integrals_per_bin(stacked.double(), model)
    assert torch.allclose(direct, expanded, rtol=1e-5, atol=1e-5)
    assert torch.allclose(
        spectrum.detector_line_integral(direct, model),
        spectrum.polychromatic_line_integrals(basis[0], basis[1], grid, acq, 0.4, model),
        atol=1e-5,
    )


@pytest.mark.parametrize("device", devices())
def test_bone_insert_causes_beam_hardening_and_cupping(device):
    grid = VoxelGrid.from_bounds(((-0.1, -0.1, -0.01), (0.1, 0.1, 0.01)), 0.004)
    acq = acquisition(
        source_to_isocenter_m=0.8,
        source_to_detector_m=1.4,
        detector_rows=4,
        detector_cols=96,
        projections=60,
        spectrum="poly",
        filtration_mm_al=1.0,
        water_correction=False,
    )
    model = spectrum.build_spectrum(120, acq.spectrum_bins)
    mu_ref = mu_water_per_m(120)
    axes = [grid.centres_1d(i, device) for i in range(2)]
    x, y = torch.meshgrid(*axes, indexing="ij")
    k = grid.shape[2] // 2

    def plane(volume):
        return volume[:, :, k]

    results = {}
    for with_bone in (False, True):
        water, bone = _water_cylinder_stack(grid, acq, model, device, bone=with_bone)
        poly = torch.stack(
            [
                spectrum.polychromatic_line_integrals(water, bone, grid, acq, float(a), model)
                for a in acq.angles_rad
            ]
        )
        mono = torch.stack(
            [projector.project(water + bone, grid, acq, float(a)) for a in acq.angles_rad]
        )
        results[with_bone] = (
            plane(reconstruction.fdk(poly, acq, grid)),
            plane(reconstruction.fdk(mono, acq, grid)),
            poly,
            mono,
        )
    centre, rim = (x**2 + y**2) < 0.015**2, ((x**2 + y**2) > 0.05**2) & ((x**2 + y**2) < 0.065**2)
    poly_plain, mono_plain = results[False][:2]
    # Cupping: the uncorrected polychromatic water cylinder is darker in the middle than at the
    # rim; the monochromatic reconstruction is flat to within a percent.
    assert float(poly_plain[rim].mean() - poly_plain[centre].mean()) > 0.01 * mu_ref
    assert abs(float(mono_plain[rim].mean() - mono_plain[centre].mean())) < 0.01 * mu_ref
    # A bone insert reconstructs lower than in the monochromatic reconstruction of the same
    # object (the hardened beam is attenuated less per unit path).
    poly_bone, mono_bone, poly_stack, mono_stack = results[True]
    insert = ((x - 0.025) ** 2 + y**2) < 0.006**2
    assert float(poly_bone[insert].mean()) < float(mono_bone[insert].mean())
    # Through the bone the polychromatic line integral is sub-linear in the monochromatic one.
    column = int(poly_stack.shape[-1] // 2)
    assert float(poly_stack[0, 1, column]) < float(mono_stack[0, 1, column])


def test_water_linearisation_is_monotone_and_extrapolates():
    model = spectrum.build_spectrum(120)
    lin = spectrum.WaterLinearisation(model, 120)
    p = torch.linspace(0, 8, 50, dtype=torch.float64)
    q = lin(p)
    assert (q[1:] > q[:-1]).all() and q[0] == 0
    assert (q >= p - 1e-9).all()  # hardening: monochromatic equivalent is never smaller
    assert float(lin(torch.tensor([60.0], dtype=torch.float64))) > 60.0


def test_mono_pipeline_does_not_import_the_spectrum_in_its_values():
    acq = acquisition()
    assert acq.spectrum == "mono" and "spectrum" not in acq.to_dict()


# ---- detector model --------------------------------------------------------------------


def test_default_detector_is_bit_identical_to_the_previous_noise():
    clean = torch.rand(6, 8, 16, dtype=torch.float64) * 3
    ideal_noise = acquisition(noise=True, photons_per_ray=1e4)
    assert torch.equal(
        noise.apply_detector(clean, ideal_noise, 11),
        noise.add_poisson_noise(clean, 1e4, 11),
    )
    quiet = acquisition(noise=False)
    assert noise.apply_detector(clean, quiet, 11) is clean


def test_detector_blur_and_electronic_noise_act_as_declared():
    flat = torch.full((1, 40, 40), 1.0, dtype=torch.float64)
    base = acquisition(noise=True, photons_per_ray=1e4)
    blurred = dataclasses.replace(base, detector=DetectorModel(blur_sigma_px=1.5))
    electronic = dataclasses.replace(base, detector=DetectorModel(electronic_noise_counts=200.0))
    plain = noise.apply_detector(flat, base, 3)
    soft = noise.apply_detector(flat, blurred, 3)
    elec = noise.apply_detector(flat, electronic, 3)
    inner = (slice(None), slice(8, 32), slice(8, 32))
    assert float(soft[inner].std()) < 0.6 * float(plain[inner].std())  # blur averages noise
    assert float(elec[inner].std()) > 1.5 * float(plain[inner].std())
    assert float(elec.mean()) == pytest.approx(1.0, abs=0.05)
    assert torch.equal(elec, noise.apply_detector(flat, electronic, 3))  # seeded
    assert not torch.equal(elec, noise.apply_detector(flat, electronic, 4))
    # Noiseless blur smooths a sharp edge but conserves the mean away from the borders.
    edge = torch.zeros(1, 1, 64, dtype=torch.float64)
    edge[..., 32:] = 3.0
    sharp_free = dataclasses.replace(base, noise=False, detector=DetectorModel(1.0, 0.0))
    out = noise.apply_detector(edge, sharp_free, 0)
    assert 0 < float(out[0, 0, 31]) < 3 and float(out[0, 0, 5]) == pytest.approx(0.0, abs=1e-6)
    assert float(out[0, 0, 30]) < float(out[0, 0, 33])


# ---- bolus kinetics --------------------------------------------------------------------


def test_linear_bolus_is_the_old_form():
    contrast = CTContrast(350.0, {"LV": 0.1}, 0.2)
    assert contrast.curve == "linear"
    for t in (-1.0, 0.1, 0.15, 0.3, 5.0):
        ramp = min(max((t - 0.1) / 0.2, 0.0), 1.0)
        assert contrast.hu(45.0, "LV", t) == 45.0 + (350.0 - 45.0) * ramp
    assert contrast.hu(45.0, "RV", 0.3) == 45.0
    assert contrast.enhancement_fraction(0.1) == pytest.approx(0.5)
    default = CTMaterials.from_dict(
        json.loads(default_config_path("ct_materials_default.json").read_text())
    )
    assert default.roles["blood"].contrast.curve == "linear"
    assert CTMaterials.from_dict(default.to_dict()).to_dict() == default.to_dict()
    assert "curve" not in default.to_dict()["roles"]["blood"]["contrast"]


def test_gamma_variate_bolus_curve():
    contrast = CTContrast(
        400.0, {"LV": 0.5, "aorta": 1.0}, None, "x", "gamma_variate", peak_time_s=2.0, washout_s=3.0
    )
    assert contrast.hu(40.0, "LV", 0.4) == 40.0  # before arrival
    assert contrast.hu(40.0, "LV", 0.5) == 40.0
    assert contrast.hu(40.0, "LV", 2.5) == pytest.approx(400.0)  # peak at arrival + tp
    assert contrast.hu(40.0, "aorta", 3.0) == pytest.approx(400.0)  # per-compartment arrival
    times = np.linspace(0.5, 30, 600)
    values = np.array([contrast.hu(40.0, "LV", t) for t in times])
    assert values.max() == pytest.approx(400.0, abs=0.5) and np.argmax(values) == pytest.approx(
        (2.5 - 0.5) / (times[1] - times[0]), abs=1.5
    )
    assert values[-1] < 40.0 + 0.01 * 360.0  # washes out towards the base
    # Peak time and washout are the stated gamma-variate parameters: tau^a exp(-tau / beta).
    a, beta = 2.0 / 3.0, 3.0
    tau = 5.0
    expected = (tau / 2.0) ** a * math.exp(a * (1 - tau / 2.0))
    assert contrast.enhancement_fraction(tau) == pytest.approx(expected)
    assert math.isclose(a * beta, 2.0)
    assert contrast.hu(40.0, "RV", 3.0) == 40.0
    again = CTMaterials.from_dict(
        {
            "schema": 1,
            "modality": "ct",
            "kvp": 120,
            "roles": {
                "blood": {
                    "hu": 40,
                    "provenance": "test",
                    "contrast": {
                        "peak_hu": 400,
                        "chamber_delays_s": {"LV": 0.5},
                        "curve": "gamma_variate",
                        "peak_time_s": 2.0,
                        "washout_s": 3.0,
                    },
                }
            },
        }
    )
    assert CTMaterials.from_dict(again.to_dict()).to_dict() == again.to_dict()
    for bad in (
        {"curve": "gamma_variate", "peak_time_s": 2.0},  # washout missing
        {"curve": "gamma_variate", "peak_time_s": 2.0, "washout_s": 3.0, "rise_s": 0.2},
        {"curve": "gamma_variate", "peak_time_s": -2.0, "washout_s": 3.0},
        {"curve": "linear", "rise_s": 0.2, "peak_time_s": 2.0},
        {"curve": "triangular", "rise_s": 0.2},
        {"rise_s": None},
    ):
        with pytest.raises(ValueError):
            CTContrast(peak_hu=300.0, chamber_delays_s={"LV": 0.0}, **bad)


def test_shipped_ct_configs_load():
    for name in ("ct_acquisition_short_scan.json",):
        acq, _ = load_acquisition(default_config_path(name))
        assert acq.scan == "short" and acq.spectrum == "poly" and not acq.detector.ideal
        assert acq.scan_duration_s < 0.2 * 1.0
    gamma = CTMaterials.from_dict(
        json.loads(default_config_path("ct_materials_gamma_variate.json").read_text())
    )
    assert gamma.roles["blood"].contrast.curve == "gamma_variate"


@pytest.mark.parametrize("device", devices())
def test_renderer_runs_a_polychromatic_dual_source_short_scan_and_records_it(device):
    from imaging_support import cube_mesh, make_frame, make_parts

    from cardioforger.imaging.materials import MaterialSet, RoleAssignment
    from cardioforger.imaging.renderers import CTRenderer

    points, cells, _ = cube_mesh(2, 0.02, origin=(-0.01, -0.01, -0.01))
    parts, positions = make_parts(points, cells, np.full(len(cells), 30), device=device)
    roles = RoleAssignment.from_dict(
        json.loads(default_config_path("roles_karlsruhe_default.json").read_text())
    )
    ct = CTMaterials.from_dict(
        json.loads(default_config_path("ct_materials_gamma_variate.json").read_text())
    )
    parts = type(parts)(**{**parts.__dict__, "wall_band_m": roles.wall_bands_m()})
    acq = acquisition(
        detector_rows=6,
        detector_cols=24,
        detector_pitch_m=(0.006, 0.006),
        projections=20,
        sources=2,
        scan="short",
        rotation_time_s=0.2,
        spectrum="poly",
        spectrum_bins=6,
        noise=True,
        detector=DetectorModel(0.5, 2.0),
    )
    frames = [make_frame(positions, 0.01 * k, tag=f"{k:x}") for k in range(22)]
    renderer = CTRenderer(0.004, ((-0.03,) * 3, (0.03,) * 3), seed=1, weights="parker")
    prepared = renderer.prepare(parts, MaterialSet(roles, ct), acq, device)
    result = renderer.render(prepared, frames)
    meta = result.metadata()
    assert meta["scan"]["scan"] == "short" and meta["scan"]["sources"] == 2
    assert meta["spectrum"]["mode"] == "poly" and meta["spectrum"]["bins"] == 6
    assert meta["detector"] == {"blur_sigma_px": 0.5, "electronic_noise_counts": 2.0}
    assert "parker" in meta["reconstruction"]
    assert result.selected.all() and float(result.line_integrals.max()) > 0
    assert torch.isfinite(result.reconstruction_hu).all()
    # Two sources at the same instant use the same frame.
    assert result.frame_index[0::2].tolist() == result.frame_index[1::2].tolist()
    with pytest.raises(ValueError, match="whole circle"):
        full = dataclasses.replace(acq, scan="full", sources=1)
        CTRenderer(0.004, ((-0.03,) * 3, (0.03,) * 3), seed=1, weights="parker").render(
            CTRenderer(0.004, ((-0.03,) * 3, (0.03,) * 3), seed=1).prepare(
                parts, MaterialSet(roles, ct), full, device
            ),
            frames,
        )
