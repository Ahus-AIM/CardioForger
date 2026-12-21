"""Independent controls for optional CT spectral/count/exposure mechanisms."""

import dataclasses

import numpy as np
import pytest
import torch
from imaging_support import devices
from test_imaging_ct_realism import acquisition

from cardioforger.imaging.ct import effects, noise, spectrum
from cardioforger.imaging.ct.acquisition import CTAcquisition
from cardioforger.imaging.materials import CTMaterials, CTRole


def test_nist_iodine_edge_and_concentration_units():
    edge = spectrum.IODINE_K_EDGE_KEV
    assert spectrum.mass_attenuation_cm2_g("iodine", edge) == pytest.approx(35.82)
    assert spectrum.mass_attenuation_cm2_g("iodine", edge - 1e-7) == pytest.approx(6.553)
    assert spectrum.mass_attenuation_cm2_g("iodine", 60) == pytest.approx(7.579)
    model = spectrum.build_spectrum(120, 10, iodine=True)
    # Extra quadrature boundary prevents interpolation/integration across the jump.
    assert len(model.weights) == 11
    assert any(model.energies_kev < edge) and any(model.energies_kev > edge)
    basis = torch.zeros(3, 1, 1, dtype=torch.float64)
    basis[2] = 4 * 0.02  # 4 mg I/ml along 2 cm, zero carrier
    result = spectrum.line_integrals_per_bin(basis, model)
    expected = 0.1 * spectrum.mass_attenuation_cm2_g("iodine", model.energies_kev) * 0.08
    np.testing.assert_allclose(result[:, 0, 0].numpy(), expected)
    assert spectrum.split_hu(1000, 120)[1] > 0  # older HU excess still bone, never iodine


def test_explicit_material_and_optional_acquisition_roundtrip():
    material = CTMaterials(
        120, {"blood": CTRole(45, "declared carrier and iodine prior", iodine_mg_ml=4)}
    )
    assert CTMaterials.from_dict(material.to_dict()).to_dict() == material.to_dict()
    assert (
        "iodine_mg_ml"
        not in CTMaterials(120, {"blood": CTRole(45, "test")}).to_dict()["roles"]["blood"]
    )
    acq = acquisition(
        spectrum="poly",
        scatter=effects.ScatterModel(0.1),
        fluence_profile=effects.FluenceProfile(4, 1),
        exposure=effects.ExposureModel(0.002, 3),
    )
    assert CTAcquisition.from_dict(acq.to_dict()) == acq
    for key in ("scatter", "fluence_profile", "exposure"):
        with pytest.raises(ValueError, match="unknown"):
            CTAcquisition.from_dict({**acquisition().to_dict(), key: {"unknown": 1}})
    for kwargs in (
        {"duration_s": 0.001},
        {"duration_s": 0, "samples": 3},
        {"duration_s": 0.001, "samples": 17},
    ):
        with pytest.raises(ValueError):
            effects.ExposureModel(**kwargs)
    with pytest.raises(ValueError):
        effects.ScatterModel(-1)
    with pytest.raises(ValueError):
        effects.FluenceProfile(float("nan"))


@pytest.mark.parametrize("device", devices())
def test_count_scatter_nonnegative_zero_and_broadening(device):
    acq = acquisition(
        detector_rows=41, detector_cols=41, scatter=effects.ScatterModel(0.2, 0.008, 0.05)
    )
    p = torch.zeros(41, 41, device=device, dtype=torch.float64)
    air = 1e5
    primary = air * torch.exp(-p)
    assert torch.equal(effects.scatter_counts(primary, air, p, acq), primary)
    p[20, 20] = 2
    primary = air * torch.exp(-p)
    off = effects.scatter_counts(
        primary, air, p, dataclasses.replace(acq, scatter=effects.ScatterModel())
    )
    assert off is primary
    added = effects.scatter_counts(primary, air, p, acq) - primary
    assert (added >= 0).all() and added[20, 22] > 0
    assert float(added.sum()) <= 0.2 * air * (1 - np.exp(-2)) * np.exp(-1) * (1 + 1e-10)
    high = (
        effects.scatter_counts(
            primary,
            air,
            p,
            dataclasses.replace(acq, scatter=effects.ScatterModel(0.4, 0.008, 0.05)),
        )
        - primary
    )
    assert torch.allclose(high, 2 * added, atol=1e-10)


@pytest.mark.parametrize("device", devices())
def test_profile_energy_dependence_air_normalization_and_noise_seed(device):
    acq = acquisition(
        spectrum="poly",
        detector_rows=9,
        detector_cols=9,
        fluence_profile=effects.FluenceProfile(8, 2),
    )
    model = spectrum.build_spectrum(120)
    profile = effects.spectral_profile(acq, model, device)
    assert profile.shape == (10, 9, 9)
    assert (profile > 0).all() and (profile <= 1).all()
    assert profile[0, 4, 0] < profile[-1, 4, 0]  # low energies attenuate more
    assert profile[:, 4, 0].mean() < profile[:, 4, 4].mean()
    assert profile[:, -1, 4].mean() < profile[:, 0, 4].mean()
    weights = torch.as_tensor(model.weights, device=device)[:, None, None]
    air = acq.photons_per_ray * (weights * profile).sum(0)
    zero = torch.zeros(1, 9, 9, device=device, dtype=torch.float64)
    measured = noise.apply_detector(zero, acq, 5, expected_counts=air[None], air_reference=air)
    assert torch.equal(measured, zero)
    noisy = dataclasses.replace(acq, noise=True)
    a = noise.apply_detector(zero, noisy, 5, expected_counts=air[None], air_reference=air)
    b = noise.apply_detector(zero, noisy, 5, expected_counts=air[None], air_reference=air)
    assert torch.equal(a, b)


def test_exposure_actual_clocks_and_no_extrapolation():
    acq = acquisition(
        start_time_s=0.01,
        rotation_time_s=0.02,
        projections=2,
        exposure=effects.ExposureModel(0.006, 3),
    )
    times, angles, indices = effects.exposure_frames(acq, np.arange(31) * 0.001, 0.001)
    np.testing.assert_allclose(times, [[0.008, 0.010, 0.012], [0.018, 0.020, 0.022]])
    np.testing.assert_array_equal(indices, [[8, 10, 12], [18, 20, 22]])
    np.testing.assert_allclose(angles[:, 1], acq.angles_rad)
    with pytest.raises(ValueError, match="outside"):
        effects.exposure_frames(
            dataclasses.replace(acq, start_time_s=0), np.arange(31) * 0.001, 0.001
        )
    # Temporal integration is counts before log, not a mean of line integrals.
    p = torch.tensor([0.0, 2.0], dtype=torch.float64)
    assert float(-torch.log(torch.exp(-p).mean())) == pytest.approx(0.5662191695)


@pytest.mark.parametrize("device", devices())
def test_renderer_effects_and_exposure_saved_motion(device):
    import json

    from imaging_support import cube_mesh, make_frame, make_parts

    from cardioforger.imaging.materials import (
        MaterialSet,
        RoleAssignment,
        default_config_path,
    )
    from cardioforger.imaging.renderers import CTRenderer

    points, cells, _ = cube_mesh(2, 0.02, origin=(-0.01, -0.01, -0.01))
    parts, positions = make_parts(points, cells, np.full(len(cells), 30), device=device)
    roles = RoleAssignment.from_dict(
        json.loads(default_config_path("roles_karlsruhe_default.json").read_text())
    )
    parts = dataclasses.replace(parts, wall_band_m=roles.wall_bands_m())
    ct = CTMaterials.from_dict(
        json.loads(default_config_path("ct_materials_default.json").read_text())
    )
    ct = dataclasses.replace(
        ct, roles={**ct.roles, "myocardium": CTRole(45, "test additive iodine", iodine_mg_ml=3)}
    )
    acq = acquisition(
        start_time_s=0.01,
        rotation_time_s=0.02,
        projections=8,
        detector_rows=6,
        detector_cols=16,
        spectrum="poly",
        water_correction=True,
        scatter=effects.ScatterModel(0.1, 0.004),
        fluence_profile=effects.FluenceProfile(4, 1),
        exposure=effects.ExposureModel(0.002, 3),
    )
    frames = [make_frame(positions + np.array([0.1 * t, 0, 0]), t) for t in np.arange(41) * 0.001]
    renderer = CTRenderer(0.004, ((-0.03,) * 3, (0.03,) * 3), seed=5)
    result = renderer.render(renderer.prepare(parts, MaterialSet(roles, ct), acq, device), frames)
    assert torch.isfinite(result.reconstruction_hu).all()
    meta = result.metadata()["ct_effects"]
    assert meta["iodine_mg_ml_by_role"] == {"myocardium": 3}
    assert np.shape(meta["sample_frame_indices"]) == (8, 3)
    assert not meta["calibrated"]


@pytest.mark.parametrize("device", devices())
def test_spatial_water_inverse_uses_each_rays_spectrum(device):
    acq = acquisition(
        spectrum="poly",
        detector_rows=5,
        detector_cols=7,
        fluence_profile=effects.FluenceProfile(20, 4),
    )
    model = spectrum.build_spectrum(120)
    profile = effects.spectral_profile(acq, model, device)
    weights = torch.as_tensor(model.weights, device=device)[:, None, None] * profile
    weights /= weights.sum(0)[None]
    rw = torch.as_tensor(model.water_ratio, device=device)[:, None, None]
    truth = torch.linspace(0, 8, 4, device=device, dtype=torch.float64)[:, None, None].expand(
        4, 5, 7
    )
    p = -torch.logsumexp(torch.log(weights)[None] - truth[:, None] * rw[None], dim=1)
    corrected = spectrum.SpatialWaterLinearisation(model, weights)(p)
    assert torch.allclose(corrected, truth, rtol=0, atol=1e-7)


def test_iodine_cannot_double_count_legacy_enhancement_or_use_mono():
    import json

    from cardioforger.imaging.ct.acquisition import load_acquisition
    from cardioforger.imaging.materials import CTContrast, default_config_path

    with pytest.raises(ValueError, match="combined"):
        CTRole(45, "test", CTContrast(350, {"LV": 0}, 0.1), iodine_mg_ml=4)
    with pytest.raises(ValueError, match="nonnegative"):
        CTRole(45, "test", iodine_mg_ml=-1)
    acq, _ = load_acquisition(default_config_path("ct_acquisition_effects.json"))
    material = CTMaterials.from_dict(
        json.loads(default_config_path("ct_materials_iodine.json").read_text())
    )
    assert acq.exposure.samples == 4 and material.roles["blood"].iodine_mg_ml == 4


@pytest.mark.parametrize("device", devices())
def test_finite_exposure_counts_match_independent_saved_volume_projections(device):
    import json

    from imaging_support import cube_mesh, make_frame, make_parts

    from cardioforger.imaging.ct import projector
    from cardioforger.imaging.materials import (
        MaterialSet,
        RoleAssignment,
        default_config_path,
    )
    from cardioforger.imaging.renderers import CTRenderer

    points, cells, _ = cube_mesh(1, 0.012, origin=(-0.006, -0.006, -0.006))
    roles = RoleAssignment.from_dict(
        json.loads(default_config_path("roles_karlsruhe_default.json").read_text())
    )
    parts, positions = make_parts(
        points, cells, np.full(len(cells), 30), wall_band_m=roles.wall_bands_m(), device=device
    )
    materials = CTMaterials.from_dict(
        json.loads(default_config_path("ct_materials_default.json").read_text())
    )
    acq = acquisition(
        start_time_s=0.01,
        rotation_time_s=0.1,
        projections=1,
        detector_rows=3,
        detector_cols=7,
        exposure=effects.ExposureModel(0.006, 3),
    )
    frame_times = [0.007, 0.008, 0.010, 0.012, 0.013]
    frames = [
        make_frame(positions + np.array([0, shift, 0]), t)
        for shift, t in zip([-0.008, -0.008, 0, 0.008, 0.008], frame_times, strict=True)
    ]
    renderer = CTRenderer(0.003, ((-0.03,) * 3, (0.03,) * 3), seed=3, max_gap_s=0.001)
    prepared = renderer.prepare(parts, MaterialSet(roles, materials), acq, device)
    job = renderer.start(prepared, frames)
    expected = []
    for f, slots in job.groups:
        raster = job.raster(prepared.cache, f)
        # Exact role/default property values instead of matching by display output.
        from cardioforger.imaging import parts as mesh_parts

        table = {
            mesh_parts.part_ids()[name]: 19.28 * (1 + hu / 1000)
            for name, hu in materials.hu_by_part(roles, frames[f].time_s).items()
        }
        volume = raster.property_volume(
            table, 19.28 * (1 + materials.roles[renderer.background_role].hu / 1000)
        )
        angle = acq.angles_rad[0] + 2 * np.pi * (frames[f].time_s - 0.01) / acq.rotation_time_s
        p = projector.project(volume, prepared.grid, acq, float(angle))
        expected.append(torch.exp(-p) * acq.photons_per_ray)
        job.frame_work(raster, f, slots, prepared.cache)
    assert len(expected) == 3
    assert torch.allclose(job.expected_counts[0], torch.stack(expected).mean(0), atol=1e-8)
    assert not torch.allclose(expected[0], expected[-1])


@pytest.mark.parametrize("device", devices())
@pytest.mark.parametrize("blur", [0.0, 0.8])
def test_quiet_fractional_air_counts_normalization(device, blur):
    from cardioforger.imaging.ct.acquisition import DetectorModel

    acq = acquisition(
        spectrum="poly",
        photons_per_ray=0.25,
        detector_rows=9,
        detector_cols=9,
        detector=DetectorModel(blur),
        fluence_profile=effects.FluenceProfile(8, 2),
    )
    model = spectrum.build_spectrum(120)
    profile = effects.spectral_profile(acq, model, device)
    weights = torch.as_tensor(model.weights, device=device)[:, None, None]
    air = acq.photons_per_ray * (weights * profile).sum(0)
    zero = torch.zeros(1, 9, 9, dtype=torch.float64, device=device)
    result = noise.apply_detector(zero, acq, 5, expected_counts=air[None], air_reference=air)
    assert torch.equal(result, zero)


def test_cli_exposure_loads_saved_bracketing_frames(tmp_path):
    import json

    from imaging_scene_cases import ct_command

    from cardioforger.cli import main

    args, output = ct_command(tmp_path)
    path = tmp_path / "acq.json"
    values = json.loads(path.read_text())
    values.update(
        start_time_s=0.01,
        rotation_time_s=0.04,
        projections=4,
        noise=False,
        exposure={"duration_s": 0.004, "samples": 3},
    )
    path.write_text(json.dumps(values))
    assert main([*args, "--native-only"]) == 0
    metadata = json.loads((output / "metadata.json").read_text())
    assert len(metadata["ct_effects"]["sample_frame_indices"]) == 4
