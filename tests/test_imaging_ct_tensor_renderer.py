"""Whole CT feature/gradient and fixed-geometry lifecycle."""

import dataclasses
import json

import numpy as np
import pytest
import torch
from imaging_support import cube_mesh, devices, make_frame, make_parts
from test_imaging_ct_realism import acquisition

from cardioforger.imaging.ct import noise, tensor_effects
from cardioforger.imaging.ct.acquisition import DetectorModel
from cardioforger.imaging.ct.effects import ExposureModel, FluenceProfile, ScatterModel
from cardioforger.imaging.ct.tensor_controls import CTMaterialControls, CTScannerControls
from cardioforger.imaging.materials import (
    CTMaterials,
    CTRole,
    MaterialSet,
    RoleAssignment,
    default_config_path,
)
from cardioforger.imaging.renderers import CTRenderer


def setup(device="cpu", *, slabs=1, scan="full", sources=1, gating=False, rich=True, noise=False):
    points, cells, _ = cube_mesh(1, 0.02, origin=(-0.01,) * 3)
    parts, positions = make_parts(points, cells, np.full(len(cells), 30), device=device)
    roles = RoleAssignment.from_dict(
        json.loads(default_config_path("roles_karlsruhe_default.json").read_text())
    )
    parts = dataclasses.replace(parts, wall_band_m=roles.wall_bands_m())
    materials = CTMaterials.from_dict(
        json.loads(default_config_path("ct_materials_default.json").read_text())
    )
    if rich:
        materials = dataclasses.replace(
            materials,
            roles={**materials.roles, "myocardium": CTRole(45, "synthetic iodine", iodine_mg_ml=3)},
        )
    acq = acquisition(
        start_time_s=0.01,
        rotation_time_s=0.02,
        projections=8,
        detector_rows=3,
        detector_cols=7,
        spectrum="poly" if rich else "mono",
        water_correction=rich,
        scan=scan,
        sources=sources,
        noise=noise,
        scatter=ScatterModel(0.1, 0.004) if rich else ScatterModel(),
        fluence_profile=FluenceProfile(4, 1) if rich else FluenceProfile(),
        exposure=ExposureModel(0.0005, 2) if rich else ExposureModel(),
        detector=DetectorModel(0.4, 5 if noise else 0) if rich else DetectorModel(),
    )
    frames = [make_frame(positions + np.array([0.1 * t, 0, 0]), t) for t in np.arange(31) * 0.001]
    renderer = CTRenderer(
        0.005,
        ((-0.025,) * 3, (0.025,) * 3),
        seed=5,
        slabs=slabs,
        weights="parker" if scan == "short" else "none",
        fdk_precision="float64",
        r_peaks_s=(0, 0.1) if gating else None,
        phase_window=(0.1, 0.2) if gating else None,
    )
    prepared = renderer.prepare(parts, MaterialSet(roles, materials), acq, device)
    return renderer, prepared, frames


@pytest.mark.parametrize("device", devices())
@pytest.mark.parametrize("cached", [False, True])
@pytest.mark.parametrize(
    "scan,sources,slabs,gated",
    [("full", 1, 1, False), ("short", 2, 2, False), ("full", 1, 1, True)],
)
def test_rich_tensor_ct_matches_reference_sampling_and_outputs(
    device, cached, scan, sources, slabs, gated
):
    renderer, prepared, frames = setup(
        device, slabs=slabs, scan=scan, sources=sources, gating=gated
    )
    expected = renderer.render(prepared, frames)
    geometry = renderer.prepare_tensor(prepared, frames, cache_basis=cached, sample_batch_size=3)
    actual = geometry.render()
    torch.testing.assert_close(actual.line_integrals, expected.line_integrals, rtol=1e-6, atol=1e-7)
    torch.testing.assert_close(actual.projections, expected.projections, rtol=1e-6, atol=1e-7)
    torch.testing.assert_close(
        actual.reconstruction_hu, expected.reconstruction_hu, rtol=1e-6, atol=0.002
    )
    assert (
        actual.metadata["sample_frame_indices"]
        == expected.metadata()["ct_effects"]["sample_frame_indices"]
    )


@pytest.mark.parametrize("device", devices())
def test_cached_changed_parameters_repeated_backward_matches_direct(device):
    renderer, prepared, frames = setup(device)
    cached = renderer.prepare_tensor(prepared, frames)
    direct = renderer.prepare_tensor(prepared, frames, cache_basis=False)
    for hu in (45.0, 57.0):
        values = torch.tensor(
            [hu, 3.5, 0.12, 4.3], device=device, dtype=torch.float64, requires_grad=True
        )
        material = CTMaterialControls(
            hu_by_role={"myocardium": values[0]}, iodine_mg_ml_by_role={"myocardium": values[1]}
        )
        scanner = CTScannerControls(scatter_strength=values[2], bowtie_mm_al=values[3])
        a, b = cached.render(material, scanner), direct.render(material, scanner)
        # A nonconstant projection weight exercises the actual scan's adjoints.
        weights = torch.linspace(0.1, 1, a.projections.numel(), device=device).reshape(
            a.projections.shape
        )
        ga = torch.autograd.grad((a.projections * weights).mean(), values, retain_graph=True)[0]
        gb = torch.autograd.grad((b.projections * weights).mean(), values)[0]
        torch.testing.assert_close(ga, gb, rtol=1e-5, atol=1e-8)
        assert torch.isfinite(
            torch.autograd.grad(a.reconstruction_hu.square().mean(), values)[0]
        ).all()
        assert not cached._basis.requires_grad and cached._basis.grad_fn is None
    assert cached.stats()["builds"] == 1


def test_quota_fallback_and_fixed_input_mutation():
    renderer, prepared, frames = setup()
    geometry = renderer.prepare_tensor(prepared, frames, max_cache_bytes=0)
    actual = geometry.render(reconstruct=False)
    assert geometry.stats()["cache_bytes"] == 0
    assert "quota" in geometry.stats()["cache_state"]
    assert actual.reconstruction_hu is None
    with pytest.raises(ValueError, match="read-only"):
        geometry.sample_angles[0, 0] = 0
    # Rebinding a public scan plan is rejected as well as in-place mutations.
    geometry.sample_angles = geometry.sample_angles.copy() + 0.1
    with pytest.raises(ValueError, match="inputs changed"):
        geometry.render()


def test_control_gradients_do_not_claim_stochastic_observation_gradients():
    renderer, prepared, frames = setup(noise=True)
    geometry = renderer.prepare_tensor(prepared, frames)
    sigma = torch.tensor(5.0, dtype=torch.float64, requires_grad=True)
    result = geometry.render(
        scanner_controls=CTScannerControls(electronic_noise_counts=sigma), reconstruct=False
    )
    assert torch.autograd.grad(result.electronic_noise_variance_counts2, sigma)[0] == 10
    with pytest.raises(ValueError, match="Poisson"):
        geometry.render(
            scanner_controls=CTScannerControls(electronic_noise_counts=sigma), observation=True
        )


@pytest.mark.parametrize("rich", [False, True])
@pytest.mark.parametrize("empty_controls", [False, True])
def test_default_sampled_observation_retains_original_seeded_path(rich, empty_controls):
    renderer, prepared, frames = setup(rich=rich, noise=True)
    expected = renderer.render(prepared, frames)
    kwargs = (
        dict(material_controls=CTMaterialControls(), scanner_controls=CTScannerControls())
        if empty_controls
        else {}
    )
    actual = renderer.prepare_tensor(prepared, frames).render(observation=True, **kwargs)
    assert torch.equal(actual.projections, expected.projections)
    assert torch.equal(actual.reconstruction_hu, expected.reconstruction_hu)


@pytest.mark.parametrize("blur", [0.0, 0.4])
def test_legacy_fractional_photon_floor_and_projection_storage(blur):
    renderer, prepared, frames = setup(rich=False)
    prepared.acquisition = dataclasses.replace(
        prepared.acquisition,
        photons_per_ray=0.01,
        detector=DetectorModel(blur, 0),
    )
    renderer.projection_dtype = "float32"
    expected = renderer.render(prepared, frames)
    actual = renderer.prepare_tensor(prepared, frames, cache_basis=False).render()
    assert actual.line_integrals.dtype == torch.float32
    assert torch.equal(actual.line_integrals, expected.line_integrals)
    torch.testing.assert_close(actual.projections, expected.projections, rtol=1e-6, atol=1e-7)


@pytest.mark.parametrize("device", devices())
def test_fp32_basis_cache_quota_output_and_repeated_gradients(device):
    renderer, prepared, frames = setup(device, slabs=2)
    reference = renderer.prepare_tensor(prepared, frames, basis_precision="float64")
    reference.prepare_basis()
    quota = reference.stats()["cache_bytes"] // 2
    candidate = renderer.prepare_tensor(
        prepared, frames, basis_precision="float32", max_cache_bytes=quota
    )
    candidate.prepare_basis()
    assert candidate._basis.dtype == torch.float32
    assert candidate.stats()["cache_bytes"] == quota
    assert candidate.stats()["basis_precision"] == "float32"
    assert not candidate._basis.requires_grad
    for hu in (45.0, 57.0):
        value = torch.tensor(hu, device=device, dtype=torch.float64, requires_grad=True)
        controls = CTMaterialControls(hu_by_role={"myocardium": value})
        actual, expected = candidate.render(controls), reference.render(controls)
        torch.testing.assert_close(actual.projections, expected.projections, atol=1e-7, rtol=1e-6)
        a = torch.autograd.grad(actual.projections.square().mean(), value)[0]
        b = torch.autograd.grad(expected.projections.square().mean(), value)[0]
        torch.testing.assert_close(a, b, rtol=1e-6, atol=1e-10)
    assert candidate.stats()["builds"] == 1
    candidate.basis_precision = "float64"
    with pytest.raises(ValueError, match="inputs changed"):
        candidate.render()


def test_precision_validation_and_cpu_auto_reference():
    renderer, prepared, frames = setup()
    for option in ("basis_precision", "scatter_precision"):
        with pytest.raises(ValueError, match="precision"):
            renderer.prepare_tensor(prepared, frames, **{option: "float16"})
    geometry = renderer.prepare_tensor(prepared, frames)
    assert geometry.basis_precision == geometry.scatter_precision == "float64"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CT FP32 matmul policy needs CUDA")
def test_cuda_auto_precision_and_tf32_is_explicitly_rejected():
    renderer, prepared, frames = setup("cuda:0")
    previous = torch.backends.cuda.matmul.allow_tf32
    try:
        torch.backends.cuda.matmul.allow_tf32 = True
        with pytest.raises(ValueError, match="IEEE FP32"):
            renderer.prepare_tensor(prepared, frames, basis_precision="float32")
        renderer.prepare_tensor(prepared, frames, basis_precision="float64")
        assert renderer.prepare_tensor(prepared, frames).basis_precision == "float64"
        torch.backends.cuda.matmul.allow_tf32 = False
        geometry = renderer.prepare_tensor(prepared, frames)
        assert geometry.basis_precision == geometry.scatter_precision == "float32"
    finally:
        torch.backends.cuda.matmul.allow_tf32 = previous


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CT FP32 autocast policy needs CUDA")
def test_declared_fp32_basis_does_not_inherit_bfloat16_autocast():
    renderer, prepared, frames = setup("cuda:0")
    geometry = renderer.prepare_tensor(prepared, frames, basis_precision="float32")
    geometry.prepare_basis()
    value = torch.tensor(53.0, device="cuda:0", dtype=torch.float64, requires_grad=True)
    controls = CTMaterialControls(hu_by_role={"myocardium": value})

    def integrals():
        return torch.cat([values for _, values in geometry._sample_integrals(controls)], dim=1)

    expected = integrals()
    with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
        actual = integrals()
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    a = torch.autograd.grad(actual.square().sum(), value)[0]
    b = torch.autograd.grad(expected.square().sum(), value)[0]
    torch.testing.assert_close(a, b, rtol=0, atol=0)


@pytest.mark.parametrize("device", devices())
@pytest.mark.parametrize("mode", ["fast", "conditional"])
def test_fast_sampled_path_uses_cached_physics_without_legacy_renderer(monkeypatch, mode, device):
    renderer, prepared, frames = setup(device, noise=True)
    geometry = renderer.prepare_tensor(prepared, frames)
    geometry.prepare_basis()

    def forbidden(*args, **kwargs):
        raise AssertionError("Fast observations must not delegate to legacy rendering")

    monkeypatch.setattr(renderer, "render", forbidden)
    first = geometry.render(observation=mode, reconstruct=False)
    second = geometry.render(observation=mode, reconstruct=False)
    assert torch.equal(first.projections, second.projections)
    assert first.projections.isfinite().all()
    with pytest.raises(ValueError, match="Poisson"):
        geometry.render(
            scanner_controls=CTScannerControls(
                photons_per_ray=torch.tensor(1e5, requires_grad=True)
            ),
            observation=mode,
        )


@pytest.mark.parametrize("device", devices())
@pytest.mark.parametrize("reconstruct", [False, True])
def test_conditional_sampled_detector_gradients_match_same_draw_finite_differences(
    device, reconstruct
):
    renderer, prepared, frames = setup(device, noise=True)
    geometry = renderer.prepare_tensor(prepared, frames)
    for name, value in (("blur_sigma_px", 0.41), ("electronic_noise_counts", 5.0)):
        leaf = torch.tensor(value, device=device, dtype=torch.float64, requires_grad=True)

        def objective(control, name=name):
            result = geometry.render(
                scanner_controls=CTScannerControls(**{name: control}),
                observation="conditional",
                reconstruct=reconstruct,
            )
            image = result.reconstruction_hu / 1000 if reconstruct else result.projections
            return image.double().square().mean()

        analytic = torch.autograd.grad(objective(leaf), leaf)[0]
        step = 0.01
        numerical = (objective(leaf.detach() + step) - objective(leaf.detach() - step)) / (2 * step)
        torch.testing.assert_close(analytic, numerical, rtol=0.03, atol=2e-6)
        assert analytic.isfinite() and analytic != 0


@pytest.mark.parametrize("device", devices())
@pytest.mark.parametrize(
    "rich,scan,sources,slabs,gated",
    [(False, "full", 1, 1, False), (True, "short", 2, 2, False), (True, "full", 1, 1, True)],
)
def test_fast_noisy_render_matches_original_detector_law_on_its_expected_counts(
    device, rich, scan, sources, slabs, gated
):
    renderer, prepared, frames = setup(
        device, rich=rich, scan=scan, sources=sources, slabs=slabs, gating=gated, noise=True
    )
    geometry = renderer.prepare_tensor(prepared, frames)
    deterministic = geometry.render(reconstruct=False)
    actual = geometry.render(observation="fast", reconstruct=False)
    reference = noise.apply_detector(
        deterministic.line_integrals,
        prepared.acquisition,
        renderer.seed,
        expected_counts=deterministic.expected_counts,
        air_reference=deterministic.air_reference,
    )
    model = tensor_effects.build_spectrum(prepared.acquisition, iodine=rich, device=device)
    reference = tensor_effects.water_linearise(
        reference.to(actual.line_integrals.dtype), model, prepared.acquisition
    )
    torch.testing.assert_close(actual.projections, reference, rtol=1e-6, atol=1e-6)
    torch.testing.assert_close(
        actual.expected_counts, deterministic.expected_counts, rtol=0, atol=0
    )
    assert geometry.stats()["builds"] == 1


def test_observation_mode_validation_and_conditional_upstream_rejection():
    renderer, prepared, frames = setup(noise=True)
    geometry = renderer.prepare_tensor(prepared, frames)
    for invalid in ("approximate", None, 1, 0.0):
        with pytest.raises(ValueError, match="Invalid CT observation mode"):
            geometry.render(observation=invalid)
    for name in ("filtration_mm_al", "bowtie_mm_al", "scatter_sigma_m"):
        with pytest.raises(ValueError, match="Poisson"):
            geometry.render(
                scanner_controls=CTScannerControls(**{name: torch.tensor(1.0, requires_grad=True)}),
                observation="conditional",
            )
    with pytest.raises(ValueError, match="Poisson"):
        geometry.render(
            material_controls=CTMaterialControls(
                hu_by_role={"myocardium": torch.tensor(45.0, requires_grad=True)}
            ),
            observation="conditional",
        )


@pytest.mark.parametrize("device", devices())
@pytest.mark.parametrize("mode", [True, "fast", "conditional"])
def test_noise_seed_override_repeats_draws_without_mutating_renderer_or_rebuilding_cache(
    device, mode
):
    renderer, prepared, frames = setup(device, noise=True)
    geometry = renderer.prepare_tensor(prepared, frames)
    initial_seed = renderer.seed
    first = geometry.render(observation=mode, seed=19, reconstruct=False)
    other = geometry.render(observation=mode, seed=20, reconstruct=False)
    repeated = geometry.render(observation=mode, seed=19, reconstruct=False)
    assert torch.equal(first.projections, repeated.projections)
    assert not torch.equal(first.projections, other.projections)
    assert renderer.seed == initial_seed
    assert geometry.stats()["builds"] == (0 if mode is True else 1)
    if mode is True:
        renderer.seed = 19
        original = renderer.render(prepared, frames)
        assert torch.equal(first.projections, original.projections)
    for invalid in (True, 1.5, 1 << 64, -(1 << 63) - 1):
        with pytest.raises(ValueError, match="noise seed"):
            geometry.render(observation=mode, seed=invalid)


def test_cache_builder_options_cpu_reference_and_mutation_guard():
    renderer, prepared, frames = setup()
    for key, value in (("cache_projector", "invalid"), ("cache_coordinate_precision", "float16")):
        with pytest.raises(ValueError, match="Cache"):
            renderer.prepare_tensor(prepared, frames, **{key: value})
    geometry = renderer.prepare_tensor(prepared, frames)
    geometry.prepare_basis()
    assert geometry.stats()["cache_execution"] == "reference"
    geometry.cache_projector = "reference"
    with pytest.raises(ValueError, match="inputs changed"):
        geometry.render()
    geometry = renderer.prepare_tensor(prepared, frames, cache_projector="shared")
    with pytest.raises(ValueError, match="CUDA fused"):
        geometry.prepare_basis()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Shared cache controls require CUDA")
def test_shared_and_reference_cache_preserve_all_material_controls_and_gradients():
    renderer, prepared, frames = setup("cuda:0", slabs=2)
    reference = renderer.prepare_tensor(prepared, frames, cache_projector="reference")
    shared = renderer.prepare_tensor(prepared, frames, cache_projector="shared")
    reference.prepare_basis()
    shared.prepare_basis()
    assert shared.stats()["cache_execution"] == "shared"
    torch.testing.assert_close(shared._basis, reference._basis, rtol=0, atol=0)
    for value in (45.0, 67.0):
        parameter = torch.tensor(value, device="cuda:0", dtype=torch.float64, requires_grad=True)
        material = CTMaterialControls(hu_by_role={"myocardium": parameter})
        a, b = reference.render(material), shared.render(material)
        torch.testing.assert_close(a.projections, b.projections, rtol=0, atol=0)
        ga = torch.autograd.grad(a.projections.square().mean(), parameter)[0]
        gb = torch.autograd.grad(b.projections.square().mean(), parameter)[0]
        torch.testing.assert_close(ga, gb, rtol=0, atol=0)


def test_independent_reconstruction_grid_preserves_tensor_projections_and_gradients():
    renderer, prepared, frames = setup(rich=False)
    base = renderer.prepare_tensor(prepared, frames).render()
    renderer.reconstruction_bounds_m = ((-0.015,) * 3, (0.015,) * 3)
    renderer.reconstruction_spacing_m = 0.005
    geometry = renderer.prepare_tensor(prepared, frames)
    actual = geometry.render()
    assert actual.reconstruction_hu.shape == (6, 6, 6)
    torch.testing.assert_close(actual.projections, base.projections, rtol=0, atol=0)
    torch.testing.assert_close(
        actual.reconstruction_hu, base.reconstruction_hu[2:8, 2:8, 2:8], rtol=1e-5, atol=1e-3
    )
    hu = torch.tensor(45.0, dtype=torch.float64, requires_grad=True)
    result = geometry.render(CTMaterialControls(hu_by_role={"myocardium": hu}))
    gradient = torch.autograd.grad(result.reconstruction_hu.square().mean(), hu)[0]
    assert torch.isfinite(gradient) and gradient.abs() > 0
