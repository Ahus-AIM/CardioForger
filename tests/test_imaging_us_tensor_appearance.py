"""Appearance controls preserve defaults, physical source signs and image gradients."""

from dataclasses import replace

import pytest
import torch
from test_imaging_us import small_protocol
from test_imaging_us_realism_renderer import _tiny_case
from test_imaging_us_tensor_scene import _case

from cardioforger.imaging.us.engine import USEngine
from cardioforger.imaging.us.tensor_appearance import SourceAppearance
from cardioforger.imaging.us.tensor_scene import PreparedTensorUSScene


def test_role_and_interface_binding_unity_zero_and_rebuilt_graphs():
    renderer, prepared, frames, _, _ = _tiny_case("frame_snapshot", propagation=False)
    prepared.protocol = replace(
        prepared.protocol, realism=replace(prepared.protocol.realism, myocardial_delay=0)
    )
    prepared.engine.protocol = prepared.protocol
    renderer.render(prepared, frames)
    scene = PreparedTensorUSScene(prepared)
    vertices = scene.reference_vertices
    baseline = scene.prepare(vertices)
    assert not hasattr(scene, "_appearance")
    names = scene.appearance.names
    assert "diffuse:myocardium" in names
    assert any(name.startswith("interface:") for name in names)
    unity = scene.prepare(vertices, appearance_controls={name: 1.0 for name in names})
    torch.testing.assert_close(unity.amplitude, baseline.amplitude, rtol=0, atol=0)
    torch.testing.assert_close(
        unity.pressure_boundary.coefficient_vectors,
        baseline.pressure_boundary.coefficient_vectors,
        rtol=0,
        atol=0,
    )
    for value in (0.0, 0.7):
        controls = torch.full((len(names),), value, dtype=torch.float64, requires_grad=True)
        frame = scene.prepare(vertices, appearance_controls=dict(zip(names, controls, strict=True)))
        # Signed vector coefficients must scale together with scalar echoes.
        torch.testing.assert_close(
            frame.pressure_boundary.coefficient_vectors,
            baseline.pressure_boundary.coefficient_vectors * value,
        )
        objective = frame.amplitude.sum() + frame.pressure_boundary.coefficient_vectors.sum()
        gradient = torch.autograd.grad(objective, controls)[0]
        assert torch.isfinite(gradient).all() and gradient.abs().max() > 0
    with pytest.raises(ValueError, match="Unknown appearance"):
        scene.prepare(vertices, appearance_controls={"diffuse:typo": 1.0})
    # A live appearance graph must work on consecutive cached iterations too.
    cache = scene.prepare_fixed_geometry(vertices, cache_device="device")
    for value in (0.6, 0.9):
        strength = vertices.new_tensor(value, requires_grad=True)
        controls = {"diffuse:myocardium": strength}
        expected = scene.prepare(vertices, appearance_controls=controls)
        actual = cache.prepare(appearance_controls=controls)
        torch.testing.assert_close(actual.amplitude, expected.amplitude, rtol=0, atol=0)
        gradient = torch.autograd.grad(actual.amplitude.sum(), strength)[0]
        assert torch.isfinite(gradient) and gradient != 0
    assert cache.metadata["parameter_graphs_retained"] == 0
    with torch.no_grad():
        exposure = prepared.engine.exposure_reference(baseline.render(1.0).envelope) * 2
    selected = ["diffuse:myocardium", next(n for n in names if n.startswith("interface:"))]
    strengths = vertices.new_tensor([0.8, 0.9], requires_grad=True)

    def image_loss(values):
        return (
            cache.prepare(appearance_controls=dict(zip(selected, values, strict=True)))
            .render(exposure)
            .bmode.square()
            .mean()
        )

    gradient = torch.autograd.grad(image_loss(strengths), strengths)[0]
    h = 0.002
    differences = torch.stack(
        [
            (image_loss(strengths.detach() + h * axis) - image_loss(strengths.detach() - h * axis))
            / (2 * h)
            for axis in torch.eye(2, dtype=vertices.dtype)
        ]
    )
    assert torch.isfinite(gradient).all() and gradient.abs().max() > 0
    torch.testing.assert_close(gradient, differences.double(), rtol=0.02, atol=2e-5)


@pytest.mark.parametrize("value", [0.0, 0.7, 1.0])
def test_scene_fibre_strength_on_fixed_factor_without_retracing(value):
    renderer, prepared, frames, _, _ = _tiny_case("frame_snapshot", propagation=False)
    renderer.render(prepared, frames)
    scene = PreparedTensorUSScene(prepared)
    with pytest.raises(ValueError, match="scene fibre bindings"):
        scene.prepare(scene.reference_vertices, scene_fibre_strength=torch.tensor(value))

    class FixedFibres:
        def factors(self, vertices, *args, **kwargs):
            yield torch.tensor([0]), vertices.new_tensor([0.4], dtype=torch.float32)

    prepared.scene["scene_anisotropy"] = FixedFibres()
    strength = torch.tensor(value, dtype=torch.float64, requires_grad=True)
    actual = scene.prepare(scene.reference_vertices, scene_fibre_strength=strength)
    (derivative,) = torch.autograd.grad(actual.amplitude.sum(), strength)
    assert torch.isfinite(derivative) and derivative != 0


def test_tensor_appearance_accepts_native_grouped_interfaces_without_duplicate_controls():
    _, prepared, _, _, _ = _tiny_case("frame_snapshot", propagation=False)
    scene = PreparedTensorUSScene(prepared)
    surfaces = scene.scene.surfaces
    first, second, *_ = surfaces.group.unique().tolist()
    members = ("scene:anatomy:batch-a", "scene:anatomy:batch-b")
    summary = {}
    for i, (name, entry) in enumerate(surfaces.summary.items()):
        if i in (first, second):
            name = members[int(i == second)]
            entry = dict(entry, roles=("myocardium", "blood"))
        summary[name] = entry
    scene.scene = replace(scene.scene, surfaces=replace(surfaces, summary=summary))
    binding = SourceAppearance(scene)
    names = tuple(f"interface:{name}" for name in members)
    alias = "interface:materials:blood:myocardium"
    gain = torch.tensor(0.7, requires_grad=True)
    grouped = binding.multiplier({alias: gain}, scene.amplitude)
    separate = binding.multiplier(dict.fromkeys(names, gain), scene.amplitude)
    torch.testing.assert_close(grouped, separate, rtol=0, atol=0)
    assert torch.autograd.grad(grouped.sum(), gain)[0] > 0
    with pytest.raises(ValueError, match="Overlapping appearance controls"):
        binding.multiplier({alias: gain, names[0]: gain}, scene.amplitude)


def test_live_interface_impedance_matches_native_material_preparation():
    renderer, prepared, frames, _, _ = _tiny_case("frame_snapshot", propagation=False)
    scene = PreparedTensorUSScene(prepared)
    density_scale = torch.tensor(1.023, dtype=torch.float64, requires_grad=True)
    actual = scene.prepare(scene.reference_vertices, impedance_scales={"myocardium": density_scale})
    nominal = renderer.prepare(
        prepared.parts,
        prepared.materials,
        prepared.protocol,
        "cpu",
        frames[0],
        prepared.imaging_scene,
        acoustic_scales={("myocardium", "density_kg_m3"): 1.023},
    )
    expected_scene = PreparedTensorUSScene(nominal)
    expected = expected_scene.prepare(expected_scene.reference_vertices)
    actual_vectors = actual.pressure_boundary.coefficient_vectors
    torch.testing.assert_close(actual.amplitude, expected.amplitude)
    torch.testing.assert_close(actual_vectors, expected.pressure_boundary.coefficient_vectors)
    (gradient,) = torch.autograd.grad(actual_vectors.square().sum(), density_scale)
    assert torch.isfinite(gradient) and gradient != 0


@pytest.mark.parametrize(
    "device",
    [
        "cpu",
        pytest.param(
            "cuda:0",
            marks=pytest.mark.skipif(
                not torch.cuda.is_available(), reason="RTX/CUDA display gradients require CUDA"
            ),
        ),
    ],
)
def test_display_control_defaults_and_finite_differences(device):
    engine = USEngine(small_protocol(lines=7, samples_axial=32), device, deposit="torch")
    depth = engine.polar_depth.expand(-1, 7)
    signal = torch.complex(0.05 + depth, depth * 0.2)
    envelope = engine.envelope(signal)
    reference = torch.tensor(2.0, device=device)
    baseline = engine.bmode(envelope, reference)
    explicit = engine.bmode(
        engine.envelope(signal, tgc_db_per_cm=engine.protocol.tgc_db_per_cm),
        reference,
        gain_db=0.0,
        dynamic_range_db=engine.protocol.dynamic_range_db,
    )
    torch.testing.assert_close(explicit, baseline, rtol=0, atol=0)
    controls = torch.tensor(
        [0.7, 65.0, 0.2], dtype=torch.float64, device=device, requires_grad=True
    )

    def objective(values):
        env = engine.envelope(signal, tgc_db_per_cm=values[2])
        return (
            engine.bmode(env, reference, gain_db=values[0], dynamic_range_db=values[1])
            .square()
            .mean()
        )

    derivative = torch.autograd.grad(objective(controls), controls)[0]
    h = 0.002
    differences = torch.stack(
        [
            (objective(controls.detach() + h * axis) - objective(controls.detach() - h * axis))
            / (2 * h)
            for axis in torch.eye(3, dtype=torch.float64, device=device)
        ]
    )
    assert torch.isfinite(derivative).all() and bool((derivative != 0).all())
    torch.testing.assert_close(derivative, differences.double(), rtol=0.02, atol=2e-5)


def test_frame_noise_display_gradients_and_recovery():
    scene, vertices = _case()
    frame = scene.prepare(vertices, vertices.new_zeros(3), torch.eye(3, dtype=vertices.dtype))
    with torch.no_grad():
        result = frame.render(1.0)
        exposure = scene.engine.exposure_reference(result.envelope) * 2
    noise = (
        torch.ones(
            (scene.engine.scheme.count, scene.engine.protocol.elements, scene.engine.samples),
            dtype=torch.complex64,
        )
        * 0.0001
    )
    strength = torch.tensor(0.0, requires_grad=True)
    noisy = frame.render(exposure, receive_noise=noise, noise_scale=strength)
    noise_gradient = torch.autograd.grad(noisy.bmode.sum(), strength)[0]
    assert torch.isfinite(noise_gradient) and noise_gradient != 0
    with pytest.raises(ValueError, match="fixed receiver noise"):
        frame.render(exposure, noise_scale=strength)
    for name in ("typo", "gamma"):
        with pytest.raises(ValueError, match="Unknown display"):
            frame.render(exposure, display_controls={name: 1.0})
    with pytest.raises(ValueError, match="tgc=True"):
        frame.render(exposure, tgc=False, display_controls={"tgc_db_per_cm": 0.1})
    coupling = torch.tensor(0.85, requires_grad=True)
    coupled = frame.render(exposure, display_controls={"coupling_strength": coupling})
    nominal = frame.engine.bmode(coupled.envelope, exposure, coupling_strength=0.85)
    torch.testing.assert_close(coupled.bmode, nominal, rtol=0, atol=0)
    coupling_gradient = torch.autograd.grad(coupled.bmode.sum(), coupling)[0]
    assert torch.isfinite(coupling_gradient) and coupling_gradient != 0
    # Full source -> RF -> image recovery, fixed anatomy/noise/exposure.
    target = frame.render(exposure).bmode.detach()
    gain = torch.tensor(4.0, requires_grad=True)
    optimizer = torch.optim.LBFGS(
        [gain],
        max_iter=15,
        tolerance_grad=1e-9,
        tolerance_change=1e-12,
        line_search_fn="strong_wolfe",
    )

    def closure():
        optimizer.zero_grad()
        current = (
            scene.prepare(vertices, vertices.new_zeros(3), torch.eye(3, dtype=vertices.dtype))
            .render(exposure, display_controls={"gain_db": gain})
            .bmode
        )
        loss = 1000 * (current - target).square().mean()
        loss.backward()
        return loss

    initial = float(closure().detach())
    optimizer.step(closure)
    assert float(closure().detach()) < initial * 1e-4
    assert abs(float(gain.detach())) < 0.01
