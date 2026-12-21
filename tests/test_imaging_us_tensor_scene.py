"""Fixed-source scene preparation retains geometry/material graphs and forward laws."""

from dataclasses import replace

import numpy as np
import pytest
import torch
from test_imaging_us import small_protocol
from test_imaging_us_realism_renderer import _tiny_case

from cardioforger.imaging.us.engine import USEngine
from cardioforger.imaging.us.realism import USRealism
from cardioforger.imaging.us.scatterers import TissueScatterers
from cardioforger.imaging.us.tensor_scene import PreparedTensorUSScene, TensorUSScene


def _case(device="cpu", *, physical=False):
    p = small_protocol(
        elements=3,
        transmits=1,
        lines=5,
        samples_axial=24,
        depth_m=0.06,
        scheme="plane_wave",
        elevation_profile="uniform",
        spectrum_support="full",
        attenuation_model="power_law",
        realism=USRealism(physical_transmit=float(physical)),
    )
    engine = USEngine(p, device, deposit="torch" if device == "cpu" else "fused")
    vertices = torch.tensor(
        [
            [-0.001, -0.0004, 0.02731],
            [0.0015, -0.0003, 0.02919],
            [-0.0003, 0.001, 0.03217],
            [-0.0004, -0.0001, 0.04411],
        ],
        dtype=torch.float64,
        device=device,
    )
    cells = torch.tensor([[0, 1, 2, 3]], device=device)
    inverse = torch.linalg.inv((vertices[1:] - vertices[0]).T)
    gradient = torch.cat([-inverse.sum(0, keepdim=True), inverse])[None]
    fibre = vertices.new_tensor([[0.7, 0.2, 0.4]])
    fibre = fibre / fibre.norm(dim=1, keepdim=True)
    tissue = TissueScatterers(
        cells.expand(2, -1),
        vertices.new_tensor([[0.2, 0.3, 0.1, 0.4], [0.4, 0.1, 0.4, 0.1]]),
        torch.tensor([0.7, -0.3], device=device),
        torch.zeros(2, dtype=torch.long, device=device),
        17,
        {"myocardium": 2},
        torch.arange(2, device=device),
        torch.tensor([8.0, 8.0], device=device),
        (fibre, gradient, cells),
    )
    return TensorUSScene(engine, tissue), vertices


def _rotation(angle):
    z, o = angle * 0, angle * 0 + 1
    return torch.stack(
        [
            torch.stack([angle.cos(), z, angle.sin()]),
            torch.stack([z, o, z]),
            torch.stack([-angle.sin(), z, angle.cos()]),
        ]
    )


@pytest.mark.parametrize("physical", [False, True])
def test_tensor_preparation_matches_existing_forward_and_complete_display(physical):
    scene, v = _case(physical=physical)
    origin, rotation = v.new_zeros(3), torch.eye(3, dtype=v.dtype)
    frame = scene.prepare(v, origin, rotation)
    q = scene.tissue.positions(v).float()
    factor, _ = scene.tissue.anisotropy_factor(v, scene.tissue.positions(v), origin)
    amplitude = scene.tissue.amplitude * factor
    torch.testing.assert_close(frame.positions_probe, q, rtol=0, atol=0)
    torch.testing.assert_close(frame.amplitude, amplitude, rtol=0, atol=0)
    if physical:
        from cardioforger.imaging.us.realism_propagation import PropagationOperator

        reference = PropagationOperator(scene.engine).prepare_frame(q, amplitude)
        polar = scene.engine.beamform(0, reference.simulate_transmit(0))
    else:
        polar = scene.engine.image(q, amplitude)
    envelope = scene.engine.envelope(polar)
    exposure = scene.engine.exposure_reference(envelope)
    result = frame.render(exposure)
    torch.testing.assert_close(result.polar, polar, rtol=0, atol=0)
    torch.testing.assert_close(result.envelope, envelope, rtol=0, atol=0)
    torch.testing.assert_close(result.bmode, scene.engine.bmode(envelope, exposure), rtol=0, atol=0)


def test_complete_display_has_geometry_probe_fibre_and_amplitude_gradients():
    scene, initial = _case()
    with torch.no_grad():
        envelope = (
            scene.prepare(initial, initial.new_zeros(3), torch.eye(3, dtype=initial.dtype))
            .render(1.0)
            .envelope
        )
        exposure = scene.engine.exposure_reference(envelope) * 0.5
    v = initial.clone().requires_grad_()
    origin = v.new_tensor([0.00011, 0.00003, -0.00002], requires_grad=True)
    angle = v.new_tensor(0.003, requires_grad=True)
    scale = v.new_tensor(0.9, requires_grad=True)
    fibre = scene.tissue.aniso_reference[0].clone().requires_grad_()
    anisotropy = v.new_tensor(0.8, requires_grad=True)
    frame = scene.prepare(
        v,
        origin,
        _rotation(angle),
        tissue_amplitude=scene.tissue.amplitude * scale,
        fibre_reference=fibre,
        anisotropy_strength=anisotropy,
    )
    result = frame.render(exposure)
    gradients = torch.autograd.grad(
        result.bmode.square().mean(), (v, origin, angle, scale, fibre, anisotropy)
    )
    for gradient in gradients:
        assert torch.isfinite(gradient).all() and gradient.abs().max() > 0

    # Independent directional finite differences through the entire displayed image.
    def value(scale_value):
        return (
            scene.prepare(
                initial,
                origin.detach(),
                _rotation(angle.detach()),
                tissue_amplitude=scene.tissue.amplitude * scale_value,
                fibre_reference=fibre.detach(),
                anisotropy_strength=anisotropy.detach(),
            )
            .render(exposure)
            .bmode.square()
            .mean()
        )

    h = 0.001
    finite_difference = (value(scale.detach() + h) - value(scale.detach() - h)) / (2 * h)
    torch.testing.assert_close(gradients[3], finite_difference.double(), rtol=0.015, atol=1e-5)


@pytest.mark.parametrize("wall_refill", [0.0, 0.75])
def test_existing_preparation_adapter_preserves_complete_physical_forward(wall_refill):
    renderer, prepared, frames, _, _ = _tiny_case("frame_snapshot")
    p = replace(
        prepared.protocol,
        start_time_s=0.0,
        frames=1,
        motion_sampling="nearest",
        realism=replace(prepared.protocol.realism, wall_blood_refill=wall_refill),
    )
    prepared.protocol = p
    prepared.engine.protocol = p
    reference = renderer.render(prepared, frames)
    adapter = PreparedTensorUSScene(prepared)
    assert bool(adapter.wall_clouds) == bool(wall_refill)
    vertices = torch.tensor(frames[0].positions_m, dtype=torch.float64)
    frame = adapter.prepare(vertices)
    result = frame.render(reference.exposure_reference)
    torch.testing.assert_close(result.envelope, reference.envelope[0], rtol=2e-6, atol=1e-7)
    torch.testing.assert_close(result.bmode, reference.bmode[0], rtol=2e-6, atol=1e-7)
    # Pericardial source and interface geometry stays connected to heart tensors.
    v = vertices.requires_grad_()
    p = replace(p, realism=replace(p.realism, myocardial_delay=0))
    prepared.protocol = p
    prepared.engine.protocol = p
    result = adapter.prepare(v).render(reference.exposure_reference)
    (gradient,) = torch.autograd.grad(result.envelope.square().sum(), (v,))
    assert torch.isfinite(gradient).all() and gradient.abs().max() > 0


def test_per_frame_layer_visibility_is_applied_as_a_gate_and_matches_native():
    renderer, prepared, frames, _, _ = _tiny_case("frame_snapshot")
    p = replace(prepared.protocol, start_time_s=0.0, frames=1, motion_sampling="nearest")
    prepared.protocol = prepared.engine.protocol = p
    cloud, kept, _ = prepared.scene["layer_clouds"][0]
    assert len(kept) >= 1
    seen = []

    def visible(frame):
        seen.append(frame.positions_m)
        return torch.zeros(len(cloud.part_id), dtype=torch.bool)  # the scene owns none of the rows

    unmasked = renderer.render(prepared, frames)
    adapter_plain = PreparedTensorUSScene(prepared)
    vertices = torch.tensor(frames[0].positions_m, dtype=torch.float64)
    plain = adapter_plain.prepare(vertices).render(unmasked.exposure_reference)
    cloud.visible = visible
    native = renderer.render(prepared, frames)
    adapter = PreparedTensorUSScene(prepared)
    seen.clear()
    result = adapter.prepare(vertices).render(native.exposure_reference)
    # the gate is evaluated on detached positions (a discrete decision, no gradient path)
    assert seen and all(isinstance(x, np.ndarray) for x in seen)  # host positions, as saved frames
    assert not torch.allclose(native.envelope[0], unmasked.envelope[0])  # the mask matters
    assert not torch.allclose(result.envelope, plain.envelope)
    torch.testing.assert_close(result.envelope, native.envelope[0], rtol=2e-6, atol=1e-7)
    torch.testing.assert_close(result.bmode, native.bmode[0], rtol=2e-6, atol=1e-7)
    # heart geometry stays differentiable through the masked scene (delay needs boundary paths)
    prepared.protocol = prepared.engine.protocol = replace(
        p, realism=replace(p.realism, myocardial_delay=0)
    )
    seen.clear()
    v = vertices.clone().requires_grad_()
    gated = adapter.prepare(v).render(native.exposure_reference)
    (gradient,) = torch.autograd.grad(gated.envelope.square().sum(), (v,))
    assert torch.isfinite(gradient).all() and gradient.abs().max() > 0


def test_missing_additional_sources_fail_instead_of_becoming_static():
    scene, v = _case()
    with pytest.raises(ValueError, match="both positions"):
        scene.prepare(
            v, v.new_zeros(3), torch.eye(3, dtype=v.dtype), additional_amplitude=v.new_ones(1)
        )


def test_prepared_tensor_readout_matches_native_noise_floors(monkeypatch):
    from cardioforger.imaging.us import depth_gain

    monkeypatch.setattr(depth_gain, "tissue_reference_intensity", lambda engine: 1e-5)
    renderer, prepared, frames, _, _ = _tiny_case("frame_snapshot")
    p = replace(
        prepared.protocol,
        frames=1,
        start_time_s=0.0,
        motion_sampling="nearest",
        receive_noise_db=-10.0,
        noise_floor_db=-29.0,
        noise_floor_post_gain_db=-37.0,
    )
    prepared.protocol = prepared.engine.protocol = p
    native = renderer.render(prepared, frames)
    adapter = PreparedTensorUSScene(prepared)
    assert adapter.receive_noise is None
    assert all(draw is not None and draw.any() for draw in adapter.polar_floors)
    frame = adapter.prepare(adapter.reference_vertices)
    result = frame.render(native.exposure_reference)
    torch.testing.assert_close(result.envelope, native.envelope[0], rtol=2e-6, atol=1e-7)
    torch.testing.assert_close(result.bmode, native.bmode[0], rtol=2e-6, atol=1e-7)

    floors = torch.tensor([-28.0, -35.0], requires_grad=True)
    tgc = torch.tensor(-0.7, requires_grad=True)
    adjusted = frame.render(
        native.exposure_reference,
        display_controls={"tgc_db_per_cm": tgc},
        receive_controls={"noise_floor_db": floors[0], "noise_floor_post_gain_db": floors[1]},
    )
    gradient = torch.autograd.grad(adjusted.envelope.square().mean(), floors)[0]
    assert torch.isfinite(gradient).all() and (gradient != 0).all()
    prepared.protocol = prepared.engine.protocol = replace(
        p, noise_floor_db=-28.0, noise_floor_post_gain_db=-35.0, tgc_db_per_cm=-0.7
    )
    expected = renderer.render(prepared, frames)
    torch.testing.assert_close(adjusted.envelope, expected.envelope[0], rtol=2e-6, atol=1e-7)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA scene boundary/FMC adjoints")
def test_cuda_scene_complete_boundary_graph_and_rigid_motion_invariance():
    scene, initial = _case(f"cuda:{min(1, torch.cuda.device_count() - 1)}", physical=True)
    scene.engine.protocol = replace(
        scene.engine.protocol,
        realism=replace(
            scene.engine.protocol.realism, myocardial_delay=0.8, path_backend="boundary"
        ),
    )
    cells = scene.tissue.aniso_reference[2]
    scene = replace(scene, myocardial_cells=cells)
    v = initial.clone().requires_grad_()
    origin = v.new_tensor([0.00011, 0.00003, -0.00002], requires_grad=True)
    angle = v.new_tensor(0.003, requires_grad=True)
    speed = v.new_tensor(1580.0, requires_grad=True)
    frame = scene.prepare(v, origin, _rotation(angle), myocardial_speed_m_s=speed)
    with torch.no_grad():
        exposure = scene.engine.exposure_reference(frame.render(1.0).envelope) * 0.5
    result = frame.render(exposure)
    gradients = torch.autograd.grad(result.bmode.square().mean(), (v, origin, angle, speed))
    for gradient in gradients:
        assert torch.isfinite(gradient).all() and gradient.abs().max() > 0
    translation = initial.new_tensor([0.012, -0.004, 0.019])
    with torch.no_grad():
        shifted = scene.prepare(
            initial + translation,
            origin.detach() + translation,
            _rotation(angle.detach()),
            myocardial_speed_m_s=speed.detach(),
        )
        same = scene.prepare(
            initial, origin.detach(), _rotation(angle.detach()), myocardial_speed_m_s=speed.detach()
        )
        torch.testing.assert_close(shifted.positions_probe, same.positions_probe, rtol=0, atol=0)
        torch.testing.assert_close(
            shifted.render(exposure).bmode, same.render(exposure).bmode, rtol=2e-5, atol=1e-6
        )
