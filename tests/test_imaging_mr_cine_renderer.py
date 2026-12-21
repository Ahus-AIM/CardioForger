"""Small actual canonical-renderer exercise; no external anatomy or CUDA required."""

import dataclasses

import numpy as np
import pytest
import torch
from test_imaging_mr import BOUNDS, make_protocol, phantom

from cardioforger.imaging.frames import FlowField
from cardioforger.imaging.renderers import MRRenderer


def scene():
    parts, materials, frames = phantom([0.0] * 7, "cpu")
    frames = [
        dataclasses.replace(
            f,
            velocities_m_s=np.zeros_like(f.positions_m),
            flow=FlowField(
                f.time_s,
                np.zeros((3, 6, 6, 6), np.float32),
                np.ones((6, 6, 6), bool),
                (-0.025, -0.025, -0.025),
                0.01,
                str(i) * 64,
            ),
        )
        for i, f in enumerate(frames)
    ]
    protocol = make_protocol(
        sequence="bssfp_flow",
        matrix=[4, 4],
        views_per_segment=4,
        phases=2,
        phase_duration_s=0.012,
        slice_thickness_m=0.02,
        slice_subsamples=1,
        cine_history={
            "lines_per_segment": 2,
            "startup_cycles": 0,
            "source_step_s": 0.012,
            "block_pulses": 4,
            "checkpoint_history": False,
        },
        off_resonance={"offset_hz": 15.0},
        chemical_shift={"enabled": True},
        susceptibility={"role_ppm": {"myocardium": 0.02}, "coarse_factor": 1},
        excitation={"b1_scale": 0.9},
        coils={"geometry": "gaussian", "count": 2, "ring_radius_m": 0.04, "sigma_m": 0.04},
        acquisition={"readout_duration_ms": 1.0},
        noise_relative=0.01,
    )
    return parts, materials, frames, protocol


def test_canonical_history_renderer_effects_noise_and_source_knots(monkeypatch):
    parts, materials, frames, protocol = scene()
    renderer = MRRenderer(0.01, BOUNDS, seed=9)
    prepared = renderer.prepare(parts, materials, protocol, "cpu")
    import cardioforger.imaging.mr.cine_tissue_velocity as tissue

    original = tissue.raster_tissue_velocity
    calls = []

    def checked_velocity(volume, parts, frame, velocity, **options):
        assert velocity.shape == (*volume.grid.shape, 3)
        assert torch.count_nonzero(velocity) == 0
        calls.append(frame.time_s)
        return original(volume, parts, frame, velocity, **options)

    monkeypatch.setattr(tissue, "raster_tissue_velocity", checked_velocity)
    # Nonzero cached flow outside all blood voxels must be suppressed.
    frames = [
        dataclasses.replace(
            f, flow=dataclasses.replace(f.flow, velocity_m_s=np.full_like(f.flow.velocity_m_s, 0.2))
        )
        for f in frames
    ]
    first = renderer.render(prepared, frames)
    repeated = renderer.render(prepared, frames)
    torch.testing.assert_close(first.kspace, repeated.kspace, rtol=0, atol=0)
    assert first.cine.shape == (2, 4, 4)
    assert first.kspace.shape == (2, 2, 4, 4)
    assert torch.isfinite(first.cine).all()
    assert first.cine.max() > 0
    metadata = first.metadata()
    history = metadata["k_space"]
    assert history["source_knots_s"] == pytest.approx([0.0, 0.012, 0.024])
    assert history["tissue_velocity"][0]["method"] == "saved_solver_nodal_velocity"
    assert first.line_times_s.max() > 0.024
    source = first.arrays["source_line_times_s"]
    torch.testing.assert_close(
        source, torch.as_tensor(first.line_times_s % 0.024), atol=1e-12, rtol=0
    )
    # All configured effects pass through the canonical history bridge, and
    # changing only the prescribed field produces a different acquired signal.
    changed = dataclasses.replace(protocol, off_resonance=None)
    other = renderer.render(renderer.prepare(parts, materials, changed, "cpu"), frames)
    assert not torch.equal(first.kspace, other.kspace)
    quiet = dataclasses.replace(protocol, noise_relative=0)
    quiet_result = renderer.render(renderer.prepare(parts, materials, quiet, "cpu"), frames)
    assert not torch.equal(first.kspace, quiet_result.kspace)
    assert calls[:3] == pytest.approx([0.0, 0.012, 0.024])


def test_history_rejects_missing_source_endpoint():
    parts, materials, frames, protocol = scene()
    renderer = MRRenderer(0.01, BOUNDS, seed=9)
    with pytest.raises(ValueError, match="endpoints"):
        renderer.start(renderer.prepare(parts, materials, protocol, "cpu"), frames[:-1])


def test_canonical_history_with_material_coordinate_texture():
    from cardioforger.imaging.scene.layer import Scene
    from cardioforger.imaging.scene.texture import TextureLayer, TextureSpec

    parts, materials, frames, protocol = scene()
    parts.fibre_reference = torch.tensor([1.0, 0, 0], dtype=torch.float64).expand(
        len(parts.cells), 3
    )
    texture_spec = TextureSpec.from_dict(
        {
            "schema": 1,
            "provenance": "synthetic canonical history regression",
            "seed": 3,
            "roles": {
                "myocardium": [
                    {
                        "kind": "isotropic",
                        "correlation_m": 0.006,
                        "mr_pd": 0.2,
                        "mr_t1": 0.1,
                        "mr_t2": 0.2,
                    }
                ]
            },
        }
    )
    textured = Scene([TextureLayer(texture_spec, parts, frames[0].positions_m)])
    renderer = MRRenderer(0.01, BOUNDS, seed=9)
    prepared = renderer.prepare(parts, materials, protocol, "cpu", scene=textured)
    result = renderer.render(prepared, frames)
    assert torch.isfinite(result.cine).all()
    assert result.cine.max() > 0
    adapter = renderer.prepare_tensor(prepared, frames)
    scale = torch.tensor([0.8, 0.9, 1.1], dtype=torch.float64, requires_grad=True)
    table = adapter.materials().float()

    def score(value):
        return adapter(table, controls={"texture_scale": value}).cine.double().square().sum()

    gradient = torch.autograd.grad(score(scale), scale)[0]
    assert torch.isfinite(gradient).all() and (gradient.abs() > 0).all()
    for index in range(3):
        direction = torch.eye(3, dtype=torch.float64)[index] * 0.005
        fd = (score(scale.detach() + direction) - score(scale.detach() - direction)) / 0.01
        torch.testing.assert_close(gradient[index], fd, rtol=0.03, atol=1e-5)
    assert result.metadata()["texture"]
    assert all(
        v.elements is not None
        for v, _ in prepared.cache._entries.values()
        if hasattr(v, "elements")
    )
    reference = renderer.render(renderer.prepare(parts, materials, protocol, "cpu"), frames)
    assert not torch.equal(result.kspace, reference.kspace)
