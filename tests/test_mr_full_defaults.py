"""Default scanner effects survive preparation and retain tensor derivatives."""

import dataclasses

import pytest
import torch
from test_imaging_mr import BOUNDS, PLANE, phantom

from cardioforger.imaging.materials import default_config_path
from cardioforger.imaging.mr.protocol import MRPlane, load_protocol
from cardioforger.imaging.renderers import MRRenderer


@pytest.mark.parametrize(
    "name",
    [
        "mr_bssfp_cine_default",
        "mr_bssfp_cine_flow_default",
        "mr_bssfp_cine_lagrangian_default",
        "mr_bssfp_cine_modern",
        "mr_pc_default",
    ],
)
def test_full_default_and_explicit_reference(name):
    protocol = load_protocol(default_config_path(name + ".json"))
    reference = load_protocol(default_config_path(name + "_reference.json"))
    assert protocol.noise_relative > 0
    assert protocol.coils.count == 8 and protocol.coils.geometry == "loop"
    assert not protocol.off_resonance.is_zero
    assert protocol.chemical_shift.enabled
    assert not protocol.susceptibility.is_zero
    assert not protocol.excitation.is_identity
    assert reference.coils is None and reference.off_resonance is None
    assert reference.matrix == protocol.matrix
    assert reference.flow == protocol.flow
    assert reference.lagrangian == protocol.lagrangian
    assert reference.pc == protocol.pc


@pytest.mark.parametrize(
    "device",
    [
        "cpu",
        pytest.param(
            "cuda:0",
            marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable"),
        ),
    ],
)
def test_default_effects_production_tensor_parity_and_fresh_gradients(device):
    protocol = dataclasses.replace(
        load_protocol(default_config_path("mr_bssfp_cine_default.json")),
        matrix=(16, 16),
        fov_m=(0.06, 0.06),
        slice_subsamples=3,
        plane=MRPlane(**PLANE),
        phases=2,
        start_time_s=0.0,
        phase_duration_s=0.016,
        views_per_segment=16,
    )
    mesh, materials, frames = phantom([0.0001 * i for i in range(9)], device)
    renderer = MRRenderer(0.005, BOUNDS, seed=3)
    prepared = renderer.prepare(mesh, materials, protocol, device)
    adapter = renderer.prepare_tensor(prepared, frames)
    reference = renderer.render(prepared, frames)
    for changed in (False, True):
        table = adapter.materials().requires_grad_()
        controls = adapter.controls()
        names = ("noise_relative", "offres_offset_hz", "b1_scale", "coil_ring_radius_m")
        fitted = {
            key: (controls[key] * (1.01 if changed else 1)).detach().requires_grad_()
            for key in names
        }
        result = adapter(table, controls=fitted)
        if not changed:
            expected = torch.as_tensor(reference.kspace, device=device)
            error = result.kspace[0] - expected
            assert error.abs().max() / expected.abs().max() <= 1e-6
            expected_image = torch.as_tensor(reference.cine, device=device)
            assert (result.cine - expected_image).abs().max() / expected_image.max() <= 1e-6
        gradients = torch.autograd.grad(result.cine.square().mean(), (table, *fitted.values()))
        assert all(torch.isfinite(value).all() and value.abs().max() > 0 for value in gradients)
