"""Canonical history dispatch retains scanner parity and fitting gradients."""

import dataclasses

import torch
from test_imaging_mr import BOUNDS
from test_imaging_mr_cine_renderer import scene

from cardioforger.imaging.mr.cine_history_source import PreparedCineHistoryAcquisition
from cardioforger.imaging.renderers import MRRenderer


def test_prepare_tensor_history_matches_noisy_renderer_and_differentiates():
    parts, materials, frames, protocol = scene()
    protocol = dataclasses.replace(
        protocol, cine_history=dataclasses.replace(protocol.cine_history, checkpoint_history=True)
    )
    renderer = MRRenderer(0.01, BOUNDS, seed=9)
    prepared = renderer.prepare(parts, materials, protocol, "cpu")
    adapter = renderer.prepare_tensor(prepared, frames)
    assert isinstance(adapter, PreparedCineHistoryAcquisition)
    table = adapter.materials().float().requires_grad_()
    controls = adapter.controls()
    flip = controls["flip_deg"].detach().requires_grad_()
    controls["flip_deg"] = flip
    actual = adapter(table, controls=controls)
    reference = renderer.render(prepared, frames)
    # Includes the same two receive channels, configured scanner effects and
    # fixed seeded noise; dispatch must not substitute static bSSFP factors.
    torch.testing.assert_close(actual.kspace[0], reference.kspace, rtol=1e-6, atol=1e-7)
    torch.testing.assert_close(actual.cine, reference.cine, rtol=1e-6, atol=1e-7)
    actual.cine.square().mean().backward()
    myocardial_pd = table.grad[adapter.source.role_indices["myocardium"], 0]
    assert torch.isfinite(table.grad).all()
    assert myocardial_pd.abs() > 0
    assert torch.isfinite(flip.grad) and flip.grad.abs() > 0
    # Re-evaluation builds a fresh history graph from changed live controls.
    changed = adapter(table.detach(), controls={**controls, "flip_deg": flip.detach() + 1.0})
    assert not torch.equal(changed.kspace, actual.kspace.detach())


def test_history_realism_controls_match_finite_differences():
    parts, materials, frames, protocol = scene()
    renderer = MRRenderer(0.01, BOUNDS, seed=9)
    adapter = renderer.prepare_tensor(renderer.prepare(parts, materials, protocol, "cpu"), frames)
    names = ("noise_relative", "offres_offset_hz", "b1_scale", "coil_ring_radius_m")
    defaults = adapter.controls()
    controls = {key: defaults[key].detach().requires_grad_() for key in names}
    table = adapter.materials().float()

    def objective(overrides):
        return adapter(table, controls=overrides).cine.double().square().mean()

    gradients = torch.autograd.grad(objective(controls), tuple(controls.values()))
    for key, gradient in zip(names, gradients, strict=True):
        assert torch.isfinite(gradient) and gradient.abs() > 0
        # Native source precision is FP32 even for FP64 acquisition controls.
        step = max(abs(float(defaults[key])) * 0.005, 0.0001)
        plus = {k: value.detach() for k, value in controls.items()}
        minus = dict(plus)
        plus[key] = plus[key] + step
        minus[key] = minus[key] - step
        finite_difference = (objective(plus) - objective(minus)) / (2 * step)
        torch.testing.assert_close(gradient.double(), finite_difference, rtol=0.03, atol=1e-5)


def test_history_does_not_silently_accept_ignored_timing_controls():
    import pytest

    parts, materials, frames, protocol = scene()
    renderer = MRRenderer(0.01, BOUNDS, seed=9)
    adapter = renderer.prepare_tensor(renderer.prepare(parts, materials, protocol, "cpu"), frames)
    assert "tr_ms" not in adapter.controls()
    assert "tr_ms" in adapter.calibration_contract()["fixed_timing"]
    with pytest.raises(ValueError, match="History timing is fixed"):
        adapter(adapter.materials(), controls={"tr_ms": torch.tensor(2.0)})
