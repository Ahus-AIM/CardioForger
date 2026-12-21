"""Conditional PD/noise cache must match actual history and reject stale physics."""

import dataclasses

import pytest
import torch
from test_imaging_mr import BOUNDS
from test_imaging_mr_cine_renderer import scene

from cardioforger.imaging.mr.cine_pd_cache import prepare_pd_cache
from cardioforger.imaging.renderers import MRRenderer


@pytest.mark.parametrize("device", ["cpu", "cuda:0"])
@pytest.mark.parametrize("channels", [1, 2])
@pytest.mark.parametrize("matrix", [(4, 4), (5, 7)])
def test_pd_cache_changed_densities_noise_and_gradients_match_native(channels, matrix, device):
    if device.startswith("cuda") and not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    parts, materials, frames, protocol = scene()
    protocol = dataclasses.replace(
        protocol,
        matrix=matrix,
        views_per_segment=matrix[0],
        coils=dataclasses.replace(protocol.coils, count=channels),
    )
    renderer = MRRenderer(0.01, BOUNDS, seed=9)
    adapter = renderer.prepare_tensor(renderer.prepare(parts, materials, protocol, device), frames)
    table = adapter.materials().float()
    controls = adapter.controls()
    cache, reference = prepare_pd_cache(adapter, table, controls=controls)
    baseline = cache(table, controls=controls)
    torch.testing.assert_close(baseline.kspace, reference.kspace[0], rtol=0, atol=0)
    table = table.clone()
    table[:, 0] = table[:, 0] * 0.91 + 0.015  # includes zero-reference-PD roles
    table.requires_grad_()
    controls = {**controls, "noise_relative": (controls["noise_relative"] * 0.73).requires_grad_()}
    cached = cache(table, controls=controls)
    native = adapter(table, controls=controls)

    def compare(actual, expected, *, gradient=False):
        if device == "cpu":
            torch.testing.assert_close(
                actual,
                expected,
                rtol=1e-4 if gradient else 1e-5,
                atol=1e-6 if gradient else 2e-7,
            )
        else:
            # CUDA inference uses fast transcendental/transport math;
            # native autograd uses Torch. Keep the established 1e-3 peak/L2 gate.
            delta = actual.detach() - expected.detach()
            assert delta.abs().max() / expected.detach().abs().max().clamp_min(1e-12) <= 1e-3
            assert delta.norm() / expected.detach().norm().clamp_min(1e-12) <= 1e-3

    compare(cached.kspace, native.kspace[0])
    compare(cached.cine, native.cine)
    inputs = (table, controls["noise_relative"])
    cg = torch.autograd.grad(cached.cine.square().mean(), inputs)
    ng = torch.autograd.grad(native.cine.square().mean(), inputs)
    compare(cg[0][:, 0], ng[0][:, 0], gradient=True)
    compare(cg[1], ng[1], gradient=True)
    with pytest.raises(ValueError, match="regenerate"):
        cache(table, controls={**controls, "flip_deg": controls["flip_deg"] + 1})
    changed = table.detach().clone()
    changed[:, 1] *= 1.01
    with pytest.raises(ValueError, match="regenerate"):
        cache(changed, controls=controls)


def test_pd_cache_detects_buffer_mutation():
    parts, materials, frames, protocol = scene()
    renderer = MRRenderer(0.01, BOUNDS, seed=9)
    adapter = renderer.prepare_tensor(renderer.prepare(parts, materials, protocol, "cpu"), frames)
    table, controls = adapter.materials().float(), adapter.controls()
    cache, _ = prepare_pd_cache(adapter, table, controls=controls)
    cache.basis.add_(1)
    with pytest.raises(RuntimeError, match="mutated"):
        cache(table, controls=controls)
