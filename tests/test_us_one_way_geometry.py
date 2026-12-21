"""Exact transient geometry reuse; CUDA checks stay explicit without a device."""

from types import SimpleNamespace as NS

import pytest
import torch
from test_imaging_us_realism_propagation import Payload, engine

from cardioforger.imaging.us.one_way_geometry import cached_row_source
from cardioforger.imaging.us.realism_propagation import PropagationOperator


def test_cached_kernel_keeps_actual_pressure_operator():
    source = cached_row_source()
    assert "form_row_precomputed" in source
    assert "near=derivative/(float)(kref*re)" in source
    assert "double rj=ranges[s*E+j],re=ranges[s*E+e]" in source


@pytest.mark.skipif(
    not torch.cuda.is_available(), reason="CUDA unavailable; no CPU production fallback"
)
@pytest.mark.parametrize("pressure", [False, True])
def test_cached_rows_match_full_rf_and_source_adjoints(pressure):
    outputs, grads = [], []
    for policy in ("reference", "precompute"):
        e = engine("cuda:0")
        e.element_x.requires_grad_()
        e.fmc_geometry_execution = policy
        q = torch.tensor(
            [[0.001, 0.0002, 0.04], [-0.002, 0.001, 0.047]], device="cuda:0", requires_grad=True
        )
        a = torch.tensor([-0.7, 0.3], device="cuda:0", requires_grad=True)
        w = torch.tensor([[0.1, 0.2, 1.0], [0.2, 0.1, 0.8]], device="cuda:0", requires_grad=True)
        frame = PropagationOperator(e, NS(physical_transmit=1)).prepare_frame(
            q, a, **({"pressure_boundary": Payload(w)} if pressure else {})
        )
        rf = frame.simulate_transmit(0)
        inputs = (q, a, w) if pressure else (q, a)
        gradient = torch.autograd.grad(rf.abs().square().sum(), (*inputs, e.element_x))
        outputs.append(rf.detach())
        grads.append(gradient)
    torch.testing.assert_close(outputs[1], outputs[0], rtol=1e-5, atol=1e-7)
    for actual, expected in zip(grads[1], grads[0], strict=True):
        torch.testing.assert_close(actual, expected, rtol=2e-4, atol=1e-5)


@pytest.mark.skipif(
    not torch.cuda.is_available(), reason="CUDA unavailable; elementary kernel unverified"
)
def test_transient_elementary_matches_independent_geometry_oracle():
    from cardioforger.imaging.us.one_way_geometry import elementary_geometry

    points = torch.tensor([[0.001, 0.002, 0.04], [-0.003, 0.001, 0.05]], device="cuda:0")
    elements = torch.linspace(-0.004, 0.004, 4, device="cuda:0")
    ranges, ports = elementary_geometry(points, elements, 0.52)
    displacement = points.double()[:, None, :].expand(-1, len(elements), -1).clone()
    displacement[:, :, 0] -= elements.double()
    expected_ranges = displacement.square().sum(-1).sqrt()
    relative = (points[:, :1] - elements[None]) / expected_ranges.float()
    expected_ports = torch.sinc(0.52 * relative) * (0.05 / expected_ranges.float())
    torch.testing.assert_close(ranges, expected_ranges, rtol=1e-15, atol=1e-16)
    torch.testing.assert_close(ports, expected_ports, rtol=2e-6, atol=2e-7)
