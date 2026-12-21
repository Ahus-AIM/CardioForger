"""Weak elevation support keeps an explicit oracle and the retained-source VJP."""

import math
from types import SimpleNamespace

import pytest
import torch
from test_imaging_us_realism_propagation import engine

from cardioforger.imaging.us.pressure_boundary import PressureBoundarySources
from cardioforger.imaging.us.realism_propagation import PropagationOperator


@pytest.mark.parametrize("floor", [-1, 1, float("nan"), float("inf")])
def test_invalid_support_policy_fails(floor):
    with pytest.raises(ValueError, match="support floor"):
        PropagationOperator(engine(), elevation_power_floor=floor)


def test_calibration_and_full_gradient_reference_keep_untruncated_support():
    e = engine()
    e.fmc_elevation_power_floor = 1e-6
    assert PropagationOperator(e).elevation_power_floor == 1e-6
    assert PropagationOperator(e, calibration=True).elevation_power_floor == 0
    assert PropagationOperator(e, gradient_support="full").elevation_power_floor == 0
    assert PropagationOperator(e, elevation_power_floor=0).elevation_power_floor == 0


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA elevation-support VJP")
def test_small_scalar_and_directed_sources_keep_gradients_and_reference():
    e = engine("cuda:0", elevation_focus_m=0.08, elevation_waist_m=0.002)
    config = SimpleNamespace(physical_transmit=1)

    def evaluate(floor, offset=0.0, derivatives=True):
        q = torch.tensor(
            [
                [0.001, 0, 0.04],
                [-0.003, 0.001, 0.065],
                [0.002, 0.001, 0.07],
                [0.002, 0.007, 0.08],
                [0, 0.008, 0.08],
            ],
            device="cuda:0",
            requires_grad=derivatives,
        )
        a = q.new_tensor([0.7 + offset, -0.4, 0.3, 1, -0.5], requires_grad=derivatives)
        w = q.new_tensor([[0.1, 0.2, 1], [0.2, 0.1, 1], [-0.4, 0.2, -1]], requires_grad=derivatives)
        op = PropagationOperator(e, config, elevation_power_floor=floor)
        frame = op.prepare_frame(q, a, pressure_boundary=PressureBoundarySources(2, w))
        loss = frame.FMC.abs().square().mean()
        gradients = torch.autograd.grad(loss, (q, a, w)) if derivatives else None
        return frame.FMC.detach(), loss.detach(), gradients, frame.formation

    reference, _, expected, _ = evaluate(0)
    result, _, actual, formation = evaluate(1e-6)
    assert torch.linalg.vector_norm(result - reference) / torch.linalg.vector_norm(reference) < 1e-5
    assert formation["scalar"]["source_rows_skipped_lens_floor"] == 2
    assert formation["pressure"]["source_rows_skipped_lens_floor"] == 2
    for got, want in zip(actual, expected, strict=True):
        assert torch.isfinite(got).all()
        assert torch.linalg.vector_norm(got - want) <= 0.01 * torch.linalg.vector_norm(want) + 1e-7
    assert torch.count_nonzero(actual[0][3:]) == 0
    h = 0.002
    finite = (evaluate(1e-6, h, False)[1] - evaluate(1e-6, -h, False)[1]) / (2 * h)
    torch.testing.assert_close(actual[1][0], finite, rtol=0.01, atol=1e-7)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA elevation-cutoff boundary")
def test_crossing_support_boundary_has_only_a_weak_signal_jump():
    e = engine("cuda:0", elevation_focus_m=0.08, elevation_waist_m=0.002)
    boundary = 0.002 * math.sqrt(-math.log(1e-6) / 2)
    outputs = []
    omitted = []
    for offset in (-1e-6, 1e-6):
        q = torch.tensor(
            [[0, 0, 0.04], [0.002, boundary + offset, 0.08]],
            device="cuda:0",
            requires_grad=True,
        )
        frame = PropagationOperator(
            e, SimpleNamespace(physical_transmit=1), elevation_power_floor=1e-6
        ).prepare_frame(q, torch.ones(2, device=q.device))
        (gradient,) = torch.autograd.grad(frame.FMC.abs().square().mean(), (q,))
        assert torch.isfinite(gradient).all()
        outputs.append(frame.FMC.detach())
        omitted.append(frame.formation["source_rows_skipped_lens_floor"])
    assert omitted == [0, 1]
    assert (outputs[1] - outputs[0]).norm() / outputs[0].norm() < 1e-5
