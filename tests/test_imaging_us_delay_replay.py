"""Combined delays replay exact arithmetic from immutable resident geometry."""

import pytest
import torch

from cardioforger.imaging.us import fmc_autograd as adj


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize("terms", ["chord", "screen", "both"])
def test_delay_replay_keeps_operation_order_and_coefficient_snapshot(dtype, terms):
    chord = torch.arange(10, dtype=torch.float64).reshape(2, 5) * 0.00321
    draws = torch.sin(chord.float() * 301)
    coefficients = [torch.tensor(value, dtype=dtype) for value in (-1.234e-5, 0.81, 2.123e-8)]
    delta, material, rms = coefficients
    expected = torch.zeros(2, 4, dtype=torch.float64)
    chief = torch.zeros(2, dtype=torch.float64)
    options = {}
    if terms in ("chord", "both"):
        expected += material * (chord[:, 1:] * delta).double()
        chief += material * (chord[:, 0] * delta).double()
        options.update(
            element_chord=chord[:, 1:].contiguous(), chief_chord=chord[:, 0].contiguous()
        )
    if terms in ("screen", "both"):
        expected += (draws[:, 1:] * rms).double()
        chief += (draws[:, 0] * rms).double()
        options.update(element_draw=draws[:, 1:].contiguous(), chief_draw=draws[:, 0].contiguous())
    replay = adj.MaterialDelayReplay(**options, delta_s=delta, material=material, rms=rms)
    tensors = [None] * 14
    tensors[5] = expected
    saved = [options.get("element_chord", draws)]
    plan = adj._delay_replay_plan(replay, tensors, saved)
    for coefficient in coefficients:
        coefficient.add_(123)
    actual, actual_chief = adj._replay_delays(saved, plan, expected.shape)
    assert torch.equal(actual, expected)
    assert torch.equal(actual_chief, chief)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA saved delay-basis version guards")
def test_delay_replay_checks_saved_basis_versions():
    basis = torch.ones(2, 4, device="cuda:0", dtype=torch.float64)
    chief = torch.ones(2, device="cuda:0", dtype=torch.float64)
    control = torch.tensor(1e-5, device="cuda:0", dtype=torch.float64, requires_grad=True)
    tensors = [torch.zeros(1, device="cuda:0") for _ in range(14)]
    tensors[0] = torch.zeros(2, 3, device="cuda:0")
    tensors[5], tensors[6] = basis * control, chief * control
    tensors[8] = torch.zeros(4, device="cuda:0")
    replay = adj.MaterialDelayReplay(
        element_chord=basis, chief_chord=chief, delta_s=control, material=1.0
    )
    descriptors = [
        adj.ScalarMaterialVJP(5, control, basis),
        adj.ScalarMaterialVJP(6, control, chief),
    ]
    value = adj.attach_impulse_adjoint(
        torch.zeros(1, device="cuda:0"),
        [[]],
        tensors,
        material_vjps=[descriptors],
        delay_replays=[replay],
    )
    basis.add_(1)
    with pytest.raises(RuntimeError, match="modified by an inplace operation"):
        value.sum().backward()
