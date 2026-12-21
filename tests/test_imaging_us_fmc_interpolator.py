"""Per-graph interpolation selection includes count-zero and dense source VJPs."""

from unittest.mock import patch

import numpy as np
import pytest
import torch

from cardioforger.imaging.us import fmc_autograd

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA interpolation VJP")


@pytest.mark.parametrize("static_empty_layout", [False, True])
@pytest.mark.parametrize("requested", ["amplitude", "constants"])
def test_cubic_count_zero_vjp_and_interpolator_snapshot(requested, static_empty_layout):
    device = torch.device("cuda:0")
    q = torch.tensor([[0.001, 0.0002, 0.04], [-0.002, 0.0003, 0.05]], device=device)
    a = torch.tensor([-0.7, 0.45], device=device, requires_grad=requested == "amplitude")
    ex = torch.linspace(-0.00045, 0.00045, 4, device=device)
    constants = torch.tensor(
        [1540.0, 0.48, 1.0, 0.5, 0.2, 10000.0],
        device=device,
        dtype=torch.float64,
        requires_grad=requested == "constants",
    )
    tensors = (
        q,
        a,
        torch.ones(2, device=device),
        torch.zeros(2, dtype=torch.bool, device=device),
        torch.zeros_like(q),
        torch.zeros(2, 4, device=device, dtype=torch.float64),
        torch.zeros(2, device=device, dtype=torch.float64),
        torch.ones(2, 5, device=device),
        ex,
        torch.ones(65537, device=device),
        torch.zeros(2, device=device),
        torch.zeros(2, device=device),
        torch.zeros_like(q),
        constants,
    )
    rows = []
    offset = 0
    for j in range(4):
        r = 4 - j
        count = 2 * 2 * r * 1024
        launch = (
            np.int64(2),
            np.int32(4),
            np.int32(j),
            np.int32(j),
            np.int32(r),
            np.int32(1024),
            np.int32(2),
            np.int32(65537),
            np.int32(0),
            np.int32(0),
            np.float64(1540),
            np.float64(1e6),
            np.float32(0.48),
            np.float32(1),
            np.float32(0.5),
            np.float32(0.2),
            np.float64(10000),
        )
        rows.append((offset, count, launch))
        offset += count
    policy = {"interpolator": "cubic4"}
    output = fmc_autograd.attach_impulse_adjoint(
        torch.zeros(offset, device=device), [rows], tensors, interpolator=policy["interpolator"]
    )
    policy["interpolator"] = "kb6"
    selected = []
    get = fmc_autograd._material_kernel

    def inspect(*args, **kwargs):
        selected.append(kwargs["interpolator"])
        if static_empty_layout:
            args = (*args[:3], (2 if requested == "amplitude" else 8192, 0, 0, ()))
        return get(*args, **kwargs)

    variable = a if requested == "amplitude" else constants
    with patch.object(fmc_autograd, "_material_kernel", inspect):
        (gradient,) = torch.autograd.grad(output, variable, torch.ones_like(output))
    assert selected == ["cubic4"]
    assert torch.isfinite(gradient).all() and gradient.abs().max() > 0
    common_sum = torch.zeros(2, device=device, dtype=torch.float64)
    alpha_sum = torch.zeros((), device=device, dtype=torch.float64)
    for j in range(4):
        for e in range(j, 4):
            radius = (
                (q.double() - torch.stack([ex[j].double(), ex[j] * 0.0, ex[j] * 0.0]))
                .square()
                .sum(1)
            ).sqrt()
            receive = (
                (q.double() - torch.stack([ex[e].double(), ex[e] * 0.0, ex[e] * 0.0]))
                .square()
                .sum(1)
            ).sqrt()
            tx = torch.sinc(0.48 * (q[:, 0] - ex[j]) / radius.float()) * (0.05 / radius.float())
            rx = torch.sinc(0.48 * (q[:, 0] - ex[e]) / receive.float()) * (0.05 / receive.float())
            distance = (radius + receive).float()
            common = tx * rx * torch.exp(-distance + 0.5 * (0.5 * distance).square())
            common_sum += common.double()
            alpha_sum += (-a.detach() * common * distance).double().sum()
    expected = common_sum.float() if requested == "amplitude" else alpha_sum
    actual = gradient if requested == "amplitude" else gradient[2]
    torch.testing.assert_close(actual, expected, rtol=2e-6, atol=2e-6)
