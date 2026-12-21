"""Global packing preserves the per-chunk RF and tangent oracle."""

from types import SimpleNamespace as NS

import pytest
import torch
from test_imaging_us_realism_propagation import engine

from cardioforger.imaging.us.formation_support import formation_chunks
from cardioforger.imaging.us.pressure_boundary import PressureBoundarySources
from cardioforger.imaging.us.realism_propagation import PropagationOperator


@pytest.mark.parametrize("pressure", [False, True])
@pytest.mark.parametrize("support", ["empty", "all", "partial"])
def test_support_keeps_source_order_mask_vectors_and_material_bases(pressure, support):
    e = engine()
    op = PropagationOperator(e, chunk_sources=2)
    q = torch.tensor([[i * 0.001, 0, 0.05] for i in range(9)])
    a = torch.arange(1.0, 10.0)
    w = torch.stack((a, -a, a / 2), dim=1)
    mask = a.remainder(2).bool()
    expected = torch.arange(9)
    if support == "empty":
        q[:, 2] *= -1
        expected = expected[:0]
    if support == "partial":
        q[1::2, 2] *= -1
        expected = expected[::2]
    control = torch.tensor(0.0, requires_grad=True)
    basis = w if pressure else a
    chunks = list(
        formation_chunks(
            op,
            q,
            a,
            mask,
            w,
            None,
            torch.zeros(6),
            (pressure, ((4 if pressure else 1, control, basis),)),
        )
    )
    indices = torch.cat([c[2] for c in chunks])
    assert torch.equal(indices, expected)
    for values, specs, ids, *_ in chunks:
        assert torch.equal(values[0], q[ids])
        assert torch.equal(values[1], a[ids])
        assert torch.equal(values[2], mask[ids])
        assert torch.equal(values[3], w[ids])
        assert torch.equal(specs[0][2], basis[ids])
        assert len(ids) <= 2
    assert sum(c[3] for c in chunks) == 9 - len(expected)


def test_detached_zero_material_basis_and_full_geometry_tangents_stay_supported():
    e = engine(elevation_focus_m=0.08, elevation_waist_m=0.002)
    op = PropagationOperator(e, gradient_support="full")
    q = torch.tensor([[0, 0, 0.05], [0, 0.1, 0.08]], requires_grad=True)
    zero = torch.zeros(2)
    control = torch.tensor(0.0, requires_grad=True)
    values, specs, ids, *_ = next(
        formation_chunks(
            op,
            q,
            zero,
            zero.bool(),
            torch.zeros_like(q),
            None,
            torch.zeros(6),
            (False, ((1, control, torch.ones(2)),)),
        )
    )
    assert ids.tolist() == [0, 1]
    assert values[0].requires_grad
    assert values[4].requires_grad
    assert torch.equal(specs[0][2], torch.ones(2))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA formation comparison")
@pytest.mark.parametrize("pressure", [False, True])
@pytest.mark.parametrize("gradients", [False, True])
@pytest.mark.parametrize("gradient_support", ["forward", "full"])
def test_global_multichunk_rf_and_all_gradients_match_reference(
    pressure, gradients, gradient_support
):
    e = engine("cuda:0", elevation_focus_m=0.08, elevation_waist_m=0.002)
    outputs, derivatives, metadata = [], [], []
    for policy in ("chunk_reference", "global"):
        q = torch.tensor(
            [[0.001 * (i % 3), 0, 0.04 + i * 0.001] for i in range(17)], device=e.device
        )
        q[1::2, 2] *= -1
        q[2, 1] = 0.1
        q.requires_grad_(gradients)
        a = torch.linspace(-0.7, 0.6, len(q), device=e.device).requires_grad_(gradients)
        w = torch.stack((a[3:] / 3, a[3:] / 2, -a[3:]), 1)
        if gradients:
            # An exactly zero fitted scalar must keep a nonzero RF tangent.
            a = a * 0
        delay = torch.tensor(0.3, device=e.device, requires_grad=gradients)
        shadow = torch.tensor(0.7, device=e.device, requires_grad=gradients)
        op = PropagationOperator(
            e,
            NS(physical_transmit=1, myocardial_delay=delay, receive_shadow=shadow),
            chunk_sources=3,
            support_execution=policy,
            gradient_support=gradient_support,
            delay_provider=lambda points, x: points[:, 2:3].double().expand(-1, len(x)) * 1e-6,
            shadow_provider=lambda points, x: torch.exp(
                -points[:, 2:3] * (1 + torch.arange(len(x) + 1, device=points.device)[None] / 10)
            ),
        )
        frame = op.prepare_frame(
            q,
            a,
            pre_shadow_amplitude=a,
            pressure_boundary=PressureBoundarySources(3, w) if pressure else None,
            pre_shadow_pressure=PressureBoundarySources(3, w) if pressure else None,
        )
        value = frame.FMC
        outputs.append(value.detach())
        metadata.append(frame.formation["scalar"] if pressure else frame.formation)
        if gradients:
            cotangent = torch.linspace(-1, 1, value.numel(), device=e.device).reshape(value.shape)
            derivatives.append(
                torch.autograd.grad(
                    (value.real * cotangent).sum(),
                    (q, a, w, delay, shadow) if pressure else (q, a, delay, shadow),
                )
            )
    torch.testing.assert_close(outputs[1], outputs[0], rtol=1e-5, atol=1e-6)
    assert metadata[1]["formation_row_launches"] < metadata[0]["formation_row_launches"]
    if gradients:
        for actual, expected in zip(derivatives[1], derivatives[0], strict=True):
            torch.testing.assert_close(actual, expected, rtol=2e-5, atol=2e-5)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA formation graph lifetime")
def test_repeat_optimizer_graph_and_empty_support():
    e = engine("cuda:0")
    control = torch.tensor(0.0, device=e.device, requires_grad=True)
    op = PropagationOperator(e, NS(physical_transmit=1), chunk_sources=1)
    for _ in range(2):
        q = torch.tensor([[0, 0, 0.04], [0, 0, -0.04]], device=e.device)
        a = control * torch.ones(2, device=e.device)
        frame = op.prepare_frame(q, a)
        derivative = torch.autograd.grad(frame.FMC.real.sum(), control)[0]
        assert derivative.abs() > 0
        assert frame.formation["source_rows_retained"] == 1
    with torch.no_grad():
        frame = op.prepare_frame(q, torch.zeros_like(a))
        assert torch.count_nonzero(frame.FMC) == 0
        assert frame.formation["formation_row_launches"] == 0


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA compact zero material tangent")
@pytest.mark.parametrize("pressure", [False, True])
def test_detached_zero_descriptor_matches_dense_tangent_across_kinds(pressure):
    e = engine("cuda:0")
    q = torch.tensor([[0.001, 0, 0.04], [0.002, 0, 0.05]], device=e.device)
    basis = torch.tensor([-0.7, 0.5], device=e.device)
    vectors = torch.stack((basis / 3, basis / 2, -basis), 1)
    derivatives = []
    for compact in (False, True):
        control = torch.tensor(0.0, device=e.device, requires_grad=True)
        a = basis if pressure else control * basis
        w = control * vectors if pressure else None
        op = PropagationOperator(e, NS(physical_transmit=1), chunk_sources=1)
        if compact:
            op.source_material_vjps = (
                (4 if pressure else 1, control, vectors if pressure else basis),
            )
            a = a.detach()
            w = w.detach() if w is not None else None
        frame = op.prepare_frame(
            q, a, pressure_boundary=PressureBoundarySources(0, w) if pressure else None
        )
        derivatives.append(torch.autograd.grad(frame.FMC.real.sum(), control)[0])
    torch.testing.assert_close(derivatives[1], derivatives[0], rtol=2e-5, atol=2e-5)
    if not pressure:
        assert derivatives[1].abs() > 0
