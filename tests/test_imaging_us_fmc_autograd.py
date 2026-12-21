"""Gradients of the discrete production FMC, independent finite differences."""

from types import SimpleNamespace as NS

import pytest
import torch
from test_imaging_us_realism_propagation import Payload, engine

from cardioforger.imaging.us.propagation import USReverberation
from cardioforger.imaging.us.realism_propagation import PropagationOperator

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA FMC adjoint required")


def inputs(device):
    q = torch.tensor([[0.0013, 0.0002, 0.0401], [-0.0021, 0.0004, 0.0513]], device=device)
    return [
        q,
        torch.tensor([-0.7, 0.45], device=device),
        torch.tensor([[0.12, 0.18, 1.0], [-0.3, 0.1, 0.8]], device=device),
        torch.full((2, 5), -2.3e-8, device=device, dtype=torch.float64),
        torch.full((2, 5), 0.8, device=device),
    ]


def form(e, xs, pressure, gaussian):
    q, a, w, delay, shadow = xs
    op = PropagationOperator(
        e,
        NS(physical_transmit=0 if gaussian else 1, myocardial_delay=1, receive_shadow=1),
        delay_provider=lambda q, x: delay,
        shadow_provider=lambda q, x: shadow,
    )
    frame = op.prepare_frame(
        q,
        a,
        pre_shadow_amplitude=a,
        pressure_boundary=Payload(w) if pressure else None,
        pre_shadow_pressure=Payload(w) if pressure else None,
    )
    return frame._form_cuda(0)[0] if gaussian else frame.FMC


@pytest.mark.parametrize("pressure,gaussian", [(False, False), (True, False), (True, True)])
def test_discrete_fmc_backward_finite_difference_and_exact_forward(pressure, gaussian):
    e = engine("cuda:0", reverberation=USReverberation(strength=0.15))
    base = inputs(e.device)
    xs = [t.clone().requires_grad_() for t in base]
    actual = form(e, xs, pressure, gaussian)
    frozen = form(e, base, pressure, gaussian)
    assert torch.equal(actual, frozen)
    generator = torch.Generator(device=e.device).manual_seed(12)
    cotangent = torch.randn(actual.shape, device=e.device, dtype=actual.dtype, generator=generator)

    def objective(values):
        return (form(e, values, pressure, gaussian).conj() * cotangent).real.sum()

    (actual.conj() * cotangent).real.sum().backward()
    probes = [
        (0, (0, 0), 2e-6),
        (0, (0, 1), 1e-5),
        (0, (0, 2), 2e-6),
        (1, (0,), 1e-3),
        (3, (0, 2), 5e-11),
        (4, (0, 2), 1e-3),
    ]
    if pressure:
        probes.append((2, (0, 2), 1e-3))
    if gaussian:
        probes.extend([(3, (0, 0), 5e-11), (4, (0, 0), 1e-3)])
    for k, index, step in probes:
        plus, minus = [t.clone() for t in base], [t.clone() for t in base]
        plus[k][index] += step
        minus[k][index] -= step
        finite_difference = float(objective(plus) - objective(minus)) / (2 * step)
        # FP32 weights/path casts bound useful FD steps; these perturbations stay
        # away from class-bin and pressure-visibility transitions.
        assert float(xs[k].grad[index]) == pytest.approx(finite_difference, rel=0.03, abs=0.02)


def test_zero_scalar_rows_keep_the_amplitude_derivative_and_chunk_graph():
    e = engine("cuda:0")
    q, a, *_ = inputs(e.device)
    a.zero_().requires_grad_()
    frame = PropagationOperator(e, NS(physical_transmit=1), chunk_sources=1).prepare_frame(q, a)
    assert torch.count_nonzero(frame.FMC) == 0
    generator = torch.Generator(device=e.device).manual_seed(24)
    cotangent = torch.randn(
        frame.FMC.shape, device=e.device, dtype=frame.FMC.dtype, generator=generator
    )
    (frame.FMC.conj() * cotangent).real.sum().backward()
    for row in range(len(q)):
        one = torch.zeros_like(a)
        one[row] = 1
        reference = PropagationOperator(e, NS(physical_transmit=1)).prepare_frame(q, one).FMC
        assert float(a.grad[row]) == pytest.approx(
            float((reference.conj() * cotangent).real.sum()), rel=1e-5
        )


def test_element_positions_and_class_pulses_keep_gradients():
    e = engine("cuda:0")
    q, a, *_ = inputs(e.device)
    e.element_x = e.element_x.clone().requires_grad_()
    e.class_pulse = e.class_pulse.clone().requires_grad_()
    frame = PropagationOperator(e, NS(physical_transmit=1)).prepare_frame(q, a)
    objective = frame.FMC.abs().square().sum()
    objective.backward()
    assert torch.isfinite(e.element_x.grad).all()
    assert torch.isfinite(e.class_pulse.grad).all()
    assert torch.count_nonzero(e.element_x.grad)
    assert torch.count_nonzero(e.class_pulse.grad)
    analytic = e.element_x.grad[0].item()
    original = e.element_x.detach().clone()
    step = 2e-6
    results = []
    for sign in (1, -1):
        e.element_x = original.clone()
        e.element_x[0] += sign * step
        results.append(
            PropagationOperator(e, NS(physical_transmit=1))
            .prepare_frame(q, a)
            .FMC.abs()
            .square()
            .sum()
            .item()
        )
    assert analytic == pytest.approx((results[0] - results[1]) / (2 * step), rel=0.03)


@pytest.mark.parametrize("value", [0.0, 0.4, 1.0])
def test_trainable_physical_strength_retains_endpoint_derivative(value):
    e = engine("cuda:0")
    q, a, *_ = inputs(e.device)
    strength = torch.tensor(value, device=e.device, requires_grad=True)
    rf = (
        PropagationOperator(e, NS(physical_transmit=strength))
        .prepare_frame(q, a)
        .simulate_transmit(0)
    )
    physical = (
        PropagationOperator(e, NS(physical_transmit=1)).prepare_frame(q, a).simulate_transmit(0)
    )
    legacy = e.simulate_transmit(0, q, a)
    # The endpoint difference is its own fixed cotangent, so this check
    # measures a positive RF norm instead of cancellation near zero/DC.
    weight = (physical - legacy).detach().conj()
    loss = (rf * weight).real.sum()
    (actual,) = torch.autograd.grad(loss, strength)
    assert float(actual) == pytest.approx(
        float(((physical - legacy) * weight).real.sum()), rel=1e-5
    )
    if value in (0, 1):
        assert torch.equal(rf, legacy if value == 0 else physical)


@pytest.mark.parametrize(
    "name,value",
    [
        ("myocardial_delay", 0.0),
        ("myocardial_delay", 0.4),
        ("receive_shadow", 0.0),
        ("receive_shadow", 0.5),
        ("receive_shadow", 1.0),
    ],
)
def test_trainable_material_shadow_strength_matches_discrete_finite_difference(name, value):
    e = engine("cuda:0")
    q, a, _, delay, shadow = inputs(e.device)
    shadow = shadow.clone()
    shadow[:, 0] = 0.65
    strength = torch.tensor(value, device=e.device, requires_grad=True)

    generator = torch.Generator(device=e.device).manual_seed(33)
    cotangent = torch.randn(
        (4, 4, e.samples // 2 + 1), device=e.device, dtype=torch.complex64, generator=generator
    )

    def objective(control):
        op = PropagationOperator(
            e,
            NS(physical_transmit=1, **{name: control}),
            delay_provider=lambda q, x: delay,
            shadow_provider=lambda q, x: shadow,
        )
        fmc = op.prepare_frame(q, a * shadow[:, 0].square(), pre_shadow_amplitude=a).FMC
        return (fmc.conj() * cotangent).real.sum()

    (analytic,) = torch.autograd.grad(objective(strength), strength)
    step = 0.005
    lower, upper = max(0, value - step), min(1, value + step)
    fd = (objective(upper) - objective(lower)) / (upper - lower)
    assert torch.isfinite(analytic)
    assert float(analytic) == pytest.approx(float(fd), rel=0.035, abs=0.02)


@pytest.mark.parametrize("tensor_screen", [False, True])
def test_local_screen_checkpoint_preserves_forward_and_all_first_derivatives(tensor_screen):
    from cardioforger.imaging.us.propagation import USAberration
    from cardioforger.imaging.us.tensor_acoustics import prepare_engine

    e = engine("cuda:0", aberration=USAberration(delay_rms_s=20e-9))
    q, a, *_ = inputs(e.device)
    outputs, gradients = [], []
    for checkpoint in (False, True):
        qq = q.clone().requires_grad_()
        rms = q.new_tensor(20e-9, requires_grad=True)
        ee = prepare_engine(e, aberration_rms_s=rms) if tensor_screen else e
        frame = PropagationOperator(
            ee, NS(physical_transmit=1), gradient_checkpoint=checkpoint, chunk_sources=1
        ).prepare_frame(qq, a)
        outputs.append(frame.FMC)
        variables = (qq, rms) if tensor_screen else (qq,)
        gradients.append(torch.autograd.grad(frame.FMC.abs().square().sum(), variables))
    assert torch.equal(outputs[0], outputs[1])
    for reference, actual in zip(*gradients, strict=True):
        torch.testing.assert_close(actual, reference, rtol=1e-6, atol=1e-7)


def test_forward_gaussian_support_keeps_signal_and_resolved_gradients():
    e = engine("cuda:0")
    # One resolved row, one row at square-underflow and one far outside the beam.
    q = torch.tensor([[0.001, 0, 0.08], [0.001, 0.0145, 0.08], [0.001, 0.1, 0.08]], device=e.device)
    a = torch.tensor([0.7, 0.5, 0.9], device=e.device)
    values, gradients = [], []
    for policy in ("full", "forward"):
        qq, aa = q.clone().requires_grad_(), a.clone().requires_grad_()
        frame = PropagationOperator(
            e, NS(physical_transmit=1), gradient_support=policy
        ).prepare_frame(qq, aa)
        values.append(frame.FMC)
        gradients.append(torch.autograd.grad(frame.FMC.abs().square().sum(), (qq, aa)))
    assert torch.equal(values[0], values[1])
    for reference, actual in zip(*gradients, strict=True):
        torch.testing.assert_close(actual, reference, rtol=1e-6, atol=1e-30)
