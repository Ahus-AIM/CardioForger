"""Global attenuation calibration through the production discrete FMC adjoint."""

from types import SimpleNamespace as NS

import pytest
import torch
from test_imaging_us_fmc_autograd import inputs
from test_imaging_us_realism_propagation import Payload, engine

from cardioforger.imaging.us.realism_propagation import PropagationOperator
from cardioforger.imaging.us.tensor_acoustics import prepare_engine

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available(), reason="CUDA FMC attenuation adjoint"
)


@pytest.mark.parametrize("pressure,gaussian", [(False, False), (True, False), (True, True)])
def test_attenuation_fmc_exact_scalar_forward_and_finite_difference(pressure, gaussian):
    device = torch.device("cuda:0")
    original = engine(device, attenuation_db_cm_mhz=0.55)
    q, a, w, *_ = inputs(device)
    control = torch.tensor(0.55, device=device, dtype=torch.float64, requires_grad=True)

    def form(value):
        acoustic = prepare_engine(original, attenuation_db_cm_mhz=value)
        op = PropagationOperator(acoustic, NS(physical_transmit=1))
        frame = op.prepare_frame(q, a, pressure_boundary=Payload(w) if pressure else None)
        return frame._form_cuda(0)[0] if gaussian else frame.FMC

    actual = form(control)
    fixed = PropagationOperator(original, NS(physical_transmit=1)).prepare_frame(
        q, a, pressure_boundary=Payload(w) if pressure else None
    )
    expected = fixed._form_cuda(0)[0] if gaussian else fixed.FMC
    assert torch.equal(actual, expected)
    generator = torch.Generator(device=device).manual_seed(51)
    cotangent = torch.randn(actual.shape, device=device, dtype=actual.dtype, generator=generator)
    objective = (actual.conj() * cotangent).real.sum()
    gradient = torch.autograd.grad(objective, control)[0]
    step = 0.002
    difference = ((form(0.55 + step) - form(0.55 - step)).conj() * cotangent).real.sum() / (
        2 * step
    )
    assert gradient.abs() > 1e-6
    assert float(gradient) == pytest.approx(float(difference), rel=5e-3, abs=0.005)


def test_attenuation_through_complete_fixed_exposure_bmode():
    original = engine("cuda:0", attenuation_db_cm_mhz=0.55)
    # Place a single source exactly on a polar sample so the objective sees its
    # main lobe. The two-source fixture above intentionally retains interference
    # for the independent scalar/pressure/Gaussian RF tests.
    source = 6 * original.protocol.lines + original.protocol.lines // 2
    q = original.pixels[source : source + 1].clone()
    a = torch.ones(1, device=original.device)

    def image(value, exposure=None):
        acoustic = prepare_engine(original, attenuation_db_cm_mhz=value)
        frame = PropagationOperator(acoustic, NS(physical_transmit=1)).prepare_frame(q, a)
        polar = sum(
            acoustic.beamform(tx, frame.simulate_transmit(tx))
            for tx in range(acoustic.scheme.count)
        )
        envelope = acoustic.envelope(polar)
        exposure = 4 * acoustic.exposure_reference(envelope) if exposure is None else exposure
        return acoustic.bmode(envelope, exposure), exposure

    with torch.no_grad():
        initial, exposure = image(0.55)
        selected = initial.flatten().argmax()
    control = torch.tensor(0.55, device=original.device, dtype=torch.float64, requires_grad=True)
    display, _ = image(control, exposure)

    def objective(image):
        return image.flatten()[selected].double().square()

    assert 0.4 < float(display.detach().flatten()[selected]) < 0.95
    gradient = torch.autograd.grad(objective(display), control)[0]
    step = 0.003
    plus, _ = image(0.55 + step, exposure)
    minus, _ = image(0.55 - step, exposure)
    difference = (objective(plus) - objective(minus)) / (2 * step)
    assert gradient.abs() > 1e-6
    assert float(gradient) == pytest.approx(float(difference), rel=1e-2, abs=3e-5)


def test_chunked_offload_keeps_each_zero_source_amplitude_derivative():
    original = engine("cuda:0")
    q, a, *_ = inputs(original.device)
    q = q.repeat(3, 1)
    zero = a.repeat(3).zero_().requires_grad_()
    with torch.autograd.graph.save_on_cpu(pin_memory=True):
        frame = PropagationOperator(
            original, NS(physical_transmit=1), chunk_sources=2
        ).prepare_frame(q, zero)
        generator = torch.Generator(device=original.device).manual_seed(73)
        cotangent = torch.randn(
            frame.FMC.shape, device=original.device, dtype=frame.FMC.dtype, generator=generator
        )
        objective = (frame.FMC.conj() * cotangent).real.sum()
    actual = torch.autograd.grad(objective, zero)[0]
    one = torch.ones_like(zero, requires_grad=True)
    reference = PropagationOperator(original, NS(physical_transmit=1)).prepare_frame(q, one).FMC
    expected = torch.autograd.grad((reference.conj() * cotangent).real.sum(), one)[0]
    assert bool((actual != 0).all())
    torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-5)
