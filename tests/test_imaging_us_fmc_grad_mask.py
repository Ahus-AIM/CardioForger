"""Requested-only FMC cotangents retain the all-output reference derivatives."""

from types import SimpleNamespace as NS
from unittest.mock import patch

import pytest
import torch
from test_imaging_us_fmc_autograd import inputs
from test_imaging_us_realism_propagation import Payload, engine

from cardioforger.imaging.us import fmc_autograd
from cardioforger.imaging.us.realism_propagation import PropagationOperator
from cardioforger.imaging.us.tensor_acoustics import prepare_engine

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA FMC cotangent mask")


@pytest.mark.parametrize(
    "pressure,gaussian,material_and_elements",
    [(False, False, False), (True, False, False), (True, True, False), (True, True, True)],
)
def test_requested_cotangents_match_all_inputs_reference(pressure, gaussian, material_and_elements):
    original = engine("cuda:0")
    base = inputs(original.device)
    attach = fmc_autograd.attach_impulse_adjoint

    def evaluate(all_inputs):
        q, a, w, delay, shadow = [value.clone() for value in base]
        q.requires_grad_()
        a.requires_grad_()
        requested = [q, a]
        acoustic = original
        if pressure:
            w.requires_grad_()
            requested.append(w)
        if material_and_elements:
            alpha = torch.tensor(0.55, device=q.device, dtype=torch.float64, requires_grad=True)
            acoustic = prepare_engine(original, attenuation_db_cm_mhz=alpha)
            acoustic.element_x = acoustic.element_x.clone().requires_grad_()
            requested.extend((alpha, acoustic.element_x))

        def reference(bank, records, values, **_options):
            return attach(bank, records, values, all_inputs=all_inputs)

        with patch.object(fmc_autograd, "attach_impulse_adjoint", reference):
            frame = PropagationOperator(
                acoustic,
                NS(physical_transmit=1, myocardial_delay=1, receive_shadow=1),
                delay_provider=lambda q, ex: delay[: len(q)],
                shadow_provider=lambda q, ex: shadow[: len(q)],
                chunk_sources=1,
            ).prepare_frame(
                q,
                a,
                pre_shadow_amplitude=a,
                pressure_boundary=Payload(w) if pressure else None,
                pre_shadow_pressure=Payload(w) if pressure else None,
            )
            value = frame._form_cuda(0)[0] if gaussian else frame.FMC
        generator = torch.Generator(device=q.device).manual_seed(81)
        cotangent = torch.randn(
            value.shape, device=q.device, dtype=value.dtype, generator=generator
        )
        gradients = torch.autograd.grad((value.conj() * cotangent).real.sum(), requested)
        return value.detach(), gradients

    selected_value, selected_gradients = evaluate(False)
    reference_value, reference_gradients = evaluate(True)
    assert torch.equal(selected_value, reference_value)
    for selected, reference in zip(selected_gradients, reference_gradients, strict=True):
        torch.testing.assert_close(selected, reference, rtol=1e-5, atol=1e-5)
