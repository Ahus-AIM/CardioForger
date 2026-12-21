"""Effective spectral-family proof for the experimental cubic policy."""

from dataclasses import replace

import pytest
import torch
from test_imaging_us_realism_propagation import engine

from cardioforger.imaging.us.interpolation_policy import (
    cubic_correction,
    mark_scalar_gaussian,
    select_interpolator,
)
from cardioforger.imaging.us.tensor_acoustics import prepare_engine


def _prepared(**overrides):
    controls = dict(
        myocardial_power=torch.tensor(3.9, dtype=torch.float64, requires_grad=True),
        attenuation_db_cm_mhz=torch.tensor(0.3, dtype=torch.float64, requires_grad=True),
        receiver_rolloff_hz=torch.tensor(1.0e6, dtype=torch.float64, requires_grad=True),
    )
    controls.update(overrides)
    value = prepare_engine(engine(), **controls)
    mark_scalar_gaussian(value, controls)
    return value, controls


def test_scalar_generation_proof_keeps_trainable_responses_and_explicit_kb6():
    value, _ = _prepared()
    assert value.class_pulse.requires_grad and value.myocardial_transfer.requires_grad
    assert select_interpolator(value, "auto") == "cubic4"
    assert select_interpolator(value, "kb6") == "kb6"
    frequency, correction = cubic_correction(value)
    nu = frequency / (2 * value.protocol.sampling_rate_hz)
    expected = torch.exp(2j * torch.pi * nu * 6) / torch.sinc(nu).pow(4)
    torch.testing.assert_close(correction, expected.to(torch.complex64), rtol=0, atol=0)


@pytest.mark.parametrize("name", ["class_pulse", "myocardial_transfer"])
@pytest.mark.parametrize("change", ["replace", "inplace", "requires_grad"])
def test_actual_response_identity_version_and_gradient_state_are_required(name, change):
    value, _ = _prepared()
    response = getattr(value, name)
    if change == "replace":
        setattr(value, name, torch.ones_like(response, requires_grad=True))
    elif change == "inplace":
        with torch.no_grad():
            response.mul_(0)
    else:
        response.detach_()
    assert select_interpolator(value, "auto") == "kb6"


@pytest.mark.parametrize(
    "missing", ["myocardial_power", "attenuation_db_cm_mhz", "receiver_rolloff_hz"]
)
def test_partial_scalar_overrides_do_not_certify_inherited_arbitrary_arrays(missing):
    value, controls = _prepared()
    controls[missing] = None
    mark_scalar_gaussian(value, controls)
    assert select_interpolator(value, "auto") == "kb6"


@pytest.mark.parametrize(
    "controls",
    [
        {"myocardial_power": 4.5001},
        {"receiver_rolloff_hz": 1.3e6},
        {"attenuation_db_cm_mhz": 100.0},
    ],
)
def test_scalar_family_outside_the_qualified_envelope_keeps_kb6(controls):
    value, _ = _prepared(**controls)
    assert select_interpolator(value, "auto") == "kb6"


@pytest.mark.parametrize("power", [4.0, 4.5])
def test_extended_power_range_retains_explicit_reference(power):
    value, _ = _prepared(myocardial_power=power)
    assert select_interpolator(value, "auto") == "cubic4"
    assert select_interpolator(value, "kb6") == "kb6"


def test_protocol_replacement_and_inference_keep_kb6():
    value, _ = _prepared()
    value.protocol = replace(value.protocol, fractional_bandwidth=1.5)
    assert select_interpolator(value, "auto") == "kb6"
    with torch.inference_mode():
        value = prepare_engine(
            engine(), myocardial_power=3.9, attenuation_db_cm_mhz=0.3, receiver_rolloff_hz=0.8e6
        )
        mark_scalar_gaussian(
            value, dict(myocardial_power=3.9, attenuation_db_cm_mhz=0.3, receiver_rolloff_hz=0.8e6)
        )
        assert select_interpolator(value, "auto") == "kb6"


def test_nominal_gaussian_protocol_does_not_certify_arbitrary_arrays():
    value = engine()
    value.class_pulse = torch.ones_like(value.class_pulse, requires_grad=True)
    assert select_interpolator(value, "auto") == "kb6"
    with pytest.raises(ValueError, match="kb6 or auto"):
        select_interpolator(value, "cubic4")
