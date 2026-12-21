"""Image support must preserve raw APIs, pressure validation and circular tails."""

from dataclasses import replace
from types import SimpleNamespace

import pytest
import torch

from cardioforger.imaging.materials import default_config_path
from cardioforger.imaging.us.engine import USEngine
from cardioforger.imaging.us.pressure_boundary import PressureBoundarySources
from cardioforger.imaging.us.protocol import load_protocol
from cardioforger.imaging.us.realism_propagation import PropagationOperator


def setup(device):
    p = replace(
        load_protocol(default_config_path("us_realism_default.json")),
        elements=8,
        transmits=1,
        depth_gain="geometric",
        receive_noise_db=None,
    )
    e = USEngine(p, device)
    return e, PropagationOperator(e, SimpleNamespace(physical_transmit=1))


def test_cpu_and_grad_context_retain_original_state():
    e, op = setup("cpu")
    q = torch.tensor([[0.0, 0.0, 0.08], [0.0, 0.0, 0.22]])
    a = torch.ones(2)
    frame = op.prepare_frame(q, a, readout_only=True)
    assert frame.q is q
    assert frame.formation["readout_support"]["execution"] == "reference"
    assert e.protocol.depth_m == 0.15


CUDA = pytest.mark.skipif(
    not torch.cuda.is_available(), reason="CUDA readout support qualification"
)


@CUDA
def test_image_restriction_keeps_period_end_and_raw_frame_domains():
    _, op = setup("cuda:0")
    q = torch.tensor([[0.0, 0.0, 0.08], [0.0, 0.0, 0.22], [0.0, 0.0, 0.305]], device="cuda:0")
    a = torch.tensor([1.0, 0.1, 0.1], device="cuda:0")
    with torch.no_grad():
        raw = op.prepare_frame(q, a)
        image = op.prepare_frame(q, a, readout_only=True)
    assert raw.q is q and len(raw.q) == 3
    torch.testing.assert_close(image.q, q[[0, 2]])
    assert image.formation["readout_support"]["kept_sources"] == 2
    assert op.engine.classes == 8


@CUDA
def test_pressure_tail_reindexed_and_invalid_sources_not_hidden():
    _, op = setup("cuda:0")
    q = torch.tensor([[0.0, 0.0, 0.08], [0.0, 0.0, 0.22], [0.0, 0.0, 0.09]], device="cuda:0")
    a = torch.tensor([1.0, 0.0, 0.0], device="cuda:0")
    w = torch.tensor([[0.0, 0.0, 1.0], [0.0, 0.0, 2.0]], device="cuda:0")
    with torch.no_grad():
        result = op.prepare_frame(
            q, a, pressure_boundary=PressureBoundarySources(1, w), readout_only=True
        )
    assert len(result.q) == 2 and result.payload.source_start == 1
    torch.testing.assert_close(result.payload.coefficient_vectors, w[1:])
    a[1] = torch.nan
    with torch.no_grad(), pytest.raises(RuntimeError, match="nonfinite"):
        op.prepare_frame(q, a, pressure_boundary=PressureBoundarySources(1, w), readout_only=True)
    with pytest.raises(ValueError, match="Myocardial mask"):
        op.prepare_frame(
            q,
            a,
            myocardial_mask=torch.ones(2, dtype=torch.bool, device=q.device),
            readout_only=True,
        )


@CUDA
@pytest.mark.parametrize("change", ["spectrum", "transfer", "reference", "grad"])
def test_edited_responses_reference_and_requested_gradients_fall_back(change):
    e, op = setup("cuda:0")
    q = torch.tensor([[0.0, 0.0, 0.08], [0.0, 0.0, 0.22]], device="cuda:0")
    a = torch.ones(2, device=q.device)
    if change == "spectrum":
        e.class_pulse.mul_(0.9)
    elif change == "transfer":
        e.myocardial_transfer.mul_(0.9)
    elif change == "reference":
        e.fmc_geometry_execution = "reference"
    else:
        q.requires_grad_()
    with torch.no_grad():
        result = op.prepare_frame(q, a, readout_only=True)
    assert result.q is q
    assert result.formation["readout_support"]["execution"] == "reference"


@CUDA
def test_actual_image_iq_stays_close_and_full_rf_request_stays_canonical():
    e, op = setup("cuda:0")
    q = torch.tensor([[0.003, 0.0, 0.08], [0.0, 0.0, 0.22]], device="cuda:0")
    a = torch.tensor([1.0, 0.1], device=q.device)
    with torch.no_grad():
        raw = op.prepare_frame(q, a)
        image = op.prepare_frame(q, a, readout_only=True)
        reference = e.beamform(0, raw.simulate_transmit(0))
        candidate = e.beamform(0, image.simulate_transmit(0))
    assert len(raw.q) == 2 and len(image.q) == 1
    assert image.formation["readout_support"]["kept_sources"] == 1
    assert (candidate - reference).norm() / reference.norm() < 0.02
