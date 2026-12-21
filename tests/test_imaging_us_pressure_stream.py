"""Directed pressure tiles preserve physical rows and source/material adjoints."""

from types import SimpleNamespace

import pytest
import torch
from test_imaging_us_realism_propagation import Payload, engine

from cardioforger.imaging.us.realism_propagation import PropagationOperator
from cardioforger.imaging.us.tensor_acoustics import prepare_engine


@pytest.mark.skipif(
    not torch.cuda.is_available(), reason="CUDA pressure row streaming qualification"
)
@pytest.mark.parametrize("tile", [1, 3, 8])
@pytest.mark.parametrize("values", [(0.3, 0.4), (0.0, 0.0)])
def test_streamed_directed_rows_preserve_mixed_fmc_and_gradients(tile, values):
    torch.manual_seed(19)
    device = "cuda:0"
    controls = tuple(
        torch.tensor(value, dtype=torch.float64, device=device, requires_grad=True)
        for value in values
    )
    e = prepare_engine(
        engine(device), reverberation_strength=controls[0], reverberation_decay=controls[1]
    )
    e.stream_pressure_rows = True
    e.pressure_row_tile = tile
    q = torch.tensor([[0.001, 0, 0.04], [-0.002, 0.001, 0.05]], device=device, requires_grad=True)
    amplitude = torch.tensor([-0.7, 0.3], device=device, requires_grad=True)
    W = torch.tensor([[0.3, 0.2, 1], [0.1, -0.4, 0.5]], device=device, requires_grad=True)

    def form():
        return (
            PropagationOperator(e, SimpleNamespace(physical_transmit=1))
            .prepare_frame(q, amplitude, pressure_boundary=Payload(W))
            .FMC
        )

    actual = form()
    e.stream_pressure_rows = False
    expected = form()
    assert not torch.equal(actual, actual.transpose(0, 1))
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    gradient = torch.randn_like(actual)
    a = torch.autograd.grad(actual, (q, amplitude, W, *controls), gradient, retain_graph=True)
    b = torch.autograd.grad(expected, (q, amplitude, W, *controls), gradient)
    for first, second in zip(a, b, strict=True):
        torch.testing.assert_close(first, second, rtol=3e-5, atol=3e-4)


def test_auto_streams_only_large_banks_and_retains_explicit_reference():
    from cardioforger.imaging.us.pressure_stream import should_stream_pressure

    e = SimpleNamespace(classes=8, samples=8192)
    assert not should_stream_pressure(e, 16)
    assert should_stream_pressure(e, 96)
    e.stream_pressure_rows = False
    assert not should_stream_pressure(e, 96)
    e.stream_pressure_rows = True
    assert should_stream_pressure(e, 16)
    e.stream_pressure_rows = "invalid"
    with pytest.raises(ValueError, match="stream_pressure_rows"):
        should_stream_pressure(e, 16)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA directed pressure oracle")
def test_multisource_pressure_tiles_preserve_complex_rf_and_source_gradients():
    torch.manual_seed(20261030)
    e = engine("cuda:0")
    q = (torch.rand(128, 3, device="cuda:0") * 0.01).requires_grad_()
    with torch.no_grad():
        q[:, 1] *= 0.1
        q[:, 2] += 0.04
    vectors = torch.randn_like(q, requires_grad=True)
    amplitude = torch.zeros(128, device="cuda:0")
    e.pressure_row_tile = 1
    e.stream_pressure_rows = False
    frame = PropagationOperator(e, SimpleNamespace(physical_transmit=1)).prepare_frame(
        q, amplitude, pressure_boundary=Payload(vectors)
    )
    expected = frame._form_cuda(None, kind="pressure")[0]
    e.stream_pressure_rows = True
    actual = frame._form_cuda(None, kind="pressure")[0]
    scale = expected.abs().max().clamp_min(1e-20)
    assert float((actual - expected).norm() / expected.norm()) < 1e-5
    assert float((actual - expected).abs().max() / scale) < 1e-5
    seed = torch.randn_like(actual)
    reference_gradients = torch.autograd.grad(expected, (q, vectors), seed, retain_graph=True)
    actual_gradients = torch.autograd.grad(actual, (q, vectors), seed)
    for ref, candidate in zip(reference_gradients, actual_gradients, strict=True):
        assert float((ref - candidate).norm() / ref.norm().clamp_min(1e-20)) < 3e-5
        assert float((ref - candidate).abs().max() / ref.abs().max().clamp_min(1e-20)) < 3e-5
