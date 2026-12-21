"""Device projection, datatype conversion and CUDA graph replay, external-fixture skips explicit."""

import numpy as np
import pytest
import torch
from test_ecg_physics import fixture

from cardioforger.ecg.prepare import assemble_weights, save_prepared
from cardioforger.ecg.projector import ECGProjector


@pytest.mark.parametrize("precision", ("float64", "float32"))
def test_projector_cuda_graph_refreshes_voltage_without_mutation(tmp_path, precision):
    if not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    points, cells, sigma, config = fixture()
    weights = assemble_weights(points, cells, sigma, config)
    save_prepared(tmp_path / "weights", weights, config, provenance={})
    projector = ECGProjector(tmp_path / "weights", device="cuda", precision=precision)
    voltage = torch.arange(4, dtype=torch.float64, device="cuda") * 0.01
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(3):
            projector.project(voltage)
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        out = projector.project(voltage)
    for factor in (1, 2):
        voltage.copy_(torch.tensor([-0.08, -0.03, 0.02, 0.03], device="cuda") * factor)
        before = voltage.clone()
        graph.replay()
        expected = weights @ voltage.cpu().numpy()
        np.testing.assert_allclose(out.cpu(), expected, rtol=2e-5, atol=1e-12)
        assert torch.equal(before, voltage)
