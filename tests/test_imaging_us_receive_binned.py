"""Receive partitioning preserves RF, window edges and partial-chunk ownership."""

import pytest
import torch
from test_imaging_us import small_protocol

from cardioforger.imaging.us.engine import USEngine
from cardioforger.imaging.us.fused import deposit_impulses
from cardioforger.imaging.us.receive_binned import BinnedReceive

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA receive accumulation")


@pytest.mark.parametrize("power", [False, True])
@pytest.mark.parametrize("index", [0, 1])
def test_partial_empty_and_outside_halo_chunks_keep_direct_impulses(power, index):
    if index >= torch.cuda.device_count():
        pytest.skip("needs a second CUDA device")
    device = f"cuda:{index}"
    generator = torch.Generator(device=device).manual_seed(714)
    n, elements, samples = 33005, 9, 2048
    classes = 3 if power else 1
    points = torch.rand((n, 3), device=device, generator=generator) * 0.08 - 0.015
    path = points[:, 2].abs() - 0.02
    gain = torch.randn(n, device=device, generator=generator)
    gain[::3] = 0
    element_x = torch.linspace(-0.01, 0.01, elements, device=device)
    constants = (1540.0, 20e6, 0.4, 0.05, 10.0, 2.0, 0.3, int(power))
    # Deliberately undersized halo: every escaping contribution must still be deposited.
    workspace = BinnedReceive(65536, samples, elements, classes, 0, 1540, 20e6, device)
    pointers = tuple(x.data_ptr() for x in (workspace.counts, workspace.offsets, workspace.order))
    stream = torch.cuda.Stream(device=device)
    stream.wait_stream(torch.cuda.current_stream(device))
    with torch.cuda.stream(stream):
        before = points.clone()
        for count in (n, 17, 0, 4097):
            actual = torch.zeros(classes * elements * samples, device=device)
            expected = torch.zeros_like(actual)
            args = (points[:count], path[:count], gain[:count], element_x)
            workspace.add(actual, *args, constants=constants)
            deposit_impulses(expected, *args, samples=samples, classes=classes, constants=constants)
            assert (actual - expected).abs().max() <= 2e-5 * expected.abs().max()
            assert torch.equal(points, before)
        empty = torch.zeros(classes * elements * samples, device=device)
        workspace.add(empty, points, path, torch.zeros_like(gain), element_x, constants=constants)
        assert torch.count_nonzero(empty) == 0
    stream.synchronize()
    assert pointers == tuple(
        x.data_ptr() for x in (workspace.counts, workspace.offsets, workspace.order)
    )


@pytest.mark.parametrize("power", [False, True])
@pytest.mark.parametrize("harmonic", [False, True])
def test_binned_engine_keeps_torch_receive_rf(power, harmonic):
    changes = {"attenuation_model": "power_law" if power else "centre_frequency"}
    if harmonic:
        changes["imaging"] = "tissue_harmonic"
    protocol = small_protocol(**changes)
    device = "cuda:0"
    generator = torch.Generator(device=device).manual_seed(716)
    positions = torch.rand((4099, 3), generator=generator, device=device) * 0.08
    positions[:, :2] -= 0.04
    amplitude = torch.randn(len(positions), generator=generator, device=device)
    reference = USEngine(protocol, device, deposit="torch")
    candidate = USEngine(protocol, device, receive_accumulation="binned", fused_chunk=4096)
    for tx in range(2):
        actual = candidate.simulate_transmit(tx, positions, amplitude)
        expected = reference.simulate_transmit(tx, positions, amplitude)
        assert (actual - expected).abs().max() <= 1e-4 * expected.abs().max()
    assert candidate._receive_workspace is not None
