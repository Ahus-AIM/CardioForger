"""Live calibration maps and channel covariance on the production CUDA path."""

import pytest
import torch
from test_imaging_mr import BOUNDS, make_protocol, phantom
from test_mr_calibration_controls import _maps, _world_receive_maps

from cardioforger.imaging.renderers import MRRenderer


@pytest.mark.skipif(
    not torch.cuda.is_available(), reason="CUDA unavailable for calibration map qualification"
)
def test_cuda_world_maps_and_receiver_factor_joint_fd():
    device = "cuda:0"
    protocol = make_protocol(
        phases=1,
        matrix=[6, 6],
        views_per_segment=6,
        noise_relative=0.02,
        coils={"count": 2, "geometry": "gaussian", "ring_radius_m": 0.09, "sigma_m": 0.06},
        off_resonance={"offset_hz": 12},
        excitation={"b1_scale": 0.9, "minimum": 0.1, "maximum": 3},
    )
    mesh, materials, frames = phantom([0.0001 * i for i in range(9)], device)
    renderer = MRRenderer(0.01, BOUNDS, seed=11)
    adapter = renderer.prepare_tensor(renderer.prepare(mesh, materials, protocol, device), frames)
    maps = {k: v.to(device) for k, v in {**_maps(), **_world_receive_maps()}.items()}
    defaults = adapter.controls()
    weight = torch.arange(72, dtype=torch.float64, device=device).reshape(1, 2, 1, 6, 6) / 72

    def loss(x):
        controls = {
            **maps,
            "b1_map_relative": maps["b1_map_relative"] * (1 + 0.05 * x[0]),
            "field_map_hz": maps["field_map_hz"] + 4 * x[1],
            "receive_maps_complex": maps["receive_maps_complex"] * torch.exp(0.2j * x[2]),
            "centre_m": defaults["centre_m"]
            + x.new_tensor([0.0013, -0.0017, 0.0021])
            + 0.0002 * x[3],
            "receiver_noise_factor": torch.eye(2, dtype=torch.complex128, device=device)
            + x[4] * x.new_tensor([[0.1, 0.2], [0.3, -0.1]]),
            "noise_relative": 0.02 + 0.01 * x[5],
        }
        result = adapter(adapter.materials(), controls=controls)
        return (
            result.kspace.real.double() * weight
            + 0.7 * result.kspace.imag.double() * weight.flip(-1)
        ).sum() + result.cine.double().square().sum()

    consumer = torch.cuda.Stream(device=device)
    consumer.wait_stream(torch.cuda.current_stream(device))
    with torch.cuda.stream(consumer):
        x = torch.zeros(6, dtype=torch.float64, device=device, requires_grad=True)
        gradient = torch.autograd.grad(loss(x), x)[0]
        assert torch.isfinite(gradient).all() and (gradient.abs() > 1e-8).all()
        for direction in torch.eye(6, dtype=torch.float64, device=device):
            step = 0.003
            numeric = (
                loss(x.detach() + step * direction) - loss(x.detach() - step * direction)
            ) / (2 * step)
            torch.testing.assert_close((gradient * direction).sum(), numeric, rtol=1e-3, atol=2e-5)
    consumer.synchronize()
