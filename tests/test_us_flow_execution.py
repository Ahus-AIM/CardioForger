"""Automatic saved-flow dispatch preserves CPU, fitted and reference behavior."""

import numpy as np
import torch

from cardioforger.imaging.us.flow import FlowSeries


def fields(directory, end=0.1):
    for time in (0.0, end):
        velocity = np.zeros((3, 20, 20, 20), np.float32)
        velocity[2] = -0.06
        np.savez(
            directory / f"flow-LH-{int(time * 1000):06d}.npz",
            time_s=time,
            velocity_m_s=velocity,
            fluid_mask=np.ones((20, 20, 20), bool),
            origin_m=np.array([-0.09, -0.09, -0.04]),
            spacing_m=0.01,
            velocity_layout="mac-lower-faces",
        )
    return FlowSeries(directory, "cpu")


def test_auto_flow_cpu_and_point_gradients_match_reference(tmp_path):
    flow = fields(tmp_path)
    assert flow.execution == "auto"
    reference = FlowSeries(tmp_path, "cpu", execution="reference")
    points = torch.tensor([[0.0, 0.0, 0.05]], dtype=torch.float64, requires_grad=True)
    actual = flow.advect(points, 0.0, 0.001)
    expected = reference.advect(points, 0.0, 0.001)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    ga = torch.autograd.grad(actual.square().sum(), points)[0]
    ge = torch.autograd.grad(expected.square().sum(), points)[0]
    torch.testing.assert_close(ga, ge, rtol=0, atol=0)


def test_explicit_fused_keeps_cpu_fallback(tmp_path):
    reference = fields(tmp_path)
    reference.execution = "reference"
    fused = FlowSeries(tmp_path, "cpu", execution="fused")
    points = torch.tensor([[0.0, 0.0, 0.05]], dtype=torch.float64)
    torch.testing.assert_close(
        fused.advect(points, 0.0, 0.001), reference.advect(points, 0.0, 0.001), rtol=0, atol=0
    )
