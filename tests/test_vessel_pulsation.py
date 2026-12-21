"""Default promotion preserves source means, systemic ownership and live gradients."""

import copy
import json
from pathlib import Path

import numpy as np
import pytest
import torch

from cardioforger.imaging.mr.pulmonary import PulmonarySpec, PulmonaryWaveforms
from cardioforger.imaging.vessel_pulsation import load, prepare


def source():
    t = np.linspace(0, 1, 101)
    p = np.stack((15 + 3 * np.sin(2 * np.pi * t), 8 + np.cos(2 * np.pi * t)), 1)
    q = np.stack((1e-4 + 2e-4 * np.sin(2 * np.pi * t), 1e-4 + 5e-5 * np.cos(2 * np.pi * t)), 1)
    return {
        "time_s": t.tolist(),
        "pressure_mmhg": p.tolist(),
        "root_flow_m3_s": q.tolist(),
        "reference_pressure_mmhg": [15.0, 8.0],
        "provenance": {"run": "immutable"},
        "connected_vessels": {
            "pressure_mmhg": np.column_stack((p * 5, p)).tolist(),
            "root_flow_m3_s": np.column_stack((q, q)).tolist(),
            "reference_pressure_mmhg": [75.0, 40.0, 15.0, 8.0],
        },
    }


def spec():
    return PulmonarySpec(
        "tree",
        "waveforms",
        pulsatility_scale=4.0,
        distensibility_per_mmhg=(0.768, 1.152),
        connected_distensibility_per_mmhg=(0.003, 0.02, 0.768, 1.152),
        excursion_limit=0.49,
    )


def test_means_systemic_area_source_and_cache():
    original = source()
    snapshot = copy.deepcopy(original)
    raw = json.dumps(original).encode()
    result = load(raw, spec())
    assert load(raw, spec()) is result
    assert original == snapshot
    t = np.array(original["time_s"])
    for connected in (False, True):
        a = original["connected_vessels"] if connected else original
        b = result["connected_vessels"] if connected else result
        cols = [2, 3] if connected else [0, 1]
        old_q, new_q = [np.array(x["root_flow_m3_s"]) for x in [a, b]]
        mean = np.trapezoid(old_q[:, cols], t, axis=0)
        np.testing.assert_allclose(new_q[:, cols], mean + 4 * (old_q[:, cols] - mean))
        if connected:
            np.testing.assert_array_equal(old_q[:, :2], new_q[:, :2])
        ds = [0.003, 0.02, 0.012, 0.018] if connected else [0.048, 0.072]
        new_ds = (
            spec().connected_distensibility_per_mmhg
            if connected
            else spec().distensibility_per_mmhg
        )
        areas = []
        for block, d, limit in [(a, ds, 0.25), (b, new_ds, 0.49)]:
            p = np.array(block["pressure_mmhg"])
            ref = np.array(block["reference_pressure_mmhg"])
            areas.append(1 + limit * np.tanh(np.array(d) * (p - ref) / limit))
        np.testing.assert_allclose(
            np.trapezoid(areas[0], t, axis=0), np.trapezoid(areas[1], t, axis=0), atol=1e-10
        )
        if connected:
            np.testing.assert_allclose(areas[0][:, :2], areas[1][:, :2], atol=1e-12)
        assert (np.ptp(areas[1][:, cols], axis=0) > np.ptp(areas[0][:, cols], axis=0)).all()
    assert load(raw, PulmonarySpec("tree", "waveforms")) == original
    with pytest.raises(ValueError, match="twice"):
        load(json.dumps(result).encode(), spec())


@pytest.mark.parametrize(
    "device",
    [
        "cpu",
        pytest.param(
            "cuda:0",
            marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable"),
        ),
    ],
)
def test_live_gradients_after_preparation(device):
    waveform = PulmonaryWaveforms(load(json.dumps(source()).encode(), spec()), device)
    d = torch.tensor(spec().distensibility_per_mmhg, device=device, requires_grad=True)
    flow = torch.tensor(1.8, device=device, requires_grad=True)
    controls = {
        "distensibility_per_mmhg": d,
        "flow_scale": flow,
        "delay_s": torch.zeros(2, device=device),
        "excursion_limit": torch.tensor(0.49, device=device),
        "external_pressure_offset_mmhg": torch.zeros(2, device=device),
    }
    area, _, q = waveform.sample(0.47, controls)
    grads = torch.autograd.grad(area.sum() + 1e4 * q.sum(), (d, flow))
    assert all(torch.isfinite(g).all() and (g.abs() > 0).all() for g in grads)


def test_all_current_pulse_programs_share_policy():
    folder = Path(__file__).parents[1] / "src/cardioforger/imaging/configs"
    selected = []
    for path in folder.glob("mr_*.json"):
        p = json.loads(path.read_text())
        if p.get("pulmonary", {}).get("waveforms") == "@record":
            selected.append(path.name)
            # the circulation's own flow (no scaling) and compliance (closure): the appearance
            # prior of 5 November (4x, 1.8, 16x/64x) gave 12 to 126 m/s in the pulmonary forests
            pulmonary = PulmonarySpec(**p["pulmonary"])
            assert pulmonary.pulsatility_scale == 1 and pulmonary.flow_scale == 1
            assert pulmonary.compliance_closure == "circulation"
            assert pulmonary.excursion_limit == 0.25
            assert p["pulmonary"]["distensibility_per_mmhg"] == [0.01, 0.015]
            assert p["pulmonary"]["connected_distensibility_per_mmhg"] == [
                0.003,
                0.02,
                0.01,
                0.015,
            ]
    assert len(selected) >= 7
    prepare.cache_clear()
