"""The connected pulmonary forest: volume conservation per phase, the circulation's own compliance
and physiological trunk speeds for the ten recorded beats, computed without a scan."""

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from cardioforger.imaging import vessel_pulsation
from cardioforger.imaging.mr.connected_vessels import (
    ConnectedVesselRaster,
    ConnectedWaveforms,
    conservative_coefficients,
)
from cardioforger.imaging.mr.pulmonary import PulmonaryRaster, PulmonarySpec
from cardioforger.imaging.vessel_pulsation import circulation_compliance

BEATS = json.loads((Path(__file__).parent / "vessel_waveform_beats.json").read_text())["beats"]
COLUMNS = ["aorta", "cava", "pulmonary_artery", "pulmonary_vein"]
LEGACY = {"distensibility_per_mmhg": (0.768, 1.152), "excursion_limit": 0.49}


def record(beat):
    """The waveform record of a recorded beat as ``mr_pulmonary_waveforms`` writes it."""
    pressure = np.asarray(beat["pressure_mmhg"])
    flow = np.asarray(beat["root_flow_m3_s"])
    reference = [float(np.mean(pressure[:, k])) for k in range(4)]
    return json.dumps(
        {
            "time_s": beat["time_s"],
            "pressure_mmhg": pressure[:, 2:].tolist(),
            "root_flow_m3_s": flow[:, 2:].tolist(),
            "reference_pressure_mmhg": reference[2:],
            "connected_vessels": {
                "columns": COLUMNS,
                "pressure_mmhg": pressure.tolist(),
                "root_flow_m3_s": flow.tolist(),
                "reference_pressure_mmhg": reference,
            },
            "provenance": {"parameters": beat["parameters"]},
        }
    ).encode()


def prepared(beat, forest_ml, central=(0.003, 0.02)):
    """The connected waveforms of a recorded beat under the closure: the circulation's flow, the
    circulation's compliance shared over a forest of ``forest_ml`` mL."""
    raw = record(beat)
    found = circulation_compliance(raw, forest_ml, 0.4 * forest_ml)
    d_artery = found["artery"]["distensibility_per_mmhg"]
    d_vein = found["vein"]["distensibility_per_mmhg"]
    central = (*central, d_artery, d_vein)
    document = vessel_pulsation.prepare(raw, 1.0, (d_artery, d_vein), central, 0.25, True)
    controls = {
        "distensibility_per_mmhg": torch.tensor(central, dtype=torch.float32),
        "delay_s": torch.zeros(4),
        "flow_scale": torch.tensor(1.0),
        "external_pressure_offset_mmhg": torch.zeros(4),
        "excursion_limit": torch.tensor(0.25),
    }
    return ConnectedWaveforms(document, "cpu"), controls


def trunk_speed_peak(beat, radius_mm, forest_ml):
    """Peak section-mean speed of the pulmonary-artery root segment over the beat, m/s."""
    waveforms, controls = prepared(beat, forest_ml)
    peak = 0.0
    for t in np.asarray(beat["time_s"])[1:-1]:
        area, _rate, flow = waveforms.sample(torch.tensor(float(t)), controls)
        peak = max(peak, float(flow[2]) / (np.pi * (radius_mm * 1e-3) ** 2 * float(area[2])))
    return peak


def synthetic_forest():
    """Two trees (artery 2, vein 3), each a trunk with two daughters, one of them forking again."""
    parent = np.array([-1, 0, 0, 1, 1, -1, 5, 5, 6, 6])
    cls = np.array([2, 2, 2, 2, 2, 3, 3, 3, 3, 3])
    radius = np.array([12.0, 8.0, 6.0, 5.0, 4.5, 5.0, 3.5, 3.0, 2.5, 2.4]) * 1e-3
    length = np.array([0.03, 0.04, 0.05, 0.03, 0.04, 0.03, 0.04, 0.05, 0.03, 0.04])
    weight, volume, prefix = conservative_coefficients(parent, radius, length, cls, np.ones(10))
    return parent, cls, radius, weight, volume, prefix


def stub_raster(waveforms):
    parent, cls, radius, weight, volume, prefix = synthetic_forest()
    raster = object.__new__(ConnectedVesselRaster)
    raster.waveforms = waveforms
    raster.cls = torch.tensor(cls).long()
    raster.radius, raster.weight, raster.volume, raster.prefix = (
        torch.tensor(x, dtype=torch.float32) for x in (radius, weight, volume, prefix)
    )
    return parent, cls, raster


@pytest.mark.parametrize("key", ["395", "853a", "250"])
def test_the_forest_conserves_volume_in_every_phase(key):
    """Flow in at the roots equals the flow out of the leaves plus the volume rate of the segments,
    and every junction passes on what its parent delivers (flow in minus flow out is the volume
    rate), at every phase of the recorded beat."""
    waveforms, controls = prepared(BEATS[key], 120.0)
    controls["pulmonary_flow_scale"] = torch.tensor(1.0)
    parent, cls, raster = stub_raster(waveforms)
    leaves = np.setdiff1d(np.arange(len(parent)), parent[parent >= 0])
    worst = 0.0
    for t in np.asarray(BEATS[key]["time_s"])[1:-1:8]:
        state = raster.state(torch.tensor(float(t)), controls)
        q_in, q_out = state["q_in"].double().numpy(), state["q_out"].double().numpy()
        rate = state["volume_rate"].double().numpy()
        flow = waveforms.sample(torch.tensor(float(t)), controls)[2].double().numpy()
        for k in (2, 3):
            roots = np.flatnonzero((parent < 0) & (cls == k))
            sign = -1.0 if k == 3 else 1.0
            total = (
                float(raster.weight.double().numpy()[roots].sum()) * sign * flow[k]
            )  # one root each
            sink = q_out[np.intersect1d(leaves, np.flatnonzero(cls == k))].sum()
            storage = rate[cls == k].sum()
            scale = max(abs(total), 1e-12)
            worst = max(worst, abs(total - sink - storage) / scale)
            for child in np.flatnonzero((parent >= 0) & (cls == k)):  # junctions
                siblings = np.flatnonzero(parent == parent[child])
                delivered = q_out[parent[child]]
                worst = max(
                    worst, abs(q_in[siblings].sum() - delivered) / max(abs(delivered), 1e-9)
                )
    assert worst < 1e-5, f"worst relative volume imbalance {worst:.2e}"  # float32 weights


def test_the_circulation_compliance_is_its_own_and_never_more_than_the_circulation_stores():
    beat = BEATS["395"]
    raw = record(beat)
    parameters = beat["parameters"]
    pressure = np.asarray(beat["pressure_mmhg"])[:, 2]
    time = np.asarray(beat["time_s"])
    mean = float(np.trapezoid(pressure, time) / (time[-1] - time[0]))
    circulation = parameters["PulArtVolumeUnstr"] + parameters["PulArtCompli"] * mean
    small = circulation_compliance(raw, 0.4 * circulation, 100.0)["artery"]
    large = circulation_compliance(raw, 3.0 * circulation, 100.0)["artery"]
    assert small["distensibility_per_mmhg"] == pytest.approx(
        parameters["PulArtCompli"] / circulation
    )
    assert large["distensibility_per_mmhg"] == pytest.approx(
        parameters["PulArtCompli"] / (3.0 * circulation)
    )  # the storage of a larger forest is the circulation's, shared over its volume
    assert 0.02 < small["distensibility_per_mmhg"] < 0.05  # per mmHg: the simulation's own value
    with pytest.raises(ValueError, match="compliance and unstressed volume"):
        bare = json.loads(raw)
        bare["provenance"] = {}
        circulation_compliance(json.dumps(bare).encode(), 100.0, 40.0)


@pytest.mark.parametrize("key", sorted(BEATS))
def test_the_trunk_speed_of_the_ten_recorded_beats_is_physiological(key):
    """Peak section-mean speed of the main pulmonary artery (root segment of 11 to 14 mm radius,
    a forest of 35 to 250 mL) with the circulation's flow and compliance: 0.4 to 1.8 m/s, and
    at most 1.25 times the recorded peak flow over the section (the area never collapses): the
    physiological range (peak about 0.6 to 1.2 m/s; the default heart's own 634 mL/s flow, the
    largest of the ten, at the upper end). The earlier appearance prior (4x centered flow, 1.8,
    d 0.768 per mmHg) gives 5 to 16 m/s on the same beats."""
    for radius, forest in ((11.0, 250.0), (14.0, 35.0), (12.0, 120.0)):
        peak = trunk_speed_peak(BEATS[key], radius, forest)
        nominal = max(r[2] for r in BEATS[key]["root_flow_m3_s"]) / (np.pi * (radius * 1e-3) ** 2)
        assert 0.4 < peak < 1.8 and peak < 1.25 * nominal, (key, radius, forest, peak, nominal)
    raw = record(BEATS[key])
    legacy_document = vessel_pulsation.prepare(
        raw, 4.0, (0.768, 1.152), (0.003, 0.02, 0.768, 1.152), 0.49
    )
    legacy = ConnectedWaveforms(legacy_document, "cpu")
    controls = {
        "distensibility_per_mmhg": torch.tensor([0.003, 0.02, 0.768, 1.152]),
        "delay_s": torch.zeros(4),
        "flow_scale": torch.tensor(1.0),
        "external_pressure_offset_mmhg": torch.zeros(4),
        "excursion_limit": torch.tensor(0.49),
    }
    worst = 0.0
    for t in np.asarray(BEATS[key]["time_s"])[1:-1]:
        area, _rate, flow = legacy.sample(torch.tensor(float(t)), controls)
        worst = max(worst, 1.8 * float(flow[2]) / (np.pi * 0.012**2 * float(area[2])))
    assert worst > 5.0  # what the closure removes


def test_the_new_key_leaves_older_protocols_unchanged():
    spec = PulmonarySpec(tree_directory="t", waveforms="w")
    assert "compliance_closure" not in spec.to_dict()  # the identity of every earlier request
    named = PulmonarySpec(tree_directory="t", waveforms="w", compliance_closure="circulation")
    assert named.to_dict()["compliance_closure"] == "circulation"
    with pytest.raises(ValueError, match="compliance_closure"):
        PulmonarySpec(tree_directory="t", waveforms="w", compliance_closure="free")
    raw = record(BEATS["395"])
    legacy = vessel_pulsation.prepare(raw, 1, (0.01, 0.015), (0.003, 0.02, 0.01, 0.015), 0.25)
    assert (
        legacy["connected_vessels"]["reference_pressure_mmhg"]
        == json.loads(raw)["connected_vessels"]["reference_pressure_mmhg"]
    )  # the unprepared source of earlier requests


def test_both_rasters_take_the_closure(tmp_path):
    """The central forest (classes 2 and 3) and the distal tree (classes 0 and 1) prepare their own
    waveforms after their volumes are known and take the circulation's compliance."""
    path = tmp_path / "waveforms.json"
    path.write_bytes(record(BEATS["748"]))
    spec = PulmonarySpec(
        tree_directory="t",
        waveforms=str(path),
        flow_scale=1.0,
        pulsatility_scale=1.0,
        excursion_limit=0.25,
        distensibility_per_mmhg=(0.01, 0.015),
        compliance_closure="circulation",
    )
    _, cls, _, _, volume, _ = synthetic_forest()
    central = object.__new__(ConnectedVesselRaster)
    central.spec, central.job = spec, SimpleNamespace(device="cpu")
    central._prepare_waveforms(central.job, volume, cls)  # about 60 mL
    controls = central.controls()
    expected = central.closure["artery"]["distensibility_per_mmhg"]
    assert float(controls["distensibility_per_mmhg"][2]) == pytest.approx(expected)
    assert float(controls["pulmonary_flow_scale"]) == pytest.approx(1.0)
    assert 0.01 < expected < 0.06 and central.closure["artery"]["rule"].startswith("C / max")
    distal = object.__new__(PulmonaryRaster)
    distal.spec, distal.job = spec, SimpleNamespace(device="cpu")
    distal._prepare_waveforms(distal.job, path.read_bytes(), volume, cls - 2)  # artery 0, vein 1
    assert float(distal.controls()["distensibility_per_mmhg"][0]) == pytest.approx(expected)
    plain = PulmonarySpec(tree_directory="t", waveforms=str(path))
    other = object.__new__(ConnectedVesselRaster)
    other.spec, other.job = plain, SimpleNamespace(device="cpu")
    other._prepare_waveforms(other.job, volume, cls)
    assert other.closure is None
    assert tuple(other.distensibility) == plain.connected_distensibility_per_mmhg
