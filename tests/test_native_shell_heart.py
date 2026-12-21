"""Accepted-boundary coupling tests use tiny CPU fakes, without shell physics."""

import copy
from types import SimpleNamespace

import pytest
import torch

from cardioforger.components.native_shell_heart import (
    NativeShellHeartValves,
    _validate_initial_pose,
)


class State:
    def __init__(self, **values):
        self.values = values

    def state_dict(self):
        return {key: value.clone() for key, value in self.values.items()}

    def load_state_dict(self, values):
        self.values = {key: value.clone() for key, value in values.items()}

    def set_motion(self, positions, velocities):
        self.values = {"positions": positions.clone(), "velocities": velocities.clone()}


class Shell:
    def __init__(self, source):
        self._support_positions = source.clone()
        self._anchor_positions = source[:1].clone()
        self.support = {
            "positions": source.clone(),
            "rates": source * 0,
            "anchors": source[:1].clone(),
            "anchor_rates": source[:1] * 0,
            "center": source.mean(0),
            "frame_rate": source.mean(0) * 0,
        }
        self.candidates = torch.zeros((1, 3, 1), dtype=torch.long)
        self.candidate_valid = torch.ones((1, 3, 1), dtype=torch.bool)
        self.options = SimpleNamespace(dt_s=0.01)

    def support_motion_state(self):
        return {key: value.clone() for key, value in self.support.items()}

    def load_support_motion_state(self, state):
        self.support = {key: value.clone() for key, value in state.items()}
        self._support_positions = self.support["positions"]
        self._anchor_positions = self.support["anchors"]

    def set_support_motion(self, **kwargs):
        self.load_support_motion_state(
            {
                "positions": kwargs["fixed_positions"],
                "rates": kwargs["fixed_velocities"],
                "anchors": kwargs["chord_anchors"],
                "anchor_rates": kwargs["chord_velocities"],
                "center": kwargs["center"],
                "frame_rate": kwargs["frame_velocity"],
            }
        )


class Bindings:
    def __init__(self, count):
        self.count = count

    def kinematics(self, source):
        return source[: self.count]


class Aperture:
    def set_measurement_frame(self, frame, center):
        self.frame, self.center = frame.clone(), center.clone()

    def area(self, x):
        return x[:, :, 2].sum(1) + 2


def controller():
    obj = NativeShellHeartValves.__new__(NativeShellHeartValves)
    obj.device = torch.device("cpu")
    source = torch.tensor([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=torch.float64)
    shell = Shell(source)
    obj.valves = {
        "aortic": {
            "shell": shell,
            "x": source[None].clone(),
            "v": source[None] * 0,
            "pressure": torch.zeros(1, dtype=torch.float64),
            "wall": State(positions=source.clone(), velocities=source * 0),
            "fixed_bindings": Bindings(3),
            "anchor_bindings": Bindings(1),
            "fixed_ids": torch.arange(3),
            "ring_ids": torch.arange(3)[:, None],
            "ring_weights": torch.ones(3, 1, dtype=torch.float64),
            "ring_reference": source,
            "reference_frame": torch.eye(3, dtype=torch.float64),
            "reference_center": source.mean(0),
            "orifice": Aperture(),
            "frames": [],
            "anchor_frames": [],
            "frame_times": [],
        }
    }
    obj.leak = 0
    obj.ramp_s = 0
    obj.frame_every_s = 0.1
    obj.automatic_frames = True
    obj.elapsed_s = 0
    obj.accepted_time_s = 0
    obj.accepted_source_positions_m = source.clone()
    obj.accepted_pressure = None
    obj.rows = []
    obj.last_report = None
    obj.areas = torch.tensor([2.0, float("nan")], dtype=torch.float64)
    obj._trial = obj._snapshot = None
    obj.physical_configuration = {"bundle_fingerprint": "test", "modulus_factors": {"aortic": 1}}
    obj.loads = []

    def advance(entry, load, dt):
        obj.loads.append(float(load))
        entry["x"].copy_(
            (entry["shell"].support["positions"] + dt * entry["shell"].support["rates"])[None]
        )
        entry["v"].copy_(entry["shell"].support["rates"][None])
        entry["shell"].support["positions"].add_(dt * entry["shell"].support["rates"])
        entry["shell"].support["anchors"].add_(dt * entry["shell"].support["anchor_rates"])
        entry["wall"].values["positions"].add_(dt * entry["wall"].values["velocities"])
        entry["pressure"].fill_(load)

    obj._advance_entry = advance
    return obj


def assert_equal(first, second):
    if isinstance(first, torch.Tensor):
        torch.testing.assert_close(first, second, rtol=0, atol=0, equal_nan=True)
    elif isinstance(first, dict):
        assert first.keys() == second.keys()
        for key in first:
            assert_equal(first[key], second[key])
    else:
        assert first == second


def test_two_accepted_times_are_causal():
    obj = controller()
    start = obj.accepted_source_positions_m.clone()
    p = torch.tensor([1.0, 2.0, 3.0])
    assert obj.begin_step(p, 0.1, 0.0, start)[0] == 2
    assert not obj.loads
    torch.testing.assert_close(obj.valves["aortic"]["x"][0], start)
    end = start + torch.tensor([0.0, 0.0, 0.2])
    assert obj.finish_step(end)[0] == pytest.approx(2.6)
    assert obj.rows[0][4] == 2  # A_n used by heart
    assert obj.rows[0][6] == pytest.approx(2.6)  # new accepted A_(n+1)
    assert obj.begin_step(p * 2, 0.1, 0.1, end)[0] == pytest.approx(2.6)
    obj.finish_step(end + torch.tensor([0.0, 0.0, 0.1]))
    assert obj.loads == [3.0, 6.0]
    torch.testing.assert_close(
        obj.valves["aortic"]["shell"].support["rates"],
        torch.tensor([[0.0, 0.0, 1.0]]).double().expand(3, 3),
    )


def test_retry_restores_original_complete_boundary_even_after_finish():
    obj = controller()
    start = obj.accepted_source_positions_m.clone()
    original = obj._capture()
    p = torch.tensor([1.0, 2.0, 3.0])
    obj.begin_step(p, 0.1, 0.0, start)
    obj.finish_step(start + 0.2)
    obj.valves["aortic"]["shell"].candidates.fill_(4)
    obj.begin_step(p, 0.05, 0.0, start)
    assert_equal(obj._capture(), original)
    assert obj.rows == []
    assert obj.valves["aortic"]["frames"] == []
    obj.finish_step(start + 0.1)
    assert obj.accepted_time_s == 0.05
    assert len(obj.rows) == 1


def test_checkpoint_retains_accepted_pressure_pose_and_physics():
    obj = controller()
    start = obj.accepted_source_positions_m.clone()
    p = torch.tensor([1.0, 2.0, 3.0])
    obj.begin_step(p, 0.1, 0.0, start)
    obj.finish_step(start + 0.2)
    state = obj.state_dict(0.1, accepted_pressure_pa_mv_tv_av=p * 2)
    resumed = controller()
    resumed.load_state_dict(state, 0.1)
    torch.testing.assert_close(resumed.accepted_pressure, p.double() * 2, check_dtype=False)
    torch.testing.assert_close(resumed.accepted_source_positions_m, start + 0.2)
    state_bad = copy.deepcopy(state)
    state_bad["physical_configuration"]["bundle_fingerprint"] = "different"
    with pytest.raises(ValueError, match="configuration"):
        resumed.load_state_dict(state_bad, 0.1)
    with pytest.raises(ValueError, match="format 3"):
        resumed.load_state_dict({"format": 2}, 0.1)
    with pytest.raises(ValueError, match="pose differs"):
        resumed.begin_step(p, 0.1, 0.1, start)


def test_unfinished_trial_checkpoint_uses_original_boundary():
    obj = controller()
    start = obj.accepted_source_positions_m.clone()
    p = torch.tensor([1.0, 2.0, 3.0])
    obj.begin_step(p, 0.1, 0.0, start)
    obj.valves["aortic"]["wall"].values["positions"].add_(1)
    state = obj.state_dict(0.0, accepted_pressure_pa_mv_tv_av=p)
    torch.testing.assert_close(state["state"]["source"], start)
    torch.testing.assert_close(state["state"]["valves"]["aortic"]["wall"]["positions"], start)
    with pytest.raises(RuntimeError, match="unfinished"):
        controller().finish_step(start)


def test_outer_transaction_restores_after_completed_finish():
    obj = controller()
    start = obj.accepted_source_positions_m.clone()
    transaction = obj.capture_trial_state()
    obj.begin_step(torch.ones(3), 0.1, 0.0, start)
    obj.finish_step(start + 0.2)
    assert obj.last_report["geometry_time_s"] == 0.1
    obj.restore_trial_state(transaction)
    assert_equal(obj._capture(), transaction["current"])
    assert obj._trial is None
    assert obj.last_report is None


def test_nonintegral_microstep_is_rejected_before_motion():
    obj = controller()
    before = obj._capture()
    with pytest.raises(ValueError, match="integral"):
        obj.begin_step(torch.ones(3), 0.015, 0.0, obj.accepted_source_positions_m)
    assert_equal(obj._capture(), before)


def test_fresh_insertion_requires_prepared_pose_or_explicit_native_restart():
    reference = torch.zeros(3, 3, dtype=torch.float64)
    _validate_initial_pose(reference, reference, None)
    with pytest.raises(ValueError, match="mechanically relaxed"):
        _validate_initial_pose(reference + 0.001, reference, None)
    _validate_initial_pose(reference + 0.001, reference, {"format": 3})


def test_changed_parameter_identity_and_invalid_restart_are_rejected_atomically():
    obj = controller()
    state = obj.state_dict(0.0, accepted_pressure_pa_mv_tv_av=torch.ones(3))
    bad = copy.deepcopy(state)
    bad["physical_configuration"]["modulus_factors"]["aortic"] = 2
    with pytest.raises(ValueError, match="configuration"):
        obj.load_state_dict(bad, 0.0)
    before = obj._capture()
    bad = copy.deepcopy(state)
    bad["state"]["valves"]["aortic"]["v"][0, 0, 0] = float("nan")
    with pytest.raises(ValueError, match="nonfinite"):
        obj.load_state_dict(bad, 0.0)
    assert_equal(obj._capture(), before)


def test_manual_frames_follow_off_grid_heart_exports_and_final_partial_interval():
    obj = controller()
    obj.automatic_frames = False
    obj.accepted_time_s = 0.003
    saved = obj.state_dict(0.003, accepted_pressure_pa_mv_tv_av=torch.zeros(3))
    resumed = controller()
    resumed.automatic_frames = False
    resumed.load_state_dict(saved, 0.003)
    obj = resumed
    start = obj.accepted_source_positions_m.clone()
    for time_s in (0.003, 0.013, 0.023):
        obj.begin_step(torch.zeros(3), 0.01, time_s, start)
        obj.finish_step(start)
    assert not obj.valves["aortic"]["frames"]
    obj.record_accepted_frame(0.033)
    obj.record_accepted_frame(0.033)
    assert obj.valves["aortic"]["frame_times"] == [0.033]
    assert [row[-1] for row in obj.rows] == [0.0, 0.0, 1.0]
    obj.begin_step(torch.zeros(3), 0.01, 0.033, start)
    obj.finish_step(start)
    obj.record_accepted_frame(0.043)  # final export before the next periodic output
    assert obj.valves["aortic"]["frame_times"] == pytest.approx([0.033, 0.043])
    assert [row[-1] for row in obj.rows] == [0.0, 0.0, 1.0, 1.0]


def test_manual_export_rejects_pending_initial_and_wrong_clocks():
    obj = controller()
    obj.automatic_frames = False
    with pytest.raises(ValueError, match="accepted-step row"):
        obj.record_accepted_frame(0.0)
    start = obj.accepted_source_positions_m.clone()
    obj.begin_step(torch.zeros(3), 0.1, 0.0, start)
    with pytest.raises(RuntimeError, match="pending trial"):
        obj.record_accepted_frame(0.0)
    obj.finish_step(start)
    with pytest.raises(ValueError, match="accepted clock"):
        obj.record_accepted_frame(0.05)
    before = obj.capture_trial_state()
    obj.record_accepted_frame(0.1)
    obj.restore_trial_state(before)
    assert obj.rows[-1][-1] == 0.0
    assert obj.valves["aortic"]["frames"] == []


def test_chord_support_lands_on_exact_bound_endpoint():
    obj = controller()
    start = obj.accepted_source_positions_m.clone()
    start[0, 0] = 0.1
    obj.accepted_source_positions_m = start.clone()
    end = start.clone()
    end[0, 0] = 0.0123467890123
    assert not torch.equal(start[:1] + 0.03 * ((end[:1] - start[:1]) / 0.03), end[:1])
    obj.begin_step(torch.zeros(3), 0.03, 0.0, start)
    obj.finish_step(end)
    assert torch.equal(obj.valves["aortic"]["shell"]._anchor_positions, end[:1])
