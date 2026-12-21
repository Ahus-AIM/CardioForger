"""Causality, recovery/block, anatomical selection, CUDA parity and rollback."""

import math
from dataclasses import asdict, replace
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from cardioforger.electrical.av_node import (
    MODEL,
    AVNode,
    AVParameters,
    initial_state,
    load_config,
    reference_step,
)
from cardioforger.electrical.av_node_prepare import select_sensor


def _reference(inputs, parameters=None, dt=0.001, end=2.0):
    parameters = AVParameters() if parameters is None else parameters
    state, output, last_count = initial_state(), [], 0
    for t in np.arange(round(end / dt) + 1) * dt:
        v = 0.02 if any(start <= t < start + 0.02 for start in inputs) else -0.08
        state, _ = reference_step(state, v, float(t), parameters)
        if state[15] > last_count:
            output.append(state[8])
            last_count = state[15]
    return state, np.asarray(output)


def test_atrial_trigger_has_no_timer_and_preserves_input_shift():
    quiet, events = _reference([])
    assert len(events) == 0 and quiet[9] == 0
    _, first = _reference([0.05, 0.85, 1.65])
    _, shifted = _reference([0.07, 0.87, 1.67])
    np.testing.assert_allclose(shifted - first, 0.02, atol=0.001)
    assert first[0] == pytest.approx(0.13, abs=0.001)


def test_recovery_makes_shorter_di_delay_longer_and_blocks_premature_input():
    rapid, rapid_outputs = _reference([0.02, 0.15, 0.37], end=0.7)
    recovered, _ = _reference([0.02, 1.02])
    assert rapid[9:12].tolist() == [3, 2, 1]
    assert len(rapid_outputs) == 2
    assert rapid[14] > recovered[14] + 0.05
    blocked, outputs = _reference([0.05, 0.85], replace(AVParameters(), blocked=True))
    assert len(outputs) == 0 and blocked[9:12].tolist() == [2, 0, 2]


def test_delay_parameter_response_and_time_quantization():
    _, base = _reference([0.053, 0.853], dt=0.001)
    _, delayed = _reference([0.053, 0.853], replace(AVParameters(), delay_min_s=0.10), dt=0.001)
    np.testing.assert_allclose(delayed - base, 0.02, atol=0.001)
    _, finer = _reference([0.053, 0.853], dt=0.0005)
    np.testing.assert_allclose(base, finer, atol=0.001)


@pytest.mark.parametrize(
    "old_threshold,new_threshold,previous_voltage,voltage,expected_inputs",
    [
        (-0.02, -0.04, -0.03, -0.03, 0),
        (-0.04, -0.02, -0.03, -0.01, 1),
    ],
    ids=["steady-voltage-does-not-become-input", "actual-upstroke-is-not-lost"],
)
def test_threshold_fork_detects_voltage_crossings_under_current_threshold(
    old_threshold, new_threshold, previous_voltage, voltage, expected_inputs
):
    original = replace(AVParameters(), threshold_v=old_threshold)
    state, _ = reference_step(initial_state(), previous_voltage, 0.01, original)
    saved = state.copy()
    changed = replace(original, threshold_v=new_threshold)
    updated, active = reference_step(state, voltage, 0.02, changed)
    assert updated[9] == expected_inputs
    assert updated[10] == expected_inputs
    assert updated[11] == 0
    assert math.isfinite(updated[5]) == bool(expected_inputs)
    assert not active
    np.testing.assert_array_equal(state, saved)


@pytest.mark.parametrize("previous_voltage", [math.nan, math.inf, -math.inf])
def test_initialized_reference_state_requires_finite_previous_sensed_voltage(previous_voltage):
    state, _ = reference_step(initial_state(), -0.08, 0.01, AVParameters())
    state[16] = previous_voltage
    with pytest.raises(ValueError, match="finite previous sensed voltage"):
        reference_step(state, 0.02, 0.02, AVParameters())


def test_depolarized_start_does_not_fabricate_input_and_pending_state_is_immutable():
    p = AVParameters()
    original = initial_state()
    state, _ = reference_step(original, 0.02, 0.05, p)
    assert state[9] == 0 and original[0] == 0
    state, _ = reference_step(state, -0.08, 0.07, p)
    state, _ = reference_step(state, 0.02, 0.10, p)
    checkpoint = state.copy()
    resumed, active = reference_step(checkpoint, -0.08, 0.181, replace(p, delay_min_s=0.10))
    assert active and resumed[8] == 0.181  # accepted old delay survives parameter change
    np.testing.assert_array_equal(state, checkpoint)
    with pytest.raises(ValueError, match="backwards"):
        reference_step(resumed, -0.08, 0.18, p)
    with pytest.raises(ValueError, match="finite"):
        reference_step(resumed, math.nan, 0.19, p)


def test_sensor_selects_right_atrial_model_tissue_without_node_numbers():
    # Nearest left atrial and ventricular nodes must not enter the sensor.
    x = np.array([[0, 0, 0], [0.1, 0, 0], [0.2, 0, 0], [0, 0, 0.1], [0, 0, -0.1]])
    material = np.array([32, 33, 72, 1, 32])
    spec = {"radius_mm": 0.5, "max_his_distance_mm": 1, "minimum_nodes": 2}
    nodes, report = select_sensor(x, material, [[0, 0, 0]], [[0, 0, -0.11]], [0, 0, 0.08], spec)
    assert nodes.tolist() == [0, 1, 2]
    assert report["nodes"] == 3
    with pytest.raises(ValueError, match="Too few"):
        select_sensor(
            x, material, [[0, 0, 0]], [[0, 0, -0.11]], [0, 0, 0.08], {**spec, "minimum_nodes": 4}
        )


def test_parameters_and_shipped_configuration_reject_invalid_models():
    config = load_config()
    assert AVParameters(**config["parameters"]) == AVParameters()
    for changes in (
        {"delay_tau_s": 0},
        {"threshold_v": math.nan},
        {"blocked": 1},
        {"delay_min_s": 0.3},
    ):
        with pytest.raises(ValueError):
            replace(AVParameters(), **changes)


def test_electrical_retry_snapshot_restores_entire_av_history():
    from cardioforger.coupling.coupled import CoupledHeart, _StepSnapshot

    av = SimpleNamespace(state=torch.as_tensor(initial_state()))
    ep = SimpleNamespace(conduction=SimpleNamespace(av_node=av, population=SimpleNamespace()))
    snapshot = _StepSnapshot()
    CoupledHeart._capture_electrical(SimpleNamespace(electrical=ep, feedback=None), snapshot)
    original = av.state
    av.state.fill_(17)
    snapshot.restore()
    assert av.state is original
    np.testing.assert_array_equal(av.state.numpy(), initial_state())


def _node(device="cuda:0", parameters=None):
    if not torch.cuda.is_available():
        pytest.skip("Requires CUDA for the AV sensing/update kernel")
    metadata = {
        "model": MODEL,
        "sensor_sha256": "test",
        "parameters": asdict(parameters or AVParameters()),
    }
    return AVNode(
        metadata,
        np.array([0, 2, 4]),
        np.array([1.0, 2.0, 3.0]),
        np.array([1, 3]),
        device=device,
        amplitude=-80,
        duration_s=0.003,
        cutoff_v=0.0,
    )


def _rest(like):
    # Cable voltage at the stimulus nodes: at rest, below the self-limiting cut-off.
    return torch.full_like(like, -0.085)


@pytest.mark.parametrize(
    "parameters",
    [
        AVParameters(),
        replace(AVParameters(), blocked=True),
        replace(AVParameters(), delay_min_s=0.10),
    ],
    ids=["nominal", "complete-block", "longer-delay"],
)
def test_cuda_reference_parity_weighted_sensing_checkpoint_and_error(parameters):
    node = _node(parameters=parameters)
    voltage = torch.full((6,), -0.08, dtype=torch.float64, device=node.device)
    stimulus = torch.zeros_like(voltage)
    reference = initial_state()
    for t in np.arange(0, 0.7, 0.001):
        value = 0.02 if any(s <= t < s + 0.02 for s in (0.02, 0.15, 0.37)) else -0.08
        voltage.fill_(value)
        node.step(float(t), voltage, stimulus, _rest(voltage))
        reference, active = reference_step(reference, value, float(t), node.parameters)
        if round(t * 1000) in (30, 100, 150, 400, 600):
            np.testing.assert_allclose(
                node.state.cpu().numpy(), reference, atol=1e-13, rtol=1e-13, equal_nan=True
            )
            assert stimulus.cpu().tolist() == [
                0,
                -80 if active else 0,
                0,
                -80 if active else 0,
                0,
                0,
            ]
    saved = {**node.state_dict(), "state": node.state.clone()}
    second = _node(parameters=parameters)
    second.load_state_dict(saved)
    voltage.fill_(-0.08)
    node.step(0.7, voltage, stimulus, _rest(voltage))
    second.step(0.7, voltage, stimulus, _rest(voltage))
    torch.testing.assert_close(node.state, second.state, equal_nan=True, rtol=0, atol=0)
    with pytest.raises(ValueError, match="sensor/model"):
        second.load_state_dict({**saved, "sensor_sha256": "other"})
    node.step(0.69, voltage, stimulus, _rest(voltage))
    assert node.state[13].item() == 1 and torch.isnan(stimulus[[1, 3]]).all()


def test_cuda_sensor_is_capacitance_weighted_and_uses_input_stream():
    node = _node()
    stream = torch.cuda.Stream(device=node.device)
    with torch.cuda.stream(stream):
        voltage = torch.full((6,), -0.08, dtype=torch.float64, device=node.device)
        stimulus = torch.zeros_like(voltage)
        node.step(0, voltage, stimulus, _rest(voltage))
        voltage[0] = 0.02  # mean = -0.0633; no rising input
        node.step(0.01, voltage, stimulus, _rest(voltage))
        voltage[4] = 0.02  # mean = -0.0133; crosses threshold
        node.step(0.02, voltage, stimulus, _rest(voltage))
    stream.synchronize()
    assert node.state[9].item() == 1 and node.state[5].item() == pytest.approx(0.1)


@pytest.mark.parametrize(
    "old_threshold,new_threshold,previous_voltage,voltage,expected_inputs",
    [(-0.02, -0.04, -0.03, -0.03, 0), (-0.04, -0.02, -0.03, -0.01, 1)],
    ids=["steady-voltage", "actual-upstroke"],
)
def test_cuda_threshold_fork_preserves_sensed_history_and_matches_reference(
    old_threshold, new_threshold, previous_voltage, voltage, expected_inputs
):
    old = _node(parameters=replace(AVParameters(), threshold_v=old_threshold))
    values = torch.full((6,), previous_voltage, dtype=torch.float64, device=old.device)
    stimulation = torch.zeros_like(values)
    old.step(0.01, values, stimulation, _rest(values))
    saved = {**old.state_dict(), "state": old.state.clone()}
    new = _node(parameters=replace(old.parameters, threshold_v=new_threshold))
    new.load_state_dict(saved)
    previous = saved["state"].cpu().numpy()
    values.fill_(voltage)
    new.step(0.02, values, stimulation, _rest(values))
    expected, active = reference_step(previous, voltage, 0.02, new.parameters)
    np.testing.assert_allclose(
        new.state.cpu().numpy(), expected, atol=1e-13, rtol=1e-13, equal_nan=True
    )
    assert expected[9] == expected_inputs and not active
    torch.testing.assert_close(old.state, saved["state"], equal_nan=True, rtol=0, atol=0)
    assert torch.count_nonzero(stimulation) == 0


@pytest.mark.parametrize("previous_voltage", [math.nan, math.inf, -math.inf])
def test_cuda_invalid_initialized_sensed_history_reaches_existing_finite_gate(previous_voltage):
    node = _node()
    values = torch.full((6,), -0.08, dtype=torch.float64, device=node.device)
    stimulation = torch.zeros_like(values)
    node.step(0.01, values, stimulation, _rest(values))
    node.state[16] = previous_voltage
    values.fill_(0.02)
    node.step(0.02, values, stimulation, _rest(values))
    assert node.state[13].item() == 1
    assert torch.isnan(stimulation[node.stimulus]).all()
    assert node.state[9].item() == 0


def test_cuda_kernel_supports_graph_capture_without_host_decision():
    node = _node()
    voltage = torch.full((6,), -0.08, dtype=torch.float64, device=node.device)
    stimulus = torch.zeros_like(voltage)
    cable = _rest(voltage)
    node.step(0, voltage, stimulus, cable)
    torch.cuda.synchronize(node.device)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        node.step(0.1, voltage, stimulus, cable)
    voltage.fill_(0.02)
    graph.replay()
    assert node.state[9].item() == 1 and node.state[5].item() == pytest.approx(0.18)


def test_cuda_his_stimulus_self_limits_at_cutoff_per_node():
    """Within the pulse, only stimulus nodes below the cut-off receive current."""
    node = _node()
    voltage = torch.full((6,), -0.08, dtype=torch.float64, device=node.device)
    stimulus = torch.zeros_like(voltage)
    cable = _rest(voltage)
    node.step(0.0, voltage, stimulus, cable)
    voltage.fill_(0.02)
    node.step(0.01, voltage, stimulus, cable)  # input; output after the 80 ms delay
    voltage.fill_(-0.08)
    node.step(0.0901, voltage, stimulus, cable)
    assert stimulus[[1, 3]].tolist() == [-80, -80]
    cable[1], cable[3] = 0.0, -1e-6  # node 1 at the cut-off: fired
    node.step(0.0905, voltage, stimulus, cable)
    assert stimulus.tolist() == [0, 0, 0, -80, 0, 0]
    cable[3] = math.nan  # a non-finite node gets no current (and stays non-finite)
    node.step(0.091, voltage, stimulus, cable)
    assert torch.count_nonzero(stimulus) == 0
    cable[1] = cable[3] = -0.085
    node.step(0.0935, voltage, stimulus, cable)  # pulse [0.0901, 0.0931) over
    assert torch.count_nonzero(stimulus) == 0
