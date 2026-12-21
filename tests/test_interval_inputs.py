import pytest
import torch

from cardioforger.electrical.electrophysiology import Electrophysiology
from cardioforger.electrical.interval_inputs import population_signature


class Population:
    count = 2
    voltage = torch.zeros(2, dtype=torch.float64)

    def step(self, voltage, stimulation, stretch):
        return voltage + stimulation + stretch


def fixture(mode):
    ep = object.__new__(Electrophysiology)
    ep.dt_seconds = 1e-5
    ep.input_execution = mode
    ep._interval_inputs = None
    ep.count = 2
    ep.populations = [(torch.tensor([0, 1]), Population())]
    ep._input_population_signature = population_signature(ep.populations)
    ep._input_full_coverage = True
    ep.voltage = torch.zeros(2, dtype=torch.float64)
    ep.stretch = torch.ones_like(ep.voltage)
    ep.stimulation = torch.zeros_like(ep.voltage)
    ep.stimulus_groups = [
        (torch.tensor([0]), torch.tensor([2.0], dtype=torch.float64), 1.0, 1e-5, 0.0)
    ]
    ep.steps = ep.requested_steps = 0
    ep.time_seconds = 0.0
    ep.clock_mode = "endpoint"
    ep.relative_residual = torch.tensor(0.0)
    ep.conduction = None
    ep.diffuse = lambda reaction: reaction  # Exercise persistent-buffer alias protection.
    ep._update_calcium = lambda: None
    return ep


def test_interval_cache_matches_native_clock_and_feedback():
    a, b = fixture("reference"), fixture("interval_cached")
    for stretch in (1.0, 2.0, 3.0):
        a.stretch.fill_(stretch)
        b.stretch.fill_(stretch)
        a.advance(3e-5)
        b.advance(3e-5)
        assert torch.equal(a.voltage, b.voltage)
        assert torch.equal(a.stimulation, b.stimulation)
        assert a.steps == b.steps and a.time_seconds == b.time_seconds
        assert b._interval_inputs is None


def test_standalone_and_changed_layout_use_reference():
    ep = fixture("interval_cached")
    ep.step()
    assert ep._interval_inputs is None
    ep.populations[0][0].add_(0)  # In-place topology edits invalidate staging.
    ep.diffuse = lambda reaction: (_ for _ in ()).throw(RuntimeError("probe"))
    with pytest.raises(RuntimeError, match="probe"):
        ep.advance(2e-5)
    assert ep._interval_inputs is None


def test_exception_clears_interval_and_retry_refreshes_stretch():
    ep = fixture("interval_cached")
    ep.diffuse = lambda reaction: (_ for _ in ()).throw(RuntimeError("probe"))
    with pytest.raises(RuntimeError):
        ep.advance(2e-5)
    assert ep._interval_inputs is None
    ep.requested_steps = 0
    ep.stretch.fill_(4.0)
    ep.diffuse = lambda reaction: reaction
    ep.advance(1e-5)
    assert torch.equal(ep.voltage, torch.tensor([6.0, 4.0], dtype=torch.float64))


def test_midinterval_stretch_mutation_is_observed():
    a, b = fixture("reference"), fixture("interval_cached")
    for ep in (a, b):

        def diffuse(reaction, ep=ep):
            ep.stretch.add_(1.0)
            return reaction

        ep.diffuse = diffuse
        ep.advance(3e-5)
    assert torch.equal(a.voltage, b.voltage)
