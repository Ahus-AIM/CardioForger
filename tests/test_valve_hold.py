"""Held reduced tricuspid (right shells replace it): history kept, others unchanged."""

import pytest
import torch
from test_valve_integration import small_system


def advance(system, source):
    old = system.initial_state()
    endpoint = source.clone()
    endpoint[:, 0] *= 1.0002
    pressure = source.new_tensor([900.0, -700.0, 400.0])
    new = system.advance_with_pressures(old, endpoint, pressure, 0.001, check=False)
    return old, new, system.last_diagnostics


def test_held_tricuspid_keeps_history_and_leaves_left_valves_unchanged():
    reference, source = small_system()
    held, _ = small_system()
    held.hold_valves(("tricuspid",))
    assert held.identity["held_valves"]["valves"] == ["tricuspid"]
    assert "held_valves" not in reference.identity
    _, expected, _ = advance(reference, source)
    old, actual, diagnostics = advance(held, source)
    for i in (0, 2):
        for key, value in expected[i].state_dict().items():
            if isinstance(value, torch.Tensor):
                torch.testing.assert_close(actual[i].state_dict()[key], value, rtol=0, atol=1e-15)
    for key, value in old[1].state_dict().items():
        if isinstance(value, torch.Tensor):
            torch.testing.assert_close(actual[1].state_dict()[key], value, rtol=0, atol=0)
    reports = diagnostics if isinstance(diagnostics, (list, tuple)) else diagnostics["reports"]
    assert bool(reports[1]["held"]) and bool(reports[1]["finite"])


def test_only_the_tricuspid_can_be_held():
    system, _ = small_system()
    with pytest.raises(ValueError, match="Only the reduced tricuspid"):
        system.hold_valves(("mitral",))
    with pytest.raises(ValueError, match="Only the reduced tricuspid"):
        system.hold_valves(())
