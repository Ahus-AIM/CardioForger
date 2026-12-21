"""Fresh coupled launch from a seed that starts with the right shells (default stack).

The seed has no coarse flow; the target initializes it with the right-valve hydraulics and
holds the reduced tricuspid. Only that held-valve entry may differ; any other valve or
non-valve difference still refuses.
"""

import pytest
from test_coarse_checkpoint import fake_flow, flow_state
from test_valve_integration import assert_target_unmodified, fixture_heart, target_snapshot

from cardioforger.core.checkpoint import load_checkpoint, save_checkpoint


def _seed(tmp_path):
    source, accepted = fixture_heart()
    source.coarse_flow = None
    path = tmp_path / "seed.pt"
    save_checkpoint(path, source, accepted)
    return path


def _target(right=True, hold=("tricuspid",)):
    target, _ = fixture_heart(fill=-999)
    target.coarse_flow = fake_flow()
    if right:
        target.coarse_flow.identity["right_valve_hydraulics"] = {"model": "right-shells-test"}
    if hold:
        target.passive_valves.hold_valves(hold)
    target.coarse_flow.initial_state = lambda *_: flow_state()
    return target


def test_fresh_right_shell_launch_holds_the_reduced_tricuspid(tmp_path):
    path = _seed(tmp_path)
    target = _target()
    with pytest.raises(ValueError, match="explicit initialization fork"):
        load_checkpoint(path, target)
    restored = load_checkpoint(path, target, allow_coarse_flow_initialization=True)
    assert restored.coarse_flow is not None


def test_held_tricuspid_without_the_right_shells_still_refuses(tmp_path):
    path = _seed(tmp_path)
    target = _target(right=False)
    snapshot = target_snapshot(target)
    with pytest.raises(ValueError, match="passive valve model differs"):
        load_checkpoint(path, target, allow_coarse_flow_initialization=True)
    assert_target_unmodified(target, snapshot)


def test_another_valve_difference_still_refuses(tmp_path):
    path = _seed(tmp_path)
    target = _target()
    target.passive_valves.identity["test_extra_valve_field"] = 1
    snapshot = target_snapshot(target)
    with pytest.raises(ValueError, match="passive valve model differs"):
        load_checkpoint(path, target, allow_coarse_flow_initialization=True)
    assert_target_unmodified(target, snapshot)


def test_a_non_valve_difference_still_refuses(tmp_path):
    path = _seed(tmp_path)
    target = _target()
    target.runtime_settings_sha256 = "unrelated-settings-change"
    snapshot = target_snapshot(target)
    with pytest.raises(ValueError):
        load_checkpoint(path, target, allow_coarse_flow_initialization=True)
    assert_target_unmodified(target, snapshot)


def test_a_held_entry_beyond_the_tricuspid_still_refuses(tmp_path):
    path = _seed(tmp_path)
    target = _target()
    held = target.passive_valves.identity["held_valves"]
    target.passive_valves.identity["held_valves"] = {**held, "valves": ["tricuspid", "mitral"]}
    snapshot = target_snapshot(target)
    with pytest.raises(ValueError, match="passive valve model differs"):
        load_checkpoint(path, target, allow_coarse_flow_initialization=True)
    assert_target_unmodified(target, snapshot)
