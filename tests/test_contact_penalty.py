"""Compression profiles preserve balance, derivatives, and explicit restart identity."""

from types import MethodType, SimpleNamespace

import numpy as np
import pytest
import torch
from test_boundary import contact
from test_checkpoint import accepted_state, fake_heart

from cardioforger.core.checkpoint import load_checkpoint, save_checkpoint
from cardioforger.mechanics.contact_penalty import (
    ContactPenaltyProfile,
    prepare_apical_penalty,
)


def fixture_profile(tmp_path, *, device="cpu", gap=-0.002, ramp_s=0.04):
    nodes, boundary = contact(device, gap)
    boundary.force_mode = "balanced"
    parameters = torch.zeros((1, 11), dtype=torch.float64)
    parameters[:, 10] = 31
    case = SimpleNamespace(
        nodes=nodes,
        surfaces={160: boundary.master},
        fixed=torch.zeros_like(nodes, dtype=torch.bool),
        cells=torch.tensor([[0, 1, 2, 3]]),
        parameters=parameters,
        metadata={"case": "planar-fixture"},
    )
    path = tmp_path / "profile"
    prepare_apical_penalty(
        case,
        path,
        nodes.cpu().numpy(),
        [0, 0, -0.001],
        [0, 0, 0.099],
        start_time_s=1,
        ramp_s=ramp_s,
    )
    profile = ContactPenaltyProfile(path, boundary, case)
    return nodes, boundary, profile


@pytest.mark.parametrize("device", ["cpu", "cuda:0"])
@pytest.mark.parametrize("gap, multiplier", [(-0.002, 32.0), (0.002, 1.0)])
def test_compression_only_force_and_full_moving_tangent(tmp_path, device, gap, multiplier):
    if device.startswith("cuda") and not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    nodes, boundary, profile = fixture_profile(tmp_path, device=device, gap=gap)
    baseline = boundary.force(nodes)
    boundary.penalty_profile = profile
    profile.set_time(1.1)
    force = boundary.force(nodes)
    torch.testing.assert_close(force, baseline * multiplier, rtol=2e-14, atol=1e-12)
    torch.testing.assert_close(force.sum(0), nodes.new_zeros(3), atol=1e-12, rtol=0)
    torch.testing.assert_close(
        torch.linalg.cross(nodes, force).sum(0), nodes.new_zeros(3), atol=1e-14, rtol=0
    )
    direction = (
        torch.arange(nodes.numel(), dtype=nodes.dtype, device=nodes.device).cos().reshape_as(nodes)
    )
    eps = 1e-8
    finite_difference = (
        boundary.force(nodes + eps * direction) - boundary.force(nodes - eps * direction)
    ) / (2 * eps)
    tangent = boundary.linearize(nodes).apply(direction)
    torch.testing.assert_close(tangent, finite_difference, rtol=3e-6, atol=1e-4)
    torch.testing.assert_close(boundary.jvp(nodes, direction), tangent, rtol=3e-12, atol=1e-8)


def test_physical_time_ramp_and_snapshot_preserve_device_scalar(tmp_path):
    nodes, boundary, profile = fixture_profile(tmp_path)
    pointer = profile.gain.data_ptr()
    boundary.penalty_profile = profile
    profile.set_time(0.9)
    assert float(profile.gain) == 0
    profile.set_time(1.02)
    assert float(profile.gain) == pytest.approx(0.5)
    profile.set_time(1.04)
    assert float(profile.gain) == 1
    assert pointer == profile.gain.data_ptr()
    profile.set_time(1.0)
    np.testing.assert_array_equal(
        profile.multipliers(nodes[boundary.pair_indices], boundary.pair_shape), 1
    )


def test_profile_rejects_changed_weights_and_source_identity(tmp_path):
    _nodes, boundary, _ = fixture_profile(tmp_path)
    path = tmp_path / "profile"
    np.savez_compressed(path / "weights.npz", weights=np.full(3, 2.0))
    case = SimpleNamespace(metadata={"case": "planar-fixture"})
    with pytest.raises(ValueError, match="stale or corrupted"):
        ContactPenaltyProfile(path, boundary, case)
    case.metadata = {"case": "different"}
    with pytest.raises(ValueError, match="different source"):
        ContactPenaltyProfile(path, boundary, case)


def profile_stub():
    gain = torch.zeros((), dtype=torch.float64)
    return SimpleNamespace(
        metadata={"format": "fixture-profile", "weights_sha256": "profile-fingerprint"},
        gain=gain,
        set_time=lambda time_s: gain.fill_(time_s),
    )


def test_changed_contact_policy_requires_explicit_fork_and_preserves_histories(tmp_path):
    source, accepted = fake_heart(), accepted_state()
    path = tmp_path / "baseline.pt"
    save_checkpoint(path, source, accepted)
    target = fake_heart(fill=-999)
    target.contact.penalty_profile = profile_stub()
    voltage = target.electrical.voltage.clone()
    with pytest.raises(ValueError, match="explicit experimental fork"):
        load_checkpoint(path, target)
    assert torch.equal(target.electrical.voltage, voltage)
    assert target.contact.penalty_profile.gain == 0
    restored = load_checkpoint(path, target, allow_contact_penalty_change=True)
    assert torch.equal(restored.mechanics.position, accepted.mechanics.position)
    assert torch.equal(restored.circulation, accepted.circulation)
    assert target.run_id != source.run_id and target.jacobian is None
    assert target.contact.penalty_profile.gain == accepted.time_s
    fork = tmp_path / "fork.pt"
    save_checkpoint(fork, target, restored)
    resumed = fake_heart(fill=-888)
    resumed.contact.penalty_profile = profile_stub()
    state = load_checkpoint(fork, resumed)
    assert resumed.run_id == target.run_id
    assert torch.equal(state.mechanics.position, restored.mechanics.position)
    assert resumed.contact.penalty_profile.gain == accepted.time_s


def test_contact_fork_does_not_authorize_other_runtime_changes(tmp_path):
    source = fake_heart()
    path = tmp_path / "baseline.pt"
    save_checkpoint(path, source, accepted_state())
    target = fake_heart(fill=-999)
    target.contact.penalty_profile = profile_stub()
    target.runtime_settings_sha256 = "different-runtime"
    voltage = target.electrical.voltage.clone()
    with pytest.raises(ValueError, match="runtime settings"):
        load_checkpoint(path, target, allow_contact_penalty_change=True)
    assert torch.equal(target.electrical.voltage, voltage)
    assert target.contact.penalty_profile.gain == 0


def test_profile_alone_requires_transactional_public_step_rollback():
    from test_coupled_retry import accepted_state as retry_state
    from test_coupled_retry import retry_heart

    heart, state = retry_heart(), retry_state()
    heart.feedback = None
    profile = profile_stub()
    profile.gain.fill_(0.125)
    heart.contact.penalty_profile = profile
    heart.contact.penalty_ramp_gain = profile.gain
    voltage = heart.electrical.voltage.clone()
    pointer = profile.gain.data_ptr()

    def rejected_advance(self, current, dt):
        profile.set_time(current.time_s + dt)
        self.electrical.voltage.add_(3)
        return current, torch.tensor([1e-6, 1.0, 0.0, 1e-12, 0.0])

    heart.advance = MethodType(rejected_advance, heart)
    with pytest.raises(RuntimeError, match="Internal histories restored"):
        heart.step(state)
    assert profile.gain == 0.125
    assert profile.gain.data_ptr() == pointer
    assert heart.contact.penalty_ramp_gain is profile.gain
    assert torch.equal(heart.electrical.voltage, voltage)
