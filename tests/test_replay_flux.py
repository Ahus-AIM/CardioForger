"""Implicit source interval ownership, finite-volume meaning and preserved reference."""

import hashlib
import json
from dataclasses import replace

import numpy as np
import pytest
from test_connected_flow_boundary import connected_box
from test_connected_flow_geometry import synthetic_connected_replay

from cardioforger.flow.connected_flow_boundary import ConnectedDeviceBoundary
from cardioforger.flow.connected_flow_geometry import (
    load_connected_replay,
    save_connected_replay,
)
from cardioforger.flow.replay_flux import (
    accepted_interval_proof,
    array_hash,
    select_source_flow,
)


def source(tmp_path):
    replay = replace(
        synthetic_connected_replay(),
        motion_mode="linear",
        provenance={"source_geometry_fingerprint": "source-geometry"},
    )
    flows = np.array([[3.0, 4.0, 5.0], [0.01, 0.135, 0.26], [0.02, 0.195, 0.37]])
    replay = replace(replay, hydraulic_flows_m3_s=flows)
    steps = [
        {
            "time_s": float(t),
            "mechanical_dt_seconds": float(t - replay.times_s[i - 1]),
            "coarse_flow": {"flow_m3_s": flows[i].tolist()},
        }
        for i, t in enumerate(replay.times_s)
        if i
    ]
    metrics = {
        "configuration": {
            "coarse_flow": {
                "model": "boundary-harmonic-potential-two-way-valves-v1",
                "geometry_fingerprint": "source-geometry",
            }
        },
        "segment_start_time_s": 0.0,
        "steps": steps,
    }
    (tmp_path / "metrics.json").write_text(json.dumps(metrics))
    return replay, metrics


def test_implicit_finite_volume_contract_knots_and_final_endpoint(tmp_path):
    replay, _ = source(tmp_path)
    held = select_source_flow(replay, "interval-endpoint", tmp_path)
    for t, index in ((0.0, 1), (0.25, 1), (0.5 - 1e-10, 1), (0.5, 2), (0.75, 2), (1.0, 2)):
        np.testing.assert_array_equal(held.hydraulic_flow_at(t), replay.hydraulic_flows_m3_s[index])
    for i in (1, 2):
        first, last = (held.volume_ledger(float(t)) for t in held.times_s[i - 1 : i + 1])
        dt = held.times_s[i] - held.times_s[i - 1]
        av, mv, pv = held.hydraulic_flows_m3_s[i]
        assert last["LV_volume_m3"] - first["LV_volume_m3"] == pytest.approx(dt * (mv - av))
        assert last["LA_volume_m3"] - first["LA_volume_m3"] == pytest.approx(dt * (pv - mv))
    assert held.fingerprint() == replay.fingerprint()
    assert held.content_fingerprint() != replay.content_fingerprint()
    with pytest.raises(ValueError, match="outside"):
        held.hydraulic_flow_at(1.01)


def test_device_boundary_uses_same_interval_endpoint(tmp_path):
    import torch

    replay, profile = connected_box()
    replay.motion_mode = "linear"
    replay.provenance = {"source_geometry_fingerprint": "source-geometry"}
    _, metrics = source(tmp_path)
    metrics["steps"] = [
        {
            "time_s": 0.1,
            "mechanical_dt_seconds": 0.1,
            "coarse_flow": {"flow_m3_s": replay.hydraulic_flows_m3_s[1].tolist()},
        }
    ]
    (tmp_path / "metrics.json").write_text(json.dumps(metrics))
    replay.provenance["interval_endpoint_flux"] = accepted_interval_proof(
        replay, tmp_path / "metrics.json"
    )
    replay.flow_mode = "interval-endpoint"
    boundary = ConnectedDeviceBoundary(
        replay, profile, spacing_m=0.002, device="cpu", dtype=torch.float64
    )
    for t in (0.0, 0.05, 0.1):
        np.testing.assert_array_equal(
            boundary.source_pose(t)[2].numpy(), replay.hydraulic_flows_m3_s[1]
        )


def test_sparse_exports_missing_logs_and_wrong_source_are_rejected(tmp_path):
    replay, metrics = source(tmp_path)
    sparse = replace(
        replay,
        times_s=replay.times_s[[0, 2]],
        source_positions_m=replay.source_positions_m[[0, 2]],
        source_velocities_m_s=replay.source_velocities_m_s[[0, 2]],
        hydraulic_flows_m3_s=replay.hydraulic_flows_m3_s[[0, 2]],
    )
    with pytest.raises(ValueError, match="skipped source frames"):
        select_source_flow(sparse, "interval-endpoint", tmp_path)
    wrong = replay.hydraulic_flows_m3_s.copy()
    wrong[1, 0] += 0.001
    with pytest.raises(ValueError, match="Exported source flow differs"):
        select_source_flow(
            replace(replay, hydraulic_flows_m3_s=wrong), "interval-endpoint", tmp_path
        )
    metrics["configuration"]["coarse_flow"]["geometry_fingerprint"] = "wrong"
    (tmp_path / "metrics.json").write_text(json.dumps(metrics))
    with pytest.raises(ValueError, match="source geometry identity"):
        select_source_flow(replay, "interval-endpoint", tmp_path)
    (tmp_path / "metrics.json").unlink()
    with pytest.raises(ValueError, match="every accepted step"):
        select_source_flow(replay, "interval-endpoint", tmp_path)


def test_policy_persistence_and_legacy_content_identity(tmp_path):
    replay, _ = source(tmp_path)
    assert select_source_flow(replay, "interpolated", tmp_path) is replay
    assert replay.flow_mode == "interpolated"
    legacy_parts = [replay.fingerprint(), replay.motion_mode]
    legacy_parts.extend(
        array_hash(getattr(replay, k))
        for k in ("source_positions_m", "source_velocities_m_s", "hydraulic_flows_m3_s")
    )
    legacy_parts.append(json.dumps(replay.provenance, sort_keys=True, allow_nan=False))
    assert (
        replay.content_fingerprint() == hashlib.sha256("".join(legacy_parts).encode()).hexdigest()
    )
    save_connected_replay(tmp_path / "legacy.npz", replay)
    with np.load(tmp_path / "legacy.npz") as d:
        assert "flow_mode" not in json.loads(str(d["metadata"]))
    assert (
        load_connected_replay(tmp_path / "legacy.npz").content_fingerprint()
        == replay.content_fingerprint()
    )
    held = select_source_flow(replay, "interval-endpoint", tmp_path)
    save_connected_replay(tmp_path / "held.npz", held)
    assert load_connected_replay(tmp_path / "held.npz").flow_mode == "interval-endpoint"
    with np.load(tmp_path / "held.npz") as d:
        arrays = {k: d[k] for k in d.files}
    meta = json.loads(str(arrays["metadata"]))
    meta.pop("flow_mode")
    arrays["metadata"] = np.array(json.dumps(meta))
    np.savez(tmp_path / "missing-policy.npz", **arrays)
    with pytest.raises(ValueError, match="fingerprints"):
        load_connected_replay(tmp_path / "missing-policy.npz")
    with pytest.raises(ValueError, match="source-flow policy"):
        replace(replay, flow_mode="unknown")
    with pytest.raises(ValueError, match="verified accepted-step"):
        replace(replay, flow_mode="interval-endpoint")
    with pytest.raises(ValueError, match="requires --source-motion linear"):
        select_source_flow(replace(replay, motion_mode="hermite"), "interval-endpoint", tmp_path)


@pytest.mark.parametrize("fluid_dt", [0.5, 1.5])
def test_backward_endpoint_flux_integrates_native_intervals_without_early_switch(fluid_dt):
    from types import SimpleNamespace

    from cardioforger.flow.replay_flux import advance_native_intervals

    class Solver:
        def __init__(self):
            self.time_s = 0.0
            self.velocity = 0.0
            self.pressure_pa = 0.0
            self.step_count = 0
            self.last_boundary_solve = {}
            self._boundary_previous = None
            self.events = []

        def advance(self, dt_s, boundary, *, max_substeps):
            end = self.time_s + dt_s
            count = 0
            while self.time_s < end - 1e-14:
                if count >= max_substeps:
                    raise RuntimeError("budget exhausted")
                dt = min(fluid_dt, end - self.time_s)
                q = boundary(self.time_s + dt)
                self.events.append((self.time_s, self.time_s + dt, q))
                self.velocity += q * dt
                self.time_s += dt
                count += 1
                self.step_count += 1
            return {
                "substeps": count,
                "maximum_advective_courant": 0.0,
                "substep_boundary_summary": {"iterations_total": count},
            }

    solver = Solver()

    def stage(index):
        return SimpleNamespace(sample=lambda t: [1.0, 10.0][index])

    metrics, _ = advance_native_intervals(solver, 2.0, np.array([0.0, 1.0, 2.0]), stage)
    assert solver.velocity == pytest.approx(11.0)
    assert all(q == (1.0 if first < 1.0 else 10.0) for first, _, q in solver.events)
    assert all(not first < 1.0 < last for first, last, _ in solver.events)
    assert metrics["substeps"] == solver.step_count
    assert metrics["source_interval_s"] == [1.0, 2.0]
    # Splitting cannot multiply the requested advance's substep budget.
    failed = Solver()
    with pytest.raises(RuntimeError, match="budget"):
        advance_native_intervals(failed, 2.0, np.array([0.0, 1.0, 2.0]), stage, max_substeps=1)
    assert failed.time_s == 0.0 and failed.velocity == 0.0 and failed.step_count == 0


def _interval_endpoint_case(tmp_path, device="cpu"):
    """A three-clock interval-endpoint wall replay and one MV sheet history (rates 1x, 3x)."""
    from cardioforger.flow.leaflet_flow_boundary import LinearLeafletHistory

    replay, profile = connected_box()
    initial = replay.source_positions_m[0]
    speed = (replay.source_positions_m[1] - initial) / 0.1
    replay.times_s = np.array([0.0, 0.1, 0.2])
    replay.source_positions_m = np.stack((initial, initial + 0.1 * speed, initial + 0.4 * speed))
    replay.source_velocities_m_s = np.zeros_like(replay.source_positions_m)
    replay.motion_mode = "linear"
    replay.hydraulic_flows_m3_s = np.array(
        [[0.0, 0.0, 0.0], [1e-6, 2e-6, 3e-6], [4e-6, 5e-6, 6e-6]]
    )
    replay.provenance = {"source_geometry_fingerprint": "source-geometry"}
    _, metrics = source(tmp_path)
    metrics["steps"] = [
        {
            "time_s": float(t),
            "mechanical_dt_seconds": 0.1,
            "coarse_flow": {"flow_m3_s": replay.hydraulic_flows_m3_s[i].tolist()},
        }
        for i, t in enumerate(replay.times_s)
        if i
    ]
    (tmp_path / "metrics.json").write_text(json.dumps(metrics))
    replay.provenance["interval_endpoint_flux"] = accepted_interval_proof(
        replay, tmp_path / "metrics.json"
    )
    replay.flow_mode = "interval-endpoint"
    points = np.array([[0.01, 0.002, 0.002], [0.012, 0.002, 0.002], [0.01, 0.004, 0.002]])
    history = LinearLeafletHistory(
        {
            "times_s": replay.times_s,
            "positions_m": np.stack(
                (points, points + np.array((0.0, 0.0, 0.001)), points + np.array((0.0, 0.0, 0.004)))
            ),
            "triangles": np.array([[0, 1, 2]]),
        },
        device=device,
    )
    return replay, profile, speed, history


def test_explicit_interval_keeps_endpoint_positions_but_uses_completed_rates_and_audit(tmp_path):
    import torch

    from cardioforger.flow.combined_heart_boundary import CombinedHeartBoundary
    from cardioforger.flow.leaflet_flow_boundary import LeafletFlowBoundary
    from cardioforger.flow.replay_flux import boundary_for_native_interval

    replay, profile, speed, history = _interval_endpoint_case(tmp_path)
    wall = CombinedHeartBoundary(
        ConnectedDeviceBoundary(replay, profile, spacing_m=0.002, device="cpu", dtype=torch.float64)
    )
    boundary = LeafletFlowBoundary(wall, {"MV": history}, spacing_m=0.002, dtype=torch.float64)
    completed = boundary_for_native_interval(boundary, 0)
    before = completed.source_pose(0.1)
    after = boundary.source_pose(0.1)
    torch.testing.assert_close(before[0], after[0])
    np.testing.assert_allclose(before[1].numpy(), speed)
    np.testing.assert_allclose(after[1].numpy(), 3 * speed)
    np.testing.assert_array_equal(before[2].numpy(), replay.hydraulic_flows_m3_s[1])
    np.testing.assert_array_equal(after[2].numpy(), replay.hydraulic_flows_m3_s[2])
    left_position, left_rate = completed.histories["MV"].sample(0.1)
    right_position, right_rate = history.sample(0.1)
    torch.testing.assert_close(left_position, right_position)
    torch.testing.assert_close(left_rate[:, 2], torch.full((3,), 0.01, dtype=torch.float64))
    torch.testing.assert_close(right_rate[:, 2], torch.full((3,), 0.03, dtype=torch.float64))

    class ZeroVelocity:
        dtype = torch.float64

        def sample_velocity(self, p):
            return torch.zeros_like(p)

    audit = completed.dense_audit(ZeroVelocity(), 0.1)
    assert audit["leaflet_interfaces"]["MV"]["normal_error_max_m_s"] == pytest.approx(0.01)


@pytest.mark.skipif(not __import__("torch").cuda.is_available(), reason="graphs need CUDA")
def test_native_interval_views_sample_graphed_walls_and_leaflets_eagerly(tmp_path):
    """The graphed wall and penalty-row samples pick the right-sided source interval; a native
    interval view forces its own bracket, so it must take the eager samples."""
    import torch

    from cardioforger.flow.combined_heart_boundary import CombinedHeartBoundary
    from cardioforger.flow.leaflet_flow_boundary import LeafletFlowBoundary
    from cardioforger.flow.replay_flux import boundary_for_native_interval

    replay, profile, _, history = _interval_endpoint_case(tmp_path, device="cuda")
    wall = ConnectedDeviceBoundary(
        replay,
        profile,
        spacing_m=0.002,
        device="cuda",
        dtype=torch.float64,
        geometry_checks="interval",
        sample_graph=True,
    )
    boundary = LeafletFlowBoundary(
        CombinedHeartBoundary(wall),
        {"MV": history},
        spacing_m=0.002,
        dtype=torch.float64,
        treatment="penalty",
    )
    assert boundary.leaflet_graph and wall.sample_graph
    graphed = boundary.sample(0.1)  # right-sided interval [0.1, 0.2]: rates 3x
    completed = boundary_for_native_interval(boundary, 0)
    assert not completed.leaflet_graph and not completed.boundary.left.sample_graph
    eager = completed.sample(0.1)  # the completed interval [0.0, 0.1]: rates 1x
    torch.testing.assert_close(eager.position_m, graphed.position_m)
    torch.testing.assert_close(eager.penalty["position_m"], graphed.penalty["position_m"])
    torch.testing.assert_close(
        graphed.penalty["velocity_m_s"][:, 2], torch.full_like(graphed.penalty["area_m2"], 0.03)
    )
    torch.testing.assert_close(
        eager.penalty["velocity_m_s"][:, 2], torch.full_like(eager.penalty["area_m2"], 0.01)
    )
    assert eager.wall_velocity_m_s.abs().max() > 0
    torch.testing.assert_close(graphed.wall_velocity_m_s, 3 * eager.wall_velocity_m_s)
