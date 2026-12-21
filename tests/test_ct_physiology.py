"""Resting proposals, real pack readback and the production cycle boundary. CPU only."""

import numpy as np
import pytest

from cardioforger.components.ct_mesh import (
    cycle,
    physiology,
)
from cardioforger.electrical.electrical_timestep import electrical_clock_time
from cardioforger.electrical.electrophysiology import source_stimulus_active

HEART = {"case": "853", "heart_sha256": "a" * 64, "lv_wall_to_cavity": 1.0}


def test_sampling_refuses_non_cohort_pack():
    with pytest.raises(ValueError, match="cohort pack"):
        physiology.packed_heart(250)


def test_invalid_geometry_is_not_imputed():
    with pytest.raises(ValueError, match="Missing chamber"):
        physiology.measures(
            {"nodes": [], "triangles": np.empty((0, 3)), "surface_ids": np.array([])}
        )


def test_fixed_draw_is_order_independent_and_geometry_adjustment_is_paired():
    base = physiology.proposal(HEART, 42, 3)
    other = physiology.proposal(HEART, 42, 4)
    assert other != base == physiology.proposal(HEART, 42, 3)
    assert base != physiology.proposal(HEART, 43, 3)
    for ratio, expected in [(0.5, 0.975), (1.05, 1.01), (1.5, 1.025)]:
        mesh = dict(HEART, lv_wall_to_cavity=ratio)
        changed = physiology.proposal(mesh, 42, 3, wall_sensitivity=True)
        assert changed["offline_only"] == base["offline_only"]
        assert changed["fixed_bpm"] == base["fixed_bpm"]
        assert changed["resistance_factors"]["wall"] == pytest.approx(expected)
        assert physiology.proposal(mesh, 42, 3)["resistance_factors"]["wall"] == 1


def test_sampling_recovers_ordered_group_means_and_reference_variability():
    measures = [[], [], []]
    for i in range(600):
        sample = physiology.proposal(HEART, 17, i)
        rr = sample["offline_only"]
        intervals = np.array(rr["intervals_ms"])
        assert not (intervals % 2).any()
        assert 178_000 <= intervals.sum() <= 180_000
        resistance = sample["variant"]["overlay"]["settings"][physiology.RESISTANCE]
        measures[sample["tertile"] - 1].append(
            [sample["fixed_bpm"], resistance["multiply"], rr["sdnn_ms"], rr["rmssd_ms"]]
        )
    bpm, factors, sdnn, rmssd = np.array([np.mean(v, axis=0) for v in measures]).T
    assert bpm == pytest.approx(physiology.BPM, abs=0.7)
    assert factors == pytest.approx(physiology.RESISTANCE_CENTRES, abs=0.02)
    assert sdnn == pytest.approx(physiology.SDNN_MS, abs=1)
    assert rmssd == pytest.approx(physiology.RMSSD_MS, abs=1)


def test_event_rows_fire_the_same_cluster_once_per_onset_in_the_window():
    cluster = np.array([[i, *cycle.ep_rules().sinus_row] for i in (44, 70)])
    rows = physiology.sinus_event_rows(cluster, [800, 760, 812])
    assert rows.shape == (8, 5)
    np.testing.assert_array_equal(rows[:, :2], np.tile(cluster[:, :2], (4, 1)))
    # Conversion used by Electrophysiology.__init__, with the actual EP clock and predicate.
    groups = np.round(rows[::2, 2:] * 1e10) * 1e-10
    for i, onset_ms in enumerate([0, 800, 1560, 2372]):
        for delta_us, count in [(-10, 0), (0, 1), (2990, 1), (3010, 0)]:
            time = electrical_clock_time(onset_ms * 100 + delta_us // 10, 1e-5)
            assert sum(source_stimulus_active(time, *g) for g in groups) == count
        assert groups[i, 0] > physiology.WINDOW_MS / 1000
    with pytest.raises(ValueError, match="sinus cluster"):
        physiology.sinus_event_rows(rows, [800])
    with pytest.raises(cycle.CycleError):
        physiology.sinus_event_rows(cluster, [801])


def test_timed_sinus_uses_the_mapped_cluster_and_preserves_original(tmp_path):
    from cardioforger.components.ct_mesh import electrical_variant as ev
    from cardioforger.electrical.electrophysiology import source_stimulus_active

    base = tmp_path / "base"
    electrical = base / "electrical-main"
    electrical.mkdir(parents=True)
    for name in ["points.npy", "conduction-system.npz"]:
        (electrical / name).write_bytes(b"unchanged")
    (electrical / "manifest.json").write_text("{}")
    rows = np.array([[i, 80.0, 0.8, 0.003, 0.0] for i in [2, 3, 5]])
    np.save(electrical / "stimulation.npy", rows)
    for intervals in ([800] * 3, [780, 820, 800]):
        out = tmp_path / str(intervals[0])
        r = ev.derive(base, dict(sinus_intervals_ms=intervals), out)
        directory = out / "electrical-main"
        events = np.load(directory / "stimulation.npy")
        np.testing.assert_array_equal(np.load(electrical / "stimulation.npy"), rows)
        assert (electrical / "manifest.json").read_text() == "{}"
        assert r["sinus_train"]["offsets_ms"] == [0, intervals[0], 1600, 2400]
        for ms in range(2400):
            now = ms / 1000
            active = [i for i, _, p, d, o in events if source_stimulus_active(now, p, d, o)]
            if intervals[0] == 800:
                assert bool(active) == source_stimulus_active(now, 0.8, 0.003, 0.0)
            if active:
                assert active == [2, 3, 5]
    with pytest.raises(ev.ElectricalOverlayError, match="final interval"):
        ev.validate(dict(sinus_intervals_ms=[780, 810, 800]))
