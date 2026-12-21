"""Anatomical ventricular activation sites and their explicit checkpoint fork."""

import json

import numpy as np
import pytest
import torch
from test_checkpoint import accepted_state, fake_heart

from cardioforger.core.checkpoint import load_checkpoint, save_checkpoint
from cardioforger.electrical import activation


class StubCoordinates:
    """Six ventricular nodes on a line; selection is by name for clarity."""

    def __init__(self):
        self.nodes = np.arange(10, 16)
        self.points = np.column_stack([np.arange(6.0), np.zeros(6), np.zeros(6)])
        self.height = np.linspace(0, 1, 6)
        self.angle_deg = np.zeros(6)
        self.distance_mm = {"LV": np.array([0.2, 0.2, 9, 9, 9, 9.0]), "RV": np.full(6, 9.0)}
        self.distance_mm["RV"][4:] = 0.3

    def select(self, site, endocardial_mm, septal_mm):
        local = {"LV": np.array([0, 1]), "RV": np.array([4, 5])}[site["chamber"]]
        return local, local[0]

    def describe(self, local):
        return {"nodes": len(local)}


def config(**site_overrides):
    base = {
        "schema": 1,
        "name": "test",
        "provenance": "unit test",
        "endocardial_distance_mm": 1.0,
        "septal_distance_mm": 15.0,
        "sites": [
            {
                "name": "lv",
                "chamber": "LV",
                "wall": "septal",
                "height": 0.5,
                "angle_deg": 0,
                "radius_mm": 2,
                "delay_ms": 0,
            },
            {
                "name": "rv",
                "chamber": "RV",
                "wall": "free",
                "height": 0.5,
                "angle_deg": 0,
                "radius_mm": 2,
                "delay_ms": 10,
                **site_overrides,
            },
        ],
    }
    return base


def source_table():
    atrial = [[1, 80, 0.8, 0.003, 0.0], [2, 80, 0.8, 0.003, 0.0]]
    ventricular = [[12, -80, 0.8, 0.003, 0.16], [13, -80, 0.8, 0.003, 0.172]]
    return np.array(atrial + ventricular, dtype=np.float64)


def write(tmp_path, data):
    path = tmp_path / "sites.json"
    path.write_text(json.dumps(data))
    return activation.load_sites(path)


def test_ventricular_rows_replaced_and_atrial_rows_kept(tmp_path):
    table, report, first = activation.build_stimulation(
        source_table(), StubCoordinates(), write(tmp_path, config())
    )
    assert first == pytest.approx(0.16)
    np.testing.assert_array_equal(table[:2], source_table()[:2])
    assert table[2:, 0].tolist() == [10, 11, 14, 15]
    assert table[2:, 4].tolist() == pytest.approx([0.16, 0.16, 0.17, 0.17])
    assert set(table[2:, 1]) == {-80} and set(table[2:, 2]) == {0.8}
    checks = activation.location_checks(table, StubCoordinates(), config(), first)
    assert checks["endocardial_fraction"] == 1.0 and checks["atrial_rows"] == 2
    assert [s["name"] for s in report] == ["lv", "rv"]


def test_site_schedule_overrides_and_disabled_sites(tmp_path):
    ectopic = config(offset_s=0.4, period_s=1.2, amplitude=-60.0)
    ectopic["sites"][1].pop("delay_ms")
    table, report, _ = activation.build_stimulation(
        source_table(), StubCoordinates(), write(tmp_path, ectopic)
    )
    rv = table[np.isin(table[:, 0], [14, 15])]
    assert rv[:, 4].tolist() == [0.4, 0.4] and set(rv[:, 2]) == {1.2} and set(rv[:, 1]) == {-60}
    assert report[1]["period_s"] == 1.2
    blocked = config(enabled=False)
    table, report, _ = activation.build_stimulation(
        source_table(), StubCoordinates(), write(tmp_path, blocked)
    )
    assert [s["name"] for s in report] == ["lv"] and 14 not in table[:, 0]


@pytest.mark.parametrize(
    "change",
    (
        {"schema": 2},
        {"sites": []},
    ),
)
def test_invalid_configs_are_rejected(tmp_path, change):
    with pytest.raises(ValueError):
        write(tmp_path, config() | change)


def test_delay_and_absolute_offset_are_exclusive(tmp_path):
    with pytest.raises(ValueError, match="exactly one"):
        write(tmp_path, config(offset_s=0.2))


def test_activation_sequence_requires_explicit_fork_and_records_provenance(tmp_path):
    source, target = fake_heart(), fake_heart(fill=-99)
    target.electrical.metadata = dict(target.electrical.metadata or {})
    target.electrical.metadata["activation_sequence"] = {"name": "test", "stimulation_sha256": "x"}
    path = tmp_path / "source.pt"
    save_checkpoint(path, source, accepted_state())
    previous = target.electrical.voltage.clone()
    with pytest.raises(ValueError, match="activation sequence"):
        load_checkpoint(path, target)
    assert torch.equal(target.electrical.voltage, previous)
    restored = load_checkpoint(path, target, allow_activation_sequence_change=True)
    assert restored.time_s == accepted_state().time_s
    assert torch.equal(target.electrical.voltage, source.electrical.voltage)
    assert target.electrical.metadata["activation_sequence"]["name"] == "test"
    provenance = target.timestep_fork_provenance
    assert provenance["source_activation_sequence"] is None
    assert provenance["activation_sequence"]["name"] == "test"
    assert not provenance["pressure_jacobian_reset"]


class StubTreeCoordinates:
    """Cavity at x=0; height grows along y."""

    class Tree:
        def query(self, points):
            return np.abs(np.asarray(points)[:, 0]), None

    def __init__(self):
        self.cavity_trees = {"LV": self.Tree(), "RV": self.Tree()}

    def height_of(self, points):
        return np.asarray(points)[:, 1]


def test_fast_endocardial_band_relabels_only_thin_low_ventricular_elements(tmp_path):
    source = tmp_path / "feedback"
    source.mkdir()
    points = np.array(
        [
            [0.1, 0.1, 0],
            [0.2, 0.1, 0],
            [0.1, 0.2, 1],
            [0.2, 0.2, 1],
            [5.0, 0.1, 0],
            [5.2, 0.1, 0],
            [5.1, 0.2, 1],
            [0.1, 0.95, 1],
        ]
    )
    cells = np.array([[0, 1, 2, 3], [4, 5, 6, 3], [0, 1, 7, 2], [0, 1, 2, 3]])
    materials = np.array([1, 2, 1, 32])
    conductivity = np.zeros((256, 3))
    conductivity[[1, 2, 32]] = [[0.84, 0.546, 0.294], [0.28, 0.182, 0.098], [0.68, 0.18, 0.18]]
    np.save(source / "cells.npy", cells)
    np.save(source / "materials.npy", materials)
    np.save(source / "conductivity.npy", conductivity)
    np.save(source / "basis.npy", np.zeros((4, 3, 3)))
    (source / "feedback.json").write_text(json.dumps({"mode": "FULL"}))
    block = {
        "material_id": 90,
        "thickness_mm": 1.0,
        "max_height": 0.3,
        "conductivity_s_per_m": [4.2, 4.2, 4.2],
    }
    out = tmp_path / "out"
    summary = activation.fast_endocardium_feedback(
        source, StubTreeCoordinates(), block, points, out
    )
    # Element 0: thin and low; 1: far from cavity; 2: too high; 3: atrial.
    assert np.load(out / "materials.npy").tolist() == [90, 2, 1, 32]
    assert np.load(out / "conductivity.npy")[90].tolist() == [4.2, 4.2, 4.2]
    np.testing.assert_array_equal(np.load(out / "conductivity.npy")[1], conductivity[1])
    assert summary["elements"] == 1 and summary["source_material_counts"] == {1: 1}
    assert json.loads((out / "feedback.json").read_text())["activation_sequence"]
    with pytest.raises(ValueError, match="unused"):
        activation.fast_endocardium_feedback(
            source, StubTreeCoordinates(), block | {"material_id": 2}, points, tmp_path / "x"
        )
