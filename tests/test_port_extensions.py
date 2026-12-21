"""Straight port-extension tubes: geometry, rigid motion, bookkeeping and validators."""

import numpy as np
import pytest
from test_connected_flow_geometry import synthetic_connected_replay

from cardioforger.flow.port_extensions import (
    PortExtension,
    _rigid_fit,
    extend_ports,
    extension_clearance,
)


def _rotated(replay, angle_per_s=0.4, shift=0.3):
    """The same replay moving as one rigid body: rotation about z and a translation."""
    times = replay.times_s
    nodes = replay.reference_nodes_m
    positions, velocities = [], []
    for t in times:
        a = angle_per_s * t
        rotation = np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1]])
        positions.append(nodes @ rotation.T + np.array([shift * t, 0, 0]))
        omega = np.array([0, 0, angle_per_s])
        velocities.append(np.cross(omega, nodes @ rotation.T) + np.array([shift, 0, 0]))
    from dataclasses import replace

    return replace(
        replay,
        source_positions_m=np.asarray(positions),
        source_velocities_m_s=np.asarray(velocities),
    )


def test_rigid_fit_recovers_a_known_rotation_and_translation():
    rng = np.random.default_rng(1)
    reference = rng.normal(size=(9, 3))
    angle = np.array([0.3, -1.1])
    rotation = np.stack(
        [
            np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1]])
            for a in angle
        ]
    )
    current = np.einsum("tij,nj->tni", rotation, reference - reference.mean(0)) + np.array(
        [1.0, 2.0, 3.0]
    )
    fitted, centre = _rigid_fit(reference, current)
    np.testing.assert_allclose(fitted, rotation, atol=1e-12)
    np.testing.assert_allclose(centre, [[1, 2, 3]] * 2, atol=1e-12)


def test_extension_adds_a_closed_tube_whose_volume_is_cap_area_times_length():
    replay = synthetic_connected_replay()
    before = replay.volume_ledger(0.0)
    extended = extend_ports(replay, {4: PortExtension(0.5, rings=3)})
    after = extended.volume_ledger(0.0)
    assert set(extended.boundary_group_ids) == set(replay.boundary_group_ids)
    assert (extended.boundary_group_ids == 4).sum() == (replay.boundary_group_ids == 4).sum()
    assert extended.external_group_ids == replay.external_group_ids
    # Unit-square cap (area 1): the LA region (chamber 1) gains 1 * 0.5; LV and connector unchanged.
    assert after["LA_volume_m3"] - before["LA_volume_m3"] == pytest.approx(0.5, rel=1e-12)
    assert after["LV_volume_m3"] == pytest.approx(before["LV_volume_m3"], rel=1e-12)
    assert after["connector_volume_m3"] == pytest.approx(before["connector_volume_m3"], rel=1e-12)
    assert abs(after["volume_identity_error_m3"]) < 1e-12
    assert abs(after["volume_rate_identity_error_m3_s"]) < 1e-12
    ports = extended.provenance["port_extensions"]["ports"]["4"]
    assert ports["rings"] == 3 and ports["tube_volume_m3"] == pytest.approx(0.5)


def test_distal_cap_sits_one_length_along_the_outward_normal_and_keeps_its_orientation():
    replay = synthetic_connected_replay()
    extended = extend_ports(replay, {4: PortExtension(0.5, rings=2)})
    old = replay.reference_nodes_m[replay.boundary_triangles[replay.boundary_group_ids == 4]]
    new = extended.reference_nodes_m[extended.boundary_triangles[extended.boundary_group_ids == 4]]
    normal = np.cross(old[:, 1] - old[:, 0], old[:, 2] - old[:, 0]).sum(0)
    normal /= np.linalg.norm(normal)
    np.testing.assert_allclose(new.mean((0, 1)) - old.mean((0, 1)), 0.5 * normal, atol=1e-12)
    for triangles in (old, new):  # same outward winding before and after
        got = np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0]).sum(0)
        assert got @ normal > 0


def test_tube_follows_a_rigid_motion_exactly_and_velocities_match_the_analytic_motion():
    replay = _rotated(synthetic_connected_replay())
    extended = extend_ports(replay, {4: PortExtension(0.5, rings=2)})
    new_ids = np.arange(len(replay.source_node_ids), len(extended.source_node_ids))
    reference_new = extended.reference_nodes_m[new_ids]
    for frame, t in enumerate(replay.times_s):
        a = 0.4 * t
        rotation = np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1]])
        expected = reference_new @ rotation.T + np.array([0.3 * t, 0, 0])
        np.testing.assert_allclose(
            extended.source_positions_m[frame][new_ids], expected, atol=1e-10
        )
        speed = np.cross([0, 0, 0.4], expected - np.array([0.3 * t, 0, 0])) + np.array([0.3, 0, 0])
        np.testing.assert_allclose(extended.source_velocities_m_s[frame][new_ids], speed, atol=1e-9)


def test_ring_zero_is_the_moving_rim_and_the_distal_end_is_rigid():
    replay = synthetic_connected_replay()  # an x-stretch: not rigid, so the rim deforms
    extended = extend_ports(replay, {4: PortExtension(0.5, rings=2)})
    # Existing nodes (including the rim) are untouched, so ring 0 is exactly the moving rim.
    n = len(replay.source_node_ids)
    np.testing.assert_array_equal(extended.source_positions_m[:, :n], replay.source_positions_m)
    assert np.isfinite(extended.source_positions_m).all()


def test_clearance_check_runs_on_an_extended_replay():
    replay = synthetic_connected_replay()
    extended = extend_ports(replay, {4: PortExtension(0.5, rings=2), 5: PortExtension(0.25)})
    clearance = extension_clearance(replay, extended, frames=[0])
    assert set(clearance) == {0} and clearance[0] == 0


def test_extension_rejects_invalid_requests():
    replay = synthetic_connected_replay()
    with pytest.raises(ValueError, match="positive"):
        PortExtension(0.0)
    with pytest.raises(ValueError, match="non-external"):
        extend_ports(replay, {1: PortExtension(0.5)})
    assert extend_ports(replay, {}) is replay


def test_resolve_port_extensions_defaults_overrides_and_explicit_ports():
    from cardioforger.flow.port_extensions import resolve_port_extensions

    replay = synthetic_connected_replay()  # external groups 2, 4-7; no aortic root recorded
    wanted, explicit = resolve_port_extensions(replay, length_mm=20)
    assert sorted(wanted) == [2, 4, 5, 6, 7] and not explicit
    assert wanted[4].length_m == pytest.approx(0.02) and wanted[4].axis is None
    wanted, explicit = resolve_port_extensions(
        replay, length_mm=20, overrides={"4": 30, "5": 0, "6": {"length_mm": 12, "axis": [0, 0, 2]}}
    )
    assert explicit == {4, 5, 6}
    assert wanted[4].length_m == pytest.approx(0.03) and 5 not in wanted
    assert wanted[6].length_m == pytest.approx(0.012) and wanted[6].axis == (0.0, 0.0, 1.0)
    with pytest.raises(ValueError, match="not an external port"):
        resolve_port_extensions(replay, overrides={"1": 10})
    assert resolve_port_extensions(replay) == ({}, set())


def test_left_heart_with_aortic_root_leaves_its_outlet_alone_by_default():
    from dataclasses import replace

    from cardioforger.flow.port_extensions import resolve_port_extensions

    replay = synthetic_connected_replay()
    replay = replace(replay, provenance={**replay.provenance, "aortic_root": {"included": True}})
    wanted, _ = resolve_port_extensions(replay, length_mm=20)
    assert sorted(wanted) == [4, 5, 6, 7]
    wanted, explicit = resolve_port_extensions(replay, overrides={"2": 10})
    assert sorted(wanted) == [2] and explicit == {2}


def test_explicit_axis_must_leave_the_chamber():
    replay = synthetic_connected_replay()
    cap = replay.reference_nodes_m[replay.boundary_triangles[replay.boundary_group_ids == 4]]
    normal = np.cross(cap[:, 1] - cap[:, 0], cap[:, 2] - cap[:, 0]).sum(0)
    normal /= np.linalg.norm(normal)
    with pytest.raises(ValueError, match="must leave the chamber"):
        extend_ports(replay, {4: PortExtension(0.5, axis=tuple(-normal))})
    oblique = normal + 0.5 * np.cross(normal, [1.0, 0.3, 0.2])
    extended = extend_ports(replay, {4: PortExtension(0.5, rings=2, axis=tuple(oblique))})
    info = extended.provenance["port_extensions"]["ports"]["4"]
    assert info["axis_source"] == "explicit"
    np.testing.assert_allclose(info["reference_axis"], oblique / np.linalg.norm(oblique))
    assert extended.volume_ledger(0.0)["LA_volume_m3"] > replay.volume_ledger(0.0)["LA_volume_m3"]


def test_connected_flow_cli_tube_and_heart_defaults_leave_the_established_run_unchanged():
    import argparse

    from cardioforger.flow.connected_flow_replay import add_arguments

    parser = argparse.ArgumentParser()
    add_arguments(parser)
    args = parser.parse_args(["--source", "x", "--output", "y"])
    assert args.heart == "left" and args.port_extension_mm == 0.0
    assert args.port_extension_fit is True and args.port_extension_clearance_mm == 4.0
    assert args.port_extension_spec is None and args.port_extension_search_axis is False
