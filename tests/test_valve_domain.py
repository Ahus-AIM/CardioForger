"""Valve fluid-domain maps: monotone radial law, fitted containment, conforming refinement."""

import numpy as np
import pytest

from cardioforger.diagnostics.mesh_quality import surface_self_intersections
from cardioforger.flow.connected_flow_geometry import validate_closed_genus_zero
from cardioforger.flow.valve_domain import (
    RadialDomainMap,
    apply_fluid_domain,
    close_marks,
    edge_ranks,
    fit_radial_map,
    load_domain_maps,
    refine_face_sets,
    sample_triangles,
    save_domain_maps,
)
from tests.test_connected_flow_geometry import synthetic_connected_replay


def _map(push=2e-3, inner=5e-3, blend=3e-3, valve="aortic", shift=0.0):
    rng = np.random.default_rng(1)
    z = np.linspace(-10e-3, 10e-3, 21)
    inner_field = inner * (1 + 0.2 * rng.random((16, len(z))))
    push_field = push * rng.random((16, len(z)))
    push_field[:, [0, -1]] = 0
    return RadialDomainMap(valve, 16, z, inner_field, push_field, blend, shift_m=shift)


@pytest.mark.parametrize("shift", [0.0, 4e-3])
def test_radial_law_is_strictly_increasing_and_reaches_the_target(shift):
    m = _map(shift=shift)
    theta = np.linspace(0, 2 * np.pi, 37)
    for z in (-12e-3, -3e-3, 0.0, 4.2e-3, 11e-3):
        r = np.linspace(0, 30e-3, 2001)
        for t in theta:
            h = m.radial(r, np.full_like(r, t), np.full_like(r, z))
            assert np.all(np.diff(h) > 0)
            inner, push = m._fields(np.array([t]), np.array([z]))
            target = m.radial(inner, np.array([t]), np.array([z]))
            assert target[0] == pytest.approx(inner[0] + push[0])
            assert h[-1] == pytest.approx(r[-1])  # identity beyond the blend shell
    local = np.random.default_rng(2).normal(scale=8e-3, size=(500, 3))
    mapped = m.apply_local(local)
    np.testing.assert_array_equal(mapped[:, 2], local[:, 2])
    angle = np.arctan2(local[:, 1], local[:, 0]) - np.arctan2(mapped[:, 1], mapped[:, 0])
    assert np.abs(np.angle(np.exp(1j * angle))).max() < 1e-12


def test_fit_contains_leaflet_envelope_plus_margin():
    rng = np.random.default_rng(3)
    theta = rng.uniform(0, 2 * np.pi, 20000)
    z = rng.uniform(-6e-3, 6e-3, 20000)
    wall = np.stack((5e-3 * np.cos(theta), 5e-3 * np.sin(theta), z), 1)
    leaf_theta = rng.uniform(0, 2 * np.pi, 5000)
    leaf_z = rng.uniform(-2e-3, 2e-3, 5000)
    radius = 7e-3 + 1e-3 * np.cos(3 * leaf_theta)
    leaflets = np.stack((radius * np.cos(leaf_theta), radius * np.sin(leaf_theta), leaf_z), 1)
    m = fit_radial_map(
        "aortic", [wall], [leaflets], z_limits_m=(-8e-3, 8e-3), margin_m=1e-3, blend_m=3e-3
    )
    mapped = m.apply_local(wall)
    r = np.hypot(mapped[:, 0], mapped[:, 1])
    band = np.abs(wall[:, 2]) <= 2e-3
    expected = 8e-3 + 1e-3 * np.cos(3 * theta[band])
    assert np.all(r[band] >= expected - 1e-4)
    assert m.report["remaining_deficit_mm"] < 0.01


def test_refinement_is_conforming_across_sets_and_keeps_volume():
    replay = synthetic_connected_replay()
    sets = [
        replay.boundary_triangles,
        *replay.original_chamber_triangles,
        replay.connector_boundary_triangles,
        *replay.original_mv_triangles,
    ]
    edges = np.unique(np.sort(replay.boundary_triangles[:, [0, 1]], axis=1), axis=0)
    rank = edge_ranks(sets, replay.reference_nodes_m)
    marked = close_marks(sets, {tuple(e) for e in edges[::3].tolist()}, rank)
    new_sets, parents, pairs = refine_face_sets(sets, marked, len(replay.reference_nodes_m), rank)
    points = np.concatenate(
        (replay.reference_nodes_m, replay.reference_nodes_m[pairs].mean(1)), axis=0
    )
    for old, new, owner in zip(sets, new_sets, parents, strict=True):
        assert len(new) > len(old) or not len(pairs)
        assert owner.max() == len(old) - 1
    for closed in (new_sets[0], new_sets[1], new_sets[2], new_sets[3]):
        validate_closed_genus_zero(closed)

    def volume(faces):
        a, b, c = (points[faces[:, k]] for k in range(3))
        return np.einsum("ij,ij->i", a, np.cross(b, c)).sum() / 6

    assert volume(new_sets[0]) == pytest.approx(3.0)


def test_apply_on_synthetic_replay_keeps_identities_and_derivatives(tmp_path):
    replay = synthetic_connected_replay()
    times = replay.times_s
    centres = np.tile([0.5, 0.5, 1.5], (len(times), 1))
    bases = np.tile(np.eye(3), (len(times), 1, 1))
    z = np.linspace(-1.2, 1.2, 25)
    push = np.zeros((16, len(z)))
    push[:, 5:-5] = 0.15 * np.sin(np.linspace(0, np.pi, len(z) - 10))[None]
    m = RadialDomainMap("aortic", 16, z, np.full((16, len(z)), 0.5), push, 0.3)
    save_domain_maps(tmp_path / "map.npz", [m], {"scope": "test"})
    (loaded,), _ = load_domain_maps(tmp_path / "map.npz")
    np.testing.assert_array_equal(loaded.push_m, m.push_m)
    frames = {"aortic": (centres, bases)}
    out = apply_fluid_domain(
        replay,
        [loaded],
        frames,
        {"aortic": (centres[0], bases[0])},
        tolerance_m=0.02,
        max_edge_m=10.0,
    )
    assert out.provenance["fluid_domain"]["moved_original_nodes"] > 0
    moved = out.source_node_ids >= len(replay.source_node_ids)
    assert len(np.unique(out.source_node_ids)) == len(out.source_node_ids)
    assert moved.sum() >= out.provenance["fluid_domain"]["moved_original_nodes"]
    out.validation_report()
    ledger = out.volume_ledger(0.5)
    assert ledger["connected_volume_m3"] > replay.volume_ledger(0.5)["connected_volume_m3"]
    # Saved velocities are the time derivative of the mapped positions (static frame).
    epsilon = 1e-6
    for time in (0.25, 0.75):
        plus = out.interpolate_source_motion(time + epsilon)[0]
        minus = out.interpolate_source_motion(time - epsilon)[0]
        np.testing.assert_allclose(
            (plus - minus) / (2 * epsilon), out.interpolate_source_motion(time)[1], atol=2e-3
        )


def test_self_intersection_detects_a_crossing_and_passes_a_closed_box():
    replay = synthetic_connected_replay()
    _, report = surface_self_intersections(replay.reference_nodes_m, replay.boundary_triangles)
    assert report["crossing_pairs"] == 0
    vertices = np.array(
        [[0, 0, 0], [1, 0, 0], [0, 1, 0], [0.2, 0.2, -0.5], [0.3, 0.2, 0.5], [0.2, 0.3, 0.5]],
        dtype=float,
    )
    _pairs, report = surface_self_intersections(vertices, np.array([[0, 1, 2], [3, 4, 5]]))
    assert report["crossing_pairs"] == 1


def test_sample_triangles_spacing():
    vertices = np.array([[0, 0, 0], [4e-3, 0, 0], [0, 4e-3, 0]], dtype=float)
    points = sample_triangles(vertices, np.array([[0, 1, 2]]), 1e-3)
    assert len(points) >= 15
    assert points[:, 2].max() == 0


def test_rigid_shift_shell_keeps_neighbour_gaps():
    m = _map(push=3e-3, shift=4e-3)
    theta, z = np.array([0.3]), np.array([1e-3])
    inner, _push = m._fields(theta, z)
    near = m.radial(inner + 3e-3, theta, z) - m.radial(inner, theta, z)
    assert near[0] == pytest.approx(3e-3)


def test_load_for_replay_reads_frames_from_the_source_record(tmp_path, monkeypatch):
    import cardioforger.flow.valve_domain as valve_domain

    class Record:
        def iter_arrays(self, names):
            yield {"position": np.zeros((4, 3))}

    metadata = {"provenance": {"valve_definition_sha256": {}}}
    monkeypatch.setattr(valve_domain, "load_domain_maps", lambda path: ([], metadata))
    monkeypatch.setattr(valve_domain, "valve_definitions", lambda directory: {"aortic": (1, "x")})
    monkeypatch.setattr(valve_domain, "source_frames", lambda d, positions: list(positions))
    monkeypatch.setattr(valve_domain, "annulus_frame", lambda d, p: (np.zeros(3), np.eye(3)))
    _, loaded, frames, _ = valve_domain.load_for_replay(
        tmp_path / "fluid-domain.npz", Record(), np.zeros((4, 3))
    )
    assert loaded is metadata and len(frames) == 1 and frames[0].shape == (4, 3)
