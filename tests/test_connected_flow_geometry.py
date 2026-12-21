"""Exact source connectivity, C1 motion and explicit connector storage checks."""

from dataclasses import replace

import numpy as np
import pytest

from cardioforger.flow.connected_flow_geometry import (
    ConnectedReplay,
    aortic_root_extension,
    load_connected_replay,
    lumped_left_flows,
    material_block_boundary,
    prepare_connected_cap_profile,
    save_connected_replay,
    validate_closed_genus_zero,
)


def synthetic_connected_replay():
    """Three adjacent unit cubes, with original caps retained for measurement."""
    nodes = np.array(
        [(x, y, z) for z in range(4) for x, y in ((0, 0), (1, 0), (1, 1), (0, 1))], dtype=float
    )
    quads = ((0, 3, 2, 1), (4, 5, 6, 7), (0, 1, 5, 4), (1, 2, 6, 5), (2, 3, 7, 6), (3, 0, 4, 7))
    cube = np.array([tri for a, b, c, d in quads for tri in ((a, b, c), (a, c, d))])
    lv, connector, la = (cube + 4 * i for i in range(3))
    lv_keep = np.r_[0:2, 4:12]
    la_keep = np.arange(2, 12)
    boundary = np.concatenate((lv[lv_keep], la[la_keep], connector[4:]))
    groups = np.zeros(len(boundary), dtype=int)
    groups[:2] = 2
    groups[10:12] = 4
    groups[12:14] = 5
    groups[14:16] = 6
    groups[16:18] = 7
    times = np.array([0.0, 0.5, 1.0])
    positions = np.repeat(nodes[None], 3, axis=0)
    velocities = np.zeros_like(positions)
    positions[:, :, 0] *= (1 + 0.1 * times + 0.05 * times**2)[:, None]
    velocities[:, :, 0] = (0.1 + 0.1 * times)[:, None] * nodes[None, :, 0]
    return ConnectedReplay(
        source_node_ids=np.arange(len(nodes)),
        reference_nodes_m=nodes,
        boundary_triangles=boundary,
        boundary_group_ids=groups,
        boundary_region_ids=np.r_[np.zeros(10, dtype=int), np.ones(10, dtype=int), np.full(8, 2)],
        boundary_source_triangle_ids=np.arange(len(boundary)),
        boundary_source_tetrahedron_ids=np.full(len(boundary), -1),
        original_mv_triangles=(lv[2:4], la[:2]),
        original_chamber_triangles=(lv, la),
        connector_boundary_triangles=connector,
        times_s=times,
        source_positions_m=positions,
        source_velocities_m_s=velocities,
        hydraulic_flows_m3_s=np.zeros((3, 3)),
        provenance={"scope": "synthetic test"},
    )


def test_native_tetrahedral_faces_and_outward_owners():
    nodes = np.array([[0.0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1], [0, 0, -1]])
    cells = np.array([[0, 1, 2, 3], [0, 2, 1, 4]])
    faces, owner = material_block_boundary(nodes, cells, np.array([0, 1]))
    assert faces.shape == (6, 3)
    assert set(owner) == {0, 1}
    assert not any(set(face) == {0, 1, 2} for face in faces)
    for face, cell_id in zip(faces, owner, strict=True):
        point = nodes[face]
        assert (
            np.dot(
                np.cross(point[1] - point[0], point[2] - point[0]),
                nodes[cells[cell_id]].mean(0) - point[0],
            )
            < 0
        )
    assert validate_closed_genus_zero(faces)["Euler_characteristic"] == 2


def test_connected_motion_storage_identity_and_analytic_derivative():
    replay = synthetic_connected_replay()
    for time in (0.0, 0.125, 0.499999, 0.5, 0.500001, 0.875, 1.0):
        ledger = replay.volume_ledger(time)
        scale, derivative = 1 + 0.1 * time + 0.05 * time * time, 0.1 + 0.1 * time
        for label, multiplier in (("connected", 3), ("LV", 1), ("LA", 1), ("connector", 1)):
            assert ledger[f"{label}_volume_m3"] == pytest.approx(multiplier * scale)
            assert ledger[f"{label}_volume_rate_m3_s"] == pytest.approx(multiplier * derivative)
        assert abs(ledger["volume_identity_error_m3"]) < 1e-14
        assert abs(ledger["volume_rate_identity_error_m3_s"]) < 1e-14
    for i, time in enumerate(replay.times_s):
        position, velocity = replay.interpolate_source_motion(time)
        np.testing.assert_allclose(position, replay.source_positions_m[i], atol=1e-15)
        np.testing.assert_allclose(velocity, replay.source_velocities_m_s[i], atol=1e-15)
    epsilon = 1e-6
    for time in (0.125, 0.5, 0.875):
        plus = replay.interpolate_source_motion(time + epsilon)[0]
        minus = replay.interpolate_source_motion(time - epsilon)[0]
        np.testing.assert_allclose(
            (plus - minus) / (2 * epsilon), replay.interpolate_source_motion(time)[1], atol=3e-10
        )
    assert replay.validation_report()["sample_count"] == 5


def test_reject_incomplete_orientation_disconnected_and_wrong_measurement():
    replay = synthetic_connected_replay()
    with pytest.raises(ValueError, match="closed"):
        validate_closed_genus_zero(replay.boundary_triangles[:-1])
    flipped = replay.boundary_triangles.copy()
    flipped[0] = flipped[0, ::-1]
    with pytest.raises(ValueError, match="oriented"):
        validate_closed_genus_zero(flipped)
    with pytest.raises(ValueError, match="connected"):
        validate_closed_genus_zero(np.r_[replay.boundary_triangles, replay.boundary_triangles + 16])
    caps = (replay.original_mv_triangles[0][:, ::-1], replay.original_mv_triangles[1])
    with pytest.raises(ValueError, match="measurement orientation"):
        replace(replay, original_mv_triangles=caps)
    with pytest.raises(ValueError, match="Inconsistent"):
        replace(replay, source_velocities_m_s=replay.source_velocities_m_s[:1])
    with pytest.raises(ValueError, match="outside"):
        replay.interpolate_source_motion(-0.01)


def test_safe_artifact_roundtrip_rejects_tampered_source(tmp_path):
    replay = synthetic_connected_replay()
    path = tmp_path / "connected.npz"
    save_connected_replay(path, replay)
    loaded = load_connected_replay(path)
    assert loaded.fingerprint() == replay.fingerprint()
    assert loaded.content_fingerprint() == replay.content_fingerprint()
    assert not loaded.source_positions_m.flags.writeable
    with pytest.raises(FileExistsError):
        save_connected_replay(path, replay)
    with np.load(path, allow_pickle=False) as data:
        changed = {name: data[name] for name in data.files}
    changed["source_positions_m"] = changed["source_positions_m"].copy()
    changed["source_positions_m"][1, 0, 0] += 0.01
    np.savez(tmp_path / "tampered.npz", **changed)
    with pytest.raises(ValueError, match="fingerprints"):
        load_connected_replay(tmp_path / "tampered.npz")


def test_declared_three_vein_replay_roundtrip_keeps_native_flux_groups(tmp_path):
    legacy = synthetic_connected_replay()
    groups = legacy.boundary_group_ids.copy()
    groups[groups == 7] = 0
    with pytest.raises(ValueError, match="Inconsistent"):
        replace(legacy, boundary_group_ids=groups)
    replay = replace(
        legacy,
        boundary_group_ids=groups,
        provenance={**legacy.provenance, "external_port_group_ids": [2, 4, 5, 6]},
    )
    path = tmp_path / "connected-three-veins.npz"
    save_connected_replay(path, replay)
    loaded = load_connected_replay(path)
    assert loaded.external_group_ids == (2, 4, 5, 6)
    assert loaded.content_fingerprint() == replay.content_fingerprint()
    assert abs(loaded.volume_ledger(0.25)["volume_identity_error_m3"]) < 1e-14


def test_profile_fails_without_source_cap_interior():
    with pytest.raises(ValueError, match="no interior"):
        prepare_connected_cap_profile(synthetic_connected_replay())


def test_refinement_preserves_moving_native_cap_facets_and_creates_a_connected_profile(monkeypatch):
    from cardioforger.flow import connected_flow_geometry as geometry

    replay = synthetic_connected_replay()
    motion = replay.source_positions_m.copy()
    speeds = replay.source_velocities_m_s.copy()
    motion[:, 0, 2] -= (0.1, 0.17, 0.3)
    speeds[:, 0, 2] -= (0.1, 0.22, 0.28)
    replay = replace(
        replay,
        reference_nodes_m=motion[0],
        source_positions_m=motion,
        source_velocities_m_s=speeds,
        provenance={"aortic_root": {"native_coupled_surface": True}},
    )

    def missing_lattice(reference, cap, rim):
        return None

    monkeypatch.setattr(geometry, "_lattice_cap", missing_lattice)
    refined = geometry.refine_rim_only_ports(replay)
    profile = prepare_connected_cap_profile(refined)
    for group in replay.external_group_ids:
        native = replay.boundary_triangles[replay.boundary_group_ids == group]
        split = refined.boundary_triangles[refined.boundary_group_ids == group]
        np.testing.assert_array_equal(geometry._rim(native), geometry._rim(split))
        assert refined.provenance["rim_only_ports_refined"]["ports"][str(group)]["method"] == (
            "native-facet-subdivision"
        )
        interior = np.setdiff1d(np.unique(split), np.unique(native))
        assert len(interior) == 3  # two triangle centers joined by their shared edge midpoint
        pairs = geometry._edges(split)
        assert len(np.unique(pairs[np.isin(pairs, interior).all(1)])) == 3
        assert np.all(profile.node_values[interior] > 0)
        assert np.all(profile.node_values[np.unique(native)] == 0)
        for time in (0.0, 0.4, 1.0):
            native_nodes, native_velocity = replay.interpolate_source_motion(time)
            split_nodes, split_velocity = refined.interpolate_source_motion(time)
            _, native_normals, native_areas = geometry._triangles(native_nodes, native)
            _, split_normals, split_areas = geometry._triangles(split_nodes, split)
            assert split_areas.sum() == pytest.approx(native_areas.sum(), abs=1e-14)
            native_flux = np.sum(native_velocity[native].mean(axis=1) * native_normals)
            split_flux = np.sum(split_velocity[split].mean(axis=1) * split_normals)
            assert split_flux == pytest.approx(native_flux, abs=1e-14)
            assert refined.volume_ledger(time) == pytest.approx(
                replay.volume_ledger(time), abs=1e-14
            )


def _small_measured_outlet_replay(lift_m):
    """The synthetic replay scaled to 1 cm cubes over 41 frames; the outlet rim corner 2 rises
    by ``lift_m`` and falls back as sin^2, so the two native triangles fold over the diagonal
    while the cap moves."""
    replay = synthetic_connected_replay()
    scale = 1e-2
    times = np.linspace(0.0, 1.0, 41)
    nodes = replay.reference_nodes_m
    positions = np.repeat(nodes[None], len(times), axis=0)
    velocities = np.zeros_like(positions)
    positions[:, :, 0] *= (1 + 0.1 * times + 0.05 * times**2)[:, None]
    velocities[:, :, 0] = (0.1 + 0.1 * times)[:, None] * nodes[None, :, 0]
    positions *= scale
    velocities *= scale
    positions[:, 2, 2] += lift_m * np.sin(np.pi * times) ** 2
    velocities[:, 2, 2] += lift_m * np.pi * np.sin(2 * np.pi * times)
    return replace(
        replay,
        reference_nodes_m=nodes * scale,
        times_s=times,
        source_positions_m=positions,
        source_velocities_m_s=velocities,
        hydraulic_flows_m3_s=np.zeros((len(times), 3)),
        provenance={"aortic_root": {"native_coupled_surface": True}},
    )


def _centre_fan_lattice(monkeypatch):
    """Stand-in for the planar lattice: one interior node at the vertex mean of every rim (the
    1 cm synthetic rims are too small for the real lattice)."""
    from cardioforger.flow import connected_flow_geometry as geometry

    def fan(reference, cap, rim):
        m = len(rim)
        position = {int(node): i for i, node in enumerate(rim)}
        local = [[position[int(node)] for node in face] for face in cap]
        forward = any((0, 1) in zip(face, face[1:] + face[:1], strict=True) for face in local)
        triangles = [(i, (i + 1) % m, m) for i in range(m)]
        if not forward:
            triangles = [(b, a, c) for a, b, c in triangles]
        return np.array(triangles), np.full((1, m), 1 / m), 2.5e-3

    monkeypatch.setattr(geometry, "_lattice_cap", fan)
    return geometry


def test_measured_outlet_uses_the_lattice_where_it_keeps_the_enclosed_volume(monkeypatch):
    geometry = _centre_fan_lattice(monkeypatch)
    flat = geometry.refine_rim_only_ports(_small_measured_outlet_replay(0.0))
    summary = flat.provenance["rim_only_ports_refined"]["ports"]["2"]
    assert summary["method"] == "projected-lattice"
    assert summary["lattice_cap_volume_change_ml"] < geometry.OUTLET_CAP_VOLUME_BUDGET_M3 * 1e6


def _connected_volumes(replay, times):
    return [replay.volume_ledger(float(t))["connected_volume_m3"] for t in times]


def test_measured_outlet_lattice_is_matched_to_the_native_volume_on_a_curved_moving_cap(
    monkeypatch,
):
    geometry = _centre_fan_lattice(monkeypatch)
    replay = _small_measured_outlet_replay(2e-3)
    refined = geometry.refine_rim_only_ports(replay)
    ports = refined.provenance["rim_only_ports_refined"]["ports"]
    outlet = ports["2"]
    assert outlet["method"] == "volume-matched-lattice"
    budget_ml = geometry.OUTLET_CAP_VOLUME_BUDGET_M3 * 1e6
    assert outlet["lattice_cap_volume_change_ml"] > budget_ml  # the plain lattice would fail
    assert outlet["matched_cap_volume_change_ml"] < budget_ml
    assert 0 < outlet["offset_max_mm"] < 5
    # the enclosed volume stays that of the native facets at every frame and midpoint
    times = np.sort(np.r_[replay.times_s, (replay.times_s[:-1] + replay.times_s[1:]) / 2])
    np.testing.assert_allclose(
        _connected_volumes(refined, times),
        _connected_volumes(replay, times),
        rtol=0,
        atol=geometry.OUTLET_CAP_VOLUME_BUDGET_M3,
    )
    # the rim is the native rim and does not move; the virtual nodes follow their rim
    count = len(replay.source_node_ids)
    np.testing.assert_array_equal(refined.source_positions_m[:, :count], replay.source_positions_m)
    rim = geometry._rim(replay.boundary_triangles[replay.boundary_group_ids == 2])
    np.testing.assert_array_equal(
        geometry._rim(refined.boundary_triangles[refined.boundary_group_ids == 2]), rim
    )
    # velocities are the derivative of the offset positions on the record clock
    node = count + outlet["virtual_nodes"] * 0  # the first virtual node belongs to port 2
    positions = refined.source_positions_m[:, node]
    np.testing.assert_allclose(
        refined.source_velocities_m_s[1, node],
        np.gradient(positions, replay.times_s, axis=0)[1],
        atol=0.5 * np.abs(replay.source_velocities_m_s).max(),
    )
    # an ordinary port is not held to the volume budget
    assert ports["4"]["method"] == "projected-lattice"
    assert "lattice_cap_volume_change_ml" not in ports["4"]


def test_measured_outlet_falls_back_to_the_native_subdivision_in_order(monkeypatch):
    geometry = _centre_fan_lattice(monkeypatch)
    monkeypatch.setattr(geometry, "_volume_matched_cap", lambda *args: None)
    replay = _small_measured_outlet_replay(2e-3)
    refined = geometry.refine_rim_only_ports(replay)
    outlet = refined.provenance["rim_only_ports_refined"]["ports"]["2"]
    assert outlet["method"] == "native-facet-subdivision"
    assert outlet["refused"] == "lattice changes the measured outlet volume"
    assert outlet["lattice_cap_volume_change_ml"] > geometry.OUTLET_CAP_VOLUME_BUDGET_M3 * 1e6
    # the subdivision keeps the native surface and its volume
    times = np.sort(np.r_[replay.times_s, (replay.times_s[:-1] + replay.times_s[1:]) / 2])
    np.testing.assert_allclose(
        _connected_volumes(refined, times), _connected_volumes(replay, times), rtol=0, atol=1e-18
    )
    monkeypatch.setattr(geometry, "_lattice_cap", lambda *args: None)
    unbuilt = geometry.refine_rim_only_ports(replay)
    port = unbuilt.provenance["rim_only_ports_refined"]["ports"]["4"]
    assert (port["method"], port["refused"]) == (
        "native-facet-subdivision",
        "lattice not constructible",
    )


def _rim_polygon(points):
    """A flat rim in the plane z = 0 and the two-triangle-per-vertex fan cap over it."""
    points = np.asarray(points, dtype=float)
    nodes = np.c_[points, np.zeros(len(points))]
    m = len(nodes)
    cap = np.array([(0, i, i + 1) for i in range(1, m - 1)])
    return nodes, cap, np.arange(m)


def _triangle_quality(points, triangles):
    a, b, c = (points[triangles[:, i]] for i in range(3))
    edges = [np.linalg.norm(u - v, axis=1) for u, v in ((a, b), (b, c), (c, a))]
    area = np.linalg.norm(np.cross(b - a, c - a), axis=1) / 2
    return 4 * np.sqrt(3) * area / sum(e * e for e in edges)


def test_lattice_cap_has_a_quality_floor_and_keeps_its_rim_on_a_curved_rim():
    from cardioforger.flow import connected_flow_geometry as geometry

    angle = np.linspace(0, 2 * np.pi, 40, endpoint=False)
    nodes, cap, _ = _rim_polygon(np.c_[12e-3 * np.cos(angle), 9e-3 * np.sin(angle)])
    nodes[:, 2] = 1.5e-3 * np.cos(2 * angle)  # a saddle rim
    cap = cap[:, ::-1]  # outward normal along +z or -z consistently
    built = geometry._lattice_cap(nodes, cap, geometry._rim(cap))
    assert built is not None
    triangles, weights, _ = built
    points = np.concatenate((nodes, weights @ nodes))
    assert _triangle_quality(points, triangles).min() > 0.4
    np.testing.assert_array_equal(geometry._rim(triangles), np.arange(len(nodes)))
    assert len(weights) > 20


def test_lattice_recovers_the_rim_edges_that_a_sharp_turn_breaks():
    from cardioforger.flow import connected_flow_geometry as geometry

    # a long thin rim with a one-sided notch: the notch vertex lies in the diametral circle
    # of its neighbor edge, so plain Delaunay loses that rim edge
    outline = [(0, 0), (12, 0), (24, 0), (24, 8), (12, 8), (12.5, 1.0), (11.5, 8), (0, 8)]
    # the notch reaches down to y = 1 from the top edge
    outline = [
        (0, 0),
        (6, 0),
        (12, 0),
        (18, 0),
        (24, 0),
        (24, 10),
        (13, 10),
        (12, 1.2),
        (11, 10),
        (0, 10),
    ]
    nodes, cap, rim = _rim_polygon(np.array(outline) * 1e-3)
    layout = geometry._lattice_layout(nodes, cap, rim)
    assert layout is not None
    simplices = layout[0]
    edges = {tuple(sorted(e)) for e in geometry._edges(simplices)}
    m = len(outline)
    assert all(tuple(sorted((i, (i + 1) % m))) in edges for i in range(m))


def test_lattice_flips_a_diagonal_that_reuses_a_retained_edge():
    from cardioforger.flow import connected_flow_geometry as geometry

    angle = np.linspace(0, 2 * np.pi, 30, endpoint=False)
    nodes, cap, _ = _rim_polygon(np.c_[14e-3 * np.cos(angle), 4e-3 * np.sin(angle)])
    cap = cap[:, ::-1]
    rim = geometry._rim(cap)
    m = len(rim)
    plain = geometry._lattice_layout(nodes, cap, rim)
    chords = {
        tuple(sorted((int(rim[a]), int(rim[b]))))
        for a, b in geometry._edges(plain[0])
        if a < m and b < m and (b - a) % m not in (1, m - 1)
    }
    assert chords  # this thin rim leaves one diagonal between rim vertices
    flipped = geometry._lattice_layout(nodes, cap, rim, frozenset(chords))
    assert flipped is not None
    where = {int(node): i for i, node in enumerate(rim)}
    avoided = {tuple(sorted((where[u], where[v]))) for u, v in chords}
    assert not avoided & {tuple(sorted(e)) for e in geometry._edges(flipped[0])}
    assert sorted(geometry._rim(flipped[0]).tolist()) == list(range(m))


def test_refinement_records_the_cap_volume_and_the_budget(monkeypatch):
    geometry = _centre_fan_lattice(monkeypatch)
    refined = geometry.refine_rim_only_ports(_small_measured_outlet_replay(0.0))
    ports = refined.provenance["rim_only_ports_refined"]["ports"]
    assert ports["2"]["method"] == "projected-lattice"
    budget_ml = geometry.OUTLET_CAP_VOLUME_BUDGET_M3 * 1e6
    assert ports["2"]["cap_volume_budget_ml"] == budget_ml
    assert ports["2"]["cap_volume_change_ml"] < budget_ml
    # a port that is not a measured outlet reports its change without a budget
    assert "cap_volume_budget_ml" not in ports["4"] and "cap_volume_change_ml" in ports["4"]


def test_aortic_extension_uses_only_attached_vessel_and_exact_distal_surface():
    nodes = np.array(
        [(x, y, z) for z in range(3) for x, y in ((0, 0), (1, 0), (1, 1), (0, 1))], dtype=float
    )
    cube = np.array(
        [[0, 1, 2, 6], [0, 2, 3, 6], [0, 3, 7, 6], [0, 7, 4, 6], [0, 4, 5, 6], [0, 5, 1, 6]]
    )
    unrelated = nodes[:8] + np.array([10, 0, 0])
    nodes = np.concatenate((nodes, unrelated))
    cells = np.concatenate((cube, cube + 4, cube + 12))
    tags = np.repeat([35, 39, 39], 6)
    cap = np.array([[0, 3, 2], [0, 2, 1]])
    distal = np.array([[8, 9, 10], [8, 10, 11]])
    block, owner, added, outlet, ids = aortic_root_extension(
        nodes, cells, tags, distal, np.full(2, 159), cap
    )
    assert set(ids) == set(range(12))
    assert set(owner).issubset(set(ids))
    assert block.max() < 12
    assert outlet.sum() == 2
    assert np.all(added[outlet])
    assert (~added).sum() == 2
    assert validate_closed_genus_zero(block)["genus"] == 0
    with pytest.raises(ValueError, match="distal truncation"):
        aortic_root_extension(nodes, cells, tags, distal, np.zeros(2, dtype=int), cap)
    with pytest.raises(ValueError, match="material39"):
        aortic_root_extension(
            nodes, cells, np.where(tags == 39, 31, tags), distal, np.full(2, 159), cap
        )


def test_connected_cli_defaults_to_aortic_root():
    import argparse

    from cardioforger.flow.connected_flow_replay import add_arguments

    parser = argparse.ArgumentParser()
    add_arguments(parser)
    args = ["--source", "source", "--output", "output"]
    assert parser.parse_args(args).aortic_root
    assert not parser.parse_args([*args, "--no-aortic-root"]).aortic_root


def test_lumped_left_flows_close_the_la_mass_balance():
    # Outward-oriented closed tetrahedron expanding uniformly: dV/dt = 3 * rate * V.
    position = np.array([[0, 0, 0], [0.02, 0, 0], [0, 0.02, 0], [0, 0, 0.02]], dtype=float)
    faces = np.array([[0, 2, 1], [0, 1, 3], [0, 3, 2], [1, 2, 3]])
    rate = 0.5
    circulation = np.zeros(17)
    circulation[8], circulation[11] = 70.0, 30.0  # AV and MV, ml/s
    frame = {"position": position, "velocity": rate * position, "circulation": circulation}
    av, mv, venous = lumped_left_flows(frame, faces)
    volume = 0.02**3 / 6
    assert (av, mv) == pytest.approx((70e-6, 30e-6))
    assert venous == pytest.approx(3 * rate * volume + 30e-6, rel=1e-12)
    with pytest.raises(KeyError):
        lumped_left_flows({"position": position, "velocity": position}, faces)
