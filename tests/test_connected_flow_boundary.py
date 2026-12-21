"""Independent closed-channel topology, moving storage and no internal forcing."""

from types import SimpleNamespace

import numpy as np
import pytest
import torch

from cardioforger.flow.coarse_flow_geometry import _rim
from cardioforger.flow.connected_flow_boundary import ConnectedDeviceBoundary


def connected_box():
    nodes, lookup, faces, groups, regions = [], {}, [], [], []

    def node(point):
        key = tuple(np.round(point, 12))
        if key not in lookup:
            lookup[key] = len(nodes)
            nodes.append(point)
        return lookup[key]

    def quad(points, normal, group, region):
        points = np.asarray(points, dtype=float)
        if np.dot(np.cross(points[1] - points[0], points[2] - points[0]), normal) < 0:
            points = points[::-1]
        ring, center = [node(p) for p in points], node(points.mean(0))
        for a, b in zip(ring, np.roll(ring, -1), strict=True):
            faces.append([a, b, center])
            groups.append(group)
            regions.append(region)

    for segment, region in enumerate((1, 2, 0)):
        a, b = 0.01 * segment, 0.01 * (segment + 1)
        for c in (0.0, 0.01):
            d = c + 0.01
            for y, direction in ((0, -1), (0.02, 1)):
                quad([[a, y, c], [b, y, c], [b, y, d], [a, y, d]], [0, direction, 0], 0, region)
            for z, direction in ((0, -1), (0.02, 1)):
                quad([[a, c, z], [b, c, z], [b, d, z], [a, d, z]], [0, 0, direction], 0, region)
    for i, y in enumerate((0.0, 0.01)):
        for j, z in enumerate((0.0, 0.01)):
            for x, direction, group, region in ((0.0, -1, 4 + 2 * i + j, 1), (0.03, 1, 2, 0)):
                quad(
                    [[x, y, z], [x, y + 0.01, z], [x, y + 0.01, z + 0.01], [x, y, z + 0.01]],
                    [direction, 0, 0],
                    group,
                    region,
                )
    sections = []
    for x, direction in ((0.02, -1), (0.01, 1)):
        ring = np.asarray(
            [
                [x, 0, 0],
                [x, 0.01, 0],
                [x, 0.02, 0],
                [x, 0.02, 0.01],
                [x, 0.02, 0.02],
                [x, 0.01, 0.02],
                [x, 0, 0.02],
                [x, 0, 0.01],
            ]
        )
        if direction < 0:
            ring = ring[::-1]
        ids, center = [node(p) for p in ring], node([x, 0.01, 0.01])
        sections.append(
            np.asarray([[a, b, center] for a, b in zip(ids, np.roll(ids, -1), strict=True)])
        )
    reference, faces, groups = np.asarray(nodes), np.asarray(faces), np.asarray(groups)
    profile = np.zeros(len(nodes))
    for group in (2, 4, 5, 6, 7):
        cap = faces[groups == group]
        profile[np.setdiff1d(np.unique(cap), _rim(cap))] = 1
    speed = 0.2 * reference + np.array([0.001, -0.002, 0.003])
    replay = SimpleNamespace(
        times_s=np.array([0.0, 0.1]),
        source_positions_m=np.stack((reference, reference + 0.1 * speed)),
        source_velocities_m_s=np.stack((0.7 * speed, 1.3 * speed)),
        motion_mode="hermite",
        hydraulic_flows_m3_s=np.array([[1e-6, 3e-6, 1.4e-6], [1.2e-6, 4e-6, 1.5e-6]]),
        boundary_triangles=faces,
        boundary_group_ids=groups,
        boundary_region_ids=np.asarray(regions),
        original_mv_triangles=tuple(sections),
    )
    return replay, profile


def test_global_closure_exact_profiles_and_no_mitral_constraints():
    replay, profile = connected_box()
    manager = ConnectedDeviceBoundary(
        replay, profile, spacing_m=0.002, device="cpu", dtype=torch.float64
    )
    assert manager.port_slots == 8  # the left and default-heart port tables keep 8 slots
    boundary = manager.sample(0.04)
    state = manager.last_geometry
    assert state["port_flow_m3_s"].shape == (8,)
    assert not torch.isin(boundary.port_id, torch.tensor([1, 3])).any()
    assert len(boundary.position_m) == 4 * len(replay.boundary_triangles)
    assert abs(float(state["target_compatibility_residual_m3_s"])) < 1e-20
    areas = manager._sum(state["face_area"], manager.groups, 8)
    correction_per_area = (
        state["port_correction_m3_s"][manager.external_ids] / areas[manager.external_ids]
    )
    torch.testing.assert_close(
        correction_per_area, correction_per_area[0].expand(5), atol=1e-18, rtol=1e-14
    )
    # Three-point rule integrates each transported P1 external profile exactly.
    count = len(replay.boundary_triangles)
    relative = boundary.target_velocity_m_s[count:] - boundary.wall_velocity_m_s[count:]
    flow = manager._sum(
        (relative * boundary.normal[count:]).sum(-1) * boundary.area_m2[count:],
        boundary.port_id[count:],
        8,
    )
    torch.testing.assert_close(flow, state["port_flow_m3_s"], atol=2e-20, rtol=2e-14)
    original = boundary.target_velocity_m_s.clone()
    manager.flows[:, 1] = 1000  # Internal reference Q cannot affect any target.
    torch.testing.assert_close(manager.sample(0.04).target_velocity_m_s, original, atol=0, rtol=0)


def test_moving_storage_ledger_matches_independent_volume_derivative_and_flux():
    replay, profile = connected_box()
    manager = ConnectedDeviceBoundary(
        replay, profile, spacing_m=0.002, device="cpu", dtype=torch.float64
    )
    stamp, delta = 0.04, 1e-6
    before = manager._geometry(stamp - delta)["region_volume_m3"].clone()
    after = manager._geometry(stamp + delta)["region_volume_m3"].clone()
    state = manager._geometry(stamp)
    torch.testing.assert_close(
        (after - before) / (2 * delta), state["region_volume_rate_m3_s"], atol=2e-15, rtol=2e-9
    )
    torch.testing.assert_close(
        state["region_volume_m3"].sum(), state["volume_m3"], atol=1e-20, rtol=1e-14
    )
    assert bool((state["region_volume_m3"] > 0).all())
    solver = SimpleNamespace(
        dtype=torch.float64,
        sample_velocity=lambda p: p.new_tensor([0.03, -0.01, 0.02]).expand_as(p),
    )
    audit = manager.dense_audit(solver, stamp, order=8)
    assert audit["finite_geometry_and_targets"] and audit["finite_sampled_velocity"]
    assert audit["relative_surface_area_vector_closure"] < 1e-14
    assert abs(audit["measured_closed_surface_divergence_flux_ml_s"]) < 1e-12
    np.testing.assert_allclose(
        audit["region_continuity_residual_ml_s_LV_LA_connector"], 0, atol=1e-12
    )
    # Section Q need not be equal/opposite: connector storage must be retained.
    assert abs(sum(audit["internal_MV_relative_outward_flux_ml_s_LV_LA"])) > 0.1
    assert (
        abs(
            audit["MV_section_sum_minus_connector_storage_ml_s"]
            - audit["region_wall_net_leak_ml_s_LV_LA_connector"][2]
        )
        < 1e-12
    )
    # A trace-free affine field matching every moving lateral wall has zero
    # connector leak, while its two measured sections differ by connector Vdot.
    position, velocity = state["position"], state["velocity"]
    low, high = position[:, 1].argmin(), position[:, 1].argmax()
    dilation = (velocity[high, 1] - velocity[low, 1]) / (position[high, 1] - position[low, 1])
    shift = velocity[low] - dilation * position[low]

    def impermeable(point):
        result = dilation * point + shift
        result[:, 0] = -2 * dilation * point[:, 0] + shift[0]
        return result

    solver.sample_velocity = impermeable
    audit = manager.dense_audit(solver, stamp, order=8)
    assert audit["wall_absolute_leak_ml_s"] < 1e-12
    assert abs(audit["MV_section_sum_minus_connector_storage_ml_s"]) < 1e-12


def test_connected_rejects_internal_cap_and_bad_profile_or_clock():
    replay, profile = connected_box()
    replay.boundary_group_ids[0] = 1
    with pytest.raises(ValueError, match="Internal MV"):
        ConnectedDeviceBoundary(replay, profile, spacing_m=0.002, device="cpu")
    replay, profile = connected_box()
    profile[replay.boundary_triangles[0, 0]] = 1
    with pytest.raises(ValueError, match=r"zero rims|wall vertices"):
        ConnectedDeviceBoundary(replay, profile, spacing_m=0.002, device="cpu")
    replay, profile = connected_box()
    manager = ConnectedDeviceBoundary(replay, profile, spacing_m=0.002, device="cpu")
    with pytest.raises(ValueError, match="clock"):
        manager.sample(0.2)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable")
def test_cuda_connected_motion_and_boundary_match_independent_cpu_path():
    replay, profile = connected_box()
    cpu = ConnectedDeviceBoundary(
        replay, profile, spacing_m=0.002, device="cpu", dtype=torch.float64
    )
    gpu = ConnectedDeviceBoundary(
        replay, profile, spacing_m=0.002, device="cuda", dtype=torch.float64
    )
    for stamp in (0, 0.035, 0.1):
        left, right = cpu.sample(stamp), gpu.sample(stamp)
        for name in (
            "position_m",
            "target_velocity_m_s",
            "normal",
            "area_m2",
            "constraint_weights",
        ):
            torch.testing.assert_close(
                getattr(left, name), getattr(right, name).cpu(), atol=2e-16, rtol=1e-12
            )


def test_serialized_profile_cannot_be_reused_for_different_source_geometry():
    from dataclasses import replace

    from cardioforger.flow.vortical_boundary import RimCapProfile

    replay, values = connected_box()
    replay.fingerprint = lambda: "correct-connected-geometry"
    profile = RimCapProfile(values, values * 1e-6, replay.fingerprint(), {})
    ConnectedDeviceBoundary(replay, profile, spacing_m=0.002, device="cpu")
    other_source = replace(profile, source_geometry_fingerprint="other-source-geometry")
    with pytest.raises(ValueError, match="geometry fingerprint"):
        ConnectedDeviceBoundary(replay, other_source, spacing_m=0.002, device="cpu")


def test_subdivided_wall_quadrature_keeps_centroids_and_integrates_port_profiles():
    replay, profile = connected_box()
    original = ConnectedDeviceBoundary(
        replay, profile, spacing_m=0.002, device="cpu", dtype=torch.float64
    )
    refined = ConnectedDeviceBoundary(
        replay,
        profile,
        spacing_m=0.002,
        device="cpu",
        dtype=torch.float64,
        wall_marker_spacing_m=0.001,
    )
    a, b = original.sample(0.04), refined.sample(0.04)
    count = len(replay.boundary_triangles)
    assert len(b.position_m) > len(a.position_m)
    # Centroid full-velocity rows are unchanged (up to summation order).
    torch.testing.assert_close(b.position_m[:count], a.position_m[:count], atol=1e-15, rtol=1e-14)
    torch.testing.assert_close(
        b.target_velocity_m_s[:count], a.target_velocity_m_s[:count], atol=1e-15, rtol=1e-12
    )
    # Midpoint sub-triangle rows partition each facet area and integrate P1 port flow exactly.
    state = refined.last_geometry
    area = refined._sum(b.area_m2[count:], b.port_id[count:], 8)
    torch.testing.assert_close(area, refined._sum(state["face_area"], refined.groups, 8))
    relative = b.target_velocity_m_s[count:] - b.wall_velocity_m_s[count:]
    flow = refined._sum(
        (relative * b.normal[count:]).sum(-1) * b.area_m2[count:], b.port_id[count:], 8
    )
    torch.testing.assert_close(flow, state["port_flow_m3_s"], atol=2e-20, rtol=2e-12)
    assert bool(b.normal_only[count:].all()) and not bool(b.normal_only[:count].any())


def test_invalid_geometry_check_option_is_rejected():
    import pytest

    from cardioforger.flow.connected_flow_boundary import ConnectedDeviceBoundary

    with pytest.raises(ValueError, match="Geometry checks"):
        ConnectedDeviceBoundary(None, None, spacing_m=0.001, geometry_checks="never")


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA graphs need CUDA")
@pytest.mark.parametrize("wall_spacing", [None, 0.0015])
def test_graphed_wall_sampling_matches_eager_sampling(wall_spacing):
    from cardioforger.flow.connected_flow_boundary import MARKER_FIELDS

    replay, profile = connected_box()
    options = {"spacing_m": 0.002, "device": "cuda", "wall_marker_spacing_m": wall_spacing}
    eager = ConnectedDeviceBoundary(replay, profile, **options)
    graphed = ConnectedDeviceBoundary(
        replay, profile, geometry_checks="interval", sample_graph=True, **options
    )
    times = np.asarray(replay.times_s)
    stamps = [times[0], 0.3 * times[0] + 0.7 * times[1], times[1], times[-1]]
    for stamp in stamps:
        a, b = eager.sample(float(stamp)), graphed.sample(float(stamp))
        for name in MARKER_FIELDS:
            assert torch.equal(getattr(a, name), getattr(b, name)), name
    graphed.verify()
    with pytest.raises(ValueError, match="interval geometry checks"):
        ConnectedDeviceBoundary(replay, profile, sample_graph=True, **options)


def test_port_table_grows_for_a_group_id_beyond_seven_and_closes_the_volume():
    """A right heart with three coronary venous inlets has groups 2, 4-8: a nine-slot table."""
    replay, _ = connected_box()
    replay.boundary_group_ids = np.where(
        replay.boundary_group_ids == 7, 8, replay.boundary_group_ids
    )
    replay.external_group_ids = (2, 4, 5, 6, 8)
    profile = np.zeros(len(replay.source_positions_m[0]))
    for group in replay.external_group_ids:
        cap = replay.boundary_triangles[replay.boundary_group_ids == group]
        profile[np.setdiff1d(np.unique(cap), _rim(cap))] = 1
    manager = ConnectedDeviceBoundary(
        replay, profile, spacing_m=0.002, device="cpu", dtype=torch.float64
    )
    assert manager.port_slots == 9
    boundary = manager.sample(0.04)
    state = manager.last_geometry
    assert state["port_flow_m3_s"].shape == (9,)
    assert float(state["port_flow_m3_s"][7]) == 0.0  # no group 7
    assert abs(float(state["target_compatibility_residual_m3_s"])) < 1e-20
    assert set(boundary.port_id.tolist()) >= {0, 2, 4, 5, 6, 8}
    # inlet share: the venous inflow splits over groups 4, 5, 6, 8 in proportion to cap area
    areas = state["face_area"]
    cap_area = manager._sum(areas, manager.groups, 9)
    raw = state["raw_port_flow_m3_s"]
    inlets = [4, 5, 6, 8]
    torch.testing.assert_close(
        raw[inlets] / raw[inlets].sum(), cap_area[inlets] / cap_area[inlets].sum()
    )


def _area_rule_reference(flow, areas):
    """The rule before 6 December 2026: every inlet (slots 4 up) takes its cap-area share."""
    return -flow[2] * areas[4:] / areas[4:].sum()


def _raw_inlets(manager, stamp):
    state = manager._geometry(stamp)
    areas = manager._sum(state["face_area"], manager.groups, manager.port_slots)
    return state["raw_port_flow_m3_s"], areas, state["reference_flow_m3_s"]


def test_without_a_mouth_the_venous_return_is_split_by_area_bit_for_bit():
    replay, profile = connected_box()
    plain = ConnectedDeviceBoundary(
        replay, profile, spacing_m=0.002, device="cpu", dtype=torch.float64
    )
    # a share is meaningless without a mouth group: any value leaves the area rule untouched
    other = ConnectedDeviceBoundary(
        replay,
        profile,
        spacing_m=0.002,
        device="cpu",
        dtype=torch.float64,
        coronary_venous_share=0.3,
    )
    raw, areas, flow = _raw_inlets(plain, 0.04)
    assert torch.equal(raw[4:], _area_rule_reference(flow, areas))  # the old formula, exactly
    assert torch.equal(_raw_inlets(other, 0.04)[0], raw)
    assert plain.metadata["venous_return_split"] == "all inlets by cap area"


def test_mouths_take_a_fixed_share_split_by_area_and_the_total_is_conserved():
    replay, profile = connected_box()
    # unequal cap areas: pull the center node of cap 7 out of its plane (a flat pyramid), so
    # that each part of the split has two inlets of different area
    cap = replay.boundary_triangles[replay.boundary_group_ids == 7]
    centre = int(np.bincount(cap.ravel()).argmax())
    replay.source_positions_m = replay.source_positions_m.copy()
    replay.source_positions_m[:, centre, 0] -= 0.03
    share = 0.05
    manager = ConnectedDeviceBoundary(
        replay,
        profile,
        spacing_m=0.002,
        device="cpu",
        dtype=torch.float64,
        coronary_groups=(6, 7),
        coronary_venous_share=share,
    )
    old = ConnectedDeviceBoundary(
        replay, profile, spacing_m=0.002, device="cpu", dtype=torch.float64
    )
    for stamp in (0.0, 0.04, 0.1):
        raw, areas, flow = _raw_inlets(manager, stamp)
        venous = -flow[2]
        assert raw[6:8].sum() == pytest.approx(share * venous, rel=1e-13)
        assert raw[4:6].sum() == pytest.approx((1 - share) * venous, rel=1e-13)
        assert raw[4:].sum() == pytest.approx(venous, rel=1e-14)  # inflow exactly conserved
        # inside each part the split is by cap area
        assert raw[6] / raw[7] == pytest.approx(areas[6] / areas[7], rel=1e-13)
        assert raw[5] / raw[4] == pytest.approx(areas[5] / areas[4], rel=1e-13)
        assert areas[7] > 1.5 * areas[6]
        assert raw[2] == flow[0] and raw[0] == raw[1] == raw[3] == 0  # outlet unchanged
        # the old rule is reproduced by the reference, and differs once the mouths are not 5 %
        reference = _area_rule_reference(flow, areas)
        assert reference.sum() == pytest.approx(venous, rel=1e-14)
        assert not torch.allclose(raw[4:], reference, rtol=1e-3)
        assert torch.equal(_raw_inlets(old, stamp)[0][4:], reference)
        # the closure still holds: targets and the moving volume balance
        state = manager._geometry(stamp)
        assert abs(float(state["target_compatibility_residual_m3_s"])) < 1e-20
    assert manager.metadata["venous_return_split"]["coronary_venous_share"] == share


def test_a_mouth_with_equal_area_to_its_inlets_still_gets_the_fixed_share():
    """The share, not the area, decides: share 0 empties the mouth, share 1 the other inlets."""
    replay, profile = connected_box()
    for share, mouth, caval in ((0.0, 0.0, 1.0), (1.0, 1.0, 0.0)):
        manager = ConnectedDeviceBoundary(
            replay,
            profile,
            spacing_m=0.002,
            device="cpu",
            dtype=torch.float64,
            coronary_groups=(7,),
            coronary_venous_share=share,
        )
        raw, _, flow = _raw_inlets(manager, 0.04)
        assert raw[7] == pytest.approx(-flow[2] * mouth, abs=1e-30)
        assert raw[4:7].sum() == pytest.approx(-flow[2] * caval, abs=1e-30)


@pytest.mark.parametrize(
    ("groups", "share"),
    [((2,), 0.05), ((6, 6), 0.05), ((9,), 0.05), ((4, 5, 6, 7), 0.05), ((6,), -0.1), ((6,), 1.5)],
)
def test_coronary_mouth_groups_and_share_are_validated(groups, share):
    replay, profile = connected_box()
    with pytest.raises(ValueError, match="Coronary vein mouths"):
        ConnectedDeviceBoundary(
            replay,
            profile,
            spacing_m=0.002,
            device="cpu",
            dtype=torch.float64,
            coronary_groups=groups,
            coronary_venous_share=share,
        )
