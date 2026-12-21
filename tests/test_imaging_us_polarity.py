"""Signed pressure controls independent of native RF/display qualification."""

from dataclasses import replace
from types import SimpleNamespace as NS

import numpy as np
import pytest
import torch
from imaging_support import make_frame
from test_imaging_us import roles_and_materials, small_protocol, us_mesh, us_parts

from cardioforger.imaging import parts as mesh_parts
from cardioforger.imaging.scene.layer import LayerInterface
from cardioforger.imaging.us.protocol import USProtocol, USSurfaces
from cardioforger.imaging.us.surfaces import SurfaceScatterers, _mesh_sides, _owner_map


def plane(
    *,
    signed=True,
    contract=True,
    reverse_roles=False,
    reverse_winding=False,
    validity=None,
    equal_impedance=False,
):
    points = torch.tensor(
        [[-0.001, -0.001, 0.05], [0.001, -0.001, 0.05], [0, 0.001, 0.05]], dtype=torch.float64
    )
    triangles = torch.tensor([[0, 2, 1] if reverse_winding else [0, 1, 2]])
    first, second = ("high", "low") if reverse_roles else ("low", "high")
    interface = LayerInterface("plane", points, triangles, first, second, contract, validity)
    empty = torch.empty((0, 3), dtype=torch.long)
    parts = NS(
        node_count=0,
        cells=torch.empty((0, 4), dtype=torch.long),
        labels=torch.empty(0, dtype=torch.long),
        cavity_triangles={c: empty for c in mesh_parts.CHAMBERS},
    )
    low = NS(density_kg_m3=1000.0, sound_speed_m_s=1500.0)
    high = NS(density_kg_m3=1200.0, sound_speed_m_s=1500.0)
    roles = {r: low for r in ("myocardium", "blood", "pericardial_surface", "low")}
    roles["high"] = low if equal_impedance else high
    settings = USSurfaces(
        enabled=True,
        density_per_mm2=10,
        reflection_polarity="signed_chief_ray" if signed else "magnitude",
    )
    source = SurfaceScatterers.sample(
        parts, roles, np.empty((0, 3)), settings, 4, "cpu", scene_interfaces=[interface]
    )
    frame = make_frame(np.empty((0, 3)), 0.0)
    scene = NS(identity="plane", interfaces=lambda f: [interface])
    return source, interface, frame, scene


def evaluate(source, interface, z=0.0):
    return source.evaluate(
        torch.empty((0, 3), dtype=torch.float64),
        torch.tensor([0.0, 0.0, z], dtype=torch.float64),
        [interface.positions],
    )


def test_static_interface_reuse_matches_uncached_material_side_qualification():
    cached, ci, first, scene = plane()
    reference, ri, _, reference_scene = plane()
    ci.static_geometry = True
    second = make_frame(np.empty((0, 3)), 0.002)
    cached.qualify_polarity([first, second], scene)
    reference.qualify_polarity([first, second], reference_scene)
    assert cached.polarity_scope["static_interface_cache_hits"] > 0
    assert torch.equal(cached.normal_orientation, reference.normal_orientation)
    for actual, expected in zip(evaluate(cached, ci), evaluate(reference, ri), strict=True):
        assert torch.equal(actual, expected)


def test_static_windows_reuse_applied_rows_and_match_uncached_qualification():
    cached, ci, _, scene = plane()
    reference, _, _, reference_scene = plane()
    ci.static_geometry = True
    frames = [make_frame(np.empty((0, 3)), 0.002 * k) for k in range(4)]
    for window in (frames[:2], frames[1:3], frames[2:4], frames[:1]):
        cached.qualify_polarity(window, scene)
        reference.qualify_polarity(window, reference_scene)
        assert torch.equal(cached.normal_orientation, reference.normal_orientation)
        assert (
            cached.summary["scene:plane"]["polarity"]
            == (reference.summary["scene:plane"]["polarity"])
        )
    assert cached._polarity_applied
    # A validity change on a static item must not be hidden by the applied record.
    ci._normal_valid_provider = lambda: torch.zeros(1, dtype=torch.bool)
    cached.qualify_polarity(frames[1:3], scene)
    assert cached.summary["scene:plane"]["polarity"]["eligible_sources"] == 0
    assert not cached._polarity_applied


def test_combined_vector_evaluation_matches_the_separate_channels():
    source, interface, _, scene = plane()
    source.qualify_polarity([make_frame(np.empty((0, 3)), 0.0)], scene)
    vertices = torch.empty((0, 3), dtype=torch.float64)
    origin = torch.tensor([0.0, 0.0, 0.01], dtype=torch.float64)
    scene_vertices = [interface.positions]
    x, scalar = source.evaluate(vertices, origin, scene_vertices)
    _, _, vectors = source.evaluate(vertices, origin, scene_vertices, pressure_boundary=True)
    cx, cscalar, cvectors = source.evaluate(vertices, origin, scene_vertices, with_vectors=True)
    assert torch.equal(cx, x) and torch.equal(cscalar, scalar) and torch.equal(cvectors, vectors)
    with pytest.raises(ValueError, match="not both"):
        source.evaluate(vertices, origin, scene_vertices, pressure_boundary=True, with_vectors=True)


def test_static_interface_cache_does_not_hide_changed_geometry_or_validity():
    source, interface, first, scene = plane()
    interface.static_geometry = True
    source.qualify_polarity([first], scene)
    interface.positions[2] = interface.positions[0]
    second = make_frame(np.empty((0, 3)), 0.002)
    source.qualify_polarity([second], scene)
    assert source.summary["scene:plane"]["polarity"]["eligible_sources"] == 0

    source, interface, first, scene = plane()
    interface.static_geometry = True
    source.qualify_polarity([first], scene)
    interface._normal_valid_provider = lambda: torch.zeros(1, dtype=torch.bool)
    source.qualify_polarity([second], scene)
    assert source.summary["scene:plane"]["polarity"]["eligible_sources"] == 0


def test_static_interface_cache_preserves_topology_guard():
    source, interface, first, scene = plane()
    interface.static_geometry = True
    source.qualify_polarity([first], scene)
    interface.triangles = interface.triangles[:, [0, 2, 1]].clone()
    second = make_frame(np.empty((0, 3)), 0.002)
    with pytest.raises(ValueError, match="topology changed"):
        source.qualify_polarity([second], scene)


def test_protocol_default_identity_and_signed_roundtrip():
    p = small_protocol()
    assert "reflection_polarity" not in p.surfaces.to_dict()
    assert USProtocol.from_dict(p.to_dict()).identity() == p.identity()
    signed = replace(p, surfaces=replace(p.surfaces, reflection_polarity="signed_chief_ray"))
    assert USProtocol.from_dict(signed.to_dict()).identity() == signed.identity()
    assert signed.identity() != p.identity()
    with pytest.raises(ValueError, match="reflection_polarity"):
        USSurfaces(reflection_polarity="signed")
    with pytest.raises(ValueError, match="lobe_power"):
        USSurfaces(reflection_polarity="signed_chief_ray", lobe_power=0)
    assert USSurfaces(lobe_power=0).lobe_power == 0
    with pytest.raises(ValueError, match="bool or None"):
        LayerInterface("x", torch.empty(0), torch.empty(0), "a", "b", 1)


def test_incident_side_reversal_and_reference_draw_identity():
    s, i, f, scene = plane()
    magnitude, mi, _, _ = plane(signed=False)
    for attr in ("vertex_ids", "barycentric", "group", "weight", "reference_twice_area_m2"):
        assert torch.equal(getattr(s, attr), getattr(magnitude, attr))
    with pytest.raises(ValueError, match="qualify_polarity"):
        evaluate(s, i)
    s.qualify_polarity([f], scene)
    x, below = evaluate(s, i)
    mx, mbelow = evaluate(magnitude, mi)
    _, above = evaluate(s, i, 0.1)
    assert torch.equal(x, mx)
    assert torch.equal(below, mbelow)
    assert torch.equal(above, -below)
    # Independent normal-incidence pressure: (Zhigh-Zlow)/(Zhigh+Zlow)=1/11.
    normal = torch.tensor([0.0, 0.0, 1.0], dtype=torch.float64)
    direction = -x / x.norm(dim=1, keepdim=True)
    expected = (2 / s.count) / 11 * (direction @ normal).square()
    torch.testing.assert_close(below.double(), expected, rtol=1e-7, atol=0)


@pytest.mark.parametrize(
    "swap_roles,flip_winding,contract", [(True, False, False), (False, True, False)]
)
def test_role_or_winding_contract_reversal_is_invariant(swap_roles, flip_winding, contract):
    s, i, f, scene = plane()
    other, oi, of, os = plane(
        reverse_roles=swap_roles, reverse_winding=flip_winding, contract=contract
    )
    if flip_winding:
        # Preserve physical material points under the fixture's changed vertex order.
        other.barycentric = other.barycentric[:, [0, 2, 1]]
    s.qualify_polarity([f], scene)
    other.qualify_polarity([of], os)
    x, a = evaluate(s, i)
    ox, oa = evaluate(other, oi)
    torch.testing.assert_close(x, ox, rtol=0, atol=1e-17)
    assert torch.equal(a, oa)


def test_unresolved_normal_retains_reference_and_equal_impedance_zero():
    s, i, f, scene = plane(contract=None)
    magnitude, mi, _, _ = plane(signed=False)
    s.qualify_polarity([f], scene)
    assert torch.equal(evaluate(s, i)[1], evaluate(magnitude, mi)[1])
    meta = s.summary["scene:plane"]["polarity"]
    assert meta["fallback_sources"] == s.count and meta["eligible_faces"] == 0
    # A zero impedance jump has zero original weight, regardless of incident side.
    zero, zi, zf, zs = plane(equal_impedance=True)
    zero.qualify_polarity([zf], zs)
    assert torch.count_nonzero(evaluate(zero, zi)[1]) == 0


def test_frozen_full_window_mask_and_explicit_requalification():
    s, i, f, scene = plane()
    f1 = make_frame(np.empty((0, 3)), 0.004)
    bad = replace(i, _normal_valid_provider=lambda: torch.tensor([False]))
    scene.interfaces = lambda frame: [i if frame.time_s == 0 else bad]
    full = s.qualify_polarity([f, f1], scene)
    magnitude, mi, _, _ = plane(signed=False)
    assert torch.equal(evaluate(s, i, 0.1)[1], evaluate(magnitude, mi, 0.1)[1])
    meta = s.summary["scene:plane"]["polarity"]
    assert meta["fallback_faces"] == 1 and meta["reference_fallback_area_mm2"] == pytest.approx(2.0)
    assert len(s.polarity_scope["frames"]) == 2
    short = s.qualify_polarity([f], scene)
    assert short != full
    assert s.summary["scene:plane"]["polarity"]["eligible_sources"] == s.count
    assert torch.equal(evaluate(s, i, 0.1)[1], -evaluate(magnitude, mi, 0.1)[1])
    assert s.qualify_polarity([f], scene) == short


@pytest.mark.parametrize("change", ["roles", "contract", "topology"])
def test_provider_contract_changes_fail_before_echo(change):
    s, i, f, scene = plane()
    if change == "roles":
        changed = replace(i, first_role="high")
    elif change == "contract":
        changed = replace(i, normal_first_to_second=False)
    else:
        changed = replace(i, triangles=i.triangles[:, [0, 2, 1]])
    scene.interfaces = lambda frame: [changed]
    with pytest.raises(ValueError, match="topology changed"):
        s.qualify_polarity([f], scene)


def test_owner_side_mapping_is_separate_from_winding_and_ambiguous_falls_back():
    p = torch.tensor([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]])
    parts = NS(cells=torch.tensor([[0, 1, 2, 3]]), labels=torch.tensor([30]), node_count=4)
    triangles = torch.tensor([[0, 1, 2], [0, 2, 1]])
    orientation, opposite, counts = _mesh_sides(triangles, p, 4, _owner_map(parts, "cpu"))
    assert orientation.tolist() == [-1, 1] and opposite.tolist() == [3, 3]
    assert sum(counts.values()) == 0
    duplicate = NS(cells=parts.cells.repeat(2, 1), labels=parts.labels.repeat(2), node_count=4)
    orientation, _, counts = _mesh_sides(triangles, p, 4, _owner_map(duplicate, "cpu"))
    assert orientation.tolist() == [0, 0] and counts["ambiguous_myocardial_owner_faces"] == 2


def test_mesh_source_draws_and_owner_inversion_window():
    points, cells, labels, faces = us_mesh()
    assignment, materials = roles_and_materials()
    parts = us_parts(points, cells, labels, faces, assignment.wall_bands_m())
    settings = USSurfaces(enabled=True, density_per_mm2=0.01, interface_gain=5)
    mag = SurfaceScatterers.sample(parts, materials.roles, points, settings, 4, "cpu")
    signed = SurfaceScatterers.sample(
        parts,
        materials.roles,
        points,
        replace(settings, reflection_polarity="signed_chief_ray"),
        4,
        "cpu",
    )
    for attr in ("vertex_ids", "barycentric", "weight", "group", "reference_twice_area_m2"):
        assert torch.equal(getattr(mag, attr), getattr(signed, attr))
    f = make_frame(points, 0.0)
    signed.qualify_polarity([f])
    origin = torch.tensor([0.04, 0.04, -0.05])
    x, a = signed.evaluate(torch.tensor(points), origin)
    mx, ma = mag.evaluate(torch.tensor(points), origin)
    assert torch.equal(x, mx) and torch.equal(a.abs(), ma)
    # A reflection inverts every tet: no per-frame normal repair is allowed.
    reflected = points.copy()
    reflected[:, 2] *= -1
    signed.qualify_polarity([f, make_frame(reflected, 0.004)])
    assert torch.count_nonzero(signed.normal_orientation) == 0
    assert torch.equal(signed.evaluate(torch.tensor(points), origin)[1], ma)


def test_paired_interfaces_coherent_first_born_control():
    # Incident low -> high -> low, forward propagation; signs cancel at h=0.
    r = (1.65e6 - 1.5e6) / (1.65e6 + 1.5e6)
    f, c = 2.5e6, 1540.0
    for h in (0.0, 1e-5, 4e-4):
        propagation = np.exp(-4j * np.pi * f * h / c)
        signed = r - r * propagation
        magnitude = r + r * propagation
        assert signed + magnitude == pytest.approx(2 * r)
        if h == 0:
            assert signed == 0 and abs(magnitude) == pytest.approx(2 * r)
    # Exercise opposite material contrasts in the production signed evaluator.
    first, fi, ff, fs = plane()
    second, si, sf, ss = plane(reverse_roles=True)
    first.qualify_polarity([ff], fs)
    second.qualify_polarity([sf], ss)
    a, b = evaluate(first, fi)[1], evaluate(second, si)[1]
    assert torch.equal(a, -b) and torch.count_nonzero(a + b) == 0
    assert torch.count_nonzero(a.abs() + b.abs()) == first.count
    # This is a two-interface first-Born oracle, not a multiple-reflection slab.


def test_rigid_geometry_probe_covariance_and_continuous_grazing():
    s, i, f, scene = plane()
    s.qualify_polarity([f], scene)
    _, a = evaluate(s, i)
    rotation = torch.tensor(
        [[0.0, 0.0, 1.0], [0.0, 1.0, 0.0], [-1.0, 0.0, 0.0]], dtype=torch.float64
    )
    shift = torch.tensor([0.12, -0.03, 0.08], dtype=torch.float64)
    _, moved = s.evaluate(
        torch.empty((0, 3), dtype=torch.float64), shift, [i.positions @ rotation.T + shift]
    )
    torch.testing.assert_close(a, moved, rtol=1e-6, atol=0)
    amplitudes = []
    for dz in (-1e-5, -1e-6, 0.0, 1e-6, 1e-5):
        _, value = s.evaluate(
            torch.empty((0, 3), dtype=torch.float64),
            torch.tensor([0.1, 0.0, 0.05 + dz], dtype=torch.float64),
            [i.positions],
        )
        amplitudes.append(value)
    assert float(amplitudes[2].abs().max()) < 1e-30  # barycentric FP64 roundoff
    assert torch.all(amplitudes[0] > 0) and torch.all(amplitudes[-1] < 0)
    torch.testing.assert_close(amplitudes[0], -amplitudes[-1], rtol=1e-6, atol=0)
    assert float(amplitudes[1].abs().max()) < float(amplitudes[0].abs().max()) * 0.011


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable")
def test_batched_scene_normals_and_summary_match_reference():
    from cardioforger.imaging.us.polarity_batched import scene_normals, summarize
    from cardioforger.imaging.us.surfaces import _SideBinding

    device = torch.device("cuda:0")
    torch.manual_seed(18)
    vertices = torch.randn(300, 3, device=device, dtype=torch.float64)
    vertices[3:6] = torch.tensor([[0, 0, 0], [1.1, 2.2, 3.3], [2.2, 4.4, 6.6]], device=device)
    vertices[6:9] = 0
    triangles = torch.arange(300, device=device).reshape(-1, 3).T.contiguous().T
    chosen = torch.arange(100, device=device)
    orientation = torch.ones(100, device=device, dtype=torch.int8)
    areas = torch.rand(100, device=device, dtype=torch.float64)
    binding = _SideBinding(5, 0, triangles, chosen, orientation, areas, scene_index=0)
    interface = LayerInterface("plane", vertices, triangles.clone(), "low", "high", True)
    with torch.no_grad():
        batch = scene_normals([binding], [(None, [interface])], device)
        current, topology = batch[(0, id(interface))]
        tri = vertices[triangles]
        cross = torch.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0], dim=1)
        reference = torch.isfinite(cross).all(1) & (cross.square().sum(1) > 0)
        assert topology
        assert torch.equal(current, reference)
        rows, selected, counts = summarize([binding], {0: current}, orientation)
        assert selected == [0]
        assert torch.equal(rows, torch.where(reference, orientation, 0))
        expected = [
            reference.sum(),
            (~reference).sum(),
            reference.sum(),
            (~reference).sum(),
            areas[reference].sum(),
            areas[~reference].sum(),
        ]
        torch.testing.assert_close(
            torch.tensor(counts[0], dtype=torch.float64),
            torch.tensor(expected),
            rtol=1e-12,
            atol=1e-12,
        )
        interface.static_geometry = True
        cache = {
            0: (
                vertices,
                interface.triangles,
                (vertices._version, interface.triangles._version),
                current,
            )
        }
        assert scene_normals([binding], [(None, [interface])], device, static_cache=cache) == {}
        vertices[0] += 0.1
        assert (0, id(interface)) in scene_normals(
            [binding], [(None, [interface])], device, static_cache=cache
        )
        interface.triangles[0] = interface.triangles[0].flip(0)
        assert not scene_normals([binding], [(None, [interface])], device, static_cache=cache)[
            (0, id(interface))
        ][1]
