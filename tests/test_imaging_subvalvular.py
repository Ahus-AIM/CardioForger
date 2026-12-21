"""Intraventricular anatomy: roles, wall binding, clearance, chords, band, false tendon."""

from dataclasses import asdict
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from cardioforger.imaging import parts as mesh_parts
from cardioforger.imaging.scene.paint import closest_point_barycentric
from cardioforger.imaging.scene.subvalvular import (
    PARTS,
    MuscleSpec,
    StrandSpec,
    SubvalvularLayer,
    SubvalvularSpec,
    TricuspidSubvalvularSpec,
    axis_frame,
    radial_profile,
    tube_meshes,
)
from cardioforger.imaging.volume import VoxelGrid
from cardioforger.valves.shell_frames import ShellSurface


def icosphere(levels=2):
    t = (1 + 5**0.5) / 2
    v = [(-1, t, 0), (1, t, 0), (-1, -t, 0), (1, -t, 0), (0, -1, t), (0, 1, t), (0, -1, -t)]
    v += [(0, 1, -t), (t, 0, -1), (t, 0, 1), (-t, 0, -1), (-t, 0, 1)]
    f = [(0, 11, 5), (0, 5, 1), (0, 1, 7), (0, 7, 10), (0, 10, 11), (1, 5, 9), (5, 11, 4)]
    f += [(11, 10, 2), (10, 7, 6), (7, 1, 8), (3, 9, 4), (3, 4, 2), (3, 2, 6), (3, 6, 8)]
    f += [(3, 8, 9), (4, 9, 5), (2, 4, 11), (6, 2, 10), (8, 6, 7), (9, 8, 1)]
    v = [np.array(p, float) / np.linalg.norm(p) for p in v]
    for _ in range(levels):
        cache, faces = {}, []

        def mid(a, b, cache=cache):
            key = tuple(sorted((a, b)))
            if key not in cache:
                v.append((v[a] + v[b]) / np.linalg.norm(v[a] + v[b]))
                cache[key] = len(v) - 1
            return cache[key]

        for a, b, c in f:
            ab, bc, ca = mid(a, b), mid(b, c), mid(c, a)
            faces += [(a, ab, ca), (b, bc, ab), (c, ca, bc), (ab, bc, ca)]
        f = faces
    return np.array(v), np.array(f)


def ventricle(centre, radius=0.025, height=0.09):
    """Closed ellipsoid cavity (ring side at the top, apex at the bottom) whose wall elements
    lie outside it: every cavity triangle is a face of one element with a node beyond it."""
    unit_points, faces = icosphere()
    points = unit_points * np.array([radius, radius, height / 2]) + np.array(centre)
    points[:, 2] += height / 2
    outer = points[faces].mean(1) + 0.01 * unit_points[faces].mean(1)
    return (
        np.vstack((points, outer)),
        faces,
        np.column_stack((faces, len(points) + np.arange(len(faces)))),
    )


def example(valve="mitral"):
    nodes, faces, cells = ventricle((0.0, 0.0, 0.0))
    other_nodes, other_faces, other_cells = ventricle((0.07, 0.0, 0.0))
    other_faces, other_cells = other_faces + len(nodes), other_cells + len(nodes)
    nodes = np.vstack((nodes, other_nodes))
    chamber, other = ("LV", "RV") if valve == "mitral" else ("RV", "LV")
    parts = SimpleNamespace(
        cavity_triangles={chamber: torch.as_tensor(faces), other: torch.as_tensor(other_faces)},
        cells=torch.as_tensor(np.vstack((cells, other_cells))),
        labels=torch.full((len(cells) + len(other_cells),), 30),
        node_count=len(nodes),
        mesh_identity="synthetic",
    )
    centre = np.array([0.0, 0.0, 0.045])

    def frame(t=0.0, scale=1.0):
        shift = t * np.array([0.01, 0.02, 0.03])
        return SimpleNamespace(time_s=t, positions_m=centre + (nodes - centre) * scale + shift)

    ring = [[0.02 * np.cos(a), 0.02 * np.sin(a), 0.085] for a in np.linspace(0, 6.0, 8)]
    leaflet = [[0.012 * np.cos(a), 0.012 * np.sin(a), 0.07] for a in np.linspace(0, 6.0, 12)]
    vertices = np.array(ring + leaflet)

    def surfaces(f):
        shift = f.time_s * np.array([0.01, 0.02, 0.03])
        return (
            ShellSurface(
                valve,
                f.time_s,
                vertices + shift,
                np.array([[0, 1, 2]]),
                np.array([0.0004]),
                np.zeros((12, 3)),
                np.array([[8 + k, 0] for k in range(12)]),
                {},
            ),
        )

    shell = SimpleNamespace(
        device="cpu",
        identity="shell-reference",
        _surfaces=surfaces,
        source=SimpleNamespace(provenance={}, coordinate_system="world"),
    )
    spec = SubvalvularSpec() if valve == "mitral" else TricuspidSubvalvularSpec()
    return SubvalvularLayer(shell, parts, frame(), spec, valve=valve), frame


def wall_distance(point, layer, frame):
    nodes = torch.as_tensor(frame.positions_m)
    xyz = nodes[layer.parts.cavity_triangles["LV" if layer.valve == "mitral" else "RV"]]
    bary = closest_point_barycentric(
        point[None, None], xyz[None, :, 0], xyz[None, :, 1], xyz[None, :, 2]
    )
    return float(((xyz[None] * bary[..., None]).sum(-2)[0] - point).norm(dim=-1).min())


def muscle(**values):
    base = dict(role="a", azimuth_deg=0, height=0.5, heads=1, length_m=0.02, radius_m=0.004)
    return MuscleSpec(**{"rise_deg": 40, **base, **values})


@pytest.mark.parametrize(
    "build",
    [
        lambda: SubvalvularSpec(chord_radius_m=0),
        lambda: SubvalvularSpec(muscles=()),
        lambda: SubvalvularSpec(base_flare=2.0),
        lambda: SubvalvularSpec(ring_points=2),
        lambda: SubvalvularSpec(muscles=(muscle(heads=4),)),
        lambda: SubvalvularSpec(muscles=(muscle(), muscle())),
        lambda: SubvalvularSpec(muscles=(muscle(rise_deg=95),)),
        lambda: SubvalvularSpec(false_tendon_probability=1.5),
    ],
)
def test_invalid_recipes_rejected(build):
    with pytest.raises(ValueError):
        build()


def test_recipe_round_trips_and_a_valve_refuses_the_other_recipe():
    recipe = SubvalvularSpec().recipe()
    assert SubvalvularSpec(**recipe).recipe() == recipe
    assert [m["role"] for m in recipe["muscles"]] == ["anterolateral", "posteromedial"]
    assert [m.role for m in TricuspidSubvalvularSpec().muscles] == ["anterior", "posterior"]
    with pytest.raises(ValueError, match="moderator_band_heights"):
        TricuspidSubvalvularSpec(moderator_band_heights=(0.5, 0.4))
    layer, frame = example()
    with pytest.raises(ValueError, match="cannot build"):
        SubvalvularLayer(layer.shell_layer, layer.parts, frame(), TricuspidSubvalvularSpec())


def test_heads_follow_the_roles_and_keep_their_geometry_over_the_beat():
    layer, frame = example()
    assert layer.n_head == 3  # anterolateral 1 head, posteromedial 2 heads
    reference = layer.endpoints(frame())
    for k in range(layer.n_head):
        base, tip = reference[k]
        assert 0.012 < float((tip - base).norm()) < 0.026
        assert wall_distance(base, layer, frame()) < 0.002  # the base lies on the wall
        assert wall_distance(tip, layer, frame()) > 0.005  # the tip is clear of it
    small = layer.endpoints(frame(0.0, 0.8))  # the same heart at a smaller cavity
    for k in range(layer.n_head):
        assert wall_distance(small[k, 1], layer, frame(0.0, 0.8)) > 0.005
    moved = layer.endpoints(frame(0.02))  # a rigid motion moves every endpoint with it
    torch.testing.assert_close(
        moved - reference, reference.new_tensor([0.0002, 0.0004, 0.0006]).expand_as(reference)
    )


def test_chords_join_heads_to_the_saved_leaflet_attachments_and_the_belly():
    layer, frame = example()
    reference = layer.endpoints(frame())
    chords = reference[layer.n_head + layer.n_tube :]
    surface = layer._surface(frame())
    np.testing.assert_allclose(chords[:, 1], surface.vertices_m[layer.chord_vertices])
    marginal, basal = chords[: layer.n_marginal], chords[layer.n_marginal :]
    tips = reference[: layer.n_head, 1]
    assert (torch.cdist(marginal[:, 0], tips).min(1).values < 1e-12).all()
    assert 0 < len(basal) <= 2 * layer.n_head
    heads = reference[: layer.n_head]
    on_head = heads[layer.chord_root[layer.n_marginal :, 0]]
    expected = on_head[:, 0] + 0.7 * (on_head[:, 1] - on_head[:, 0])
    # the heads are embedded 1 mm into the wall
    torch.testing.assert_close(basal[:, 0], expected, atol=1.5e-3, rtol=0)
    assert float(layer.radii[-1]) == 0.0005 > float(layer.radii[layer.n_head + layer.n_tube])
    np.testing.assert_allclose(layer.wall_bary.sum(1), 1)
    assert (layer.wall_bary >= -1e-12).all()
    assert layer.metadata()["marginal_chordae"] == 12


def test_trabecular_cords_are_wall_bound_sparse_and_regional():
    layer, frame = example()
    assert 0 < layer.n_strand <= layer.spec.strands.count == 90
    cords = layer.endpoints(frame())[layer.n_head + layer.n_special : layer.n_head + layer.n_tube]
    spec = layer.spec.strands
    length = (cords[:, 1] - cords[:, 0]).norm(dim=1)
    assert (
        float(length.min()) > 0.5 * spec.length_m[0]
        and float(length.max()) < 1.3 * spec.length_m[1]
    )
    radius = layer.radii[layer.n_head + layer.n_special : layer.n_head + layer.n_tube]
    assert spec.radius_m[0] <= float(radius.min()) and float(radius.max()) <= spec.radius_m[1]
    assert (
        layer.part_index[layer.n_head + layer.n_special : layer.n_head + layer.n_tube] == 2
    ).all()
    # the same heart draws the same cords; another heart draws other ones
    shell, parts = layer.shell_layer, layer.parts
    again = SubvalvularLayer(shell, parts, frame(), SubvalvularSpec())
    assert again.identity == layer.identity
    other = SimpleNamespace(**{**vars(parts), "mesh_identity": "another heart"})
    assert SubvalvularLayer(shell, other, frame(), SubvalvularSpec()).identity != layer.identity
    # a bare wall grows no cords; they add no specular surface
    bare = StrandSpec(
        **{**asdict(spec), "weights": {k: dict.fromkeys(v, 0.0) for k, v in spec.weights.items()}}
    )
    assert SubvalvularLayer(shell, parts, frame(), SubvalvularSpec(strands=bare)).n_strand == 0
    assert len(layer.interfaces(frame())) == layer.n_head + layer.n_special + len(
        layer.chord_vertices
    )
    # the cords end on the wall (or on a head) and are in the occupancy and the paint
    wall_wall = layer.tube_ends[layer.n_special :, 1] >= 0
    for end in cords[wall_wall].reshape(-1, 3)[:20]:
        assert wall_distance(end, layer, frame()) < 0.0015 + layer.spec.base_embed_m


def test_rf_radius_bound_contains_moving_clouds_and_interfaces(monkeypatch):
    layer, frame = example()
    cloud = layer.scatterers(1.0, 7)
    frames = [frame(0.01), frame(0.06)]
    origin = torch.tensor([0.03, -0.07, 0.11], dtype=torch.float64)
    cap = layer.rf_record_radius_bound(frames, origin)
    assert cap == cloud.rf_record_radius_bound(frames, origin, selection=torch.tensor([0]))
    for current in frames:
        for points in [cloud.move(current), *(p.positions for p in layer.interfaces(current))]:
            assert (points - origin).norm(dim=1).max() <= cap
    bad = layer.endpoints(frames[0]).clone()
    bad[0, 0, 0] = torch.inf
    monkeypatch.setattr(layer, "endpoints", lambda _: bad)
    assert layer.rf_record_radius_bound(frames, origin) is None


def test_occupancy_voxel_paint_and_brute_force_agree_and_preserve_other_parts():
    layer, frame = example()
    ends = layer.endpoints(frame())
    low, high = ends.amin((0, 1)) - 0.01, ends.amax((0, 1)) + 0.01
    points = low + (high - low) * torch.rand(20000, 3, dtype=torch.float64)
    points = torch.cat((points, ends.mean(1) + 5e-5, ends[:, 0] + 0.3 * (ends[:, 1] - ends[:, 0])))
    muscle_mask, connective, cords = layer._masks(points, ends)
    expect = [torch.zeros(len(points), dtype=torch.bool) for _ in range(3)]
    for k, (start, stop) in enumerate(ends):
        delta = stop - start
        s = ((points - start) * delta).sum(-1) / delta.square().sum()
        distance = (points - start - s[:, None] * delta).norm(dim=-1)
        taper = radial_profile(s.clamp(0, 1), layer.spec.base_flare)
        radius = layer.radii[k] * (taper if layer.taper[k] else 1.0)
        expect[int(layer.part_index[k])] |= (s >= 0) & (s <= 1) & (distance <= radius)
    assert muscle_mask.any() and connective.any() and cords.any()
    assert torch.equal(muscle_mask, expect[0]) and torch.equal(connective, expect[1])
    assert torch.equal(cords, expect[2])
    assert torch.equal(layer.solid_occupancy(points, frame()), muscle_mask | connective | cords)
    grid = VoxelGrid(tuple((low - 0.005).tolist()), 0.001, (60, 60, 120))
    part = torch.full(grid.shape, mesh_parts.CHAMBER_SURFACES["LV"], dtype=torch.int32)
    part[:5] = 7
    painted, counts = layer.paint(part, grid, frame())
    assert (painted[:5] == 7).all()
    assert all(counts[name] > 0 for name in PARTS)
    new = {mesh_parts.part_ids()[name] for name in PARTS}
    assert set(painted[painted != part].tolist()) <= new


def test_persistent_draws_and_material_coordinates_follow_the_wall():
    layer, frame = example()
    first, second = layer.scatterers(2.0, 5), layer.scatterers(2.0, 5)
    assert first.counts_by_part == second.counts_by_part
    assert first.counts_by_part[PARTS[0]] > 0 and first.counts_by_part[PARTS[1]] > 0
    torch.testing.assert_close(first.move(frame()), second.move(frame()))
    # a rigid translation leaves the material points where the reference scatterers are
    material, direction = first.material_coordinates(frame(0.03))
    assert material.shape == first.move(frame(0.03)).shape == (len(first.part_id), 3)
    shift = material.new_tensor([0.0003, 0.0006, 0.0009])
    torch.testing.assert_close(
        material - first.move(frame()), shift.expand_as(material), atol=1e-9, rtol=0
    )
    assert float((direction.norm(dim=1) - 1).abs().max()) < 1e-9


def test_saved_endpoint_velocity_transports_the_bodies_with_the_wall():
    layer, frame = example()
    points = layer.endpoints(frame(0.02))[: layer.n_head].mean(1)
    velocity = layer.velocity_m_s(points, frame(0.02), frame(0), frame(0.04))
    torch.testing.assert_close(
        velocity, velocity.new_tensor([0.01, 0.02, 0.03]).expand_as(velocity)
    )
    with pytest.raises(ValueError, match="bracketing"):
        layer.velocity_m_s(points, frame(0.02), frame(0.03), frame(0.04))


def test_surface_meshes_have_outward_normals_a_flared_base_and_a_closed_tip():
    endpoints = torch.tensor([[[0.0, 0.0, 0.0], [0.0, 0.0, 0.05]]], dtype=torch.float64)
    ((points, faces),) = tube_meshes(endpoints, 0.004, 10, 12, taper=True, flare=0.3)
    corners = points[faces]
    normal = torch.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0], dim=1)
    assert float(normal.norm(dim=1).min()) > 0  # no degenerate triangle
    side = corners.mean(1) * torch.tensor([1.0, 1.0, 0.0], dtype=torch.float64)
    assert float((normal * side).sum(1).min()) >= -1e-18  # outward on the sides
    assert torch.allclose(points[-1], endpoints[0, 1])  # the exact tip
    assert float(points[:12, :2].norm(dim=1).max()) == pytest.approx(0.004 * 1.3, rel=1e-6)
    assert torch.allclose(axis_frame(endpoints[0])[0], torch.tensor([0.0, 0.0, 1.0]).double())


def test_tricuspid_has_two_muscles_a_moderator_band_and_septal_chord_roots():
    layer, frame = example("tricuspid")
    assert layer.n_head == 3  # anterior 1 head, posterior 2 heads, no septal muscle
    assert layer.tube_names == ("moderator_band",)
    band = layer.endpoints(frame())[layer.n_head]
    assert 0.005 < float((band[1] - band[0]).norm()) < 0.06
    for end in band:
        assert wall_distance(end, layer, frame()) < 0.0015  # both ends in the wall
    names = [i.name for i in layer.interfaces(frame())]
    assert names[0] == "tricuspid:papillary:0" and "tricuspid:moderator_band" in names
    assert int(layer.part_index[layer.n_head]) == 0  # myocardium
    assert int(layer.part_index[-1]) == 1  # chords are connective tissue


def test_false_tendon_is_seeded_per_heart_connective_and_optional():
    layer, frame = example()
    shell, parts = layer.shell_layer, layer.parts
    with_tendon = SubvalvularLayer(
        shell, parts, frame(), SubvalvularSpec(false_tendon_probability=1)
    )
    again = SubvalvularLayer(shell, parts, frame(), SubvalvularSpec(false_tendon_probability=1))
    without = SubvalvularLayer(shell, parts, frame(), SubvalvularSpec(false_tendon_probability=0))
    assert with_tendon.tube_names == ("false_tendon",) and without.tube_names == ()
    assert with_tendon.identity == again.identity != without.identity
    tendon = with_tendon.endpoints(frame())[with_tendon.n_head]
    assert 0.0005 <= float(with_tendon.radii[with_tendon.n_head]) <= 0.0016
    assert int(with_tendon.part_index[with_tendon.n_head]) == 1  # connective tissue
    assert float((tendon[1] - tendon[0]).norm()) > 0.01
    # the draw belongs to the heart: the same heart gives the same answer
    spec = SubvalvularSpec()
    assert SubvalvularLayer(shell, parts, frame(), spec).tube_names == layer.tube_names


def test_a_valve_without_saved_chords_cannot_silently_render_without_anatomy():
    layer, frame = example()
    shell = SimpleNamespace(
        device="cpu",
        identity="x",
        _surfaces=lambda f: (
            ShellSurface(
                "mitral",
                0.0,
                np.zeros((3, 3)),
                np.array([[0, 1, 2]]),
                np.array([4e-4]),
                np.zeros((0, 3)),
                np.zeros((0, 2), int),
                {},
            ),
        ),
        source=SimpleNamespace(provenance={}, coordinate_system="world"),
    )
    with pytest.raises(ValueError, match="chord anchors"):
        SubvalvularLayer(shell, layer.parts, frame())
