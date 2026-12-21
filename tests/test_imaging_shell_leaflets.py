"""Accepted open shell surfaces enter all modality scene paths on the source clock."""

from types import SimpleNamespace

import numpy as np
import pytest
import torch

from cardioforger.imaging.scene.shell_leaflets import (
    AcceptedShellLayer,
    RecordShellSource,
    append_shell_scene,
    thin_surface_contains,
)
from cardioforger.imaging.volume import VoxelGrid


class Source:
    times_s = np.array([0.0, 1.0])

    def sample(self, time_s, positions_m, *, policy):
        assert policy == "exact"
        if time_s not in self.times_s:
            raise ValueError("No accepted shell frame")
        return tuple(
            SimpleNamespace(
                name=name,
                time_s=time_s,
                vertices_m=np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
                + np.array([0.0, 0.0, time_s + offset]),
                triangles=np.array([[0, 1, 2]]),
                triangle_thickness_m=np.array([0.1]),
                provenance={"source": name, "sha256": name * 10},
            )
            for name, offset in [("aortic", 0.0), ("mitral", 2.0)]
        )


def frame(time):
    return SimpleNamespace(
        time_s=time, positions_m=np.zeros((1, 3)), mesh_identity="mesh", source_identity="a" * 64
    )


def test_open_triangle_occupancy_uses_physical_thickness_and_edges():
    triangle = torch.tensor(
        [[[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]], dtype=torch.float64
    )
    points = torch.tensor(
        [[0.2, 0.2, 0.049], [0.2, 0.2, 0.051], [0.8, 0.8, 0.0], [-0.02, 0.2, 0.0]]
    )
    assert thin_surface_contains(points, triangle, torch.tensor([0.1])).tolist() == [
        True,
        False,
        False,
        True,
    ]


def test_voxel_paint_and_blood_exclusion_follow_saved_motion():
    layer = AcceptedShellLayer(Source(), frame(0.0), "cpu")
    grid = VoxelGrid((0.0, 0.0, -0.05), 0.1, (2, 2, 12))
    empty = torch.zeros(grid.shape, dtype=torch.int32)
    initial, counts = layer.paint(empty, grid, frame(0.0))
    moved, _ = layer.paint(empty, grid, frame(1.0))
    assert counts["scene:aortic_leaflet"] == 4
    assert (initial[:, :, 0] == 2601).all()
    assert (moved[:, :, 10] == 2601).all()
    assert not (initial == moved).all()
    assert not empty.any()
    points = torch.tensor([[0.1, 0.1, 0.0], [0.1, 0.1, 1.0]], dtype=torch.float64)
    assert layer.solid_occupancy(points, frame(0.0)).tolist() == [True, False]
    assert layer.solid_occupancy(points, frame(1.0)).tolist() == [False, True]


def test_native_hollow_rings_are_not_relabelled_as_legacy_solid_passages():
    source = Source()
    native = AcceptedShellLayer(source, frame(0), "cpu", hollow_rings=True)
    legacy = AcceptedShellLayer(source, frame(0), "cpu")
    assert native.material_role_overrides == {}
    assert legacy.material_role_overrides == {35: "blood", 37: "blood"}
    grid = VoxelGrid((2.0, 2.0, 2.0), 0.1, (1, 1, 2))
    labels = torch.tensor([[[35, 37]]], dtype=torch.int32)
    painted, _ = native.paint(labels, grid, frame(0))
    assert torch.equal(painted, labels)
    original, _ = legacy.paint(labels, grid, frame(0))
    assert original.tolist() == [[[1035, 1037]]]


def test_ultrasound_interfaces_and_persistent_scatterers_share_geometry():
    layer = AcceptedShellLayer(Source(), frame(0.0), "cpu")
    surfaces = layer.interfaces(frame(1.0))
    assert surfaces[0].positions[0, 2] == 1.0
    assert (surfaces[0].first_role, surfaces[0].second_role) == ("blood", "connective")
    cloud = layer.scatterers(1e-6, 5)
    first, second = cloud.move(frame(0.0)), cloud.move(frame(1.0))
    torch.testing.assert_close(
        second - first, torch.tensor([0.0, 0.0, 1.0]).double().expand_as(first)
    )
    assert set(cloud.part_id.tolist()) == {2601, 2602}
    assert layer.solid_occupancy(first, frame(0.0)).all()
    with pytest.raises(ValueError, match="No accepted shell"):
        layer.interfaces(frame(0.5))


def test_explicit_reference_retains_original_scene(tmp_path):
    args = SimpleNamespace(no_shell_leaflets=True, shell_run=None)
    sentinel = object()
    assert append_shell_scene(sentinel, args, frame(0.0), "cpu") is sentinel


def test_default_us_depth_extends_five_cm_with_other_sampling_retained():
    import json

    from cardioforger.imaging.materials import default_config_path

    for name in ("us_phased_array_default.json", "us_phased_array_focused.json"):
        config = json.loads(default_config_path(name).read_text())
        assert config["depth_m"] == 0.20
        assert config["image"]["samples_axial"] == 512
        assert config["image"]["lines"] == 160
        assert config["image"]["pixels_per_mm"] == 2.0


def test_ultrasound_surface_offsets_allow_independent_shell_vertex_counts():
    from test_imaging_us import roles_and_materials, us_mesh, us_parts

    from cardioforger.imaging.scene.layer import LayerInterface
    from cardioforger.imaging.us.protocol import USSurfaces
    from cardioforger.imaging.us.surfaces import SurfaceScatterers

    positions, cells, labels, faces = us_mesh()
    assignment, acoustic = roles_and_materials()
    parts = us_parts(positions, cells, labels, faces, assignment.wall_bands_m())
    layer = AcceptedShellLayer(Source(), frame(0.0), "cpu")
    interfaces = layer.interfaces(frame(0.0))
    # A second independently sized surface must start after the first surface's
    # actual vertices, rather than another entire myocardial vertex block.
    last = interfaces[-1]
    interfaces[-1] = LayerInterface(
        last.name,
        torch.cat([last.positions, last.positions[:1]]),
        last.triangles,
        last.first_role,
        last.second_role,
    )
    surfaces = SurfaceScatterers.sample(
        parts,
        acoustic.roles,
        positions,
        USSurfaces(enabled=True, density_per_mm2=1e-5),
        7,
        "cpu",
        scene_interfaces=interfaces,
    )
    xyz, amplitude = surfaces.evaluate(
        torch.as_tensor(positions), torch.zeros(3), [item.positions for item in interfaces]
    )
    assert len(xyz) == 10
    assert torch.isfinite(amplitude).all()
    assert (xyz[:, 2] == 0).sum() == 5
    assert (torch.isclose(xyz[:, 2], torch.tensor(2.0, dtype=xyz.dtype))).sum() == 5


def test_shell_replaces_entire_static_valve_proxy_volume_with_blood():
    layer = AcceptedShellLayer(Source(), frame(0.0), "cpu")
    grid = VoxelGrid((10.0, 10.0, 10.0), 0.1, (2, 2, 1))
    original = torch.tensor([35, 37, 1035, 1037], dtype=torch.int32).reshape(grid.shape)
    painted, _ = layer.paint(original, grid, frame(0.0))
    assert painted.flatten().tolist() == [1035, 1037, 1035, 1037]
    assert original.flatten().tolist() == [35, 37, 1035, 1037]


def test_ultrasound_proxy_becomes_blood_and_only_exact_block_caps_disappear():
    from test_imaging_us import roles_and_materials, us_mesh, us_parts

    from cardioforger.imaging.us.protocol import USSurfaces
    from cardioforger.imaging.us.scatterers import TissueScatterers
    from cardioforger.imaging.us.surfaces import SurfaceScatterers

    positions, cells, labels, faces = us_mesh()
    labels[:] = 35
    assignment, acoustic = roles_and_materials()
    parts = us_parts(positions, cells, labels, faces, assignment.wall_bands_m())
    original = TissueScatterers.sample(parts, assignment, acoustic.roles, positions, 0.01, 7, "cpu")
    replaced = TissueScatterers.sample(
        parts, assignment, acoustic.roles, positions, 0.01, 7, "cpu", role_overrides={35: "blood"}
    )
    assert original.counts_by_role["valve"] > 0
    assert replaced.counts_by_role["valve"] == 0
    assert replaced.counts_by_role["blood"] == original.counts_by_role["valve"]
    settings = USSurfaces(enabled=True, density_per_mm2=0.01)
    reference = SurfaceScatterers.sample(parts, acoustic.roles, positions, settings, 7, "cpu")
    active = SurfaceScatterers.sample(
        parts, acoustic.roles, positions, settings, 7, "cpu", exclude_block_labels=(35,)
    )
    assert reference.summary["endocardium:LV"]["faces"] > 0
    assert active.summary["endocardium:LV"]["faces"] == 0
    for chamber in ("RA", "RV", "LA"):
        assert (
            active.summary[f"endocardium:{chamber}"]["faces"]
            == reference.summary[f"endocardium:{chamber}"]["faces"]
        )


def test_native_passage_blood_uses_saved_velocity_without_duplicate_tissue(tmp_path):
    from test_imaging_us import roles_and_materials, us_mesh, us_parts
    from test_imaging_us_temporal import write_fields

    from cardioforger.imaging.us.flow import FlowSeries
    from cardioforger.imaging.us.scatterers import BloodScatterers, TissueScatterers

    positions, cells, labels, faces = us_mesh()
    labels[:] = 35
    assignment, acoustic = roles_and_materials()
    parts = us_parts(positions, cells, labels, faces, assignment.wall_bands_m())
    fields = np.zeros((3, 64, 64, 64), dtype=np.float32)
    fields[0] = 0.1
    write_fields(tmp_path, [0.0, 0.01, 0.02], fields)
    flow = FlowSeries(tmp_path, "cpu")
    blood = BloodScatterers.seed_lumens(
        parts, positions, 1.0, 0.01, 7, 0.0, "cpu", flow_chambers=("LV", "LA")
    )
    count = blood.count
    blood.add_passages(parts, positions, (35,), flow.field(0), 0.01, 1.0)
    assert blood.count - count == blood.passage_counts["35"] > 0
    assert blood.passage_flow_counts["35"] == blood.passage_counts["35"]
    assert blood.flow_mask[count:].all()
    initial = blood.seed_positions[count:]
    moved = flow.advect(initial.clone(), 0.0, 0.01)
    torch.testing.assert_close(
        moved - initial,
        torch.tensor([0.001, 0.0, 0.0]).double().expand_as(initial),
        rtol=1e-5,
        atol=1e-10,
    )
    tissue = TissueScatterers.sample(
        parts,
        assignment,
        acoustic.roles,
        positions,
        0.01,
        7,
        "cpu",
        role_overrides={35: "blood"},
        exclude_labels=(35,),
    )
    assert tissue.count == 0


def test_uncovered_connector_blood_is_not_given_a_velocity():
    from test_imaging_us import roles_and_materials, us_mesh, us_parts

    from cardioforger.imaging.us.flow import FlowField
    from cardioforger.imaging.us.scatterers import BloodScatterers

    positions, cells, labels, faces = us_mesh()
    labels[:] = 37
    assignment, _ = roles_and_materials()
    parts = us_parts(positions, cells, labels, faces, assignment.wall_bands_m())
    field = FlowField(
        0.0,
        torch.ones(3, 3, 3, 3),
        torch.ones(3),
        0.001,
        (3, 3, 3),
        torch.ones(3, 3, 3, dtype=torch.bool),
    )
    blood = BloodScatterers.seed_lumens(parts, positions, 1.0, 0.01, 7, 0.0, "cpu")
    count = blood.count
    blood.add_passages(parts, positions, (37,), field, 0.01, 1.0)
    assert blood.passage_counts["37"] > 0
    assert blood.passage_flow_counts["37"] == 0
    assert not blood.flow_mask[count:].any()
    assert blood.wall_mask[count:].all()
    torch.testing.assert_close(
        blood.positions_at(blood.seed_positions, torch.tensor(positions)), blood.seed_positions
    )


def test_renderer_routes_passage_seeds_into_shared_flow_cloud(tmp_path):
    from imaging_support import make_frame
    from test_imaging_us import roles_and_materials, small_protocol, us_mesh, us_parts
    from test_imaging_us_temporal import write_fields

    from cardioforger.imaging.materials import MaterialSet
    from cardioforger.imaging.scene.layer import Scene
    from cardioforger.imaging.us.protocol import USProbe, USSurfaces
    from cardioforger.imaging.us.renderer import USRenderer

    positions, cells, labels, faces = us_mesh()
    labels[:] = 35
    assignment, acoustic = roles_and_materials()
    parts = us_parts(positions, cells, labels, faces, assignment.wall_bands_m())
    fields = np.zeros((3, 64, 64, 64), dtype=np.float32)
    fields[0] = 0.1
    write_fields(tmp_path, [0.0, 0.01, 0.02], fields)
    initial = make_frame(positions, 0.0)
    layer = AcceptedShellLayer(Source(), initial, "cpu")
    protocol = small_protocol(
        scatterers_per_mm3=0.01,
        blood_scatterers_per_mm3=0.01,
        surfaces=USSurfaces(enabled=False),
        probe=USProbe((0.04, 0.04, -0.01), (0, 0, 1), (1, 0, 0)),
    )
    prepared = USRenderer(7, flow_directory=tmp_path).prepare(
        parts, MaterialSet(assignment, acoustic), protocol, "cpu", initial, Scene([layer])
    )
    blood = prepared.scene["blood"]
    assert prepared.scene["tissue"].count == 0
    assert not len(prepared.scene["passage_index"])
    assert blood.passage_counts["35"] > 0
    assert blood.passage_counts["37"] == 0
    assert blood.passage_flow_counts["35"] == blood.passage_counts["35"]
    passage = blood.chamber == -1
    assert blood.flow_mask[passage].all()
    assert set(torch.nonzero(passage).flatten().tolist()) <= set(
        prepared.scene["flow_index"].tolist()
    )


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_fused_shell_occupancy_matches_reference_regions_and_moving_inputs(dtype):
    if not torch.cuda.is_available():
        pytest.skip("CUDA is required for fused shell occupancy")
    device = torch.device("cuda:1" if torch.cuda.device_count() > 1 else "cuda:0")
    generator = torch.Generator(device=device).manual_seed(20261025)
    triangles = torch.randn((37, 3, 3), generator=generator, device=device, dtype=dtype)
    # Include collinear and completely collapsed triangles.
    triangles[0, 2] = triangles[0, 1]
    triangles[1] = 0
    thickness = torch.full((37,), 0.1, device=device, dtype=dtype)
    points = torch.randn((4096, 3), generator=generator, device=device, dtype=dtype)
    points = torch.cat((points, triangles.reshape(-1, 3)))
    for shift in (0.0, 0.731):
        triangles.add_(shift)
        reference = thin_surface_contains(points, triangles, thickness, backend="torch")
        fused = thin_surface_contains(points, triangles, thickness, backend="fused")
        assert torch.equal(reference, fused)
        assert torch.equal(reference, thin_surface_contains(points, triangles, thickness))
    assert not thin_surface_contains(points[:0], triangles, thickness, backend="fused").numel()
    assert not thin_surface_contains(points, triangles[:0], thickness[:0], backend="fused").any()


def test_fused_shell_occupancy_boundaries_nondefault_stream_and_layer_reference():
    if not torch.cuda.is_available():
        pytest.skip("CUDA is required for fused shell occupancy")
    device = torch.device("cuda:1" if torch.cuda.device_count() > 1 else "cuda:0")
    stream = torch.cuda.Stream(device=device)
    with torch.cuda.stream(stream):
        tri = torch.tensor(
            [[[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]],
            dtype=torch.float64,
            device=device,
        )
        # Exact face/edge/vertex threshold, next representable inside/outside.
        z = torch.tensor(0.125, dtype=torch.float64, device=device)
        heights = torch.stack((torch.nextafter(z, z * 0), z, torch.nextafter(z, z * 2)))
        points = torch.cat(
            [
                torch.stack((torch.full_like(heights, x), torch.full_like(heights, y), heights), 1)
                for x, y in ((0.2, 0.2), (0.0, 0.0), (0.5, 0.5))
            ]
        )
        thickness = torch.tensor([0.25], dtype=torch.float64, device=device)
        reference = thin_surface_contains(points, tri, thickness, backend="torch")
        fused = thin_surface_contains(points, tri, thickness, backend="fused")
        layer = AcceptedShellLayer(Source(), frame(0.0), device)
        layer_ref = layer.solid_occupancy(points, frame(0.0), backend="torch")
        layer_fused = layer.solid_occupancy(points, frame(0.0), backend="fused")
    stream.synchronize()
    assert torch.equal(reference, fused)
    assert torch.equal(layer_ref, layer_fused)
    # Oblique geometry, edge offsets and exactly-on-band points exercise bounds
    # independently of axis alignment. Query tensor contents change in place.
    with torch.cuda.stream(stream):
        angle = torch.tensor(0.731, device=device, dtype=torch.float64)
        rotation = torch.eye(3, device=device, dtype=torch.float64)
        rotation[0, 0] = rotation[2, 2] = angle.cos()
        rotation[0, 2], rotation[2, 0] = angle.sin(), -angle.sin()
        tri.copy_(tri @ rotation)
        points.copy_(points @ rotation)
        rotated_ref = thin_surface_contains(points, tri, thickness, backend="torch")
        rotated_fused = thin_surface_contains(points, tri, thickness, backend="fused")
    stream.synchronize()
    assert torch.equal(rotated_ref, rotated_fused)


def test_shell_occupancy_backend_validation():
    points = torch.zeros((1, 3))
    triangles = torch.zeros((1, 3, 3))
    thickness = torch.ones(1)
    with pytest.raises(ValueError, match="backend"):
        thin_surface_contains(points, triangles, thickness, backend="unknown")
    with pytest.raises(ValueError, match="CUDA"):
        thin_surface_contains(points, triangles, thickness, backend="fused")


def test_tensor_shell_bindings_preserve_draws_and_independent_geometry_gradients():
    layer = AcceptedShellLayer(Source(), frame(0.0), "cpu")
    cloud = layer.scatterers(1e-6, 5)
    coordinates = layer.tensor_vertices(frame(0.0))
    torch.testing.assert_close(
        cloud.move_vertices(coordinates), cloud.move(frame(0.0)), rtol=1e-14, atol=1e-15
    )
    interfaces = layer.tensor_interfaces(coordinates)
    assert interfaces[0].positions is coordinates["aortic"]
    parameter = torch.tensor(0.03, dtype=torch.float64, requires_grad=True)
    direction = coordinates["aortic"].new_tensor(
        [[0.01, 0.0, 0.02], [0.0, 0.01, -0.01], [0.01, 0.01, 0.0]]
    )
    weights = torch.linspace(0.1, 1.0, len(cloud.part_id) * 3, dtype=torch.float64).reshape(-1, 3)

    def objective(value):
        changed = {**coordinates, "aortic": coordinates["aortic"] + value * direction}
        return (cloud.move_vertices(changed) * weights).sum()

    (gradient,) = torch.autograd.grad(objective(parameter), (parameter,))
    step = 1e-4
    difference = (objective(parameter.detach() + step) - objective(parameter.detach() - step)) / (
        2 * step
    )
    assert torch.isfinite(gradient) and gradient.abs() > 0
    torch.testing.assert_close(gradient, difference, rtol=1e-7, atol=1e-9)


class FakeRecord:
    """The BeatRecord surface RecordShellSource uses: world shells already registered."""

    layout = "unified"
    run = "fake"
    times = np.array([0.0, 0.001, 0.002])

    def __init__(self, valid=(False, True, True)):
        shell = SimpleNamespace(
            triangles=np.array([[0, 1, 2]]),
            triangle_thickness_m=np.array([0.1]),
            chords=np.zeros((0, 2), int),
        )
        self.static = SimpleNamespace(shells={"aortic": shell, "mitral": shell})
        self.valid = np.array(valid)

    def series(self, name):
        if name != "shell_valid":
            raise KeyError(name)
        return self.valid

    def frame(self, index):
        tri = np.array([[0.0, 0, 0], [1, 0, 0], [0, 1, 0]]) + index
        ok = self.valid[index]
        return SimpleNamespace(
            index=index,
            position=np.full((1, 3), float(index)),
            shell_aortic_position_m=tri if ok else None,
            shell_mitral_position_m=tri + 5 if ok else None,
            shell_mitral_chord_anchor_m=np.ones((2, 3)) if ok else None,
        )


def test_record_shell_source_serves_registered_world_shells_exactly():
    source = RecordShellSource(FakeRecord())
    assert source.times_s.tolist() == [0.001, 0.002]
    surfaces = source.sample(0.001, np.full((1, 3), 1.0), policy="exact")
    assert [s.name for s in surfaces] == ["aortic", "mitral"]
    assert surfaces[1].vertices_m[0, 0] == 6.0 and len(surfaces[1].chord_anchors_m) == 2
    assert len(surfaces[0].chord_anchors_m) == 0
    with pytest.raises(ValueError, match="differs from actual"):
        source.sample(0.001, np.zeros((1, 3)), policy="exact")
    with pytest.raises(ValueError, match="No accepted shell"):
        source.sample(0.0, np.zeros((1, 3)), policy="exact")  # shell_valid False: never filled
    with pytest.raises(ValueError, match="No accepted shell"):
        source.sample(0.0015, np.zeros((1, 3)), policy="exact")
    mid = source.sample(0.0015, np.zeros((1, 3)), policy="linear")
    assert mid[0].vertices_m[0, 0] == pytest.approx(1.5)
    assert mid[0].provenance["source_times_s"] == [0.001, 0.002]


def test_record_shell_rf_bound_covers_interfaces_and_thickness_samples(monkeypatch):
    source = RecordShellSource(FakeRecord())
    source.static["mitral"].chords = np.array([[0, 0], [1, 1]])
    frames = [frame(source.record.times[i]) for i in (1, 2)]
    for i, endpoint in enumerate(frames, start=1):
        endpoint.positions_m = source.record.frame(i).position
    layer = AcceptedShellLayer(source, frames[0], "cpu", thickness_m_by_valve={"mitral": 0.2})
    cloud = layer.scatterers(1e-6, seed=7)
    origin = torch.tensor([0.4, 1.2, 7.0], dtype=torch.float64)

    interfaces_bound = layer.rf_record_radius_bound(frames, origin)
    cloud_bound = cloud.rf_record_radius_bound(frames, origin)
    calls = []
    original = layer._recorded_geometry_radius_bounds

    def compute(*args):
        calls.append(1)
        return original(*args)

    monkeypatch.setattr(layer, "_recorded_geometry_radius_bounds", compute)
    cache = {}

    def reach(motion):
        raise AssertionError("Recorded shell proof needs no motion field")

    def memoize(owner, compute):
        if id(owner) not in cache:
            cache[id(owner)] = compute()
        return cache[id(owner)]

    reach.memoize_bound = memoize
    assert layer.rf_record_radius_bound(frames, origin, motion_reach=reach) == interfaces_bound
    assert cloud.rf_record_radius_bound(frames, origin, motion_reach=reach) == cloud_bound
    assert layer.rf_record_anchor_radius_bound(frames, origin, "mitral", motion_reach=reach) > 0
    assert layer.rf_record_anchor_radius_bound(frames, origin, "aortic", motion_reach=reach) is None
    assert len(calls) == 1
    assert cloud_bound > interfaces_bound
    for endpoint in frames:
        for interface in layer.interfaces(endpoint):
            assert (interface.positions - origin).norm(dim=1).max() <= interfaces_bound
        assert (cloud.move(endpoint) - origin).norm(dim=1).max() <= cloud_bound

    bad_frame = SimpleNamespace(time_s=frames[0].time_s, positions_m=frames[0].positions_m + 1)
    with pytest.raises(ValueError, match="differs from actual"):
        layer.rf_record_radius_bound([bad_frame], origin)
    assert cloud.rf_record_radius_bound(frames, origin.fill_(float("nan"))) is None


def test_bounded_shell_paint_matches_entire_lattice():
    layer = AcceptedShellLayer(Source(), frame(0.0), "cpu")
    for origin in [(-0.23, -0.17, -0.19), (2.0, 2.0, 2.0), (-3.0, -3.0, -3.0)]:
        grid = VoxelGrid(origin, 0.13, (14, 13, 18))
        original = torch.arange(np.prod(grid.shape), dtype=torch.int32).reshape(grid.shape) % 9
        expected = original.clone()
        points = grid.world_centres("cpu").reshape(-1, 3)
        counts = {}
        from cardioforger.imaging import parts

        for surface in layer._surfaces(frame(0.0)):
            vertices, faces, thickness = layer._geometry(surface, "cpu")
            mask = thin_surface_contains(points, vertices[faces], thickness)
            name = "scene:" + surface.name + "_leaflet"
            expected.view(-1)[mask] = parts.part_ids()[name]
            counts[name] = int(mask.sum())
        actual, actual_counts = layer.paint(original, grid, frame(0.0))
        assert torch.equal(actual, expected)
        assert actual_counts == counts


def test_saved_shell_pose_reuse_keeps_position_validation(monkeypatch):
    record = FakeRecord()
    saved = record.frame(1)
    source = RecordShellSource(record)
    monkeypatch.setattr(record, "frame", lambda index: pytest.fail("unexpected source reread"))
    surfaces = source.sample(0.001, saved.position, source_frame=saved)
    assert np.array_equal(surfaces[0].vertices_m, saved.shell_aortic_position_m)
    with pytest.raises(ValueError, match="differs from actual"):
        source.sample(0.001, saved.position + 1, source_frame=saved)


@pytest.mark.parametrize("name", ["aortic", "mitral", "tricuspid", "pulmonary"])
def test_recorded_leaflet_default_and_explicit_floor_preserve_rotated_occupancy(name):
    from dataclasses import replace

    from cardioforger.imaging.scene.shell_leaflets import imaging_shell_surface
    from cardioforger.valves.shell_frames import ShellSurface

    source = Source().sample(0.0, None, policy="exact")[0]
    original = replace(
        ShellSurface(
            **vars(source),
            chord_anchors_m=np.zeros((0, 3)),
            chord_edges=np.zeros((0, 2), dtype=int),
        ),
        name=name,
        triangle_thickness_m=np.array([0.0002]),
    )
    assert imaging_shell_surface(original) is original
    surface = imaging_shell_surface(original, 0.0015)
    assert original.triangle_thickness_m[0] == 0.0002
    assert surface.triangle_thickness_m[0] == 0.0015
    assert imaging_shell_surface(original, None) is original
    assert np.array_equal(surface.vertices_m, original.vertices_m)
    tri = torch.tensor(surface.vertices_m[surface.triangles], dtype=torch.float64)
    centre = tri[0].mean(0)
    normal = torch.linalg.cross(tri[0, 1] - tri[0, 0], tri[0, 2] - tri[0, 0])
    normal /= normal.norm()
    points = centre + torch.tensor([0.00070, 0.00080])[:, None] * normal
    angle = 0.73
    rotation = torch.tensor(
        [[np.cos(angle), 0, np.sin(angle)], [0, 1, 0], [-np.sin(angle), 0, np.cos(angle)]],
        dtype=torch.float64,
    )
    thickness = torch.tensor(surface.triangle_thickness_m)
    assert thin_surface_contains(points, tri, thickness).tolist() == [True, False]
    assert thin_surface_contains(points @ rotation, tri @ rotation, thickness).tolist() == [
        True,
        False,
    ]


def test_fitted_anatomy_rejects_missing_real_valves():
    from cardioforger.imaging.scene.anatomy import AnatomyLayer

    anatomy = object.__new__(AnatomyLayer)
    scene = SimpleNamespace(layers=[anatomy], subvalvular_spec=None)
    args = SimpleNamespace(beat_record=SimpleNamespace(static=SimpleNamespace(shells={})))
    with pytest.raises(ValueError, match="all four accepted valves"):
        append_shell_scene(scene, args, frame(0), "cpu")


def test_leaflet_imaging_preserves_native_attachments_in_paint_and_query():
    layer = AcceptedShellLayer(Source(), frame(0), "cpu")
    grid = VoxelGrid((0.0, 0.0, -0.05), 0.1, (2, 2, 1))
    base = torch.tensor([30, 41, 39, 1035], dtype=torch.int32).reshape(grid.shape)
    painted, counts = layer.paint(base, grid, frame(0))
    assert painted.flatten().tolist() == [30, 41, 39, 2601]
    assert counts["scene:aortic_leaflet"] == 1
    queried = layer.material_at(grid.world_centres("cpu").reshape(-1, 3), frame(0), base.flatten())
    assert torch.equal(queried, painted.flatten())


def test_per_valve_thickness_changes_imaging_occupancy_without_changing_source():
    from cardioforger.valves.shell_frames import ShellSurface

    class PhysicalSource(Source):
        def sample(self, *args, **kwargs):
            return tuple(
                ShellSurface(
                    **vars(surface),
                    chord_anchors_m=np.zeros((0, 3)),
                    chord_edges=np.zeros((0, 2), dtype=int),
                )
                for surface in super().sample(*args, **kwargs)
            )

    source = PhysicalSource()
    original = AcceptedShellLayer(source, frame(0), "cpu")
    changed = AcceptedShellLayer(source, frame(0), "cpu", thickness_m_by_valve={"mitral": 0.2})
    points = torch.tensor([[0.2, 0.2, 0.075], [0.2, 0.2, 2.075]], dtype=torch.float64)
    assert original.solid_occupancy(points, frame(0)).tolist() == [False, False]
    assert changed.solid_occupancy(points, frame(0)).tolist() == [False, True]
    assert changed.identity != original.identity
    assert source.sample(0, None, policy="exact")[1].triangle_thickness_m[0] == 0.1
    assert changed.reference[0].triangle_thickness_m[0] == 0.1
    assert changed.reference[1].triangle_thickness_m[0] == 0.2
    assert changed.material_at(points, frame(0), torch.zeros(2, dtype=torch.int32)).tolist() == [
        0,
        2602,
    ]


def test_nonfinite_later_anchor_packet_cannot_hide_in_shared_vertex_proof():
    class BadAnchors(FakeRecord):
        def frame(self, index):
            value = super().frame(index)
            if index == 2:
                value.shell_mitral_chord_anchor_m[1, 1] = np.nan
            return value

    source = RecordShellSource(BadAnchors())
    source.static["mitral"].chords = np.array([[0, 0], [1, 1]])
    frames = [frame(source.record.times[i]) for i in (1, 2)]
    for i, endpoint in enumerate(frames, start=1):
        endpoint.positions_m = source.record.frame(i).position
    layer = AcceptedShellLayer(source, frames[0], "cpu")
    origin = torch.zeros(3, dtype=torch.float64)
    assert np.isfinite(layer.rf_record_radius_bound(frames, origin))
    assert layer.rf_record_anchor_radius_bound(frames[:1], origin, "mitral") > 0
    assert layer.rf_record_anchor_radius_bound(frames, origin, "mitral") is None
    assert layer.rf_record_anchor_radius_bound(frames, origin, "unmatched-valve") is None


@pytest.mark.parametrize("count", [1, 3])
def test_malformed_anchor_count_invalidates_only_attached_family_proof(count):
    class BadCount(FakeRecord):
        def frame(self, index):
            value = super().frame(index)
            if index == 2:
                value.shell_mitral_chord_anchor_m = np.ones((count, 3))
            return value

    source = RecordShellSource(BadCount())
    source.static["mitral"].chords = np.array([[0, 0], [1, 1]])
    frames = [frame(source.record.times[i]) for i in (1, 2)]
    for i, endpoint in enumerate(frames, start=1):
        endpoint.positions_m = source.record.frame(i).position
    layer = AcceptedShellLayer(source, frames[0], "cpu")
    origin = torch.zeros(3, dtype=torch.float64)
    assert layer.rf_record_anchor_radius_bound(frames[:1], origin, "mitral") > 0
    assert layer.rf_record_anchor_radius_bound(frames, origin, "mitral") is None
    assert np.isfinite(layer.rf_record_radius_bound(frames, origin))


def test_shell_spatial_bins_cover_expanded_triangle_boxes():
    from cardioforger.imaging.scene.shell_occupancy_cuda import _spatial_bins

    generator = torch.Generator().manual_seed(52)
    low = torch.rand((160, 3), generator=generator, dtype=torch.float64) * 0.03
    high = low + torch.rand((160, 3), generator=generator, dtype=torch.float64) * 0.002
    radius = torch.full((160,), 0.0005, dtype=torch.float64)
    grid, offsets, faces = _spatial_bins(torch.cat((low, high), 1), radius)
    for point in (low - radius[:, None], high + radius[:, None], (low + high) / 2):
        ijk = np.clip(np.floor((point.numpy() - grid[:3]) / grid[3:]).astype(int), 0, 7)
        cells = (ijk[:, 0] * 8 + ijk[:, 1]) * 8 + ijk[:, 2]
        for face, cell in enumerate(cells):
            assert face in faces[offsets[cell] : offsets[cell + 1]]


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable")
def test_binned_shell_queries_preserve_original_cuda_predicate(monkeypatch):
    from cardioforger.imaging.scene import shell_occupancy_cuda as module

    torch.manual_seed(47)
    centres = torch.rand(160, 3, dtype=torch.float64, device="cuda") * 0.03
    triangles = centres[:, None] + torch.tensor(
        [[0.0, 0.0, 0.0], [0.001, 0.0, 0.0], [0.0, 0.001, 0.0]], dtype=torch.float64, device="cuda"
    )
    thickness = torch.full((160,), 0.0005, dtype=torch.float64, device="cuda")
    points = torch.cat(
        [
            triangles.mean(1) + torch.tensor([0.0, 0.0, offset], dtype=torch.float64, device="cuda")
            for offset in (0.0, 0.00025, -0.00025, 0.00025000001, -0.00025000001)
        ]
    )
    actual = module.contains(points, triangles, thickness)
    monkeypatch.setattr(module, "_spatial_bins", lambda *args: None)
    expected = module.contains(points, triangles, thickness)
    assert torch.equal(actual, expected)
