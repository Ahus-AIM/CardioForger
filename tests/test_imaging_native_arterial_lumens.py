"""Native arterial blood uses actual closed roots, preserving tissue and chambers."""

import hashlib
import json
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from imaging_support import IDENTITY, cube_mesh, make_frame

from cardioforger.imaging.native_arterial_lumens import (
    NativeArterialInterfaceLayer,
    validate_record_case,
)
from cardioforger.imaging.parts import MeshParts
from cardioforger.imaging.publication import require_us_acquisition
from cardioforger.imaging.scene.shell_leaflets import append_shell_scene
from cardioforger.imaging.scene.vessels import native_arterial_anchors
from cardioforger.imaging.us.flow import WallFollowingRefill, wall_blood_grid
from cardioforger.imaging.us.scatterers import BloodScatterers
from cardioforger.imaging.volume import rasterize


def root_fixture(*, mixed_materials=False):
    points, surfaces = [], {}

    def box(origin, size):
        start = len(points)
        p = (
            np.array([[x, y, z] for z in (0, size[2]) for y in (0, size[1]) for x in (0, size[0])])
            + origin
        )
        faces = np.array(
            [
                [0, 1, 3],
                [0, 3, 2],
                [4, 6, 7],
                [4, 7, 5],
                [0, 4, 5],
                [0, 5, 1],
                [2, 3, 7],
                [2, 7, 6],
                [0, 2, 6],
                [0, 6, 4],
                [1, 5, 7],
                [1, 7, 3],
            ]
        )
        tri = p[faces]
        normal = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
        flip = np.einsum("ij,ij->i", normal, tri.mean(1) - p.mean(0)) < 0
        faces[flip] = faces[flip][:, ::-1]
        points.extend(p)
        return faces + start

    for index, sid in enumerate((131, 132, 130, 133)):
        surfaces[sid] = box([-0.03 - 0.01 * index, 0, 0], [0.004, 0.004, 0.004])
    surfaces[171] = surfaces[131][:2].copy()
    surfaces[172] = surfaces[130][:2].copy()
    for lateral, proximal, distal, x in ((175, 173, 176, 0.02), (178, 174, 177, 0.05)):
        faces = box([x, 0, 0], [0.004, 0.004, 0.008])
        surfaces[lateral], surfaces[proximal], surfaces[distal] = (
            faces[4:],
            faces[:2, ::-1].copy(),
            faces[2:4],
        )
    # Each actual lateral face has one native backing owner. Distinct native
    # roles can share the same root surface number.
    cells, labels = [], []
    for sid in (175, 178):
        for index, face in enumerate(surfaces[sid]):
            triangle = np.array(points)[face]
            normal = np.cross(triangle[1] - triangle[0], triangle[2] - triangle[0])
            apex = triangle.mean(0) + 0.001 * normal / np.linalg.norm(normal)
            cells.append([*face, len(points)])
            points.append(apex)
            labels.append((35 if index == 0 else 31) if mixed_materials and index < 2 else 40)
    # A native tissue island inside the declared root must retain priority.
    start = len(points)
    points.extend(
        [[0.021, 0.001, 0.003], [0.023, 0.001, 0.003], [0.021, 0.003, 0.003], [0.021, 0.001, 0.005]]
    )
    x = np.array(points)
    cells.append([start, start + 1, start + 2, start + 3])
    labels.append(40)
    cells = np.array(cells)
    parts = MeshParts.from_arrays(
        cells, labels, surfaces, len(x), IDENTITY, {}, reference_positions=x
    )
    return parts, x, surfaces


def test_native_roots_fill_shared_blood_ids_and_protect_native_tissue():
    parts, x, _ = root_fixture()
    raw = {name: faces.clone() for name, faces in parts.cavity_triangles.items()}
    raster = rasterize(
        make_frame(x, 0), parts, 0.001, ((0.018, -0.002, -0.002), (0.056, 0.006, 0.01)), "cpu"
    )
    assert int((raster.part_id == 131).sum()) > 100
    assert int((raster.part_id == 130).sum()) == 128
    assert int((raster.part_id == 40).sum()) > 0
    assert all(torch.equal(raw[n], parts.cavity_triangles[n]) for n in raw)
    shifted = x.copy()
    shifted[:, 0] += 0.001
    moved = rasterize(
        make_frame(shifted, 0.1),
        parts,
        0.001,
        ((0.018, -0.002, -0.002), (0.056, 0.006, 0.01)),
        "cpu",
    )
    assert torch.equal(raster.part_id[:-1], moved.part_id[1:])


def test_only_actual_lateral_roots_are_acoustic_interfaces_and_rigidly_follow():
    parts, x, _ = root_fixture()
    layer = NativeArterialInterfaceLayer(parts, make_frame(x, 0), "cpu")
    first = layer.interfaces(make_frame(x, 0))
    shift = np.array([0.001, -0.002, 0.003])
    second = layer.interfaces(make_frame(x + shift, 0.1))
    assert [len(item.triangles) for item in first] == [8, 8]
    for item, live in zip(first, second, strict=True):
        assert (item.first_role, item.second_role) == ("blood", "vessel_wall")
        torch.testing.assert_close(
            live.positions, item.positions + torch.tensor(shift), rtol=0, atol=1e-17
        )
        root = parts.native_arterial_lumens[item.name.split(":")[1]]
        assert not set(map(tuple, item.triangles.tolist())) & set(
            map(tuple, root.distal_triangles.tolist())
        )
    assert layer.scatterers(1, 7).part_id.numel() == 0
    bad = SimpleNamespace(mesh_identity="another", positions_m=x)
    with pytest.raises(ValueError, match="different source meshes"):
        layer.interfaces(bad)


@pytest.mark.parametrize("kind", ["partial", "open", "orientation"])
def test_partial_open_or_inconsistently_oriented_roots_are_rejected(kind):
    parts, x, surfaces = root_fixture()
    if kind == "partial":
        del surfaces[176]
    elif kind == "open":
        surfaces[178] = surfaces[178][1:]
    else:
        surfaces[177] = surfaces[177].copy()
        surfaces[177][0] = surfaces[177][0, ::-1]
    with pytest.raises(ValueError):
        MeshParts.from_arrays(
            parts.cells, parts.labels, surfaces, len(x), IDENTITY, {}, reference_positions=x
        )


def test_native_source_case_requires_provenance_and_presence_without_rehashing(tmp_path):
    path = tmp_path / "case.npz"
    path.write_bytes(b"case-one")
    record = SimpleNamespace(
        provenance={"provenance": {"case_npz_sha256": hashlib.sha256(b"case-one").hexdigest()}}
    )
    validate_record_case(record, tmp_path)
    path.write_bytes(b"case-two")
    validate_record_case(record, tmp_path)
    path.unlink()
    with pytest.raises(FileNotFoundError):
        validate_record_case(record, tmp_path)
    with pytest.raises(ValueError, match="recorded source case identity"):
        validate_record_case(SimpleNamespace(provenance={}), tmp_path)


def test_record_root_surfaces_must_match_case_even_when_cells_and_labels_match():
    parts, x, surfaces = root_fixture()
    parameters = torch.zeros((len(parts.cells), 12), dtype=torch.float64)
    parameters[:, 10] = parts.labels
    case = SimpleNamespace(
        nodes=torch.tensor(x),
        cells=parts.cells,
        parameters=parameters,
        surfaces={sid: torch.tensor(faces.copy()) for sid, faces in surfaces.items()},
    )
    triangles = np.concatenate(list(surfaces.values()))
    ids = np.concatenate([np.full(len(faces), sid) for sid, faces in surfaces.items()])
    triangles[ids == 176] = triangles[ids == 173]
    static = SimpleNamespace(
        node_count=len(x),
        mesh={
            "cells": parts.cells.numpy(),
            "cell_labels": parts.labels.numpy(),
            "triangles": triangles,
            "surface_ids": ids,
        },
    )
    with pytest.raises(ValueError, match="arterial surfaces differ"):
        MeshParts.from_record(static, {}, case)


def test_no_shell_option_keeps_native_blood_wall_interfaces():
    parts, x, _ = root_fixture()
    args = SimpleNamespace(no_shell_leaflets=True)
    scene = append_shell_scene(None, args, make_frame(x, 0), "cpu", parts=parts)
    assert [item.name for item in scene.layers] == ["native_arterial_interfaces"]
    assert len(scene.interfaces(make_frame(x, 0))) == 2


def test_common_native_scene_frontend_keeps_declared_identity_without_rehashing(tmp_path):
    parts, x, _ = root_fixture()
    case = tmp_path / "case.npz"
    case.write_bytes(b"foreign case")
    args = SimpleNamespace(
        no_shell_leaflets=True,
        case=case,
        beat_record=SimpleNamespace(
            provenance={
                "provenance": {"case_npz_sha256": hashlib.sha256(b"accepted case").hexdigest()}
            }
        ),
    )
    append_shell_scene(None, args, make_frame(x, 0), "cpu", parts=parts)


def test_ultrasound_seeds_root_blood_and_uses_its_native_wall_motion():
    parts, x, _ = root_fixture()
    blood = BloodScatterers.seed_lumens(parts, x, 1, 0.3, 17, 0, "cpu", spacing_m=0.002)
    assert int((blood.seed_positions[:, 0] > 0.015).sum()) > 0
    ids = blood.wall_vertices.numpy()
    assert np.intersect1d(ids, np.unique(parts.native_arterial_lumens["aortic"].triangles)).size > 0
    moved = blood.positions_at(blood.seed_positions, torch.tensor(x + np.array([0.001, 0, 0])))
    torch.testing.assert_close(
        moved,
        blood.seed_positions + blood.seed_positions.new_tensor([0.001, 0, 0]),
        rtol=0,
        atol=1e-12,
    )


def test_publication_rejects_the_legacy_arterial_wall_refill(tmp_path):
    metadata = {
        "parts_summary": {"native_arterial_lumens": {"aortic": {}}},
        "scatterers": {"wall_blood_refill": {"enabled": True}},
    }
    (tmp_path / "metadata.json").write_text(json.dumps(metadata))
    with pytest.raises(ValueError, match="native vessel lumens included in blood refill"):
        require_us_acquisition(tmp_path)


def test_wall_refill_retains_native_aortic_blood_beyond_chamber_bounds():
    parts, x, _ = root_fixture()
    spacing = 0.001
    density = 1.0
    blood = BloodScatterers.seed_lumens(parts, x, 1.0, density, 17, 0.0, "cpu")
    aortic_ids = ((blood.seed_positions[:, 0] > 0.015) & (blood.chamber == 0)).nonzero().flatten()
    assert aortic_ids.numel() > 100

    # Frame coordinates are the device tensor supplied by both US renderer paths.
    vertices = torch.tensor(x)
    frame = SimpleNamespace(
        positions_m=vertices,
        mesh_identity=parts.mesh_identity,
        time_s=0.0,
        source_identity=IDENTITY,
    )
    grid, lumen = wall_blood_grid(parts, frame, "LV", spacing)
    cloud = WallFollowingRefill(blood, 0, 0.75, density, 1.0, spacing, 7, "cpu")
    points, _, ids = cloud.update(vertices, grid, lumen)
    assert torch.isin(aortic_ids, ids).all()
    torch.testing.assert_close(
        points[torch.isin(ids, aortic_ids)], blood.seed_positions[aortic_ids]
    )


def test_natural_port_anchors_use_distal_blood_radius_and_outward_direction():
    parts, x, _ = root_fixture()
    anchors = native_arterial_anchors(parts, x)
    assert set(anchors) == {"LV", "RV"}
    for chamber in anchors:
        anchor = anchors[chamber]
        assert anchor.radius_is_lumen
        assert anchor.radius_m == pytest.approx(np.sqrt(0.004**2 / np.pi))
        np.testing.assert_allclose(anchor.direction, [0, 0, 1])
        assert np.all(x[anchor.nodes, 2] == 0.008)


def test_reference_echo_exclusion_uses_native_root_blood_and_leaves_other_points():
    parts, x, _ = root_fixture()
    frame = make_frame(x, 0)
    layer = NativeArterialInterfaceLayer(parts, frame, "cpu")
    query = torch.tensor(
        [[0.022, 0.002, 0.004], [0.052, 0.002, 0.004], [0.04, 0.002, 0.004]], dtype=torch.float64
    )
    assert layer.contains_material(query, frame).tolist() == [True, True, False]


def test_lateral_interfaces_use_actual_native_backing_roles():
    parts, x, _ = root_fixture(mixed_materials=True)
    layer = NativeArterialInterfaceLayer(parts, make_frame(x, 0), "cpu")
    interfaces = layer.interfaces(make_frame(x, 0))
    for root in ("aortic", "pulmonary"):
        own = [item for item in interfaces if f":{root}:" in item.name]
        assert sorted((item.second_role, len(item.triangles)) for item in own) == [
            ("myocardium", 1),
            ("valve", 1),
            ("vessel_wall", 6),
        ]


def test_native_myocardial_root_faces_are_not_also_epicardial_echoes():
    from cardioforger.imaging.us.surfaces import epicardial_faces

    parts, x, surfaces = root_fixture(mixed_materials=True)

    def keys(f):
        return set(map(tuple, np.sort(np.asarray(f), axis=1)))

    root_faces = keys(
        torch.cat([root.lateral_triangles for root in parts.native_arterial_lumens.values()])
    )
    native = keys(epicardial_faces(parts))
    assert native and not native & root_faces
    legacy_surfaces = {sid: faces for sid, faces in surfaces.items() if sid in (130, 131, 132, 133)}
    legacy = MeshParts.from_arrays(parts.cells, parts.labels, legacy_surfaces, len(x), IDENTITY, {})
    assert len(keys(epicardial_faces(legacy)) & root_faces) == 2


def test_new_sampling_boundary_does_not_change_legacy_chamber_arrays():
    parts, x, surfaces = root_fixture()
    legacy = {sid: faces for sid, faces in surfaces.items() if sid in (130, 131, 132, 133)}
    parts = MeshParts.from_arrays(parts.cells, parts.labels, legacy, len(x), IDENTITY, {})
    assert parts.native_arterial_lumens == {}
    assert "native_arterial_lumens" not in parts.summary
    assert all(
        parts.blood_boundary_triangles(name) is faces
        for name, faces in parts.cavity_triangles.items()
    )


def test_actual_hollow_annular_tissue_is_not_eroded_to_legacy_proxy_blood():
    parts, x, surfaces = root_fixture()
    extra, cells, cube = cube_mesh(4, 0.012, origin=(0.08, 0, 0))
    keep = ~((cube[:, :2] >= 1) & (cube[:, :2] < 3)).all(1)
    cells = cells[keep] + len(x)
    points = np.concatenate((x, extra))
    cells = np.concatenate((parts.cells.numpy(), cells))
    labels = np.r_[parts.labels.numpy(), np.full(len(cells) - len(parts.cells), 35)]
    native = MeshParts.from_arrays(
        cells, labels, surfaces, len(points), IDENTITY, {35: 0.001}, reference_positions=points
    )
    legacy_surfaces = {sid: faces for sid, faces in surfaces.items() if sid in (130, 131, 132, 133)}
    legacy = MeshParts.from_arrays(
        cells, labels, legacy_surfaces, len(points), IDENTITY, {35: 0.001}
    )
    bounds = ((0.079, -0.001, -0.001), (0.093, 0.013, 0.013))
    a = rasterize(make_frame(points, 0), native, 0.0005, bounds, "cpu").part_id
    b = rasterize(make_frame(points, 0), legacy, 0.0005, bounds, "cpu").part_id
    assert int((a == 35).sum()) > 0 and not bool((a == 1035).any())
    assert int((b == 1035).sum()) > 0
    assert not bool(((a == 130) | (a == 131)).any())


def test_missing_acoustic_owner_does_not_block_voxel_paint_but_refuses_us():
    parts, x, _ = root_fixture()
    frame = make_frame(x, 0)
    # Remove the real backing cell of one lateral face, preserving the blood
    # surface. Voxel materials remain explicit; no acoustic wall may be invented.
    parts.cells = parts.cells[1:]
    parts.labels = parts.labels[1:]
    layer = NativeArterialInterfaceLayer(parts, frame, "cpu")
    assert layer.invalid_backing
    ids = torch.tensor([[[30]]], dtype=torch.int32)
    painted, counts = layer.paint(ids, None, frame)
    torch.testing.assert_close(painted, ids)
    assert counts == {}
    with pytest.raises(ValueError, match="exactly one tissue owner"):
        layer.interfaces(frame)
