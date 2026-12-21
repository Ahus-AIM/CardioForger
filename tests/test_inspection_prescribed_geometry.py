"""Separate design bundle semantics and meaningful persistent-scene checks."""

import json
import os

import numpy as np
import pytest

from cardioforger.diagnostics.inspection_bundle import (
    read_inspection_bundle,
    read_prescribed_geometry_bundle,
    validate_prescribed_geometry,
    write_prescribed_geometry_bundle,
)


@pytest.fixture
def geometry():
    root = np.array([[0.0, 0, 0], [1, 0, 0], [0, 1, 0]]) * 0.01
    closed = np.vstack([root, [0.003, 0.003, 0.005]])
    opened = closed.copy()
    opened[3] = [0.007, 0.006, 0.007]
    result = dict(
        root_vertices_m=root,
        root_triangles=np.array([[0, 1, 2]]),
        closed_vertices_m=closed,
        open_vertices_m=opened,
        leaflet_triangles=np.array([[0, 1, 3], [1, 2, 3], [2, 0, 3]]),
        triangle_leaflet_ids=np.arange(3),
        fixed_mask=np.array([True, True, True, False]),
        attachment_leaflet_vertex_ids=np.arange(3),
        attachment_root_vertex_ids=np.arange(3),
        opening_fraction=np.array([0.0, 0.5, 1.0]),
    )

    result["pose_vertices_m"] = np.stack([closed, (closed + opened) / 2, opened])
    result["pose_vertices_m"][:, result["fixed_mask"]] = closed[result["fixed_mask"]]
    return result


def test_separate_bundle_roundtrip_and_native_reader_rejection(tmp_path, geometry):
    path = write_prescribed_geometry_bundle(tmp_path / "bundle", geometry, {})
    metadata, saved = read_prescribed_geometry_bundle(path)
    assert metadata["units"] == {"geometry": "m", "opening_fraction": "dimensionless"}
    for key in geometry:
        np.testing.assert_array_equal(saved[key], geometry[key])
    with pytest.raises(ValueError):
        read_inspection_bundle(path)
    manifest = json.loads(path.read_text())
    manifest["archive_sha256"] = "changed"
    path.write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="hash"):
        read_prescribed_geometry_bundle(path)


@pytest.mark.parametrize(
    "field", ["frame_times_s", "native_times_s", "ecg_leads_mv", "pressure_pa", "flow_m3_s"]
)
def test_forbid_physical_history_fields(geometry, field):
    geometry[field] = np.zeros(3)
    with pytest.raises(ValueError, match="forbidden"):
        validate_prescribed_geometry(geometry)


def test_all_fixed_supports_need_exact_root_correspondence(geometry):
    geometry["attachment_leaflet_vertex_ids"] = np.array([0, 1])
    geometry["attachment_root_vertex_ids"] = np.array([0, 1])
    with pytest.raises(ValueError, match="All fixed"):
        validate_prescribed_geometry(geometry)


def test_no_unfixed_attachment_or_moving_support(geometry):
    geometry["fixed_mask"][2] = False
    with pytest.raises(ValueError, match="All fixed"):
        validate_prescribed_geometry(geometry)
    geometry["fixed_mask"][2] = True
    geometry["open_vertices_m"][0, 0] += 0.001
    with pytest.raises(ValueError, match="fixed"):
        validate_prescribed_geometry(geometry)


def test_root_boundary_must_coincide(geometry):
    geometry["root_vertices_m"][0, 0] += 0.001
    with pytest.raises(ValueError, match="coincide"):
        validate_prescribed_geometry(geometry)


@pytest.mark.parametrize("fraction", [[0, float("nan")], [-0.1, 1], [0, 1.1]])
def test_invalid_design_fraction(geometry, fraction):
    geometry["opening_fraction"] = np.array(fraction)
    with pytest.raises(ValueError, match="fraction"):
        validate_prescribed_geometry(geometry)


@pytest.mark.skipif(
    os.environ.get("CARDIAC_TEST_RENDER") != "1", reason="Explicit EGL render environment required"
)
def test_prescribed_scene_moves_pixels_and_keeps_shared_supports(geometry):
    from cardioforger.diagnostics.inspection_scene import PrescribedGeometryScene

    scene = PrescribedGeometryScene({}, geometry, window_size=(960, 400))
    try:
        closed = scene.render()
        scene.update(2)
        opened = scene.render()
        assert np.count_nonzero(np.any(closed != opened, axis=-1)) > 500
        np.testing.assert_array_equal(scene.parts[0].points, geometry["open_vertices_m"] * 1000)
        scene.set_root_visible(False)
        assert all(not actor.GetVisibility() for actor in scene.root_actors)
        assert np.any(scene.render() != opened)
    finally:
        scene.close()


def test_prescribed_pose_cannot_move_attachment(geometry):
    geometry["pose_vertices_m"][1, 0, 0] += 0.001
    with pytest.raises(ValueError, match="exactly fixed"):
        validate_prescribed_geometry(geometry)
