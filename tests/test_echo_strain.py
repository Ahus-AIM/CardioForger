"""Landmarks retain material attachment, strain invariants and explicit beam support."""

import json

import numpy as np
from test_inspection_strain import model

from cardioforger.diagnostics.echo_strain import (
    _reference_contour,
    advect,
    project,
    sample_material_contour,
)
from cardioforger.imaging.materials import default_config_path
from cardioforger.imaging.us.protocol import USProbe, USProtocol


def test_25_wall_landmarks_are_material_and_rigid_motion_preserves_strain(tmp_path):
    metadata, arrays, path = model(tmp_path)
    p = metadata["planes"]["A2C"]
    probe = USProbe((np.asarray(p["origin"]) / 1000).tolist(), p["v"], p["u"])
    reference = arrays["frame/0/position_mm"] / 1000
    with np.load(path) as case:
        contour, info = _reference_contour(case, reference, probe)
        nodes, weights, face_ids = sample_material_contour(contour, case["triangles"])
        assert nodes.shape == (25, 3) and weights.shape == (25, 3)
        assert np.array_equal(nodes, case["triangles"][face_ids])
    assert info["endpoint_names"] == ["MV", "MV"]
    assert np.all(weights >= 0) and np.allclose(weights.sum(1), 1)
    points = advect(nodes, weights, reference)
    assert np.allclose(points[[0, -1]] * 1000, contour["reference_points_mm"][[0, -1]])
    # A rigid rotation/translation leaves every material segment length unchanged.
    rotation = np.array([[0, -1, 0], [1, 0, 0], [0, 0, 1]])
    moved = reference @ rotation.T + [0.2, 0.3, -0.1]
    tracked = advect(nodes, weights, moved)
    lengths = np.linalg.norm(np.diff(points, axis=0), axis=1)
    assert np.allclose(np.linalg.norm(np.diff(tracked, axis=0), axis=1), lengths)
    shortened = advect(nodes, weights, 0.8 * reference)
    strain = np.linalg.norm(np.diff(shortened, axis=0), axis=1) / lengths - 1
    assert np.allclose(strain, -0.2)
    # The displayed path is open: no artificial segment closes the mitral gap.
    assert len(points) - 1 == 24 and np.linalg.norm(points[0] - points[-1]) > 0


def test_projection_retains_out_of_plane_offset_even_with_same_image_coordinates():
    protocol = USProtocol.from_dict(
        json.loads(default_config_path("us_realism_default.json").read_text())
    )
    probe = USProbe((0, 0, 0), (0, 0, 1), (1, 0, 0))
    points = np.array([[0.01, 0, 0.08], [0.01, 0.1, 0.08]])
    x, z = np.linspace(-0.1, 0.1, 101), np.linspace(0, 0.2, 101)
    pixels, offset, support, sector = project(
        points, probe, protocol, x, z, np.ones((101, 101), bool)
    )
    assert np.array_equal(pixels[0], pixels[1])
    assert np.array_equal(offset, [0, 0.1]) and sector.all()
    assert support[0] == 1 and support[1] < 0.1


def test_native_hollow_cap_requires_explicit_disk_and_never_becomes_wall(tmp_path):
    import pytest

    metadata, arrays, path = model(tmp_path)
    p = metadata["planes"]["A2C"]
    probe = USProbe((np.asarray(p["origin"]) / 1000).tolist(), p["v"], p["u"])
    reference = arrays["frame/0/position_mm"] / 1000
    with np.load(path) as data:
        case = {key: data[key] for key in data.files}
    cap_cells = case["parameters"][:, 10] == 37
    cap_faces = case["triangles"][cap_cells]
    case["cells"] = case["cells"][~cap_cells]
    case["parameters"] = case["parameters"][~cap_cells]
    with pytest.raises(ValueError, match="explicit native AV/MV disk"):
        _reference_contour(case, reference, probe)
    case["triangles"] = np.concatenate((case["triangles"], cap_faces))
    case["surface_ids"] = np.r_[case["surface_ids"], np.full(len(cap_faces), 171)]
    contour, info = _reference_contour(case, reference, probe)
    nodes, weights, faces = sample_material_contour(contour, case["triangles"])
    assert nodes.shape == (25, 3) and len(faces) == 25
    assert info["endpoint_names"] == ["MV", "MV"]
    assert not np.any(np.isin(faces, np.flatnonzero(cap_cells)))
    assert np.allclose(weights.sum(1), 1)


def test_pixel_endpoints_are_stable_with_float32_scan_grid_quantisation():
    protocol = USProtocol.from_dict(
        json.loads(default_config_path("us_realism_default.json").read_text())
    )
    probe = USProbe((0, 0, 0), (0, 0, 1), (1, 0, 0))
    x = np.linspace(-0.1, 0.1, 400, dtype=np.float32).astype(float)
    z = np.linspace(0, 0.2, 400, dtype=np.float32).astype(float)
    points = np.array([[x[0], 0, z[0]], [x[-1], 0, z[-1]]])
    pixels, *_ = project(points, probe, protocol, x, z, np.ones((400, 400), bool))
    assert np.allclose(pixels, [[0, 0], [399, 399]], atol=1e-10, rtol=0)
