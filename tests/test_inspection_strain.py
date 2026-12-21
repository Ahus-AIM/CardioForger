"""Saved-material strain invariants without simulation, calibration or fiber guesses."""

import json
from copy import deepcopy

import numpy as np
import pytest

from cardioforger.diagnostics.inspection_strain import (
    VIEWS,
    _contour,
    build_longitudinal_strain,
    load_longitudinal_strain,
    save_longitudinal_strain,
    validate_longitudinal_strain,
)


def model(tmp_path, transforms=None, volumes=None):
    """Faceted LV bowl with a separate explicitly labeled mitral cap."""
    count = 16
    theta = np.arange(count) * 2 * np.pi / count + 0.131
    points = [[0.0, 0.0, -1.0]]
    for z in (-0.9, -0.5, 0.0):
        radius = np.sqrt(1 - z * z)
        points.extend(
            np.column_stack((radius * np.cos(theta), radius * np.sin(theta), np.full(count, z)))
        )
    faces = [[0, 1 + j, 1 + (j + 1) % count] for j in range(count)]
    for ring in range(2):
        for j in range(count):
            a, b = 1 + ring * count + j, 1 + ring * count + (j + 1) % count
            faces.extend([[a, b, b + count], [a, b + count, a + count]])
    wall_count = len(faces)
    center = len(points)
    points.append([0.0, 0.0, 0.0])
    faces.extend([1 + 2 * count + j, 1 + 2 * count + (j + 1) % count, center] for j in range(count))
    faces = np.asarray(faces, dtype=np.int64)
    labels = np.r_[np.full(wall_count, 31), np.full(count, 37)]
    cells = []
    for face in faces:
        cells.append([*face, len(points)])
        points.append(np.mean(np.asarray(points)[face], axis=0) * 0.9 + [0.01, 0.02, -0.03])
    reference = np.asarray(points) * 50  # millimetres
    parameters = np.zeros((len(cells), 11))
    parameters[:, 10] = labels
    path = tmp_path / "case.npz"
    np.savez(
        path,
        cells=np.asarray(cells),
        parameters=parameters,
        triangles=faces,
        surface_ids=np.full(len(faces), 131),
    )
    planes = {}
    for name, angle in zip(VIEWS, [0.23, 1.13, 2.18], strict=True):
        planes[name] = {
            "origin": [2.15, 1.85, 0.0],
            "u": [-np.sin(angle), np.cos(angle), 0.0],
            "v": [0.0, 0.0, 1.0],
            "normal": [np.cos(angle), np.sin(angle), 0.0],
        }
    metadata = {"planes": planes, "archive_sha256": "caller-bound-bundle"}
    transforms = transforms or [lambda x: x, lambda x: x]
    times = np.arange(len(transforms), dtype=float) + 1.6
    arrays = {
        "frame_times_s": times,
        "history_times_s": times.copy(),
        "chambers_volume_ml": np.column_stack(
            (
                volumes if volumes is not None else np.arange(len(times), 0, -1),
                np.ones((len(times), 3)),
            )
        ),
    }
    arrays.update(
        {
            f"frame/{i}/position_mm": transform(reference.copy())
            for i, transform in enumerate(transforms)
        }
    )
    return metadata, arrays, path


def test_uniform_shortening_reference_zero_and_material_weights(tmp_path):
    metadata, source, case = model(tmp_path, [lambda x: x, lambda x: 0.9 * x])
    info, arrays = build_longitudinal_strain(metadata, source, case)
    np.testing.assert_allclose(arrays["strain_percent"][0], 0, atol=0, rtol=0)
    np.testing.assert_allclose(arrays["strain_percent"][1], -10, atol=1e-12, rtol=0)
    assert info["reference_index"] == 0
    for name in VIEWS:
        np.testing.assert_allclose(arrays[f"{name}_edge_weights"].sum(1), 1)
        assert info["view_details"][name]["endpoint_cap_labels"] == [37, 37]
    assert "clinical GLS" in info["limitations"]
    assert not arrays["strain_percent"].flags.writeable


def test_actual_maximum_volume_frame_is_reference_not_first_or_longest(tmp_path):
    metadata, source, case = model(
        tmp_path, [lambda x: 0.9 * x, lambda x: x, lambda x: 0.8 * x], [1, 3, 2]
    )
    info, arrays = build_longitudinal_strain(metadata, source, case)
    assert info["reference_index"] == 1
    assert info["reference_time_s"] == source["frame_times_s"][1]
    np.testing.assert_allclose(
        arrays["strain_percent"], np.array([[-10] * 3, [0] * 3, [-20] * 3]), atol=1e-12
    )


def test_rigid_translation_and_rotation_leave_material_lengths_unchanged(tmp_path):
    angle = 0.73
    rotation = np.array(
        [[np.cos(angle), -np.sin(angle), 0], [np.sin(angle), np.cos(angle), 0], [0, 0, 1.0]]
    )
    metadata, source, case = model(tmp_path, [lambda x: x, lambda x: x @ rotation + [120, -20, 44]])
    _, arrays = build_longitudinal_strain(metadata, source, case)
    np.testing.assert_allclose(arrays["strain_percent"], 0, atol=1e-12, rtol=0)


def test_directional_deformation_has_view_specific_response_without_sign_clipping(tmp_path):
    metadata, source, case = model(tmp_path, [lambda x: x, lambda x: x * [1.2, 0.9, 1.0]])
    _, arrays = build_longitudinal_strain(metadata, source, case)
    assert np.ptp(arrays["strain_percent"][1]) > 0.1
    assert np.any(arrays["strain_percent"][1] > 0)


def contour_fixture(depths):
    # Disconnected vertical strips: each reference-plane intersection is one simple chain.
    points, faces, caps = [], [], {}
    for start, end in depths:
        offset = len(points)
        points.extend([[-1, start, 0], [1, start, 0], [-1, end, 0], [1, end, 0]])
        faces.extend([[offset, offset + 1, offset + 2], [offset + 1, offset + 3, offset + 2]])
        caps[(offset, offset + 1)] = {37}
        caps[(offset + 2, offset + 3)] = {35}
    plane = {
        "origin": np.zeros(3),
        "u": np.array([0, 0, 1]),
        "v": np.array([0, 1, 0]),
        "normal": np.array([1, 0, 0]),
    }
    return np.asarray(points, float), np.asarray(faces), caps, plane


def test_apical_component_selection_preserves_basal_exclusion_provenance():
    points, faces, caps, plane = contour_fixture([(-10, 0), (2, 3)])
    selected, info = _contour(points, faces, np.arange(4), caps, plane)
    assert len(selected["segments"]) == 2
    assert selected["reference_points_mm"][:, 1].min() == -10
    assert info["excluded_components"] == [{"apical_depth_mm": 2.0, "length_mm": 1.0}]
    assert selected["endpoint_cap_labels"].tolist() == [37, 35]


def test_ambiguous_or_degenerate_contours_reject_without_guessed_joins():
    points, faces, caps, plane = contour_fixture([(-10, 0), (-10, 1)])
    with pytest.raises(ValueError, match="Ambiguous"):
        _contour(points, faces, np.arange(4), caps, plane)
    plane["origin"] = np.array([1.0, 0, 0])
    with pytest.raises(ValueError, match="Degenerate"):
        _contour(points, faces, np.arange(4), caps, plane)


def test_nonmatching_volume_clock_and_native_node_identity_rejected(tmp_path):
    metadata, arrays, case = model(tmp_path)
    arrays["history_times_s"] = arrays["history_times_s"] + 0.01
    with pytest.raises(ValueError, match="clocks"):
        build_longitudinal_strain(metadata, arrays, case)
    arrays["history_times_s"] = arrays["frame_times_s"].copy()
    arrays["frame/1/position_mm"] = arrays["frame/1/position_mm"][:-1]
    with pytest.raises(ValueError, match="node identity"):
        build_longitudinal_strain(metadata, arrays, case)


def test_small_sidecar_roundtrip_and_immutable_reference_source_binding(tmp_path):
    metadata, source, case = model(tmp_path)
    info, arrays = build_longitudinal_strain(
        metadata, source, case, case_identity={"declared_sha256": "caller-verified"}
    )
    path = save_longitudinal_strain(tmp_path / "strain.json", info, arrays)
    loaded, numeric = load_longitudinal_strain(
        path,
        frame_times_s=source["frame_times_s"],
        source_bundle_archive_sha256="caller-bound-bundle",
    )
    assert loaded["case_identity"] == {"declared_sha256": "caller-verified"}
    for key in arrays:
        np.testing.assert_array_equal(numeric[key], arrays[key])
    with pytest.raises(ValueError, match="Fresh"):
        save_longitudinal_strain(path, info, arrays)
    with pytest.raises(ValueError, match="clocks"):
        load_longitudinal_strain(path, frame_times_s=source["frame_times_s"] + 0.01)
    with pytest.raises(ValueError, match="source bundle"):
        load_longitudinal_strain(path, source_bundle_archive_sha256="other")
    broken = {key: value.copy() for key, value in arrays.items()}
    broken["strain_percent"][1, 0] = 42
    with pytest.raises(ValueError, match="reference/formula"):
        validate_longitudinal_strain(info, broken)
    wrong_weights = {key: value.copy() for key, value in arrays.items()}
    wrong_weights["A2C_edge_weights"][0] += [0.001, -0.001]
    with pytest.raises(ValueError, match="interpolation"):
        validate_longitudinal_strain(info, wrong_weights)
    changed = deepcopy(info)
    changed["reference_index"] = 1
    with pytest.raises(ValueError, match="reference changed"):
        validate_longitudinal_strain(changed, arrays)
    record = json.loads(path.read_text())
    record["archive"] = "../other.npz"
    path.write_text(json.dumps(record))
    with pytest.raises(ValueError, match="local filename"):
        load_longitudinal_strain(path)
