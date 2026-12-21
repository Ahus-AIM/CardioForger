import json

import numpy as np
import pytest

from cardioforger.components.native_shell_bundle import (
    _array_hash,
    _source_hash,
    load_native_shell_bundle,
)
from cardioforger.valves.native_surface_bindings import NativeSurfaceBindings


def archive_fixture(path):
    source = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]])
    points = np.array([[0.2, 0.2, 0.01], [0.3, 0.2, 0.01], [0.2, 0.3, 0.01]])
    binding = NativeSurfaceBindings.prepare(
        source, np.array([[0, 1, 2]]), points, rationale="portable binding test"
    )
    faces = np.array([[0, 2, 1], [0, 1, 3], [0, 3, 2], [1, 2, 3]])
    arrays = dict(
        reference_source_nodes_m=source,
        closed_wall_triangles=faces,
        group_ids=np.zeros(4, dtype=int),
        physical_face_mask=np.ones(4, dtype=bool),
    )
    metadata = {
        "identity": "native-domain-shell-reference-bundle-v1",
        "reference_source_sha256": _source_hash(source),
        "case_sha256": "a" * 64,
        "valves": {},
    }
    for name in ("aortic", "mitral"):
        fields = dict(
            vertices=points,
            triangles=np.array([[0, 1, 2]]),
            leaflet_of_triangle=np.zeros(1, dtype=int),
            fixed=np.ones(3, dtype=bool),
            chords=np.empty((0, 2), dtype=int),
            chord_anchors=np.empty((0, 3)),
            chord_rest_m=np.empty(0),
            axis=np.array([0.0, 0.0, 1.0]),
            center=source.mean(0),
            thickness_scale=np.ones(3),
            start_vertices=np.empty((0, 3)),
            fixed_vertex_ids=np.arange(3),
            annulus_center_m=source.mean(0),
            annulus_frame_rows=np.eye(3),
            annulus_source_node_ids=np.arange(4)[:, None],
            annulus_source_weights=np.ones((4, 1)),
            annulus_reference_points_m=source,
        )
        arrays.update({name + "_" + key: value for key, value in fields.items()})
        arrays.update(
            {
                name + "_fixed_binding_" + key: value
                for key, value in binding.export_arrays().items()
            }
        )
        metadata["valves"][name] = dict(material={}, options={})
    arrays["metadata_json"] = np.array(json.dumps(metadata, sort_keys=True))
    arrays["fingerprint"] = np.array(_array_hash(arrays))
    np.savez(path, **arrays)
    return source, arrays


def test_portable_roundtrip_and_caller_source_identity(tmp_path):
    path = tmp_path / "bundle.npz"
    source, _ = archive_fixture(path)
    bundle = load_native_shell_bundle(
        path, expected_reference_source_nodes_m=source, expected_case_sha256="a" * 64
    )
    assert len(bundle.valves) == 2
    np.testing.assert_array_equal(bundle.valves["mitral"].annulus_reference_points_m, source)
    assert bundle.valves["aortic"].mesh.start_vertices is None
    assert bundle.valves["aortic"].fixed_bindings.reference_source_sha256 == _source_hash(source)
    with pytest.raises(ValueError, match="reference source arrays differ"):
        load_native_shell_bundle(path, expected_reference_source_nodes_m=source + 0.001)
    with pytest.raises(ValueError, match="source case identity differ"):
        load_native_shell_bundle(path, expected_case_sha256="b" * 64)


def test_tampered_bundle_is_rejected(tmp_path):
    path = tmp_path / "bundle.npz"
    _, arrays = archive_fixture(path)
    arrays["mitral_vertices"][0, 2] += 0.001
    np.savez(path, **arrays)
    with pytest.raises(ValueError, match="fingerprint differs"):
        load_native_shell_bundle(path)


def test_new_insertion_reference_preserves_rigid_anatomical_landmarks():
    from cardioforger.components.native_shell_bundle import _insertion_definition
    from cardioforger.valves.valve_geometry import prepare_template_valve

    angles = np.linspace(0, 2 * np.pi, 32, endpoint=False)
    ring = np.column_stack((0.016 * np.cos(angles), 0.012 * np.sin(angles), np.zeros(32)))
    source = np.concatenate((ring, np.array([[0.01, 0.005, 0.018], [-0.01, -0.005, 0.02]])))
    definition = prepare_template_valve(
        "mitral", source, np.arange(32), [0.0, 0.0, 1.0], chord_root_source_ids=np.array([32, 33])
    )
    rotation = np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
    shift = np.array([0.01, -0.02, 0.03])
    accepted = source @ rotation + shift
    posed = _insertion_definition(
        definition, accepted, {"mode": "experimental-zero-applied-load-native-insertion"}
    )
    np.testing.assert_array_equal(posed.reference_source_nodes_m, accepted)
    np.testing.assert_allclose(
        posed.vertices_m, definition.vertices_m @ rotation + shift, atol=1e-15
    )
    np.testing.assert_allclose(
        posed.pressure_normal, definition.pressure_normal @ rotation, atol=1e-15
    )
    np.testing.assert_array_equal(definition.reference_source_nodes_m, source)
