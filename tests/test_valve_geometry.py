"""CPU preparation checks for topology, source attachments and donor provenance."""

import hashlib
import json
from dataclasses import replace
from types import SimpleNamespace

import meshio
import numpy as np
import pytest
import torch

from cardioforger.valves.valve_geometry import (
    LEAFLET_NAMES,
    SourceAttachment,
    _serialize,
    import_donor_valve,
    load_valve_geometry,
    prepare_generated_clearance_patch,
    prepare_generated_secondary_chords,
    prepare_template_valve,
    register_donor_to_source,
    save_valve_geometry,
    select_wall_root_nodes,
    source_annulus_proxy,
)


def source_ring():
    angle = np.linspace(0, 2 * np.pi, 32, endpoint=False)
    ring = np.stack((0.016 * np.cos(angle), 0.012 * np.sin(angle), np.zeros_like(angle)), 1)
    walls = np.array([[0.010, 0.005, 0.018], [-0.010, -0.005, 0.020], [0.002, -0.009, 0.022]])
    return np.concatenate((ring, walls)), np.arange(32, dtype=np.int64)


def template(name="mitral", **kwargs):
    source, ids = source_ring()
    return prepare_template_valve(name, source, ids, [0.0, 0.0, 1.0], **kwargs)


def test_clearance_patch_preserves_fixed_anatomy_bindings_and_column_identity(tmp_path):
    original = template(chord_root_source_ids=np.array([32, 33]))
    changed = prepare_generated_clearance_patch(
        original,
        seed_vertex_ids=np.array([20, 21, 22]),
        source_case_sha256="a" * 64,
        rationale="Explicit generated clearance test, not measured anatomy",
    )
    fixed = np.r_[
        original.annulus.vertex_ids, np.concatenate(original.free_edges), original.roots.vertex_ids
    ]
    np.testing.assert_array_equal(changed.vertices_m[fixed], original.vertices_m[fixed])
    np.testing.assert_array_equal(
        changed.reference_source_nodes_m, original.reference_source_nodes_m
    )
    assert changed.annulus is original.annulus and changed.roots is original.roots
    assert changed.thickness_m == original.thickness_m
    shell = np.unique(original.triangles)
    assert np.linalg.norm(
        changed.vertices_m[shell] - original.vertices_m[shell], axis=1
    ).max() == pytest.approx(0.00015)
    columns = np.array(changed.provenance["material_column_hinge_vertex_ids"])
    for leaflet in range(2):
        ids = np.unique(original.triangles[original.triangle_leaflet_ids == leaflet])
        hinges = np.intersect1d(ids, original.annulus.vertex_ids)
        assert np.isin(columns[ids], hinges).all()
    assert changed.provenance["template"].endswith("v4-clearance")
    assert changed.fingerprint() != original.fingerprint()
    assert proper_chord_crossings(changed) == []
    path = tmp_path / "clearance.npz"
    save_valve_geometry(path, changed)
    assert load_valve_geometry(path).fingerprint() == changed.fingerprint()
    with pytest.raises(ValueError, match="uncorrected"):
        prepare_generated_clearance_patch(
            changed, seed_vertex_ids=np.array([20]), source_case_sha256="a" * 64, rationale="repeat"
        )
    invalid = columns.copy()
    invalid[20] = 20
    with pytest.raises(ValueError, match="annular feet"):
        replace(
            changed,
            provenance={**changed.provenance, "material_column_hinge_vertex_ids": invalid.tolist()},
        )


def test_secondary_chords_preserve_shell_roots_and_physical_insertion_offsets(tmp_path):
    original = template("tricuspid", chord_root_source_ids=np.array([32, 33, 34]))
    changed = prepare_generated_secondary_chords(
        original, source_case_sha256="a" * 64, rationale="Generated secondary insertion test"
    )
    shell = np.unique(original.triangles)
    np.testing.assert_array_equal(changed.vertices_m[shell], original.vertices_m[shell])
    np.testing.assert_array_equal(changed.chord_edges, original.chord_edges)
    np.testing.assert_array_equal(
        changed.vertices_m[original.roots.vertex_ids],
        original.vertices_m[original.roots.vertex_ids],
    )
    assert changed.roots is original.roots and changed.annulus is original.annulus
    np.testing.assert_array_equal(
        changed.chord_attachment_offsets_m, original.chord_attachment_offsets_m
    )
    assert np.all(changed.radial_coordinates[changed.chord_attachment_shell_vertex_ids] == 0.75)
    assert np.all(changed.radial_coordinates[changed.chord_attachment_vertex_ids] == 0.75)
    assert proper_chord_crossings(changed) == []
    path = tmp_path / "secondary.npz"
    save_valve_geometry(path, changed)
    assert load_valve_geometry(path).fingerprint() == changed.fingerprint()
    with pytest.raises(ValueError, match="existing material row"):
        prepare_generated_secondary_chords(
            original, source_case_sha256="a" * 64, target_radial_coordinate=0.8, rationale="test"
        )


@pytest.mark.parametrize("name", LEAFLET_NAMES)
def test_templates_have_distinct_coaptable_leaflets_and_valid_boundary_chains(name):
    geometry = template(name)
    assert geometry.leaflet_names == LEAFLET_NAMES[name]
    assert set(geometry.triangle_leaflet_ids) == set(range(len(LEAFLET_NAMES[name])))
    triangles = geometry.vertices_m[geometry.triangles]
    normals = np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0])
    assert np.all(normals @ geometry.pressure_normal > 0)
    assert all(len(edge) == 9 for edge in geometry.free_edges)
    # Opposing free edges meet on a complete central partition, rather than
    # terminating as short wall strips around a permanently uncovered aperture.
    for edge in geometry.free_edges:
        inner = geometry.vertices_m[edge[1:-1]]
        assert np.all(inner[:, 2] > 0)
    assert projected_coverage_ratio(geometry) == pytest.approx(1.0, abs=1e-12)
    assert geometry.provenance["template"].endswith("-v3")
    if name == "mitral":
        np.testing.assert_allclose(
            geometry.vertices_m[geometry.free_edges[0]],
            geometry.vertices_m[geometry.free_edges[1][::-1]],
            atol=1e-15,
        )
    else:
        free_middle = [geometry.vertices_m[edge[len(edge) // 2]] for edge in geometry.free_edges]
        np.testing.assert_allclose(free_middle, np.broadcast_to(free_middle[0], (3, 3)), atol=1e-15)
    assert not geometry.vertices_m.flags.writeable
    assert geometry.provenance["geometry_origin"] == "generated"
    assert geometry.provenance["active_contraction"] is False
    assert geometry.chord_edges.shape == (0, 2)


def test_generated_mitral_saddle_and_source_displacements_preserve_explicit_offsets():
    geometry = template()
    attachment = geometry.annulus
    reference_support = attachment.interpolate(geometry.reference_source_nodes_m)
    hinge_offset = geometry.vertices_m[attachment.vertex_ids] - reference_support
    assert np.ptp(hinge_offset[:, 2]) > 0.002
    assert np.ptp(hinge_offset[:, :2]) == 0
    displacement = np.array([0.001, -0.002, 0.003])
    moved_support = attachment.interpolate(geometry.reference_source_nodes_m + displacement)
    np.testing.assert_allclose(
        moved_support - reference_support, np.broadcast_to(displacement, moved_support.shape)
    )
    np.testing.assert_allclose(
        geometry.vertices_m[attachment.vertex_ids] + moved_support - reference_support,
        moved_support + hinge_offset,
    )
    assert "Generated" in geometry.provenance["mitral_saddle"]


@pytest.mark.parametrize("name", ["mitral", "tricuspid"])
def test_av_tethers_use_explicit_downstream_source_wall_nodes(name):
    source, ring = source_ring()
    roots = select_wall_root_nodes(name, source, ring, [0.0, 0.0, 1.0], np.arange(32, 35))
    geometry = prepare_template_valve(
        name, source, ring, [0.0, 0.0, 1.0], chord_root_source_ids=roots
    )
    offsets = np.asarray(geometry.provenance["root_rest_offsets_m"])
    np.testing.assert_allclose(
        geometry.vertices_m[geometry.roots.vertex_ids],
        geometry.roots.interpolate(source) + offsets,
    )
    # Papillary-tip projections follow generated commissures rather than arbitrary
    # equally spaced source-wall angles. Actual wall supports keep separate IDs.
    root_delta = (
        geometry.vertices_m[geometry.roots.vertex_ids]
        - geometry.vertices_m[geometry.commissure_ids]
    )
    planar_delta = root_delta - np.outer(
        root_delta @ geometry.pressure_normal, geometry.pressure_normal
    )
    np.testing.assert_allclose(planar_delta, 0, atol=1e-15)
    assert set(geometry.roots.vertex_ids).issubset(set(geometry.chord_edges.ravel()))
    assert np.all(geometry.vertices_m[geometry.roots.vertex_ids, 2] > 0.01)
    assert "not measured papillary" in geometry.roots.provenance
    assert proper_chord_crossings(geometry) == []
    ghosts = geometry.chord_attachment_vertex_ids
    parents = geometry.chord_attachment_shell_vertex_ids
    assert len(ghosts) > 0
    assert not np.isin(ghosts, geometry.triangles).any()
    np.testing.assert_allclose(
        np.linalg.norm(geometry.vertices_m[ghosts] - geometry.vertices_m[parents], axis=1),
        geometry.thickness_m / 2,
        atol=1e-15,
    )
    assert np.all(
        (geometry.vertices_m[ghosts] - geometry.vertices_m[parents]) @ geometry.pressure_normal > 0
    )
    assert set(geometry.chord_edges[:, 0]) == set(ghosts)
    with pytest.raises(ValueError, match="ventricular side"):
        prepare_template_valve(name, source, ring, [0.0, 0.0, -1.0], chord_root_source_ids=roots)


def test_semilunar_has_no_papillary_supports_and_bad_units_do_not_enter_templates():
    with pytest.raises(ValueError, match="Aortic"):
        template("aortic", chord_root_source_ids=np.array([32, 33]))
    source, ring = source_ring()
    with pytest.raises(ValueError, match="metre-based"):
        prepare_template_valve("mitral", source * 1000, ring, [0.0, 0.0, 1.0])
    with pytest.raises(ValueError, match="pressure normal"):
        prepare_template_valve("mitral", source, ring, [0.0, 0.0, 0.0])


def test_source_attachment_validation_rejects_fractional_indices_and_bad_weights():
    with pytest.raises(ValueError, match="integer dtype"):
        SourceAttachment([0.2], [[0]], [[1.0]], "bad")
    with pytest.raises(ValueError, match="weights"):
        SourceAttachment([0], [[0, 1]], [[0.5, 0.4]], "bad")
    with pytest.raises(ValueError, match="weights"):
        SourceAttachment([0], [[0, 1]], [[1.1, -0.1]], "bad")
    with pytest.raises(ValueError, match="out of range"):
        SourceAttachment([0], [[99]], [[1.0]], "explicit").interpolate(np.zeros((2, 3)))


def test_geometry_rejects_degenerate_or_mislabelled_shells_and_bad_source_indices():
    geometry = template()
    faces = geometry.triangles.copy()
    faces[0] = [0, 0, 1]
    with pytest.raises(ValueError, match="Degenerate"):
        replace(geometry, triangles=faces)
    faces = geometry.triangles.copy()
    faces[0] = faces[0, ::-1]
    with pytest.raises(ValueError, match="winding"):
        replace(geometry, triangles=faces)
    with pytest.raises(ValueError, match="Every anatomical leaflet"):
        replace(geometry, triangle_leaflet_ids=np.zeros(len(faces), dtype=np.int64))
    with pytest.raises(ValueError, match="out of range"):
        replace(
            geometry,
            annulus=replace(
                geometry.annulus, source_node_ids=geometry.annulus.source_node_ids + 1000
            ),
        )


def test_save_load_preserves_identity_and_rejects_tampered_artifact(tmp_path):
    geometry = template("tricuspid", chord_root_source_ids=np.array([32, 33, 34]))
    path = tmp_path / "tricuspid.npz"
    save_valve_geometry(path, geometry)
    restored = load_valve_geometry(path)
    assert restored.fingerprint() == geometry.fingerprint()
    assert restored.roots.provenance == geometry.roots.provenance
    np.testing.assert_array_equal(
        restored.chord_attachment_vertex_ids, geometry.chord_attachment_vertex_ids
    )
    np.testing.assert_array_equal(
        restored.chord_attachment_offsets_m, geometry.chord_attachment_offsets_m
    )
    assert not restored.triangles.flags.writeable
    with np.load(path, allow_pickle=False) as archive:
        arrays = {key: archive[key] for key in archive.files}
    arrays["vertices_m"] = arrays["vertices_m"].copy()
    arrays["vertices_m"][20, 2] += 0.00001
    np.savez(path, **arrays)
    with pytest.raises(ValueError, match="fingerprint"):
        load_valve_geometry(path)


def _full_fingerprint(geometry):
    """Reference: every array and the metadata hashed on each call (no reuse)."""
    digest = hashlib.sha256()
    arrays, metadata = _serialize(geometry)
    for key, value in sorted(arrays.items()):
        digest.update(key.encode())
        digest.update(str(value.dtype).encode())
        digest.update(str(value.shape).encode())
        digest.update(value.tobytes())
    digest.update(json.dumps(metadata, sort_keys=True, allow_nan=False).encode())
    return digest.hexdigest()


def _reviewed(geometry):
    """Same geometry with a nested (mutable) provenance dictionary."""
    return replace(geometry, provenance={**geometry.provenance, "review": {"state": "a"}})


def test_fingerprint_reuses_only_read_only_array_hashes_and_follows_provenance():
    geometry = _reviewed(template("tricuspid", chord_root_source_ids=np.array([32, 33, 34])))
    first = geometry.fingerprint()
    assert geometry.fingerprint() == first == _full_fingerprint(geometry)
    # The hashed arrays are read-only: an in-place write raises instead of going unnoticed.
    for array in (geometry.vertices_m, geometry.annulus.weights, geometry.free_edges[0]):
        with pytest.raises(ValueError, match="read-only"):
            array[0] = array[1]
    # Provenance is serialized on every call, including in-place nested changes.
    geometry.provenance["review"]["state"] = "b"
    changed = geometry.fingerprint()
    assert changed == _full_fingerprint(geometry) != first
    # An array made writeable again is hashed in full on every call.
    geometry.vertices_m.flags.writeable = True
    geometry.vertices_m[20, 2] += 0.00001
    assert geometry.fingerprint() == _full_fingerprint(geometry) != changed


def test_valve_graph_identity_follows_in_place_geometry_provenance_changes():
    from cardioforger.valves.passive_valves import PassiveValveModel
    from cardioforger.valves.valve_graph import PassiveValveGraphRunner

    angle = np.arange(24) * 2 * np.pi / 24
    source = np.column_stack((0.015 * np.cos(angle), 0.012 * np.sin(angle), np.zeros(24)))
    geometry = _reviewed(
        prepare_template_valve(
            "aortic", source, np.arange(24), [0.0, 0, 1], radial_rows=2, segments_per_leaflet=4
        )
    )
    # The runner's per-advance identity check, evaluated without capturing a graph.
    runner = SimpleNamespace(models=(PassiveValveModel(geometry),))
    identity = PassiveValveGraphRunner._identity(runner)
    assert PassiveValveGraphRunner._identity(runner) == identity
    geometry.provenance["review"]["state"] = "b"
    assert PassiveValveGraphRunner._identity(runner) != identity


def test_device_ready_cpu_arrays_preserve_integer_indices_and_physical_coordinates():
    geometry = template("aortic")
    arrays = geometry.to_tensors(device="cpu", dtype=torch.float64)
    assert arrays["triangles"].dtype == torch.long
    assert arrays["vertices_m"].dtype == torch.float64
    assert arrays["root_vertex_ids"].numel() == 0
    np.testing.assert_array_equal(arrays["vertices_m"].numpy(), geometry.vertices_m)
    assert arrays["free_edge_offsets"].tolist() == [0, 9, 18, 27]


def write_donor(path, geometry):
    # A small fixture with explicit native-mm coordinates and anatomical cell labels.
    meshio.write(
        path,
        meshio.Mesh(
            geometry.vertices_m * 1000,
            [("triangle", geometry.triangles)],
            cell_data={"element_sets": [geometry.triangle_leaflet_ids + 10]},
        ),
    )


def donor_arguments(geometry):
    return dict(
        name=geometry.name,
        units="mm",
        provenance={
            "description": "Synthetic test donor",
            "source_url": "https://example.org/fixture",
            "license": "CC0",
            "valve_type": geometry.name,
        },
        annulus=geometry.annulus,
        leaflet_label_map={10 + i: name for i, name in enumerate(geometry.leaflet_names)},
        free_edges=geometry.free_edges,
        commissure_ids=geometry.commissure_ids,
        reference_source_nodes_m=geometry.reference_source_nodes_m,
        pressure_normal=geometry.pressure_normal.copy(),
    )


def test_donor_import_converts_explicit_units_and_preserves_leaflet_identity(tmp_path):
    original = template("tricuspid")
    path = tmp_path / "donor.vtu"
    write_donor(path, original)
    geometry = import_donor_valve(path, **donor_arguments(original))
    np.testing.assert_allclose(geometry.vertices_m, original.vertices_m, atol=1e-15)
    np.testing.assert_array_equal(geometry.triangle_leaflet_ids, original.triangle_leaflet_ids)
    assert len(geometry.provenance["input_sha256"]) == 64
    assert geometry.provenance["input_units"] == "mm"
    assert geometry.provenance["geometry_origin"] == "external_donor"
    # Public callers may pass the immutable normal from a previous prepared geometry.
    arguments = donor_arguments(original)
    arguments["pressure_normal"] = original.pressure_normal
    assert import_donor_valve(path, **arguments).fingerprint() == geometry.fingerprint()


def test_donor_import_requires_units_license_and_same_anatomical_valve(tmp_path):
    original = template("tricuspid")
    path = tmp_path / "donor.vtu"
    write_donor(path, original)
    arguments = donor_arguments(original)
    with pytest.raises(ValueError, match="units"):
        import_donor_valve(path, **{**arguments, "units": "unknown"})
    arguments["provenance"].pop("license")
    with pytest.raises(ValueError, match="license"):
        import_donor_valve(path, **arguments)
    arguments = donor_arguments(original)
    arguments["provenance"]["valve_type"] = "mitral"
    with pytest.raises(ValueError, match="valve_type"):
        import_donor_valve(path, **arguments)


def test_proxy_preserves_original_source_ids_and_declares_uncertainty():
    source, _ = source_ring()
    cells = np.array(
        [
            [0, 8, 16, 32],
            [0, 16, 24, 32],
            [0, 4, 8, 32],
            [8, 12, 16, 32],
            [16, 20, 24, 32],
            [24, 28, 0, 32],
        ],
        dtype=np.int64,
    )
    ring, provenance = source_annulus_proxy("mitral", source, cells, np.full(len(cells), 37))
    assert set(ring).issubset(set(cells.ravel()))
    assert len(ring) >= 6
    assert "not measured" in provenance["method"]
    json.dumps(provenance)


def test_donor_registration_preserves_shape_and_binds_exact_target_reference(tmp_path):
    original = template("tricuspid", chord_root_source_ids=np.array([32, 33, 34]))
    path = tmp_path / "donor.vtu"
    write_donor(path, original)
    donor = import_donor_valve(
        path, **donor_arguments(original), chord_edges=original.chord_edges, roots=original.roots
    )
    rotation = np.array([[1.0, 0.0, 0.0], [0.0, 0.8, -0.6], [0.0, 0.6, 0.8]])
    source = original.reference_source_nodes_m @ rotation.T * 1.2 + [0.04, -0.01, 0.005]
    result = register_donor_to_source(
        donor,
        source,
        np.arange(32),
        rotation[:, 2],
        source_snapshot_sha256="a" * 64,
        wall_node_ids=np.arange(32, 35),
    )
    np.testing.assert_array_equal(result.reference_source_nodes_m, source)
    np.testing.assert_array_equal(result.triangles, donor.triangles)
    # A similarity transfer retains all relative lengths with one reported scale.
    old_edges = np.linalg.norm(np.diff(donor.vertices_m[donor.chord_edges], axis=1)[:, 0], axis=1)
    new_edges = np.linalg.norm(np.diff(result.vertices_m[result.chord_edges], axis=1)[:, 0], axis=1)
    np.testing.assert_allclose(
        new_edges / old_edges, result.provenance["registration_isotropic_scale"]
    )
    assert set(result.roots.source_node_ids.ravel()).issubset({32, 33, 34})
    assert "unvalidated" in result.provenance["commissural_orientation"]
    assert result.provenance["source_snapshot_sha256"] == "a" * 64
    saved = tmp_path / "registered.npz"
    save_valve_geometry(saved, result)
    assert load_valve_geometry(saved).fingerprint() == result.fingerprint()


def test_registration_rejects_generated_donor_or_missing_ventricular_wall(tmp_path):
    original = template("tricuspid", chord_root_source_ids=np.array([32, 33, 34]))
    arguments = dict(
        source_nodes_m=original.reference_source_nodes_m,
        annulus_source_node_ids=np.arange(32),
        pressure_normal=[0.0, 0.0, 1.0],
        source_snapshot_sha256="a" * 64,
    )
    with pytest.raises(ValueError, match="external donor"):
        register_donor_to_source(original, **arguments)
    path = tmp_path / "donor.vtu"
    write_donor(path, original)
    donor = import_donor_valve(
        path, **donor_arguments(original), chord_edges=original.chord_edges, roots=original.roots
    )
    with pytest.raises(ValueError, match="ventricular-wall"):
        register_donor_to_source(donor, **arguments)


def projected_coverage_ratio(geometry):
    """Signed triangle sum versus annular polygon area, independently computed."""
    tri = geometry.vertices_m[geometry.triangles]
    area = (
        np.sum(np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]) @ geometry.pressure_normal)
        / 2
    )
    ring = geometry.vertices_m[geometry.annulus.vertex_ids]
    polygon = abs(np.sum(np.cross(ring, np.roll(ring, -1, axis=0)) @ geometry.pressure_normal)) / 2
    return area / polygon


def proper_chord_crossings(geometry):
    """Independent linear-system test for proper segment/triangle crossings."""
    crossings = []
    for chord_id, (a, b) in enumerate(geometry.chord_edges):
        start, end = geometry.vertices_m[[a, b]]
        for face_id, face in enumerate(geometry.triangles):
            p0, p1, p2 = geometry.vertices_m[face]
            matrix = np.stack((p1 - p0, p2 - p0, start - end), axis=1)
            if abs(np.linalg.det(matrix)) < 1e-14:
                continue
            u, v, t = np.linalg.solve(matrix, start - p0)
            if min(u, v, t, 1 - t, 1 - u - v) > 1e-8:
                crossings.append((chord_id, face_id))
    return crossings


@pytest.mark.parametrize("segments", [7, 8])
def test_coaptation_partition_and_underside_tethers_survive_nonplanar_annulus(segments):
    source, ring = source_ring()
    source[:32, 2] = 0.0018 * np.sin(np.arange(32) * 2 * np.pi / 32)
    # Shallower source supports need an explicit bounded downstream root offset.
    source[32:, 2] = [0.005, 0.0055, 0.006]
    geometry = prepare_template_valve(
        "tricuspid",
        source,
        ring,
        [0.0, 0.0, 1.0],
        segments_per_leaflet=segments,
        chord_root_source_ids=np.arange(32, 35),
    )
    assert projected_coverage_ratio(geometry) == pytest.approx(1.0, abs=1e-12)
    assert proper_chord_crossings(geometry) == []
    offsets = np.asarray(geometry.provenance["root_rest_offsets_m"])
    assert np.max(offsets[:, 2]) > 0
    delta = (
        geometry.vertices_m[geometry.roots.vertex_ids]
        - geometry.vertices_m[geometry.commissure_ids]
    )
    np.testing.assert_allclose(delta[:, :2], 0, atol=1e-15)
