"""Packaged physical geometry and planes work without artifact Python helpers."""

import json

import numpy as np
import pytest

from cardioforger.diagnostics import anatomy
from cardioforger.diagnostics.anatomy import load_anatomy_helper


@pytest.fixture
def case(tmp_path):
    nodes = np.array([[0, 0, 0], [0.001, 0, 0], [0, 0.001, 0], [0, 0, 0.001]])
    parameters = np.zeros((1, 11))
    parameters[:, 10] = 31
    path = tmp_path / "case.npz"
    np.savez(
        path,
        nodes=nodes,
        cells=np.array([[0, 1, 2, 3]]),
        parameters=parameters,
        triangles=np.array([[0, 2, 1], [0, 1, 3], [0, 3, 2], [1, 2, 3]]),
        surface_ids=np.full(4, 131),
    )
    return path


@pytest.fixture
def plane():
    return {
        "origin": np.array([0, 0, 0.25]),
        "u": np.array([1, 0, 0]),
        "v": np.array([0, 1, 0]),
        "normal": np.array([0, 0, 1]),
    }


def test_case_directory_needs_no_external_python_or_reference_frame(case):
    helper, geometry, accepted = load_anatomy_helper(case.parent)
    assert helper is anatomy
    assert accepted["coordinate_units"] == "mm"
    assert tuple(geometry.VIEWS) == anatomy.VIEW_NAMES
    assert geometry.REFERENCE[1, 0] == 1  # Exactly one meters-to-mm conversion.
    assert case == geometry.CASE  # connected-flow-video bundles the case from here.
    for name in anatomy.VIEW_NAMES:
        low, high = geometry.LIMITS[name]
        np.testing.assert_allclose(high - low, [190, 190], rtol=0, atol=1e-12)
    sources = anatomy.source_files(case.parent)
    assert set(sources) == {"anatomy.py", "anatomy_planes.json", "case.npz"}
    assert all(path.is_file() for path in sources.values())


def test_mesh_and_surface_sections_preserve_physical_area_centroid(case, plane):
    geometry, _ = anatomy.load_geometry(case)
    polygons, tags = geometry.slice_polygons(geometry.REFERENCE, plane)
    assert tags.tolist() == [31]
    expected = np.array([[0, 0], [0.75, 0], [0, 0.75]])
    np.testing.assert_array_equal(polygons[0], expected)
    area, center = geometry.surface_section(geometry.REFERENCE, geometry.CAVITIES["LV"], plane)
    assert area == 0.28125
    np.testing.assert_array_equal(center, [0.25, 0.25])
    assert geometry.surface_segments(geometry.REFERENCE, geometry.CAVITIES["LV"], plane).shape == (
        3,
        2,
        2,
    )
    assert geometry.anatomy_areas(plane)["LV"] == area


def test_saved_reference_is_loaded_in_meters_without_moving_fixed_planes(case, tmp_path):
    reference = tmp_path / "reference-frame.npz"
    with np.load(case) as data:
        position = data["nodes"] + 0.002
    np.savez(reference, position=position)
    geometry, accepted = anatomy.load_geometry(case, reference=reference)
    np.testing.assert_array_equal(geometry.REFERENCE, position * 1000)
    for name in anatomy.VIEW_NAMES:
        np.testing.assert_array_equal(
            geometry.VIEWS[name]["origin"], accepted["views"][name]["origin"]
        )


def test_physical_leaflet_prism_and_finite_chord_sections(plane):
    triangle = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0]], dtype=float)
    before = triangle.copy()
    sections = anatomy.leaflet_sections(triangle, np.array([[0, 1, 2]]), plane)
    assert len(sections) == 1
    assert len(sections[0]) == 3
    np.testing.assert_array_equal(triangle, before)
    chords = anatomy.chord_sections(
        np.array([[0, 0, -1], [0, 0, 1]], dtype=float), np.array([[0, 1]]), plane
    )
    assert len(chords) == 1 and len(chords[0]) == 64
    xy = chords[0]
    area = abs(np.sum(xy[:, 0] * np.roll(xy[:, 1], -1) - xy[:, 1] * np.roll(xy[:, 0], -1))) / 2
    expected = anatomy.CHORD_AREA_MM2 * 64 * np.sin(2 * np.pi / 64) / (2 * np.pi)
    assert area == pytest.approx(expected, rel=1e-14)


def test_leaflet_sections_use_declared_triangle_thickness(plane):
    triangle = np.array([[0.0, 0, 0], [1, 0, 0], [0, 1, 0]])
    faces = np.array([[0, 1, 2]])
    assert anatomy.leaflet_sections(triangle, faces, plane, thickness_mm=0.4) == []
    assert len(anatomy.leaflet_sections(triangle, faces, plane, thickness_mm=np.array([0.6]))) == 1
    for bad in (0, -1, np.nan, np.array([0.4, 0.5])):
        with pytest.raises(ValueError, match="thickness"):
            anatomy.leaflet_sections(triangle, faces, plane, thickness_mm=bad)


@pytest.mark.parametrize("error", ["units", "span", "axes", "nonfinite"])
def test_invalid_plane_configuration_fails_explicitly(case, tmp_path, error):
    spec = json.loads(anatomy.DEFAULT_PLANES.read_text())
    if error == "units":
        spec["coordinate_units"] = "m"
    elif error == "span":
        spec["common_panel_span_mm"] = 180
    elif error == "axes":
        spec["views"]["A2C"]["u"] = [2, 0, 0]
    else:
        spec["views"]["A2C"]["origin"][0] = float("nan")
    path = tmp_path / "bad-planes.json"
    path.write_text(json.dumps(spec))
    with pytest.raises(ValueError):
        anatomy.load_geometry(case, planes=path)


def test_partial_legacy_helper_is_not_silently_replaced(case):
    (case.parent / "slice_geometry.py").write_text('raise RuntimeError("legacy helper selected")\n')
    with pytest.raises(ValueError, match="restyle-bundle"):
        load_anatomy_helper(case.parent)
    with pytest.raises(RuntimeError, match="legacy helper selected"):
        load_anatomy_helper(case.parent, allow_archived=True)


def test_bundle_roundtrip_fingerprints_packaged_helper_and_planes(case, tmp_path):
    from types import SimpleNamespace

    from cardioforger.diagnostics.video_bundle import read_bundle, write_bundle

    planes = case.parent / "fixed-views.json"
    planes.write_bytes(anatomy.DEFAULT_PLANES.read_bytes())
    settings = tmp_path / "source-settings.xml"
    settings.write_text("<settings />")
    output = tmp_path / "bundle"
    output.mkdir()
    with np.load(case) as data:
        source = {"time_s": np.array(0.0), "position": data["nodes"]}
    tracer = {"position_m": np.empty((0, 3)), "status": np.empty(0), "speed_m_s": np.empty(0)}
    manifest = write_bundle(
        output,
        SimpleNamespace(anatomy=case.parent, settings=settings),
        [(source, tracer, {})],
        np.array([0.0]),
        np.zeros((1, 4)),
        np.zeros((1, 4)),
        {
            "scope": "synthetic geometry control",
            "source_provenance": {
                "source_frame_sha256": {"trajectory/frame-000000.npz": "fixture"}
            },
        },
        {"producer_metrics_sha256": "fixture"},
        case,
    )
    metadata, cache, *_ = read_bundle(manifest)
    assert set(metadata["anatomy_sha256"]) == {"anatomy.py", "fixed-views.json", "case.npz"}
    np.testing.assert_array_equal(cache[0][0]["position"], source["position"])
    spec = json.loads(planes.read_text())
    spec["views"]["A2C"]["origin"][0] += 1
    planes.write_text(json.dumps(spec))
    with pytest.raises(ValueError, match=r"Anatomy rendering input changed: fixed-views\.json"):
        read_bundle(manifest, allow_renderer_change=True)


def test_region_table_knows_root8_labels_and_degrades_for_unknown_ones(case):
    geometry, _ = anatomy.load_geometry(case)
    tags = np.array([30, 40, 41, 42, 99])
    with pytest.warns(UserWarning, match="99"):
        colors = [geometry.REGIONS[int(tag)] for tag in tags]
    assert [c[0] for c in colors[:4]] != ["unlabelled"] * 4
    assert all(name != "unlabelled" for name, _ in colors[:4])
    assert colors[4] == ("unlabelled", "#808080")
    assert len({colour for _, colour in colors}) == 5


def test_region_file_lacking_a_label_falls_back_instead_of_failing(case, tmp_path):
    regions = tmp_path / "regions.json"
    regions.write_text(json.dumps({"31": ["Left ventricular wall", "#d84b43"]}))
    geometry, _ = anatomy.load_geometry(case, regions=regions)
    assert geometry.REGIONS[31][0] == "Left ventricular wall"
    with pytest.warns(UserWarning):
        assert geometry.REGIONS[42] == anatomy.UNLABELLED
