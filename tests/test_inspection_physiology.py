"""Physiology uses exact owners and saved clocks, never guessed stress or times."""

import copy
import json

import numpy as np
import pytest
from beat_record_support import write_run

from cardioforger.core.beat_record import BeatRecord
from cardioforger.core.hashing import file_sha256
from cardioforger.diagnostics.inspection_physiology import (
    augment_inspection_bundle,
    myocardial_surface,
    prepared_run_identity,
    validate_physiology,
    validate_voltage_identity,
    validate_voltage_record,
)


def test_material_surface_owners_are_exact_and_internal_faces_removed():
    cells = np.array([[0, 1, 2, 3], [0, 2, 1, 4], [5, 6, 7, 8]])
    ids, tri, owners = myocardial_surface(cells, np.array([31, 31, 60]))
    assert len(tri) == 6
    assert set(owners) == {0, 1}
    for face, owner in zip(ids[tri], owners, strict=True):
        assert set(face) <= set(cells[owner])
    assert not any(set(face) == {0, 1, 2} for face in ids[tri])


@pytest.fixture
def physiology():
    arrays = {
        "physiology_node_ids": np.array([0, 2, 3]),
        "physiology_triangles": np.array([[0, 1, 2]]),
        "physiology_owner_tetrahedra": np.array([7]),
        "frame_times_s": np.array([1.0]),
        "physiology_times_s": np.array([1.0]),
        "history_times_s": np.array([1.0]),
        "chambers_volume_ml": np.full((1, 4), 10.0),
        "frame/0/position_mm": np.zeros((4, 3)),
        "frame/0/voltage_mv": np.array([-80.0]),
        "frame/0/active_tension_kpa": np.array([2.0]),
    }
    metadata = {
        "physiology": {
            "voltage_clim_mv": [-90, 40],
            "active_tension_clim_kpa": [0, 3],
            "voltage_association": "cell",
            "active_tension_association": "cell",
            "colormap": "magma",
            "chamber_order": ["LV", "RA", "RV", "LA"],
        }
    }
    return arrays, metadata


@pytest.mark.parametrize(
    "fault",
    ["clock", "nan", "shape", "ids", "triangles", "owners", "limits", "volume", "association"],
)
def test_validation_rejects_corruption(physiology, fault):
    arrays, metadata = copy.deepcopy(physiology)
    if fault == "clock":
        arrays["physiology_times_s"] += 0.001
    if fault == "nan":
        arrays["frame/0/voltage_mv"][0] = np.nan
    if fault == "shape":
        arrays["frame/0/active_tension_kpa"] = np.ones(2)
    if fault == "ids":
        arrays["physiology_node_ids"][2] = 99
    if fault == "triangles":
        arrays["physiology_triangles"][0, 0] = 3
    if fault == "owners":
        arrays["physiology_owner_tetrahedra"][0] = -1
    if fault == "limits":
        metadata["physiology"]["voltage_clim_mv"] = [1, 1]
    if fault == "volume":
        arrays["chambers_volume_ml"][0, 0] = -1
    if fault == "association":
        metadata["physiology"]["voltage_association"] = "point"
    with pytest.raises(ValueError):
        validate_physiology(arrays, metadata)


def test_valid_physiology_and_legacy_bundle(physiology):
    validate_physiology(*physiology)
    validate_physiology({}, {})


def test_augmentation_saved_centroid_weights_units_and_source_clock(tmp_path, monkeypatch):
    from cardioforger.diagnostics import inspection_bundle as bundles

    source, prepared = tmp_path / "source", tmp_path / "prepared"
    monkeypatch.setattr(
        "cardioforger.diagnostics.inspection_physiology.prepared_run_identity",
        lambda *args: {"fixture": True},
    )
    (prepared / "mechanics").mkdir(parents=True)
    (prepared / "mapping").mkdir()
    (prepared / "mapping/mapping.json").write_text(json.dumps({"ep_nodes": 4}))
    position = np.arange(12.0).reshape(4, 3) / 1000
    write_run(
        source,
        [
            {
                "time_s": time,
                "position": position,
                "tension_pa": np.array([2000.0 + i * 1000]),
                "circulation": np.arange(17.0) + 10,
                "pressure_mmhg_lv_ra_rv_la": np.arange(4.0),
            }
            for i, time in enumerate([1.0, 1.001])
        ],
        voltage=[np.array([-80.0, -40, 0, 20])] * 2,
        voltage_meta={"every_ms": 1.0},
        ecg_identity={"run_id": "fixture", "configuration": {"case": "fixture"}},
        provenance={"run_id": "fixture"},
    )
    parameters = np.zeros((1, 12))
    parameters[:, 10] = 31
    np.savez(prepared / "mechanics/case.npz", cells=np.array([[0, 1, 2, 3]]), parameters=parameters)
    np.savez(
        prepared / "mapping/mapping.npz",
        points=np.array([[0, 1, 2, 3]]),
        weights=np.array([[0.1, 0.2, 0.3, 0.4]]),
        forward_mapped=np.array([True]),
    )
    base = {
        "frame_times_s": np.array([1.0, 1.001]),
        "history_times_s": np.array([1.0, 1.001]),
        "chambers_mmhg": np.tile(np.arange(4.0), (2, 1)),
        "frame/0/position_mm": position * 1000,
        "frame/1/position_mm": position * 1000,
    }
    monkeypatch.setattr(
        bundles,
        "read_inspection_bundle",
        lambda _: (
            {"limitations": "Fixed native cuts; no spatial/temporal interpolation."},
            copy.deepcopy(base),
        ),
    )
    monkeypatch.setattr(
        bundles, "write_inspection_bundle", lambda output, arrays, metadata: (arrays, metadata)
    )

    arrays, metadata = augment_inspection_bundle(
        "bundle", source, prepared, source, tmp_path / "out"
    )
    np.testing.assert_allclose(arrays["frame/0/voltage_mv"], -8)
    np.testing.assert_array_equal(arrays["frame/1/active_tension_kpa"], np.full(4, 3.0))
    np.testing.assert_array_equal(arrays["chambers_volume_ml"][0], [10, 13, 14, 17])
    assert metadata["physiology"]["active_tension_clim_kpa"] == [0, 3]
    assert (
        "no spatial or temporal interpolation of saved flow or anatomy" in metadata["limitations"]
    )
    assert "prepared EP centroid interpolation" in metadata["limitations"]
    assert "excludes passive and total stress" in metadata["limitations"]
    base["chambers_mmhg"][0, 0] += 0.1
    with pytest.raises(ValueError, match="pressure history differs"):
        augment_inspection_bundle("bundle", source, prepared, source, tmp_path / "bad-pressure")
    base["chambers_mmhg"][0, 0] -= 0.1
    base["frame_times_s"][0] += 0.0001
    with pytest.raises(ValueError, match="No accepted frame"):
        augment_inspection_bundle("bundle", source, prepared, source, tmp_path / "bad")


def test_capture_must_have_explicit_passed_comparison(tmp_path, monkeypatch):
    monkeypatch.setattr(
        "cardioforger.diagnostics.inspection_physiology.prepared_run_identity",
        lambda *args: {},
    )
    source, capture = tmp_path / "original", tmp_path / "capture"
    capture.mkdir()
    (capture / "voltage-capture-comparison.json").write_text(json.dumps({"passed": False}))
    with pytest.raises(ValueError, match="not a passed match"):
        augment_inspection_bundle("missing", source, tmp_path, capture, tmp_path / "out")


@pytest.fixture
def prepared_identity_source(tmp_path):

    prepared = tmp_path / "prepared"
    for directory in ("mechanics", "mapping", "electrical-main"):
        (prepared / directory).mkdir(parents=True)
    files = [
        prepared / "mechanics/case.npz",
        prepared / "mapping/mapping.npz",
        prepared / "electrical-main/manifest.json",
        prepared / "electrical-main/points.npy",
    ]
    for i, path in enumerate(files):
        path.write_bytes(str(i).encode())
    mapping = prepared / "mapping/mapping.json"
    mapping.write_text(
        json.dumps({"case_sha256": file_sha256(files[0]), "mapping_sha256": file_sha256(files[1])})
    )
    model = tmp_path / "main-prepared.json"
    model.write_text(
        json.dumps(
            {
                "files_sha256": {
                    str(path.relative_to(tmp_path)): file_sha256(path) for path in [*files, mapping]
                }
            }
        )
    )
    source = tmp_path / "run"
    run = {
        "commands": [
            {
                "output": str(source),
                "argv": [
                    "--case",
                    str(prepared / "mechanics"),
                    "--mapping",
                    str(prepared / "mapping"),
                    "--electrical",
                    str(prepared / "electrical-main"),
                ],
            }
        ],
        "prepared_model": {"manifest": str(model), "manifest_sha256": file_sha256(model)},
        "electrical_manifest_sha256": file_sha256(files[2]),
    }
    (tmp_path / "run.main-run.json").write_text(json.dumps(run))
    return source, prepared, files, run


def test_prepared_identity_binds_case_mapping_and_ep_node_order(prepared_identity_source):
    source, prepared, files, _run = prepared_identity_source
    assert len(prepared_run_identity(source, prepared)["inputs"]) == 5
    files[-1].write_bytes(b"changed node order")
    with pytest.raises(ValueError, match="prepared input changed"):
        prepared_run_identity(source, prepared)


@pytest.mark.parametrize("corruption", [None, "shift", "reverse", "width", "units", "dtype"])
def test_voltage_record_saved_clocks_and_payload_are_checked(tmp_path, corruption):
    index = {"units": "millivolt, float16", "every_ms": 1.0, "start_time_s": 1.0}
    times = np.array([1.0, 1.001, 1.002, 1.003])
    tissue = [np.zeros(4, dtype=np.float16) for _ in times]
    if corruption == "shift":
        times[2:] += 0.0001
    if corruption == "reverse":
        times[2:] = times[2:][::-1]
    if corruption == "width":
        tissue = [np.zeros(5, dtype=np.float16) for _ in times]
    if corruption == "units":
        index["units"] = "volts"
    steps = [{"time_s": t, "position": np.zeros((2, 3))} for t in times]
    if corruption == "dtype":
        # the record stores float16; a wider payload cannot be written back, so drop the step
        steps = steps[:3]
        tissue = tissue[:3]
        steps.append({"time_s": 1.0035, "position": np.zeros((2, 3))})
        tissue.append(np.zeros(4, dtype=np.float16))
    write_run(tmp_path, steps, voltage=tissue, voltage_meta={"every_ms": 1.0})
    record = BeatRecord.open(tmp_path)
    if corruption is None:
        validate_voltage_record(record, index, 4)
    else:
        with pytest.raises(ValueError):
            validate_voltage_record(record, index, 4)


@pytest.mark.parametrize("fault", [None, "run_id", "configuration", "missing"])
def test_voltage_identity_must_match_recorded_ecg_source(tmp_path, fault):
    identity = {"run_id": "accepted", "configuration": {"mapping": "reference"}}
    sampling = copy.deepcopy(identity)
    if fault == "run_id":
        sampling["run_id"] = "other"
    if fault == "configuration":
        sampling["configuration"]["mapping"] = "other"
    if fault == "missing":
        identity = {}
    write_run(
        tmp_path,
        [{"time_s": 1.0, "position": np.zeros((2, 3))}],
        ecg_identity=identity,
    )
    record = BeatRecord.open(tmp_path)
    if fault is None:
        assert validate_voltage_identity(record, {"coupled_sampling": sampling})["run_id"] == (
            "accepted"
        )
    else:
        with pytest.raises(ValueError, match="ECG source identity"):
            validate_voltage_identity(record, {"coupled_sampling": sampling})


@pytest.mark.parametrize(
    "fault",
    [
        None,
        "points",
        "ep_manifest",
        "base_model",
        "overlay",
        "mapping",
        "producer_scenario",
        "directory",
    ],
)
def test_scenario_voltage_binding_requires_base_mapping_and_pinned_derived_ep(
    prepared_identity_source, fault
):
    from cardioforger.core.scenarios import canonical_sha256

    source, prepared, files, run = prepared_identity_source
    data = prepared.parent
    model_path = data / "main-prepared.json"
    model = json.loads(model_path.read_text())
    model["electrical"] = "prepared/electrical-main"
    model_path.write_text(json.dumps(model))
    derived = data / "scenarios/example"
    electrical = derived / "electrical-main"
    electrical.mkdir(parents=True)
    (electrical / "manifest.json").write_bytes(b"scenario-specific EP manifest")
    (electrical / "points.npy").write_bytes(files[-1].read_bytes())
    overlay = {"branches": {"lbb": {"enabled": False}}}
    scenario = dict(
        name="lbbb",
        resolved={"conduction": overlay},
        sha256=canonical_sha256({"conduction": overlay}),
        derived_directory=str(derived),
        electrical=str(electrical),
    )
    derived_record = dict(
        schema=1,
        status="complete",
        model="scenario-ep-v1",
        electrical="electrical-main",
        main_data=str(data),
        main_manifest_sha256=file_sha256(model_path),
        conduction_overlay_sha256=canonical_sha256(overlay),
    )
    run["prepared_model"]["manifest_sha256"] = file_sha256(model_path)
    run["electrical_manifest_sha256"] = file_sha256(electrical / "manifest.json")
    run["scenario"] = scenario
    argv = run["commands"][0]["argv"]
    argv[argv.index("--electrical") + 1] = str(electrical)
    if fault == "points":
        (electrical / "points.npy").write_bytes(b"reordered points")
    if fault == "ep_manifest":
        (electrical / "manifest.json").write_bytes(b"changed operator")
    if fault == "base_model":
        derived_record["main_manifest_sha256"] = "wrong"
    if fault == "overlay":
        derived_record["conduction_overlay_sha256"] = "wrong"
    if fault == "mapping":
        (prepared / "mapping/mapping.npz").write_bytes(b"changed transfer")
    if fault == "producer_scenario":
        scenario["sha256"] = "wrong"
    if fault == "directory":
        scenario["electrical"] = str(prepared / "electrical-main")
    (derived / "scenario-prepared.json").write_text(json.dumps(derived_record))
    source.with_name(source.name + ".main-run.json").write_text(json.dumps(run))
    if fault:
        with pytest.raises(ValueError):
            prepared_run_identity(source, prepared)
    else:
        result = prepared_run_identity(source, prepared)
        assert len(result["inputs"]) == 5
        assert result["inputs"][-1]["sha256"] == file_sha256(files[-1])
        assert result["scenario"]["scenario_sha256"] == scenario["sha256"]


def test_combined_myocardium_uses_union_boundary_with_exact_external_owners():
    cells = np.array([[0, 1, 2, 3], [0, 2, 1, 4], [0, 3, 1, 5]])
    labels = np.array([30, 31, 40])
    old_ids, old_tri, old_owner = myocardial_surface(cells, labels)
    ids, tri, owners = myocardial_surface(cells, labels, material_interfaces=False)
    old_faces, faces = old_ids[old_tri], ids[tri]
    # Earlier per-material exports stay unchanged, including the shared pair.
    assert len(old_faces) == 8
    assert len(faces) == 6
    assert not any(set(face) == {0, 1, 2} for face in faces)
    assert len(np.unique(np.sort(faces, axis=1), axis=0)) == len(faces)
    # A face contacting a distinct non-myocardial physical actor is retained.
    assert any(set(face) == {0, 1, 3} for face in faces)
    for face, owner in zip(faces, owners, strict=True):
        match = np.all(np.sort(old_faces, axis=1) == np.sort(face), axis=1)
        assert match.sum() == 1
        assert old_owner[match][0] == owner
        assert set(face) <= set(cells[owner])
    scalar = np.array([-75.0, 24.0, 999.0])
    np.testing.assert_array_equal(scalar[owners], np.where(owners == 0, -75.0, 24.0))
