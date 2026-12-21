import json

import pytest

from cardioforger.imaging.publication import require_scanner_result, scanner_receipt


def test_publication_rejects_missing_receipt_and_changed_scanner_arrays(tmp_path):
    folder = tmp_path / "ct"
    folder.mkdir()
    (folder / "metadata.json").write_text(json.dumps({"renderer": "CTRenderer"}))
    for name in ("projections.npz", "reconstruction.npz"):
        (folder / name).write_bytes(b"fixture scanner output")
    manifest = {
        "status": "complete",
        "jobs": [{"id": "ct", "status": "complete"}],
        "results": {"ct": {"directory": str(folder)}},
    }
    path = tmp_path / "imaging-run.json"
    path.write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="receipt"):
        require_scanner_result(tmp_path, "ct")
    manifest["jobs"][0]["scanner_process"] = scanner_receipt(folder, "ct")
    path.write_text(json.dumps(manifest))
    assert require_scanner_result(tmp_path, "ct") == folder
    (folder / "reconstruction.npz").write_bytes(b"hand-built replacement image")
    with pytest.raises(ValueError, match="changed"):
        require_scanner_result(tmp_path, "ct")


def test_anatomy_only_output_cannot_be_published_as_scanner_result(tmp_path):
    (tmp_path / "metadata.json").write_text(json.dumps({"renderer": "anatomy raster"}))
    with pytest.raises(ValueError, match="canonical"):
        scanner_receipt(tmp_path, "mr")


def test_us_gallery_contract_rejects_reference_preset_and_gain_or_material_changes(tmp_path):
    from cardioforger.core.hashing import file_sha256
    from cardioforger.imaging.materials import default_config_path
    from cardioforger.imaging.publication import require_us_acquisition
    from cardioforger.imaging.us.protocol import load_protocol

    protocol = load_protocol(default_config_path("us_realism_default.json")).to_dict()
    metadata = {
        "protocol": protocol,
        "config_hashes": {
            "acoustic_materials_effective_sha256": file_sha256(
                default_config_path("acoustic_materials_realism.json")
            )
        },
    }
    path = tmp_path / "metadata.json"

    def save():
        path.write_text(json.dumps(metadata))

    save()
    require_us_acquisition(tmp_path)
    protocol["start_time_s"] = 0.402
    protocol["frames"] = 1
    save()
    require_us_acquisition(tmp_path)
    protocol["display"]["tgc_db_per_cm"] += 1
    save()
    with pytest.raises(ValueError, match="contract mismatch"):
        require_us_acquisition(tmp_path)
    metadata["protocol"] = load_protocol(
        default_config_path("us_phased_array_focused.json")
    ).to_dict()
    save()
    with pytest.raises(ValueError, match="do not substitute"):
        require_us_acquisition(tmp_path)
    # Explicit reference contracts remain available for requested reference work.
    require_us_acquisition(tmp_path, protocol=default_config_path("us_phased_array_focused.json"))
    metadata["config_hashes"]["acoustic_materials_effective_sha256"] = "wrong"
    save()
    with pytest.raises(ValueError, match="material contract"):
        require_us_acquisition(
            tmp_path, protocol=default_config_path("us_phased_array_focused.json")
        )


def test_us_anatomical_roles_append_without_changing_native_materials(tmp_path, monkeypatch):
    import dataclasses

    from anatomy_model_support import model_fixture, scene_spec

    from cardioforger.imaging.anatomy_materials import load_anatomy_materials
    from cardioforger.imaging.anatomy_properties import bind_anatomy_properties
    from cardioforger.imaging.materials import (
        MaterialSet,
        default_config_path,
        load_acoustic_materials,
        load_role_assignment,
    )
    from cardioforger.imaging.publication import require_us_acquisition
    from cardioforger.imaging.scene.anatomy import AnatomyLayer
    from cardioforger.imaging.scene.layer import Scene
    from cardioforger.imaging.us.protocol import load_protocol

    path, context, parts = model_fixture(tmp_path, monkeypatch)
    scene = Scene(
        [AnatomyLayer.build(parts, context.case["nodes"], scene_spec(tmp_path, path, "us"))]
    )
    base = load_acoustic_materials(default_config_path("acoustic_materials_realism.json"))
    result = bind_anatomy_properties(
        MaterialSet(
            load_role_assignment(default_config_path("roles_karlsruhe_default.json")), base
        ),
        scene,
    )
    metadata = dict(
        protocol=load_protocol(default_config_path("us_realism_default.json")).to_dict(),
        config_hashes={"acoustic_materials_effective_sha256": result.properties.sha256},
        anatomical_material_binding=dict(
            base_sha256=base.sha256,
            catalog_sha256=load_anatomy_materials().sha256,
            effective_roles={k: dataclasses.asdict(v) for k, v in result.properties.roles.items()},
        ),
    )
    output = tmp_path / "metadata.json"
    output.write_text(json.dumps(metadata))
    require_us_acquisition(tmp_path)
    metadata["anatomical_material_binding"]["effective_roles"]["myocardium"]["sound_speed_m_s"] += 1
    output.write_text(json.dumps(metadata))
    with pytest.raises(ValueError, match="material contract"):
        require_us_acquisition(tmp_path)
