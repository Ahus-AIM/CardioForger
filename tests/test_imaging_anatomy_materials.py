import json

import pytest

from cardioforger.imaging.anatomy_materials import load_anatomy_materials
from cardioforger.imaging.materials import (
    AcousticRole,
    CTRole,
    MRRole,
    default_config_path,
)


def test_catalog_covers_chest_labels_and_uses_current_engine_properties():
    catalog = load_anatomy_materials()
    expected = {
        "Air",
        "Spinal canal",
        "Spinal cord",
        "Sternum",
        "Trachea",
        "Esophagus",
        "Upper lobe of lung L",
        "Lower lobe of lung L",
        "Upper lobe of lung R",
        "Middle lobe of lung R",
        "Lower lobe of lung R",
        "Liver",
        "Spleen",
        "Kidney R",
        "Kidney L",
        "Gallbladder",
        "Stomach",
        "Pancreas",
        "Adrenal gland R",
        "Adrenal gland L",
        "Portal vein and splenic vein",
        "Small intestine",
        "Duodenum",
        "Colon",
        "Bowel space",
        "Carotid artery L",
        "Aorta",
        "Inferior vena cava",
        "Pulmonary artery",
        "Pulmonary vein",
        "Muscle (other)",
        "Subcutaneous tissue",
        "Mediastinum",
        "Soft tissue (other)",
        "Heart (fitted)",
        "Soft tissue (body)",
        "HOLE",
    }
    for stem in (
        "Deep muscle of back",
        "Iliopsoas",
        "Psoas major",
        "Rectus abdominis",
        "Mammary gland",
    ):
        expected.update(f"{stem} {side}" for side in ("L", "R"))
    expected.update(f"Vertebra {i}" for i in range(1, 25))
    expected.update(f"Rib {i}" for i in range(1, 25))
    expected.update(f"Bone 554-{i}" for i in range(1, 12))
    assert set(catalog.labels) == expected
    assert len(catalog.sha256) == 64
    for tissue in catalog.tissues.values():
        assert isinstance(tissue.ct, CTRole)
        assert isinstance(tissue.mr, MRRole)
        assert isinstance(tissue.us, AcousticRole)
        assert tissue.ct.contrast is None and tissue.ct.iodine_mg_ml is None


def test_separate_regions_preserve_blood_air_fluid_and_wall_identity():
    catalog = load_anatomy_materials()
    blood = catalog.for_label("Aorta", region="lumen")
    wall = catalog.for_label("Aorta", region="wall")
    assert blood is catalog.tissues["blood"]
    assert wall is catalog.tissues["vessel_wall"]
    assert blood.us.diffuse_rms_relative < wall.us.diffuse_rms_relative
    assert catalog.for_label("Trachea", region="lumen").ct.hu == -1000
    assert catalog.for_label("Gallbladder", region="lumen") is catalog.tissues["fluid"]
    assert catalog.for_label("Spinal canal", region="csf") is catalog.tissues["csf"]
    assert (
        catalog.for_label("Kidney L", region="medulla").mr.t1_ms
        > catalog.for_label("Kidney L", region="cortex").mr.t1_ms
    )
    assert (
        catalog.for_label("Rib 1", region="marrow").mr.pd_relative
        > catalog.for_label("Rib 1", region="cortex").mr.pd_relative
    )
    assert catalog.for_label("Mammary gland L") is catalog.tissues["breast"]
    assert catalog.for_label("Soft tissue (other)") is not catalog.tissues["fat"]


@pytest.mark.parametrize(
    "label, region, message",
    [
        ("Aorta", None, "explicit region"),
        ("Colon", None, "explicit region"),
        ("Spinal canal", None, "explicit region"),
        ("Heart (fitted)", None, "native heart"),
        ("HOLE", None, "Unfilled"),
        ("not an organ", None, "Unknown anatomy"),
        ("Liver", "lumen", "unknown region"),
    ],
)
def test_no_silent_fallback_for_missing_or_ambiguous_geometry(label, region, message):
    with pytest.raises(ValueError, match=message):
        load_anatomy_materials().for_label(label, region=region)


def test_edits_roundtrip_as_engine_inputs_and_change_identity(tmp_path):
    path = default_config_path("anatomy_materials_default.json")
    data = json.loads(path.read_text())
    data["materials"]["liver"]["ct"]["hu"] = 62
    data["materials"]["liver"]["mr"]["t1_ms"] = 650
    data["materials"]["liver"]["us"]["diffuse_rms_relative"] = 0.3
    edited = tmp_path / "tuned.json"
    edited.write_text(json.dumps(data))
    loaded = load_anatomy_materials(edited)
    liver = loaded.for_label("Liver")
    assert (liver.ct.hu, liver.mr.t1_ms, liver.us.diffuse_rms_relative) == (62, 650, 0.3)
    assert loaded.sha256 != load_anatomy_materials().sha256


@pytest.mark.parametrize(
    "mutate, message",
    [
        (lambda d: d.update(schema=2), "schema"),
        (lambda d: d["reference_conditions"].update(mr_field_t=3), "1.5 T"),
        (lambda d: d["materials"]["liver"]["mr"].update(t2star_ms=10000), "t2star"),
        (lambda d: d["materials"]["liver"]["ct"].update(hu=float("nan")), "finite"),
        (lambda d: d["materials"]["liver"]["us"].update(sound_speed_m_s=-1), "positive"),
        (lambda d: d["materials"]["liver"]["us"].update(brightness=2), "unknown"),
        (lambda d: d["materials"]["liver"].update(source_ids=["invented"]), "source"),
        (
            lambda d: d["compositions"]["water"]["element_mass_fractions"].update(H=0.5),
            "sum to one",
        ),
        (lambda d: d["labels"]["Liver"].update(material="missing"), "unknown material"),
    ],
)
def test_bad_material_edits_are_rejected(tmp_path, mutate, message):
    data = json.loads(default_config_path("anatomy_materials_default.json").read_text())
    mutate(data)
    path = tmp_path / "invalid.json"
    path.write_text(json.dumps(data))
    with pytest.raises(ValueError, match=message):
        load_anatomy_materials(path)
