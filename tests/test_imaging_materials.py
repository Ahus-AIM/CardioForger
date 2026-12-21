import copy
import json

import pytest

from cardioforger.imaging import parts as mesh_parts
from cardioforger.imaging.materials import (
    CORE_ROLES,
    AcousticMaterials,
    CTMaterials,
    MaterialSet,
    RoleAssignment,
    default_config_path,
    load_acoustic_materials,
    load_ct_materials,
    load_role_assignment,
)


def assignment_dict():
    return json.loads(default_config_path("roles_karlsruhe_default.json").read_text())


def ct_dict():
    return json.loads(default_config_path("ct_materials_default.json").read_text())


def test_defaults_load_with_hash_and_cover_every_role():
    roles = load_role_assignment(default_config_path("roles_karlsruhe_default.json"))
    ct = load_ct_materials(default_config_path("ct_materials_default.json"))
    acoustic = load_acoustic_materials(default_config_path("acoustic_materials_default.json"))
    assert len(roles.sha256) == len(ct.sha256) == len(acoustic.sha256) == 64
    assert set(ct.roles) == set(acoustic.roles) == set(CORE_ROLES)
    MaterialSet(roles, ct)
    assert roles.wall_bands_m() == dict.fromkeys(range(34, 40), 0.001)
    assert all(
        "ASSUMED" in r.provenance or "PLACEHOLDER" in r.provenance for r in ct.roles.values()
    )


def test_acoustic_values_match_sibling_catalog_entries():
    acoustic = load_acoustic_materials(default_config_path("acoustic_materials_default.json"))
    blood = acoustic.roles["blood"]
    assert (blood.density_kg_m3, blood.sound_speed_m_s, blood.attenuation_power) == (
        1049,
        1590,
        1.56,
    )
    assert acoustic.roles["lung"].sound_speed_m_s == 600


@pytest.mark.parametrize(
    "mutate",
    [
        lambda d: d["parts"].__setitem__("30", {"role": "unobtainium"}),
        lambda d: d["parts"].__setitem__("30", {"role": "myocardium", "extra": 1}),
        lambda d: d["parts"].__setitem__("77", {"role": "myocardium"}),
        lambda d: d["parts"]["34"].pop("wall_band_m"),
        lambda d: d["parts"]["30"].update(lumen_proxy=True, wall_band_m=0.001),
        lambda d: d["parts"].pop("60"),
        lambda d: d["parts"].pop("lumen:36"),
        lambda d: d.pop("provenance"),
        lambda d: d.update(schema=2),
        lambda d: d["parts"]["34"].update(wall_band_m=-0.001),
        *(lambda d, k=k: d["parts"][k].update(wall_band_m=0.0) for k in ("34", "37", "39")),
        lambda d: d["parts"]["lumen:LV"].update(chamber="RV"),
    ],
)
def test_role_assignment_rejects_invalid(mutate):
    values = assignment_dict()
    mutate(values)
    with pytest.raises(ValueError):
        RoleAssignment.from_dict(values)


def test_closure_proxy_may_declare_no_wall():
    values = assignment_dict()
    values["parts"]["38"].update(wall_band_m=0.0)
    assert RoleAssignment.from_dict(values).wall_bands_m()[38] == 0.0


@pytest.mark.parametrize(
    "mutate",
    [
        lambda d: d.update(kvp=95),
        lambda d: d["roles"]["fat"].pop("provenance"),
        lambda d: d["roles"]["fat"].update(hu=float("nan")),
        lambda d: d["roles"]["fat"].update(hu=-2000),
        lambda d: d["roles"].__setitem__("unobtainium", {"hu": 1, "provenance": "x"}),
        lambda d: d["roles"]["blood"]["contrast"].pop("rise_s"),
        lambda d: d["roles"]["blood"]["contrast"]["chamber_delays_s"].clear(),
        lambda d: d["roles"]["blood"]["contrast"].update(phase=""),
        lambda d: (
            d["parts"].__setitem__("lumen:39", {"role": "blood", "contrast_compartment": ""})
            if "parts" in d
            else d["roles"]["blood"]["contrast"].update(chamber_delays_s={"": 0.0})
        ),
        lambda d: d["roles"]["fat"].update(contrast=copy.deepcopy(d["roles"]["blood"]["contrast"])),
        lambda d: d.update(modality="ultrasound"),
    ],
)
def test_ct_materials_reject_invalid(mutate):
    values = ct_dict()
    mutate(values)
    with pytest.raises(ValueError):
        CTMaterials.from_dict(values)


def test_undefined_role_in_use_fails_loudly():
    values = ct_dict()
    del values["roles"]["valve"]
    with pytest.raises(ValueError, match="valve"):
        MaterialSet(RoleAssignment.from_dict(assignment_dict()), CTMaterials.from_dict(values))


def test_acoustic_validation():
    values = json.loads(default_config_path("acoustic_materials_default.json").read_text())
    values["roles"]["blood"]["sound_speed_m_s"] = 0
    with pytest.raises(ValueError):
        AcousticMaterials.from_dict(values)


def test_contrast_timing_per_chamber():
    values = ct_dict()
    values["roles"]["blood"]["contrast"]["chamber_delays_s"] = {"LV": 1.0, "LA": 0.0, "aorta": 0.0}
    values["roles"]["blood"]["contrast"]["rise_s"] = 2.0
    values["roles"]["blood"]["contrast"].pop("phase")
    ct = CTMaterials.from_dict(values)
    parts = assignment_dict()
    parts["parts"]["lumen:39"]["contrast_compartment"] = "aorta"
    parts["parts"]["lumen:36"]["contrast_compartment"] = "RV"
    roles = RoleAssignment.from_dict(parts)
    assert ct.hu_by_part(roles, 0.5)["lumen:LV"] == 45
    assert ct.hu_by_part(roles, 2.0)["lumen:LV"] == pytest.approx(45 + 305 * 0.5)
    assert ct.hu_by_part(roles, 3.0)["lumen:LV"] == 350
    assert ct.hu_by_part(roles, 3.0)["lumen:39"] == 350  # aorta compartment enhances
    assert ct.hu_by_part(roles, 3.0)["lumen:RV"] == 45  # right heart absent: unenhanced
    assert ct.hu_by_part(roles, 3.0)["lumen:36"] == 45  # follows the unenhanced RV
    assert ct.hu_by_part(roles, 3.0)["lumen:34"] == 45  # no compartment named: unenhanced
    assert roles.to_dict()["parts"]["lumen:39"]["contrast_compartment"] == "aorta"
    assert ct.to_dict()["roles"]["blood"]["contrast"]["phase"] == "unspecified"


def test_label_table_is_centralised():
    assert set(mesh_parts.part_ids()) == set(mesh_parts.part_names())
    assert len(set(mesh_parts.part_ids().values())) == len(mesh_parts.part_ids())
    assert mesh_parts.CHAMBER_SURFACES == {"LV": 131, "RA": 132, "RV": 130, "LA": 133}
    assert mesh_parts.DISTAL_OUTLET_SURFACE == 159


def test_optional_backscatter_law_roundtrip_and_legacy_identity():
    values = json.loads(default_config_path("acoustic_materials_default.json").read_text())
    # Older serialization already materializes omitted zero dB values.
    for entry in values["roles"].values():
        entry.setdefault("backscatter_anisotropy_db", 0.0)
    legacy = AcousticMaterials.from_dict(values)
    assert legacy.to_dict() == values
    role = values["roles"]["myocardium"]
    role["backscatter_anisotropy_model"] = "yociss_fei_2021"
    paper = AcousticMaterials.from_dict(values)
    assert paper.to_dict() == values
    role["backscatter_anisotropy_model"] = "unknown"
    with pytest.raises(ValueError, match="anisotropy model"):
        AcousticMaterials.from_dict(values)


def test_water_replacement_role_is_optional_and_ultrasound_only():
    from dataclasses import replace

    from cardioforger.imaging.anatomy_properties import acoustic_water_role
    from cardioforger.imaging.materials import ROLES, PartRole, load_mr_materials

    assert "us_water" not in CORE_ROLES and "us_water" not in ROLES
    assert PartRole("us_water").role == "us_water"
    acoustic = load_acoustic_materials(default_config_path("acoustic_materials_realism.json"))
    water = acoustic_water_role(acoustic.roles["serous_fluid"])
    assert replace(acoustic, roles={**acoustic.roles, "us_water": water}).roles["us_water"] == water
    for materials in (
        load_ct_materials(default_config_path("ct_materials_default.json")),
        load_mr_materials(default_config_path("mr_materials_default.json")),
    ):
        with pytest.raises(ValueError, match="unknown role 'us_water'"):
            replace(materials, roles={**materials.roles, "us_water": materials.roles["blood"]})
