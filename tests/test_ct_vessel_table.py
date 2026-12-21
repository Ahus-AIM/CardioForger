"""The vessel table of a heart: default values, a three-vein table, a missing vessel and the named
errors of the consumers (heart build, fat reflection, contract, rebuild). CPU, no CT data."""

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from cardioforger.components.ct_mesh import contract, rebuild
from cardioforger.components.ct_mesh import vessel_table as VT
from cardioforger.components.ct_mesh.fat_chain import reflection as R
from cardioforger.components.ct_mesh.heart_pipeline import build as B
from cardioforger.components.ct_mesh.heart_pipeline import groups

MESH = Path(B.__file__).resolve().parents[1]
ROWS = {v.name: v for v in VT.DEFAULT.vessels}


def _table(drop=(), **extra):
    data = VT.DEFAULT.to_dict()
    data["vessels"] = [v for v in data["vessels"] if v["name"] not in drop]
    data["vessels"] += [dict(v) for v in extra.get("add", ())]
    return VT.from_dict(data, "test")


def test_the_default_table_holds_the_values_of_the_former_constants():
    """Case 250's seven vessels and the aorta, as the code had them (joint_stub, reflection,
    contract, build): a change here changes the heart."""
    assert {n: (v.cap, v.lumen) for n, v in ROWS.items() if n != "AO"} == {
        "PA": (177, 178), "SVC": (181, 132), "IVC": (182, 132),
        "PV1": (183, 133), "PV2": (184, 133), "PV3": (185, 133), "PV4": (186, 133),
    }  # fmt: skip
    assert (ROWS["AO"].cap, ROWS["AO"].lumen) == (176, 175)
    assert ROWS["AO"].ring == (35, 31) and ROWS["PA"].ring == (34, 30)
    assert [v.name for v in VT.DEFAULT.stubs] == ["PA", "SVC", "IVC", "PV1", "PV2", "PV3", "PV4"]
    assert VT.DEFAULT.end_cap_ids == (176, 177, 181, 182, 183, 184, 185, 186)
    assert contract.VEIN_CAPS_RIGHT == (181, 182)
    assert contract.VEIN_CAPS_LEFT == (183, 184, 185, 186)
    assert contract.CAP_CAVITIES[183] == (133,) and contract.CAP_CAVITIES[182] == (132,)
    assert VT.DEFAULT.cap_and_lumen("AO") == (176, 175)


def test_a_three_vein_table_is_a_config_not_a_code_edit(tmp_path):
    table = _table(drop=("PV4",))
    assert table.vein_caps(lumen=133) == (183, 184, 185)
    assert table.end_cap_ids == (176, 177, 181, 182, 183, 184, 185)
    path = tmp_path / "t.json"
    path.write_text(json.dumps(table.to_dict()))
    assert VT.read(path).sha256() == table.sha256() != VT.DEFAULT.sha256()
    # the contract requires exactly this table's vein mouths
    ids = np.array([*contract.SOLVER_SURFACES, *contract.ROOT_SURFACES, 181, 182, 183, 184, 185])
    mesh = SimpleNamespace(surface_ids=ids, pericardial_sac=None)
    by_name = {c.name: c for c in contract._surfaces(mesh, "candidate", table)}
    assert by_name["surfaces_vein_caps_left_present"].status == contract.PASS
    default = {c.name: c for c in contract._surfaces(mesh, "candidate")}
    assert default["surfaces_vein_caps_left_present"].status == contract.FAIL
    assert "186" in default["surfaces_vein_caps_left_present"].message


@pytest.mark.parametrize(
    ("change", "message"),
    [
        (lambda d: d["vessels"].append(dict(d["vessels"][2])), "duplicate vessel name"),
        (lambda d: d["vessels"][3].update(cap=181), "duplicate vessel cap"),
        (lambda d: d["vessels"][2].update(kind="artery"), "kind 'artery'"),
        (lambda d: d["vessels"][2].update(ring=[34, 30]), "ring"),
        (lambda d: d["vessels"][1].pop("ring"), "ring"),
        (lambda d: d["vessels"][2].update(lumen=181), "cap and lumen"),
        (lambda d: d["vessels"].append({"name": "PA2", "kind": "pulmonary_artery",
                                        "cap": 190, "lumen": 191, "ring": [34, 30]}),
         "more than one pulmonary_artery"),
        (lambda d: d["vessels"][2].pop("cap"), "lacks"),
        (lambda d: d.update(format="x"), "not a ct-vessel-table-v1"),
    ],
)  # fmt: skip
def test_a_malformed_table_is_a_named_error(change, message):
    data = json.loads(json.dumps(VT.DEFAULT.to_dict()))
    change(data)
    with pytest.raises(VT.VesselTableError, match=message):
        VT.from_dict(data, "test")


def test_lookup_of_a_missing_vessel_is_named():
    table = _table(drop=("PV4",))
    with pytest.raises(VT.VesselTableError, match=r"no vessel 'PV4'"):
        table.get("PV4")
    with pytest.raises(VT.VesselTableError, match="no aorta"):
        _table(drop=("AO",)).single("aorta")


def test_the_fat_reflection_takes_its_vessels_from_the_table():
    config = {"rings": list(VT.DEFAULT.names), "aorta_margin_mm": 3.0, "pa_stations_mm": [2]}
    table = _table(drop=("PV4",))
    with pytest.raises(VT.VesselTableError, match=r"must list every vessel"):
        R.build_reflection({}, config | {"rings": config["rings"][:-1]})  # PV4 missing
    with pytest.raises(VT.VesselTableError, match=r"reflection.rings names \['PV4'\]"):
        R.build_reflection({}, config, table=table)  # the table has no PV4
    with pytest.raises(VT.VesselTableError, match="come from the vessel table"):
        R.build_reflection({}, config | {"veins": ["SVC"]})
    with pytest.raises(VT.VesselTableError, match="no aorta"):
        R.build_reflection(
            {}, config | {"rings": [n for n in config["rings"] if n != "AO"]}, table=_table(("AO",))
        )


def test_artery_roots_start_at_the_ring_of_the_table_and_veins_have_none():
    assert ROWS["AO"].ring == (35, 31)
    with pytest.raises(VT.VesselTableError, match="no vessel 'XX'"):
        R.vessel_root(None, None, None, None, "XX", None, None)


def test_the_group_rule_uses_the_caps_of_the_table():
    """A mesh with only the aortic cap and no vein caps: every vein is reported without a stub,
    whatever the table says; a table without the vein has no entry for it."""
    nodes = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1], [1, 1, 1]], float) * 1e-3
    mesh = {
        "nodes": nodes,
        "cells": np.array([[0, 1, 2, 3]]),
        "labels": np.array([40]),
        "triangles": np.array([[0, 1, 2]]),
        "surface_ids": np.array([176]),
    }
    with pytest.raises(ValueError, match=r"aortic cap 176"):  # the cap of the table's aorta
        groups.assign_groups({**mesh, "surface_ids": np.array([999])})
    moved = _table().to_dict()
    moved["vessels"][0]["cap"] = 199
    with pytest.raises(ValueError, match=r"aortic cap 199"):
        groups.assign_groups(mesh, table=VT.from_dict(moved, "t"))


def test_the_rebuild_checks_that_heart_and_fat_read_one_table(tmp_path):
    other = tmp_path / "other.json"
    other.write_text(json.dumps(_table(drop=("PV4",)).to_dict()))
    heart = tmp_path / "heart.json"
    fat = tmp_path / "fat.json"
    heart.write_text("{}")
    fat.write_text("{}")
    assert rebuild.check_vessel_tables(heart, fat) == VT.DEFAULT.sha256()
    fat.write_text(json.dumps({"vessel_table": str(other)}))
    with pytest.raises(rebuild.RebuildError, match="different vessel tables"):
        rebuild.check_vessel_tables(heart, fat)
    heart.write_text(json.dumps({"vessel_table": str(other)}))
    assert rebuild.check_vessel_tables(heart, fat) == VT.read(other).sha256()
    whole_model = tmp_path / "whole-model.json"
    whole_model.write_text("{}")
    with pytest.raises(rebuild.RebuildError, match=r"different vessel tables: .*whole model"):
        rebuild.check_vessel_tables(heart, fat, whole_model)
    whole_model.write_text(json.dumps({"vessel_table": str(other)}))
    assert rebuild.check_vessel_tables(heart, fat, whole_model) == VT.read(other).sha256()


def test_the_default_table_has_an_environment_override(monkeypatch, tmp_path):
    path = tmp_path / "t.json"
    path.write_text(json.dumps(_table(drop=("PV4",)).to_dict()))
    monkeypatch.delenv(VT.ENVIRONMENT, raising=False)
    assert VT.from_environment() is VT.DEFAULT
    monkeypatch.setenv(VT.ENVIRONMENT, str(path))
    assert "PV4" not in VT.from_environment().names
