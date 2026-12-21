"""Take-over of the sac, the valves and the electrical geometry in a variant run (no GPU, no data).

A stage is taken from an earlier run only when the key of its own inputs equals the recorded one and
its recorded outputs are on disk unchanged; an overlay that changes an input changes the key."""

import dataclasses
import json
from pathlib import Path

import numpy as np
import pytest

from cardioforger.components.ct_mesh import (
    cycle,
    ep,
    fixed_sac,
    fixed_sac_case,
    valves,
    whole_model,
)
from cardioforger.components.ct_mesh import piece_reuse as reuse
from cardioforger.components.ct_mesh import preparation_reuse as preparation
from cardioforger.components.ct_mesh import stage_reuse as stage

OPTIONS = {"added_fluid_ml": 0.0, "backstop": "none", "film_patch": "epicardium"}


def _case_folder(root, parameters=1.0, metadata=None):
    """A ``<root>/case`` folder with a small ``case.npz`` and a ``case.json`` (a stiffened case)."""
    folder = Path(root) / "case"
    folder.mkdir(parents=True)
    np.savez(
        folder / "case.npz", nodes=np.arange(12.0).reshape(4, 3), parameters=np.full(5, parameters)
    )
    metadata = metadata or {
        "contact_master_exclusion": {"excluded_faces": 3},
        "settings_sha256": "aa",
        "aortic_wall_stiffening": {
            "factor": 4.0,
            "source_case": "/earlier/run/preparation/7/case",
            "reused_calibration": {"from": "/earlier/run/stiffened/7"},
        },
        "fixed_sac": {
            "fibres_check": {"file": "/earlier/run/stiffened/7/fibres.npz", "rows": 5},
            "wave_lumen_files": {"wave_source": "/earlier/run/stiffened/7", "verified": True},
        },
    }
    (folder / "case.json").write_text(json.dumps(metadata, indent=2))
    return Path(root)


# ---------------------------------------------------------------------------- the content of a case


def test_a_case_keeps_its_content_and_loses_where_it_came_from(tmp_path):
    first = stage.case_inputs(_case_folder(tmp_path / "a") / "case")
    again = json.loads((tmp_path / "a/case/case.json").read_text())
    again["settings_sha256"] = "bb"  # the variant's settings: a digest, not a content of the case
    again["aortic_wall_stiffening"]["source_case"] = "/this/run/preparation/7/case"
    again["aortic_wall_stiffening"].pop("reused_calibration")
    again["fixed_sac"]["fibres_check"]["file"] = "/this/run/stiffened/7/fibres.npz"
    again["fixed_sac"]["wave_lumen_files"]["wave_source"] = "/this/run/stiffened/7"
    other = stage.case_inputs(_case_folder(tmp_path / "b", metadata=again) / "case")
    assert other == first
    # a value of the case, however small, is not provenance
    again["aortic_wall_stiffening"]["factor"] = 4.5
    assert stage.case_inputs(_case_folder(tmp_path / "c", metadata=again) / "case") != first
    again["aortic_wall_stiffening"]["factor"] = 4.0
    again["fixed_sac"]["wave_lumen_files"]["verified"] = False
    assert stage.case_inputs(_case_folder(tmp_path / "d", metadata=again) / "case") != first
    # the arrays decide, not the file bytes
    arrays = stage.case_inputs(_case_folder(tmp_path / "e", parameters=2.0) / "case")
    assert arrays["case_npz_arrays_sha256"] != first["case_npz_arrays_sha256"]
    assert arrays["case_json_content_sha256"] == first["case_json_content_sha256"]


# ---------------------------------------------------------------------------- finding a stage


def _earlier(tmp_path, key, files=None, **record):
    folder = tmp_path / "earlier"
    folder.mkdir(exist_ok=True)
    for name, content in (files or {"a.bin": b"one"}).items():
        (folder / name).write_bytes(content)
    document = stage.write_record(
        folder, "demo", key, stage.outputs_of(folder, files or {"a.bin": 1}), seconds=7.0, **record
    )
    return folder, document


def test_a_stage_is_taken_only_for_its_own_key_with_its_files_unchanged(tmp_path):
    key = reuse.make_key("demo", {"case": "x", "option": 1})
    folder, _ = _earlier(tmp_path, key)
    found, record, reasons = stage.find([folder], "demo", key)
    assert found == folder and record["seconds_when_computed"] == 7.0 and reasons == []
    # an input that changed: the key differs, the part is named
    changed = reuse.make_key("demo", {"case": "x", "option": 2})
    found, _, reasons = stage.find([folder], "demo", changed)
    assert found is None and reasons[0]["reason"] == "inputs differ"
    assert reasons[0]["differs"] == ["option"]
    # a file that was changed or removed after the record
    (folder / "a.bin").write_bytes(b"two")
    assert "output missing or changed: a.bin" in stage.find([folder], "demo", key)[2][0]["reason"]
    (folder / "a.bin").unlink()
    assert "output missing or changed" in stage.find([folder], "demo", key)[2][0]["reason"]


def test_a_missing_refused_or_foreign_record_is_named_and_never_a_key_error(tmp_path):
    key = reuse.make_key("demo", {"case": "x"})
    empty = tmp_path / "empty"
    empty.mkdir()
    assert stage.find([empty], "demo", key)[2] == [
        {"folder": str(empty), "reason": "unknown: no stage-piece.json"}
    ]
    assert stage.find([], "demo", key)[2] == [{"reason": "no earlier run given"}]
    for text in ("{not json", json.dumps({"piece": "other"}), json.dumps({"piece": "demo"})):
        folder = tmp_path / f"f{abs(hash(text))}"
        folder.mkdir()
        (folder / stage.RECORD).write_text(text)
        found, _, reasons = stage.find([folder], "demo", key)
        assert found is None and len(reasons) == 1 and reasons[0]["folder"] == str(folder)
    # an output recorded without its hash (a refused or unfinished stage) is not taken
    folder, document = _earlier(tmp_path, key)
    document["outputs"]["a.bin"] = None
    (folder / stage.RECORD).write_text(json.dumps(document))
    assert "output missing or changed" in stage.find([folder], "demo", key)[2][0]["reason"]
    # the first folder that has it wins; a folder that does not is only a reason
    good, _ = _earlier(tmp_path, key)
    assert stage.find([empty, good], "demo", key)[0] == good
    assert stage.find([good], "demo", key, check=lambda f, r: "tampered")[2][0]["reason"] == (
        "record not borne out: tampered"
    )


# ---------------------------------------------------------------------------- the sac


def _sac_key(source, exclusion=None, parameters=None, **options):
    return fixed_sac_case.sac_key(
        source,
        exclusion if exclusion is not None else {"excluded_faces": 3},
        parameters or fixed_sac.FixedSacParameters(),
        {**OPTIONS, **options},
    )


def test_the_sac_key_follows_the_case_arrays_the_exclusion_and_every_option(tmp_path):
    source = _case_folder(tmp_path / "s")
    base = _sac_key(source)
    assert _sac_key(source) == base
    # what a settings-only overlay does not change: a rate or an afterload leaves the arrays alone
    same = _case_folder(tmp_path / "t")
    assert _sac_key(same)["key"] == base["key"]
    # what changes an input of the sac: the arrays (chamber material, aortic wall share) ...
    assert _sac_key(_case_folder(tmp_path / "u", parameters=3.0))["key"] != base["key"]
    # ... the pericardial options of the overlay ...
    assert _sac_key(source, added_fluid_ml=20.0)["key"] != base["key"]
    assert reuse.differing_parts(base, _sac_key(source, added_fluid_ml=20.0)) == ["options"]
    # ... the contact exclusion and the builder parameters
    assert _sac_key(source, exclusion={"excluded_faces": 4})["key"] != base["key"]
    parameters = dataclasses.replace(fixed_sac.FixedSacParameters(), film_offset_m=0.003)
    assert _sac_key(source, parameters=parameters)["key"] != base["key"]
    # the arrays of a caller that has them loaded give the digest of the file
    with np.load(source / "case/case.npz") as f:
        loaded = {name: f[name] for name in f.files}
    parameters = fixed_sac.FixedSacParameters()
    assert fixed_sac_case.sac_key(
        source, {"excluded_faces": 3}, parameters, OPTIONS, arrays=loaded
    ) == fixed_sac_case.sac_key(source, {"excluded_faces": 3}, parameters, OPTIONS)
    # the number of processes of the contour is speed, not content
    workers = dataclasses.replace(fixed_sac.FixedSacParameters(), workers=2)
    assert _sac_key(source, parameters=workers)["key"] == base["key"]


def _sac_folder(root, block=None):
    """A finished sac folder with its record, as ``fixed_sac_case.prepare`` leaves it."""
    root = Path(root)
    (root / "case").mkdir(parents=True)
    for name in fixed_sac_case.CONTENT_FILES:
        (root / name).write_bytes(name.encode())
    block = block or {
        "format": "fixed-sac-v1",
        "field": {"file": "sac_field.npz", "sha256": None},
        "build": {"triangles": 3},
        "wave_lumen_files": {"wave_source": "/earlier/run/stiffened/7"},
        "fibres_check": {"file": "/earlier/run/stiffened/7/fibres.npz"},
        "pad_removal_reindexes": {"per_cell_rows": []},
    }
    outputs = stage.outputs_of(root, fixed_sac_case.CONTENT_FILES)
    block["field"]["sha256"] = outputs["case/sac_field.npz"]
    (root / "case/case.json").write_text(json.dumps({"fixed_sac": block}))
    key = reuse.make_key("sac", {"x": 1})
    stage.write_record(
        root,
        "sac",
        key,
        outputs,
        seconds=20.0,
        extra={"block_sha256": fixed_sac_case.block_digest(block)},
    )
    return root, key


def test_a_sac_is_taken_with_its_record_and_not_with_what_names_the_earlier_run(tmp_path):
    earlier, key = _sac_folder(tmp_path / "run/sac/7")
    found, _, _ = stage.find([earlier], "sac", key, check=fixed_sac_case._block_unchanged)
    assert found == earlier
    block = fixed_sac_case.take_sac(earlier, tmp_path / "new/sac/7", log=lambda *a: None)
    assert "wave_lumen_files" not in block and "fibres_check" not in block
    assert block["build"] == {"triangles": 3}
    for name in fixed_sac_case.CONTENT_FILES:
        assert (tmp_path / "new/sac/7" / name).read_bytes() == name.encode()
    # a record that names the earlier run outside the parts written again is bound to it
    bound = {"format": "x", "field": {"sha256": None}, "source": str(tmp_path / "run/stiffened/7")}
    bound_folder, _ = _sac_folder(tmp_path / "run/sac/8", block=bound)
    assert (
        fixed_sac_case.take_sac(bound_folder, tmp_path / "new/sac/8", log=lambda *a: None) is None
    )
    assert not (tmp_path / "new/sac/8").exists()


def test_a_sac_whose_record_was_edited_is_not_taken(tmp_path):
    earlier, key = _sac_folder(tmp_path / "sac/7")
    document = json.loads((earlier / "case/case.json").read_text())
    document["fixed_sac"]["build"]["triangles"] = 4
    (earlier / "case/case.json").write_text(json.dumps(document))
    reasons = stage.find([earlier], "sac", key, check=fixed_sac_case._block_unchanged)[2]
    assert reasons[0]["reason"] == "record not borne out: fixed_sac record of case.json changed"
    (earlier / "case/case.json").write_text("{}")
    reasons = stage.find([earlier], "sac", key, check=fixed_sac_case._block_unchanged)[2]
    assert "no fixed_sac record" in reasons[0]["reason"]


# ---------------------------------------------------------------------------- the valves


def _valves_folder(run, this_case_json, case_json, source_case_extra=None):
    """A finished valves folder of the run ``run`` as ``valves.prepare`` leaves it."""
    root = Path(run) / "valves"
    for name, content in {
        "coarse-flow.npz": b"flow",
        "data/prepared/mechanics/case.npz": b"case",
        "ring-valves/tricuspid.npz": b"tri",
        "valves/aortic.npz": b"aortic",
    }.items():
        (root / name).parent.mkdir(parents=True, exist_ok=True)
        (root / name).write_bytes(content)
    (root / "data/prepared/mechanics/case.json").write_text(json.dumps(case_json, indent=2))
    (root / "ct-valves.json").write_text(
        json.dumps({"case_dir": f"{run}/sac/7", "closure": {"status": "pass"}}, indent=1) + "\n"
    )
    (root / "ring-valves/right-valves.json").write_text(
        json.dumps({"data": f"{root}/data", "start_pose": {"status": "applied"}}, indent=1) + "\n"
    )
    (root / "valves/valves.json").write_text(
        json.dumps(
            {"source_case": {**case_json, **(source_case_extra or {})}, "valves": [1]}, indent=2
        )
    )
    key = reuse.make_key("valves", {"x": 1})
    stage.write_record(
        root, "valves", key, stage.outputs_of(root, valves._files(root)), seconds=60.0
    )
    return root, key


def test_valves_are_taken_for_this_runs_case_with_the_files_that_name_a_run_written_again(tmp_path):
    earlier_run, this_run = tmp_path / "base/run", tmp_path / "var/run"
    earlier_case = {"settings_sha256": "aa", "reused": {"from": "/x"}, "k": 1}
    this_case = {"settings_sha256": "bb", "reused": {"from": f"{earlier_run}/stiffened/7"}, "k": 1}
    root, key = _valves_folder(earlier_run, this_case, earlier_case, {"constitutive": "energy"})
    (this_run / "sac/7/case").mkdir(parents=True)
    (this_run / "sac/7/case/case.json").write_text(json.dumps(this_case, indent=2))
    found, record, _ = stage.find([root], "valves", key)
    receipt = valves.take_valves(found, record, this_run / "valves", this_run / "sac/7", log=print)
    out = this_run / "valves"
    assert receipt["case_dir"] == str((this_run / "sac/7").resolve())
    assert json.loads((out / "ring-valves/right-valves.json").read_text())["data"] == str(
        out.resolve() / "data"
    )
    assert json.loads((out / "data/prepared/mechanics/case.json").read_text()) == this_case
    source_case = json.loads((out / "valves/valves.json").read_text())["source_case"]
    assert source_case == {
        **this_case,
        "constitutive": "energy",
    }  # the case, with what the code adds
    assert (out / "ring-valves/tricuspid.npz").read_bytes() == b"tri"  # arrays of the earlier run
    assert (out / "valves/valves.json").read_text().endswith("}")  # the form of the writer
    assert stage.read_record(out) is None  # prepare writes the record, not the take-over


def test_valves_that_still_name_the_earlier_run_are_not_taken(tmp_path):
    earlier_run, this_run = tmp_path / "base/run", tmp_path / "var/run"
    case = {"k": 1}
    root, key = _valves_folder(earlier_run, case, case)
    document = json.loads((root / "ct-valves.json").read_text())
    document["note"] = f"made in {earlier_run}"
    (root / "ct-valves.json").write_text(json.dumps(document, indent=1) + "\n")
    stage.write_record(
        root, "valves", key, stage.outputs_of(root, valves._files(root)), seconds=60.0
    )
    (this_run / "sac/7/case").mkdir(parents=True)
    (this_run / "sac/7/case/case.json").write_text(json.dumps(case))
    record = stage.read_record(root)
    assert valves.take_valves(root, record, this_run / "valves", this_run / "sac/7") is None
    assert not (this_run / "valves").exists()


def test_the_json_form_of_a_file_is_kept_or_the_file_is_not_taken():
    value = {"a": [1, 2], "b": {"c": 1.5}}
    for indent, end in ((1, "\n"), (2, ""), (None, "")):
        text = json.dumps(value, indent=indent) + end
        assert (
            valves._dump_like(text, {**value, "d": 3})
            == json.dumps({**value, "d": 3}, indent=indent) + end
        )
    assert valves._dump_like('{"a":   1}', {"a": 2}) is None


def test_the_valves_key_follows_the_case_the_adjustment_and_the_closure_test(tmp_path):
    folder = _case_folder(tmp_path / "v") / "case"
    base = valves.valves_key(folder, {"size": 1.25}, None, None)
    assert valves.valves_key(folder, {"size": 1.25}, None, None) == base
    other = _case_folder(tmp_path / "w") / "case"
    assert valves.valves_key(other, {"size": 1.25}, None, None)["key"] == base["key"]
    assert valves.valves_key(folder, {"size": 1.3}, None, None)["key"] != base["key"]
    assert valves.valves_key(folder, {"size": 1.25}, 10.0, None)["key"] != base["key"]
    stiffer = _case_folder(tmp_path / "x", parameters=2.0) / "case"
    assert valves.valves_key(stiffer, {"size": 1.25}, None, None)["key"] != base["key"]


# ---------------------------------------------------------------------------- the whole-model plan


def _plan(reuse_from=None):
    config = json.loads(whole_model.CONFIG.read_text())
    config["heart"]["resolved"] = config["fat"]["resolved"] = "/x"
    if reuse_from:
        config["reuse_from"] = reuse_from
    return {s["name"]: s for s in whole_model.build_plan(config, Path("/out"), "cuda:0")}


def test_the_plan_names_the_earlier_runs_for_the_stages_that_can_take_from_them():
    plain, taking = _plan(), _plan(["/base/run"])
    for name in ("sac", "valves"):
        command = plain[name]["command"]
        assert "--reuse-from" not in (command if name == "sac" else command[0] + command[1])
    assert taking["sac"]["command"][-2:] == ["--reuse-from", "/base/run/sac"]
    calibre, scaled = taking["valves"]["command"]
    assert calibre[-2:] == ["--reuse-from", "/base/run/valve-calibre"]
    assert scaled[-2:] == ["--reuse-from", "/base/run/valves"]
    # the identity of a stage is the options and the source, not where a piece may come from
    for name, entry in plain.items():
        assert entry["options"] == taking[name]["options"]


# ------------------------------------------------------------------- the electrical geometry


def _ep_inputs(tmp_path, period):
    case = tmp_path / "case.npz"
    np.savez(case, nodes=np.arange(6.0))
    fibres = tmp_path / "fibres.npz"
    np.savez(fibres, basis=np.eye(3))
    source = tmp_path / "source"
    (source / "source/JPhys/materialFiles").mkdir(parents=True, exist_ok=True)
    (source / "source/JPhys/settings").mkdir(parents=True, exist_ok=True)
    (source / "source/cell-fixtures").mkdir(parents=True, exist_ok=True)
    (source / "source/JPhys/materialFiles/materialIntra.def").write_text("m")
    (source / "source/JPhys/settings/IV.aclt").write_text("s")
    return case, fibres, 1, cycle.ep_rules(period), source


def test_the_geometry_key_ignores_the_cycle_length_and_nothing_else(tmp_path):
    case, fibres, level, rules, source = _ep_inputs(tmp_path, 0.8)
    full = preparation.ep_key(case, fibres, level, rules, source)
    geometry = preparation.ep_geometry_key(case, fibres, level, rules, source)
    for period in (0.6, 1.0):
        faster = cycle.ep_rules(period)
        assert preparation.ep_key(case, fibres, level, faster, source)["key"] != full["key"]
        assert preparation.ep_geometry_key(case, fibres, level, faster, source) == geometry
    # any other rule, the level, the case or the source files change the geometry key
    other = dataclasses.replace(rules, mouth_step_mm=2.0)
    assert preparation.ep_geometry_key(case, fibres, level, other, source)["key"] != geometry["key"]
    amplitude = dataclasses.replace(rules, sinus_row=(70.0, 0.8, 0.003, 0.0))
    assert preparation.ep_geometry_key(case, fibres, level, amplitude, source) != geometry
    assert preparation.ep_geometry_key(case, fibres, 2, rules, source) != geometry
    (source / "source/JPhys/settings/IV.aclt").write_text("changed")
    assert preparation.ep_geometry_key(case, fibres, level, rules, source) != geometry


def test_the_geometry_of_an_earlier_ep_folder_is_taken_without_the_stimulus_files(tmp_path):
    earlier, stage_dir = tmp_path / "ep-old", tmp_path / "ep-new"
    for folder in ep.GEOMETRY_FOLDERS:
        (earlier / folder).mkdir(parents=True)
        (earlier / folder / "file.bin").write_bytes(folder.encode())
    (earlier / "source/JPhys/geoFiles/heart.vec").write_bytes(b"labels")
    (earlier / "source/JPhys/stimFiles").mkdir()
    (earlier / "source/JPhys/stimFiles/stimulation.acnd").write_text("0.8")
    (earlier / "ep.json").write_text(
        json.dumps({"chain": {"operators": {"nnz": 5}, "reverse_owners": {"moved": 2}}})
    )
    (stage_dir / "source/JPhys/geoFiles").mkdir(parents=True)
    (stage_dir / "source/JPhys/geoFiles/heart.vec").write_bytes(b"labels")
    operators, owners = ep.take_geometry(earlier, stage_dir, log=lambda *a: None)
    assert operators == {"nnz": 5} and owners == {"moved": 2}
    for folder in ep.GEOMETRY_FOLDERS:
        assert (stage_dir / folder / "file.bin").read_bytes() == folder.encode()
    assert not (stage_dir / "source/JPhys/stimFiles").exists()  # the stimulus is this run's own
    # a heart.vec that differs is a different mesh: refused, not overwritten
    (earlier / "source/JPhys/geoFiles/heart.vec").write_bytes(b"other labels")
    with pytest.raises(ValueError, match="differs from this run's"):
        ep.take_geometry(earlier, tmp_path / "ep-new", log=lambda *a: None)


# ---------------------------------------------------------------------------- the receipts


def test_the_lift_preflight_offers_the_conversion_of_every_earlier_run(tmp_path, monkeypatch):
    from cardioforger.components.ct_mesh import lift_preflight

    seen = {}

    def preflight(case, beat_run, heart, trees, output, reuse_from=()):
        seen["reuse_from"] = list(reuse_from)
        return {"pass": True}

    monkeypatch.setattr(lift_preflight, "preflight", preflight)
    monkeypatch.setattr(lift_preflight, "summary", lambda record: {"pass": record["pass"]})
    config = {
        "heart": {"resolved": "/h.npz"},
        "coronary_lift_preflight": {"trees": "/t"},
        "reuse_from": ["/base/run", "/other/run"],
    }
    whole_model.check_coronary_lift_preflight(config, tmp_path, "7")
    assert seen["reuse_from"] == [
        Path("/base/run/lift-preflight"),
        Path("/other/run/lift-preflight"),
    ]
    del config["reuse_from"]
    whole_model.check_coronary_lift_preflight(config, tmp_path, "7")
    assert seen["reuse_from"] == []


def test_the_beat_receipt_and_the_cohort_line_say_what_was_taken_from_where(tmp_path):
    from cardioforger.components.ct_mesh import cohort_chain as chain
    from cardioforger.components.ct_mesh import cohort_chain_report as report

    run = tmp_path / "OUT-V/7/beat/run"
    baseline = tmp_path / "OUT/7/beat/run"
    key = reuse.make_key("sac", {"x": 1})
    (run / "sac/7").mkdir(parents=True)
    stage.write_record(run / "sac/7", "sac", key, {}, seconds=20.0, reused_from=baseline / "sac/7")
    (run / "valves").mkdir()
    stage.write_record(
        run / "valves",
        "valves",
        key,
        {},
        seconds=60.0,
        reuse_record={
            "folders": [{"folder": "/x", "reason": "inputs differ", "differs": ["adjust"]}]
        },
    )
    (run / "lift-preflight").mkdir()
    (run / "lift-preflight/conversion-key.json").write_text(
        json.dumps({"key": {"key": "k"}, "reused_from": str(baseline / "lift-preflight")})
    )
    numbers = report.stage_reuse_numbers(run)
    assert numbers["sac"]["reused_from"] == str(baseline / "sac/7")
    assert numbers["sac"]["seconds_when_computed"] == 20.0 and numbers["sac"]["key"] == key["key"]
    assert numbers["valves"]["reused_from"] is None  # computed here
    assert numbers["valves"]["not_taken"][0]["differs"] == ["adjust"]  # and why
    assert "valve_calibre" not in numbers  # no record: unknown, never reused
    assert numbers["lift_conversion"]["reused_from"] == str(baseline / "lift-preflight")
    reuse_block = {
        "pieces": {"pad": {"reused_from": str(baseline / "preparation/7")}, "ep": {}},
        "stages": numbers,
    }
    notes = chain._reuse_notes({"numbers": {"reuse": reuse_block}})
    assert notes == ["took pad, sac, lift_conversion from OUT/7"]
    assert chain._reuse_notes({"numbers": {}}) == [] and chain._reuse_notes(None) == []
