"""Content keys of the preparation pieces and the variant overlay (no GPU, no external data)."""

import json
from types import SimpleNamespace

import numpy as np
import pytest

from cardioforger.components.ct_mesh import (
    cohort_chain as chain,
)
from cardioforger.components.ct_mesh import (
    piece_reuse as reuse,
)
from cardioforger.components.ct_mesh import (
    preparation_reuse as preparation,
)
from cardioforger.components.ct_mesh import (
    variant,
)
from cardioforger.core.hashing import file_sha256

SETTINGS = """<Materials>
<Mat_30><Type>Usyk</Type><Usyk><a>880</a><aScale>0.07</aScale></Usyk>
<TensionModel>Land17</TensionModel><Land17><Ca50>0.805</Ca50><Tref>440</Tref></Land17></Mat_30>
<Mat_31><Type>Usyk</Type><Usyk><a>880</a><aScale>0.042</aScale></Usyk>
<TensionModel>Land17</TensionModel><Land17><Ca50>0.805</Ca50><Tref>400</Tref></Land17></Mat_31>
</Materials>
<Solver><Plugins><Circulation>true</Circulation></Plugins></Solver>
<Plugins>
<Circulation><PressureUnit>mmHg</PressureUnit><VolumeUnit>ml</VolumeUnit><Circs><Circ_1>
<CircParameters><SysPerResist>        0.60 </SysPerResist>
<SysArtCompli>2.5</SysArtCompli></CircParameters>
<InitialConditions><RvPressure>3.75</RvPressure><LvPressure>7.50</LvPressure>
<RaPressure>4.5</RaPressure><LaPressure>8.25</LaPressure><TotalVolume>5500</TotalVolume></InitialConditions>
<Cavities><RvSurface>130</RvSurface><LvSurface>131</LvSurface><RaSurface>132</RaSurface>
<LaSurface>133</LaSurface></Cavities>
</Circ_1></Circs></Circulation>
<ContactHandling><Alpha>1e7</Alpha></ContactHandling>
</Plugins>
"""
PERIPHERAL = "Plugins.Circulation.Circs.Circ_1.CircParameters.SysPerResist"
TREF = "Materials.Mat_30.Land17.Tref"


def overlay(**sections):
    return {"schema": "ct-variant-v1", "name": "t", **sections}


# ---------------------------------------------------------------------------- digests


def test_array_digests_follow_names_dtypes_shapes_and_values(tmp_path):
    a = np.arange(12.0).reshape(3, 4)
    base = reuse.digest_arrays([("x", a)])
    assert reuse.digest_arrays([("x", a.copy())]) == base
    assert reuse.digest_arrays([("y", a)]) != base
    assert reuse.digest_arrays([("x", a.reshape(4, 3))]) != base
    assert reuse.digest_arrays([("x", a.astype(np.float32))]) != base
    changed = a.copy()
    changed[1, 1] += 1e-12
    assert reuse.digest_arrays([("x", changed)]) != base
    np.savez(tmp_path / "a.npz", x=a, y=a + 1)
    np.savez_compressed(tmp_path / "b.npz", y=a + 1, x=a)  # another writer, same arrays
    assert reuse.npz_digest(tmp_path / "a.npz") == reuse.npz_digest(tmp_path / "b.npz")
    assert reuse.npz_digest(tmp_path / "a.npz", ["x"]) != reuse.npz_digest(tmp_path / "a.npz")


def test_a_key_names_the_parts_that_differ():
    one = reuse.make_key("unload", {"a": 1, "b": [1, 2]})
    assert reuse.make_key("unload", {"b": [1, 2], "a": 1})["key"] == one["key"]
    assert reuse.make_key("ep", {"a": 1, "b": [1, 2]})["key"] != one["key"]
    other = reuse.make_key("unload", {"a": 1, "b": [1, 3]})
    assert other["key"] != one["key"] and reuse.differing_parts(one, other) == ["b"]


# ---------------------------------------------------------------------------- the overlay


def test_an_overlay_names_known_leaves_with_units_and_nothing_else():
    ok = variant.parse(overlay(settings={PERIPHERAL: {"multiply": 1.5, "unit": "mmHg*s/ml"}}))
    assert ok.name == "t" and len(ok.sha256) == 64
    assert (
        variant.parse(overlay(settings={PERIPHERAL: {"multiply": 1.5, "unit": "mmHg*s/ml"}})) == ok
    )
    for bad in (
        overlay(settings={PERIPHERAL: {"multiply": 1.5, "unit": "kPa"}}),
        overlay(settings={PERIPHERAL: {"multiply": -1.0, "unit": "mmHg*s/ml"}}),
        overlay(settings={"Materials.Mat_30.Usyk.a": 5.0}),
        overlay(settings={"Mesh.Tetgen.Unit": 2.0}),
        overlay(sac={"film_stiffness_pa_per_m": 1.0}),
        overlay(sac={"added_fluid_ml": -1.0}),
        overlay(aortic_wall={"target_share_of_sys_art_compli": 1.2}),
        overlay(geometry={"scale": 1.1}),
        {"schema": "other", "name": "t"},
        overlay(name="a b"),
    ):
        with pytest.raises(variant.VariantError):
            variant.parse(bad)
    changed = variant.parse(overlay(settings={PERIPHERAL: {"multiply": 1.6, "unit": "mmHg*s/ml"}}))
    assert changed.sha256 != ok.sha256


def test_the_derived_settings_differ_from_the_template_in_the_named_leaves_only(tmp_path):
    template = tmp_path / "template.xml"
    template.write_text(SETTINGS)
    chosen = variant.parse(
        overlay(
            settings={
                PERIPHERAL: {"multiply": 0.7, "unit": "mmHg*s/ml"},
                TREF: {"multiply": 1.2, "unit": "kPa"},
            },
            sac={"added_fluid_ml": 20},
        )
    )
    record = variant.apply_settings(template, chosen, tmp_path / "derived.xml")
    before, after = SETTINGS.splitlines(), (tmp_path / "derived.xml").read_text().splitlines()
    changed = [(x, y) for x, y in zip(before, after, strict=True) if x != y]
    assert len(changed) == 2  # two lines: nothing else of the file differs
    assert "<Tref>440</Tref>" in changed[0][0] and "<Tref>528</Tref>" in changed[0][1]
    assert "<Tref>400</Tref>" in (tmp_path / "derived.xml").read_text()  # Mat_31 untouched
    assert "<SysPerResist>0.42</SysPerResist>" in changed[1][1]
    assert [e["after"] for e in record["edits"]] == [0.42, 528.0]
    assert variant.sac_arguments(chosen) == ["--added-fluid-ml", "20.0"]
    ambiguous = variant.parse(overlay(settings={"Materials.Mat_30.Land17.Tref": 500.0}))
    stray = tmp_path / "stray.xml"
    stray.write_text(SETTINGS.replace("<Tref>440</Tref>", "<Tref>440</Tref><Tref>441</Tref>"))
    with pytest.raises(variant.VariantError, match="names 2 elements"):
        variant.apply_settings(stray, ambiguous, tmp_path / "x.xml")


# ---------------------------------------------------------------------------- the unloading


def _case(tmp_path, name="case.npz", **changes):
    arrays = {
        "nodes": np.arange(12.0).reshape(4, 3),
        "cells": np.arange(4).reshape(1, 4),
        "parameters": np.tile(np.arange(12.0), (1, 1)),
    }
    arrays.update(changes)
    np.savez(tmp_path / name, **arrays)
    return tmp_path / name


def _xml(tmp_path, name, text):
    path = tmp_path / name
    path.write_text(text)
    return path


OPTIONS = {
    "tolerance_p99_mm": 0.01,
    "tolerance_max_mm": 0.05,
    "max_iterations": 60,
    "restart_ratio": None,
    "final_steps": None,
    "pressure_ramp": [],
}


def test_the_unload_key_follows_what_the_unloading_reads(tmp_path):
    case = _case(tmp_path)
    base = preparation.unload_key(case, _xml(tmp_path, "a.xml", SETTINGS), OPTIONS)
    # contractility, afterload and the sac are not read by the unloading: the key is the same
    other = SETTINGS.replace("<Tref>440</Tref>", "<Tref>528</Tref>").replace("0.60", "0.90")
    other = other.replace("<TotalVolume>5500", "<TotalVolume>5600")
    same = preparation.unload_key(case, _xml(tmp_path, "b.xml", other), OPTIONS)
    assert same["key"] == base["key"]
    # the initial pressures, the cavity surfaces and the contact alpha are read
    for old, new, part in (
        ("<LvPressure>7.50", "<LvPressure>8.50", "circulation"),
        ("<LaSurface>133", "<LaSurface>134", "circulation"),
        ("<Alpha>1e7", "<Alpha>2e7", "circulation"),
    ):
        key = preparation.unload_key(
            case, _xml(tmp_path, "c.xml", SETTINGS.replace(old, new)), OPTIONS
        )
        assert reuse.differing_parts(base, key) == [part], old
    # the prepared case carries the stiffness the settings gave it: other arrays, other key
    stiffer = _case(tmp_path, "stiffer.npz", parameters=np.tile(np.arange(12.0) * 2, (1, 1)))
    key = preparation.unload_key(stiffer, _xml(tmp_path, "d.xml", SETTINGS), OPTIONS)
    assert reuse.differing_parts(base, key) == ["case_arrays_sha256"]
    tighter = preparation.unload_key(
        case, _xml(tmp_path, "e.xml", SETTINGS), {**OPTIONS, "tolerance_p99_mm": 0.005}
    )
    assert reuse.differing_parts(base, tighter) == ["options"]


def _padded(**changes):
    values = {
        "nodes": np.arange(12.0).reshape(4, 3),
        "cells": np.arange(4).reshape(1, 4),
        "labels": np.array([31]),
        "triangles": np.array([[0, 1, 2]]),
        "surface_ids": np.array([131]),
        "markers": np.zeros(4, np.int64),
        "basis": np.tile(np.eye(3), (1, 1, 1)),
        "vessel_end_nodes": None,
        "unloaded": np.arange(12.0).reshape(4, 3) + 0.5,
        "inflated": np.arange(12.0).reshape(4, 3) + 0.25,
        "unload": {"converged": True, "p99_mm": 0.004},
    }
    values.update(changes)
    return SimpleNamespace(**values)


def test_the_contract_key_follows_the_mesh_the_states_as_exported_and_the_labels():
    base = preparation.contract_key(_padded(), {30, 31}, None, False)
    assert preparation.contract_key(_padded(), {31, 30}, None, False)["key"] == base["key"]
    # a state that exports to the same text is the same state (the text is what is read)
    rounded = _padded(inflated=np.round(np.arange(12.0).reshape(4, 3) + 0.25 + 3e-13, 11))
    assert preparation.contract_key(rounded, {30, 31}, None, False)["key"] == base["key"]
    for changes, part in (
        ({"unloaded": np.arange(12.0).reshape(4, 3) + 0.6}, "states_text_sha256"),
        ({"unload": {"converged": True, "p99_mm": 0.005}}, "unload"),
        ({"nodes": np.arange(12.0).reshape(4, 3) * 1.1}, "padded_arrays_sha256"),
    ):
        key = preparation.contract_key(_padded(**changes), {30, 31}, None, False)
        assert reuse.differing_parts(base, key) == [part]
    assert reuse.differing_parts(
        base, preparation.contract_key(_padded(), {30, 31, 2001}, None, False)
    ) == ["material_labels"]


def test_the_case_file_takes_the_earlier_bytes_only_when_the_arrays_are_equal(tmp_path):
    earlier = tmp_path / "earlier"
    (earlier / "case").mkdir(parents=True)
    old = _case(earlier / "case")
    digest = reuse.npz_digest(old)
    (earlier / "pipeline.json").write_text(
        json.dumps(
            {
                "pieces": {
                    "case": {
                        "arrays_sha256": digest,
                        "file_sha256": file_sha256(old),
                    }
                }
            }
        )
    )
    now = tmp_path / "now"
    now.mkdir()
    again = _case(now, "case.npz")  # the same arrays, written again: another zip (timestamps)
    record = preparation.canonical_case(again, [earlier])
    assert record["canonicalized_from"] == str(old)
    assert again.read_bytes() == old.read_bytes() and record["file_sha256"] == file_sha256(old)
    different = _case(now, "other.npz", parameters=np.zeros((1, 12)))
    before = different.read_bytes()
    record = preparation.canonical_case(different, [earlier])
    assert "canonicalized_from" not in record and different.read_bytes() == before
    with old.open("ab") as stream:  # an earlier file that is not the recorded one is not used
        stream.write(b"x")
    record = preparation.canonical_case(_case(now, "third.npz"), [earlier])
    assert "canonicalized_from" not in record


# ---------------------------------------------------------------------------- the preflight


def _baseline(tmp_path, *, gate=True, passed=True, beats=0, key="K"):
    run = tmp_path / "base"
    (run / "preparation/7").mkdir(parents=True)
    (run / "stages").mkdir()
    (run / "preparation/7/pipeline.json").write_text(
        json.dumps(
            {
                "launch_gate": {"allowed": gate},
                "preflight": {"passed": passed, "steps": 260},
                "pieces": {"pad": {"key": {"key": key, "parts": {"a": 1}}}},
            }
        )
    )
    (run / "stages/05-beats.json").write_text(json.dumps({"stage": "beats", "exit_code": beats}))
    return run


def test_the_preflight_is_waived_only_for_the_same_mesh_that_passed_a_beat(tmp_path):
    run = _baseline(tmp_path)
    pad_key = {"key": "K", "parts": {"a": 1}}
    assert preparation.preflight_waiver(run, "7", pad_key)["verified"] is True
    changed = preparation.preflight_waiver(run, "7", {"key": "L", "parts": {"a": 2}})
    assert changed["verified"] is False and "pad key differs: a" in changed["reasons"][0]
    for options, reason in (
        ({"gate": False}, "launch gate"),
        ({"passed": False}, "passed preflight"),
        ({"beats": 1}, "beats stage"),
    ):
        refused = preparation.preflight_waiver(
            _baseline(tmp_path / str(options), **options), "7", pad_key
        )
        assert refused["verified"] is False and reason in " ".join(refused["reasons"])
    assert preparation.preflight_waiver(tmp_path / "nowhere", "7", pad_key)["verified"] is False


# ---------------------------------------------------------------------------- the chain


def test_a_variant_adds_its_settings_and_the_runs_to_take_pieces_from(tmp_path):
    base = tmp_path / "whole-model-config.json"
    base.write_text(
        json.dumps(
            {
                "heart": {"path": "h", "sha256": "1"},
                "fat": {"path": "f", "sha256": "2"},
                "beats": {"steps": 4000},
                "aortic_wall": {"target_share_of_sys_art_compli": 0.65, "factors": [1, 2]},
                "settings": None,
            }
        )
    )
    plain = chain.beat_config(base, "/i/h.npz", "/i/f.npz", 1050)
    assert "variant" not in plain and "reuse_from" not in plain
    chosen = variant.parse(overlay(aortic_wall={"target_share_of_sys_art_compli": 0.5}))
    config = chain.beat_config(
        base,
        "/i/h.npz",
        "/i/f.npz",
        1050,
        settings={"path": "/i/s.xml", "sha256": "3"},
        variant=chosen,
        reuse_runs=["/b/run"],
        waiver_run="/b/run",
    )
    assert config["settings"] == {"path": "/i/s.xml", "sha256": "3"}
    assert config["aortic_wall"]["target_share_of_sys_art_compli"] == 0.5
    assert config["variant"]["sha256"] == chosen.sha256
    assert config["reuse_from"] == ["/b/run"] and config["preflight_waiver_from"] == "/b/run"


def test_a_variant_heart_takes_pieces_from_its_baseline_and_its_own_superseded_beats(tmp_path):
    heart = chain.Heart(tmp_path / "v", "7", tmp_path / "fit", None, "cuda:0", chest="s0011")
    assert heart.reuse_runs() == [] and heart.waiver_run() is None
    baseline = tmp_path / "base/7"
    (baseline / "beat/run/preparation").mkdir(parents=True)
    (baseline / "receipts").mkdir()
    heart.baseline = baseline
    assert heart.reuse_runs() == [baseline / "beat/run"]
    assert heart.waiver_run() is None  # no variant: a plain run waives nothing
    heart.variant = variant.parse(overlay())
    (baseline / "receipts/beat.json").write_text(json.dumps({"verdict": "refused"}))
    assert heart.waiver_run() is None  # the baseline did not pass its beat
    (baseline / "receipts/beat.json").write_text(json.dumps({"verdict": "complete"}))
    assert heart.waiver_run() == baseline / "beat/run"
    (heart.dir / "beat.superseded-1/run/preparation").mkdir(parents=True)
    assert heart.reuse_runs() == [baseline / "beat/run", heart.dir / "beat.superseded-1/run"]


def test_a_truncated_pipeline_record_in_a_reuse_folder_is_not_a_reason_to_stop(
    tmp_path, monkeypatch
):
    """``_take_contract`` read the earlier run's ``pipeline.json`` outside its ``try``: a record cut
    short crashed the build instead of computing the contract."""
    from cardioforger.components.ct_mesh import pipeline, preparation_reuse

    earlier = tmp_path / "earlier"
    earlier.mkdir()
    (earlier / "pipeline.json").write_text('{"pieces": {"contract": ')
    monkeypatch.setattr(preparation_reuse, "contract_key", lambda *a: {"key": "k"})
    record = {"pieces": {}}
    taken = pipeline._take_contract(None, None, {}, None, [earlier], tmp_path / "out", record)
    assert taken is False
    assert (
        record["contract_reuse"]["used"] is False
        and "unknown" in record["contract_reuse"]["reason"]
    )
    assert record["pieces"]["contract_key_pending"] == {"key": "k"}  # still recorded after the run
