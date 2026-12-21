"""A shape study holds its parent's circulation scale: the overlay key
``circulation_reference_lv_ml`` (variant, beat configuration, plan commands,
``periodic_circulation_settings``). No GPU."""

import json

import pytest

from cardioforger.components.ct_mesh import cohort_chain as chain
from cardioforger.components.ct_mesh import first_beat, variant
from cardioforger.components.ct_mesh import whole_model as W

TEMPLATE = (
    "<Circ_1><CircParameters>"
    "<SysArtResist>0.6</SysArtResist><SysArtCompli>2.0</SysArtCompli>"
    "<SysArtVolumeUnstr>800.0</SysArtVolumeUnstr><SysVenCompli>100.0</SysVenCompli>"
    "<SysVenVolumeUnstr>2850.0</SysVenVolumeUnstr><PulArtVolumeUnstr>150.0</PulArtVolumeUnstr>"
    "<PulArtCompli>10.0</PulArtCompli><PulVenVolumeUnstr>200.0</PulVenVolumeUnstr>"
    "<PulVenCompli>15.0</PulVenCompli>"
    "</CircParameters><InitialConditions><TotalVolume>5500.0</TotalVolume>"
    "<SysArtVolume>985.0</SysArtVolume><PulArtVolume>301.0</PulArtVolume>"
    "<PulVenVolume>310.0</PulVenVolume><RaPressure>4.5</RaPressure>"
    "</InitialConditions></Circ_1>"
)


def _periodic(tmp_path, monkeypatch, candidate_lv, **options):
    template = tmp_path / "settings.xml"
    template.write_text(TEMPLATE)
    volumes = iter(
        [
            {"LV": candidate_lv, "RA": 100.0, "RV": 100.0, "LA": 100.0},
            {"LV": 200.0, "RA": 100.0, "RV": 100.0, "LA": 100.0},
        ]
    )
    monkeypatch.setattr(first_beat, "chamber_volumes_ml", lambda _: next(volumes))
    return first_beat.periodic_circulation_settings(
        "case.npz", template, tmp_path / "out.xml", basis="LV", **options
    )


def test_the_reference_volume_sets_the_similarity_factor_and_the_total_still_follows_the_chambers(
    tmp_path, monkeypatch
):
    own = _periodic(tmp_path, monkeypatch, 150.0)
    held = _periodic(tmp_path, monkeypatch, 150.0, reference_lv_ml=100.0)
    assert own["sigma"] == pytest.approx(0.75) and own["reference_lv_ml"] is None
    assert held["sigma"] == pytest.approx(0.5) and held["reference_lv_ml"] == 100.0
    assert held["candidate_volumes_ml"]["LV"] == 150.0  # the heart's own chamber is still counted
    # the same factor as a heart whose own LV is the reference; the larger chamber raises the total
    same = _periodic(tmp_path, monkeypatch, 100.0)
    assert same["sigma"] == pytest.approx(held["sigma"])
    assert held["total_volume_ml"] == pytest.approx(same["total_volume_ml"] + 50.0)
    text = (tmp_path / "out.xml").read_text()
    assert (
        "<SysArtResist>1.2</SysArtResist>" in text
    )  # the last call: reference LV 100 -> sigma 0.5


@pytest.mark.parametrize("value", [0.0, -3.0])
def test_a_reference_volume_must_be_positive(tmp_path, monkeypatch, value):
    with pytest.raises(ValueError, match="reference_lv_ml"):
        _periodic(tmp_path, monkeypatch, 100.0, reference_lv_ml=value)


def test_the_reference_volume_goes_with_the_lv_basis_only(tmp_path, monkeypatch):
    template = tmp_path / "settings.xml"
    template.write_text(TEMPLATE)
    monkeypatch.setattr(
        first_beat, "chamber_volumes_ml", lambda _: {"LV": 1.0, "RA": 1.0, "RV": 1.0, "LA": 1.0}
    )
    with pytest.raises(ValueError, match="LV basis only"):
        first_beat.periodic_circulation_settings(
            "c.npz", template, tmp_path / "o.xml", basis="sum", reference_lv_ml=80.0
        )


def _overlay(**more):
    return {"schema": variant.SCHEMA, "name": "held", **more}


def test_the_overlay_names_the_reference_and_refuses_nonsense():
    plain, held = (
        variant.parse(_overlay()),
        variant.parse(_overlay(circulation_reference_lv_ml=75.7)),
    )
    assert plain.circulation_reference_lv_ml is None and held.circulation_reference_lv_ml == 75.7
    assert plain.sha256 != held.sha256  # the key is in the hash
    for bad in (0, -1, 5.0, 900.0, "75", True):
        with pytest.raises(variant.VariantError, match="CirculationReference"):
            variant.parse(_overlay(circulation_reference_lv_ml=bad))


def test_the_beat_configuration_carries_the_reference_only_when_the_overlay_has_one(tmp_path):
    base = {
        "case": "9",
        "heart": {"path": "/b/heart.npz", "sha256": "h"},
        "fat": {"path": "/b/fat.npz", "sha256": "f"},
        "beats": {"steps": 4000, "checkpoint_every": 200, "circulation": "periodic-lv"},
        "aortic_wall": {"target_share_of_sys_art_compli": 0.654},
        "pad": {"rule": "all-faces-v2"},
    }
    path = tmp_path / "config.json"
    path.write_text(json.dumps(base))
    without = chain.beat_config(
        path, "/i/h.npz", "/i/f.npz", 1050, variant=variant.parse(_overlay())
    )
    assert "circulation_reference_lv_ml" not in without["beats"]
    held = chain.beat_config(
        path,
        "/i/h.npz",
        "/i/f.npz",
        1050,
        variant=variant.parse(_overlay(circulation_reference_lv_ml=75.7)),
    )
    assert held["beats"]["circulation_reference_lv_ml"] == 75.7
    assert held["beats"]["steps"] == 1050 and held["beats"]["circulation"] == "periodic-lv"


def test_the_plan_gives_the_reference_to_the_aortic_wall_and_the_beat(tmp_path):
    config = json.loads(W.CONFIG.read_text())
    config.update(case="9", heart={"sha256": "h"}, fat={"sha256": "f"})
    config["aortic_wall"] = {"target_share_of_sys_art_compli": 0.654, "factors": [1, 2]}
    out = tmp_path / "out"
    default = {s["name"]: s for s in W.build_plan(config, out, "cuda:0")}
    for name in ("aortic_wall", "beats"):
        assert "--circulation-reference-lv-ml" not in default[name]["command"]
    config["beats"] = {**config["beats"], "circulation_reference_lv_ml": 75.7}
    plan = {s["name"]: s for s in W.build_plan(config, out, "cuda:0")}
    for name in ("aortic_wall", "beats"):
        command = plan[name]["command"]
        assert command[command.index("--circulation-reference-lv-ml") + 1] == "75.7"
    assert plan["aortic_wall"]["options"]["circulation_reference_lv_ml"] == 75.7  # in the identity
    assert plan["beats"]["options"]["circulation_reference_lv_ml"] == 75.7
