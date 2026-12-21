"""Protocol controls preserve reference identity and remain independent."""

from dataclasses import replace

import pytest
from test_imaging_us import roles_and_materials, small_protocol

from cardioforger.imaging.materials import MaterialSet, default_config_path
from cardioforger.imaging.us.protocol import USProbe, USProtocol, load_protocol
from cardioforger.imaging.us.realism import USRealism, apply_overrides, source_materials


def test_reference_identity_and_independent_roundtrip():
    p = small_protocol()
    assert "realism" not in p.to_dict()
    assert replace(p, realism=USRealism()).identity() == p.identity()
    changed = replace(p, realism=USRealism(myocardial_delay=0.5, pressure_boundary=2))
    assert USProtocol.from_dict(changed.to_dict()).identity() == changed.identity()
    assert changed.realism.physical_transmit == 0
    assert changed.realism.fibre_strength == 1
    assert changed.identity() != p.identity()


def test_inner_pericardial_factor_keeps_unscaled_identities_and_validates():
    p = small_protocol()
    old = replace(p, realism=USRealism(pericardial_outer_layer=1, myocardial_delay=0.5))
    assert "pericardial_inner_layers" not in old.to_dict()["realism"]  # earlier identities hold
    assert replace(old, realism=replace(old.realism, pericardial_inner_layers=1.0)) == old
    scaled = replace(old, realism=replace(old.realism, pericardial_inner_layers=0.8))
    assert scaled.to_dict()["realism"]["pericardial_inner_layers"] == 0.8
    assert scaled.identity() != old.identity()
    assert USProtocol.from_dict(scaled.to_dict()).identity() == scaled.identity()
    assert apply_overrides(old, ["pericardial_inner_layers=0.8"]) == scaled
    for bad in (-0.1, float("nan"), float("inf")):
        with pytest.raises(ValueError):
            USRealism(pericardial_inner_layers=bad)


def test_realism_default_file_leaves_the_inner_factor_unscaled():
    p = load_protocol(default_config_path("us_realism_default.json"))
    assert (p.realism.pericardial_outer_layer, p.realism.pericardial_inner_layers) == (1, 1)
    assert "pericardial_inner_layers" not in p.to_dict()["realism"]


@pytest.mark.parametrize(
    "settings",
    [
        {"myocardial_delay": -1},
        {"myocardial_delay": 3},
        {"physical_transmit": 1.1},
        {"receive_shadow": float("nan")},
        {"myocardial_compartments": float("inf")},
        {"fibre_strength": True},
        {"wall_blood_refill": 1},
        {"pericardial_ownership": 0.5},
        {"temporal_mode": "hidden_fallback"},
    ],
)
def test_invalid_controls_fail(settings):
    with pytest.raises(ValueError):
        USRealism(**settings)


def test_cli_overrides_only_change_named_effects():
    p = small_protocol()
    q = apply_overrides(p, ["myocardial_delay=0.5", "myocardial_spectrum=2", "fibre_strength=0"])
    assert q.realism.myocardial_delay == 0.5
    assert q.realism.fibre_strength == 0
    assert q.myocardial_backscatter_power == 7.8
    assert q.realism.myocardial_compartments == 0
    assert p.realism == USRealism()
    with pytest.raises(ValueError, match="Unknown"):
        apply_overrides(p, ["invisible_switch=1"])
    with pytest.raises(ValueError, match="geometry switch"):
        apply_overrides(p, ["pericardial_ownership=0.5"])


def test_material_controls_do_not_change_speed_or_other_roles():
    roles, props = roles_and_materials()
    m = MaterialSet(roles, props)
    assert source_materials(m, USRealism()) is m
    updated = source_materials(m, USRealism(fibre_strength=2, myocardial_strength=0.25))
    old, new = props.roles["myocardium"], updated.properties.roles["myocardium"]
    assert new.diffuse_rms_relative == old.diffuse_rms_relative * 0.25
    assert new.backscatter_anisotropy_db == old.backscatter_anisotropy_db * 2
    assert new.sound_speed_m_s == old.sound_speed_m_s
    assert updated.properties.roles["blood"] is props.roles["blood"]
    assert len(updated.properties.sha256) == 64 and updated.properties.sha256 != props.sha256
    assert (
        source_materials(m, USRealism(fibre_strength=2, myocardial_strength=0.25)).properties.sha256
        == updated.properties.sha256
    )


def test_combined_preset_has_explicit_reference_and_model_controls():
    p = load_protocol(default_config_path("us_realism_default.json"))
    assert (p.depth_m, p.sector_angle_deg, p.transmit_span_deg) == (0.15, 60, 60)
    assert (p.elements, p.transmits, p.samples_axial, p.lines) == (96, 48, 512, 160)
    assert p.probe is None
    for pose in (
        USProbe((0, 0, 0), (0, 0, 1), (1, 0, 0)),
        USProbe((0.01, -0.02, 0.03), (0, 1, 0), (1, 0, 0)),
    ):
        moved = USProtocol.from_dict(replace(p, probe=pose).to_dict())
        assert replace(moved, probe=None) == p
    assert p.realism.physical_transmit == p.realism.receive_shadow == 1
    assert p.realism.myocardial_delay == 0
    assert p.realism.pressure_boundary == p.realism.myocardial_compartments == 1
    assert p.realism.wall_blood_refill == 0.75
    assert p.realism.temporal_mode == "frame_snapshot"
    assert p.spectrum_support == "full"
    assert USProtocol.from_dict(p.to_dict()).identity() == p.identity()
    enabled = apply_overrides(p, ["myocardial_delay=1"])
    assert enabled.realism.myocardial_delay == 1
    assert replace(enabled, realism=replace(enabled.realism, myocardial_delay=0)) == p
    assert enabled.identity() != p.identity()
