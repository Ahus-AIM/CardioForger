"""Composition of the MR realism toggles: one chi source, map and scene agree, any set composes."""

import hashlib
import itertools
import json
from importlib.resources import files
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from test_mr_cine_history_acquisition import fixture, single_pulse_schedule

from cardioforger.imaging.anatomy_materials import load_anatomy_materials
from cardioforger.imaging.mr import b0_map, realism
from cardioforger.imaging.mr.cine_history_acquisition import acquire_cine_history
from cardioforger.imaging.mr.cine_schedule import build_rhythm_schedule
from cardioforger.imaging.mr.effects import (
    MRPhaseFold,
    MRRFInterference,
    MRRhythm,
    MRSusceptibility,
)
from cardioforger.imaging.mr.protocol import MROffResonance, MRProtocol
from cardioforger.imaging.mr.susceptibility_roles import (
    default_protocol_role_ppm,
    resolve_role_ppm,
)

CONFIGS = files("cardioforger.imaging") / "configs"
PRIOR = {"lung": 6.0, "air": 9.0, "fat": 0.4}
PRIOR_SUSCEPTIBILITY = MRSusceptibility(PRIOR)


def _protocol_dict(base="default"):
    values = json.loads((CONFIGS / realism.BASES[base]).read_text())
    values.pop("pulmonary", None)
    return values


# ---- one source of truth for the susceptibility of a role --------------------------------------


def test_default_priors_are_read_from_the_default_protocol():
    assert default_protocol_role_ppm() == PRIOR


def test_without_an_overlay_the_table_is_the_protocol_table():
    assert resolve_role_ppm(PRIOR, None) == (PRIOR, {})
    assert resolve_role_ppm(PRIOR, []) == (PRIOR, {})


def test_lung_density_roles_inherit_the_lung_value_and_the_density_rule_is_selectable():
    ppm, source = resolve_role_ppm(PRIOR, ["lung"])
    assert all(ppm[f"lung_density_{k}"] == 6.0 for k in range(8))
    assert "inherits protocol role lung" in source["lung_density_3"]
    dense, source = resolve_role_ppm(PRIOR, ["lung"], "density")
    assert dense["lung_density_0"] == pytest.approx(8.704) and dense["lung_density_7"] < 6.0
    assert "density rule" in source["lung_density_0"]
    with pytest.raises(ValueError):
        resolve_role_ppm(PRIOR, ["lung"], "other")


def test_roles_are_active_only_for_declared_families_and_protocol_entries_win():
    bone, _ = resolve_role_ppm(PRIOR, ["bone"])
    assert bone["bone_cortex"] == pytest.approx(-2.25) and "lung_density_0" not in bone
    assert {"marrow_water_rich", "bone_marrow", "marrow_fatty"} <= bone.keys()
    wall, _ = resolve_role_ppm(PRIOR, ["wall", "bowel"])  # fat and air follow the protocol
    assert wall["fat"] == 0.4 and wall["air"] == 9.0 and "bone_cortex" not in wall
    explicit, source = resolve_role_ppm({**PRIOR, "bone_cortex": -1.0, "lung_density_2": 5.0}, None)
    assert explicit["bone_cortex"] == -1.0
    both, source = resolve_role_ppm(
        {**PRIOR, "bone_cortex": -1.0, "lung_density_2": 5.0}, ["bone", "lung"]
    )
    assert both["bone_cortex"] == -1.0 and both["lung_density_2"] == 5.0
    assert "bone_cortex" not in source and "lung_density_2" not in source


def test_every_resolved_role_is_a_valid_susceptibility_role():
    ppm, _ = resolve_role_ppm(PRIOR, ["bone", "wall", "bowel", "lung"], "density")
    MRSusceptibility(role_ppm=ppm)  # role names and magnitudes validated by the protocol block


def test_overlay_values_take_the_role_value_through_the_catalog():
    from cardioforger.imaging.mr.susceptibility_roles import interior_value_roles

    catalog = load_anatomy_materials(None, supplement=True)
    roles = interior_value_roles(catalog)
    ppm, _ = resolve_role_ppm(PRIOR, ["bone", "wall", "bowel", "lung"])
    assert ppm[roles[5]] == 0.4 and ppm[roles[7]] == 9.0  # wall fat = fat, bowel gas = air
    assert ppm[roles[11]] == 6.0 and ppm[roles[1]] == pytest.approx(-2.25)


# ---- the spec: any set of toggles, validated ---------------------------------------------------


def test_empty_spec_gives_the_default_protocol_and_every_toggle_is_listed_off():
    spec = realism.normalize_spec({})
    assert spec == {
        "base": "default",
        "chest_interior": False,
        "lung_chi": "protocol",
        "b0_map": False,
        "phase_fold": False,
        "rf_interference": False,
        "rhythm": False,
        "zero_fill": False,
        "fat_spectrum": False,
    }
    default = json.loads((CONFIGS / "mr_cine_default.json").read_text())
    assert realism.protocol_values(spec) == default


def test_abdominal_realism_adds_only_the_measured_bowel_family():
    standard = realism.resolve("realism")
    abdomen = realism.resolve("abdominal-realism")
    assert set(standard["chest_interior"]["families"]) == {"bone", "wall", "lung"}
    assert set(abdomen["chest_interior"]["families"]) == {"bone", "wall", "lung", "bowel"}
    assert {k: v for k, v in standard.items() if k != "chest_interior"} == {
        k: v for k, v in abdomen.items() if k != "chest_interior"
    }
    assert realism.protocol_values(standard) == realism.protocol_values(abdomen)


def test_spec_refuses_unknown_toggles_parameters_and_useless_combinations():
    with pytest.raises(ValueError, match="unknown realism toggles"):
        realism.normalize_spec({"zebra": True})
    with pytest.raises(ValueError):
        realism.normalize_spec({"base": "other"})
    with pytest.raises(ValueError):
        realism.normalize_spec({"phase_fold": {"extent": 0.06}})
    with pytest.raises(ValueError):
        realism.normalize_spec({"b0_map": {"shim": 2}})
    with pytest.raises(ValueError):
        realism.normalize_spec({"b0_map": {"shim_order": 3}})
    with pytest.raises(ValueError, match="lung family"):
        realism.normalize_spec({"lung_chi": "density", "chest_interior": ["bone"]})
    with pytest.raises(ValueError, match="lung family"):
        realism.normalize_spec({"lung_chi": "density"})
    with pytest.raises(ValueError):
        realism.normalize_spec({"chest_interior": ["marrow"]})


@pytest.mark.parametrize("base", ["default", "clinical"])
def test_every_artifact_block_works_under_both_timings(base):
    blocks = {
        "phase_fold": {"extent_m": 0.06, "sides": [-1, 1]},
        "rf_interference": {
            "frequency_hz": 76250.0,
            "amplitude_sigma": 1.0,
            "phase_jitter_rad": 3.0,
        },
        "rhythm": {"rr_sd_fraction": 0.05, "ectopic_beats": [4]},
        "fat_spectrum": {"config": "mr_fat_spectrum_triglyceride.json"},
    }
    for count in range(len(blocks) + 1):
        for names in itertools.combinations(blocks, count):
            spec = realism.normalize_spec({"base": base, **{n: blocks[n] for n in names}})
            values = realism.protocol_values(spec)
            values.pop("pulmonary")
            protocol = MRProtocol.from_dict(values)
            assert MRProtocol.from_dict(protocol.to_dict()) == protocol
            assert (protocol.tr_ms == 2.8) == (base == "clinical")
            for name in blocks:
                assert (getattr(protocol, name) is not None) == (name in names)


def test_presets_are_valid_and_the_default_preset_is_the_empty_set():
    presets = realism.load_presets()["presets"]
    assert realism.resolve("default") == realism.normalize_spec({})
    for name in presets:
        spec = realism.resolve(name)
        values = realism.protocol_values(spec, "/map.npz")
        values.pop("pulmonary")
        MRProtocol.from_dict(values)
    assert realism.resolve("realism")["rf_interference"] is False
    assert realism.resolve("realism")["b0_map"]["shim_order"] == 2
    assert realism.resolve("difficult")["rf_interference"]["amplitude_sigma"] == 1.0
    assert realism.resolve("realism", {"rhythm": False})["rhythm"] is False  # override key by key
    with pytest.raises(ValueError):
        realism.resolve("nonexistent")


def test_a_map_replaces_the_analytic_detuning_and_the_per_role_dipole():
    values = realism.protocol_values(realism.normalize_spec({"b0_map": {}}), "/maps/x.npz")
    assert "susceptibility" not in values
    assert values["off_resonance"] == {
        "offset_hz": 0.0,
        "linear_hz_per_m": [0.0, 0.0, 0.0],
        "quadratic_hz_per_m2": [0.0, 0.0, 0.0],
        "map_path": "/maps/x.npz",
    }


def test_scene_toggles_are_written_into_the_anatomy_layer_only(tmp_path):
    scene = {
        "schema": 1,
        "layers": [
            {
                "layer": "anatomy",
                "spec": {
                    "schema": 1,
                    "model": "@prepared",
                    "position": "ct_mr",
                    "materials": "m.json",
                },
            },
            {"layer": "texture", "spec": "t.json"},
        ],
    }
    (tmp_path / "scene.json").write_text(json.dumps(scene))
    off = realism.scene_values(tmp_path / "scene.json", realism.normalize_spec({}))
    assert "chest_interior" not in off["layers"][0]["spec"]
    assert off["layers"][1]["spec"] == str(tmp_path / "t.json")
    spec = realism.normalize_spec(
        {
            "chest_interior": {"families": ["bone", "lung"], "directory": "/ov"},
            "lung_chi": "density",
        }
    )
    anatomy = realism.scene_values(tmp_path / "scene.json", spec)["layers"][0]["spec"]
    assert anatomy["chest_interior"] == "/ov"
    assert anatomy["chest_interior_families"] == ["bone", "lung"]
    assert anatomy["chest_interior_lung_chi"] == "density"
    assert anatomy["materials"] == str(tmp_path / "m.json")


# ---- B0 map and scene: built from the same overlay, refused when they differ --------------------


class _Model:
    """Phantom prepared model: 2 mm class grid, native metres = chest millimetres / 1000."""

    shape = (24, 20, 20)

    def __init__(self):
        self.document = {
            "identity": "phantom-1",
            "grid": {
                "spacing_mm": 2.0,
                "origin_mm": [-24.0, -20.0, -20.0],
                "shape": list(self.shape),
            },
            "landmarks": {"heart centre": [0.0, 0.0, 0.0]},
            "classes": {
                "10": {"name": "Rib", "category": "bone"},
                "20": {"name": "Muscle (other)", "category": "muscle"},
                "30": {"name": "Lung", "category": "lung"},
                "1030": {"name": "LV", "category": "myocardium"},
            },
        }
        volume = np.zeros(self.shape, np.uint16)
        volume[2:10, 2:18, 2:18] = 20
        volume[3:7, 3:9, 4:16] = 10  # bone inside the wall
        volume[12:22, 2:18, 2:18] = 30
        volume[10:12, 8:12, 8:12] = 1030
        self._volume = volume

    def volume(self, position):
        return self._volume

    def native_to_volume(self, points_m, position):
        return np.asarray(points_m) * 1000.0

    def volume_to_native(self, points_mm, position):
        return np.asarray(points_mm) / 1000.0

    def patient_direction_to_native(self, direction, position):
        return np.asarray(direction, float)


def _overlay_directory(tmp_path, model, stray_value=False, bone=True, lung=True):
    overlay = np.zeros(model.shape, np.uint8)
    volume = model.volume("ct_mr")
    if bone:
        overlay[volume == 10] = 1  # cortex over all rib voxels
        overlay[4:6, 4:7, 6:14] = 3
    if lung:
        overlay[volume == 30] = 11
    if stray_value:
        overlay[volume == 20] = 1  # a bone value over wall-class voxels: ignored by family
    directory = tmp_path / ("ov-" + str(int(bone)) + str(int(lung)) + str(int(stray_value)))
    directory.mkdir()
    np.save(directory / "overlay.npy", overlay)
    manifest = {
        "format": "chest-interior-v1",
        "grid": model.document["grid"],
        "crop_lo": [0, 0, 0],
        "crop_shape": list(model.shape),
        "overlay_sha256": hashlib.sha256((directory / "overlay.npy").read_bytes()).hexdigest(),
        "chest_field_decoded_sha256": "0" * 64,
        "rules": {},
        "overlay_codes": {},
    }
    (directory / "manifest.json").write_text(json.dumps(manifest))
    return directory, manifest["overlay_sha256"]


def _build(tmp_path, model, name, interior=None, **options):
    record = b0_map.build_b0_map(
        model,
        "ct_mr",
        tmp_path / f"{name}.npz",
        half_size_m=0.02,
        shim_order=1,
        interior=interior,
        **options,
    )
    return np.load(tmp_path / f"{name}.npz")["field_hz"], record


def _layer(model, sha, families, lung="protocol", position="ct_mr"):
    return SimpleNamespace(
        model=model,
        position=SimpleNamespace(value=position),
        chest_interior=object() if sha else None,
        chest_interior_record=None
        if not sha
        else {"overlay_sha256": sha, "families_resolved": list(families), "lung_chi": lung},
        anatomy_identity="x",
    )


def test_prepared_gas_supplies_b0_without_double_applying_a_legacy_overlay(tmp_path):
    model = _Model()
    model.document["classes"]["80"] = {"name": "Stomach", "category": "organ"}
    model._volume[2:8, 10:14, 4:14] = 80
    directory, _ = _overlay_directory(tmp_path, model, bone=False, lung=False)
    values = np.zeros(model.shape, dtype=np.uint8)
    values[model._volume == 80] = 7
    np.save(directory / "overlay.npy", values)
    file = directory / "manifest.json"
    manifest = json.loads(file.read_text())
    sha = hashlib.sha256((directory / "overlay.npy").read_bytes()).hexdigest()
    file.write_text(json.dumps({**manifest, "overlay_sha256": sha}))
    plain, old_record = _build(tmp_path, model, "plain")
    spec = {"directory": str(directory), "families": ["bowel"]}
    legacy, _ = _build(tmp_path, model, "legacy-gas", interior=spec)
    model.document["source_organ_interior"] = {**spec, "overlay_sha256": sha}
    prepared, organ_record = _build(tmp_path, model, "prepared-gas")
    combined, combined_record = _build(tmp_path, model, "both", interior=spec)

    assert not np.array_equal(prepared, plain)
    np.testing.assert_array_equal(prepared, legacy)
    np.testing.assert_array_equal(combined, legacy)
    state = b0_map.scene_state_of_layer(_layer(model, None, []))
    assert organ_record["scene_state"] == state
    assert combined_record["scene_state"] == b0_map.scene_state_of_layer(
        _layer(model, sha, ["bowel"])
    )
    with pytest.raises(b0_map.MapSceneMismatch, match="prepared organ interior"):
        b0_map.check_map_against_scene(old_record, state)


def test_map_for_the_interior_matches_the_scene_state_and_follows_the_family_rule(tmp_path):
    model = _Model()
    plain, plain_record = _build(tmp_path, model, "plain")
    assert plain_record["scene_state"]["chest_interior"] is None
    # lung family with the protocol rule: levels carry the lung value, so the field is unchanged
    directory, sha = _overlay_directory(tmp_path, model, bone=False)
    lung, record = _build(tmp_path, model, "lung", {"directory": directory, "families": ["lung"]})
    assert np.array_equal(lung, plain)
    assert record["scene_state"]["chest_interior"] == {
        "overlay_sha256": sha,
        "families": ["lung"],
        "lung_chi": "protocol",
    }
    assert record["overlay"]["roles_added_to_protocol_table"]["lung_density_1"].startswith(
        "inherits"
    )
    # the declared alternative changes it
    dense, _ = _build(
        tmp_path,
        model,
        "dense",
        {"directory": directory, "families": ["lung"], "lung_chi": "density"},
    )
    assert not np.allclose(dense, plain)
    # bone family: cortex and marrow change the field
    bdir, _ = _overlay_directory(tmp_path, model, lung=False)
    bone, _ = _build(tmp_path, model, "bone", {"directory": bdir, "families": ["bone"]})
    assert not np.allclose(bone, plain)
    # a bone value over voxels of another family is ignored, as the scene does
    sdir, _ = _overlay_directory(tmp_path, model, stray_value=True, bone=False, lung=False)
    stray, _ = _build(tmp_path, model, "stray", {"directory": sdir, "families": ["bone"]})
    assert np.array_equal(stray, plain)
    # the scene layer states the same thing
    assert b0_map.scene_state_of_layer(_layer(model, sha, ["lung"])) == record["scene_state"]


def test_a_map_is_refused_by_name_when_scene_and_map_differ(tmp_path):
    model = _Model()
    directory, sha = _overlay_directory(tmp_path, model)
    _, record = _build(tmp_path, model, "m", {"directory": directory, "families": ["bone", "lung"]})
    good = b0_map.scene_state_of_layer(_layer(model, sha, ["bone", "lung"]))
    b0_map.check_map_against_scene(record, good, "m.npz")
    for layer, word in (
        (_layer(model, sha, ["bone"]), "families"),
        (_layer(model, sha, ["bone", "lung"], lung="density"), "lung_chi"),
        (_layer(model, "f" * 64, ["bone", "lung"]), "overlay_sha256"),
        (_layer(model, None, []), "overlay"),
    ):
        with pytest.raises(b0_map.MapSceneMismatch, match=word):
            b0_map.check_map_against_scene(record, b0_map.scene_state_of_layer(layer), "m.npz")
    other = _Model()
    other.document["identity"] = "phantom-2"
    with pytest.raises(b0_map.MapSceneMismatch, match="model_identity"):
        b0_map.check_map_against_scene(
            record, b0_map.scene_state_of_layer(_layer(other, sha, ["bone", "lung"]))
        )
    # a map built without an overlay is refused by a scene that has one, and accepted without
    _, plain = _build(tmp_path, model, "p")
    b0_map.check_map_against_scene(plain, b0_map.scene_state_of_layer(_layer(model, None, [])))
    with pytest.raises(b0_map.MapSceneMismatch, match="overlay"):
        b0_map.check_map_against_scene(
            plain, b0_map.scene_state_of_layer(_layer(model, sha, ["bone"]))
        )
    # an older map (no scene state) with a generic overlay is never mixed
    legacy = {k: v for k, v in record.items() if k != "scene_state"}
    with pytest.raises(b0_map.MapSceneMismatch, match="generic overlay"):
        b0_map.check_map_against_scene(legacy, good)


def test_render_refuses_a_map_with_per_role_susceptibility_and_a_mismatching_overlay(tmp_path):
    model = _Model()
    directory, sha = _overlay_directory(tmp_path, model)
    _build(tmp_path, model, "m", {"directory": directory, "families": ["bone", "lung"]})

    def job(susceptibility, layer):
        return SimpleNamespace(
            protocol=SimpleNamespace(
                off_resonance=MROffResonance(map_path=str(tmp_path / "m.npz")),
                susceptibility=susceptibility,
            ),
            prepared=SimpleNamespace(scene=SimpleNamespace(layers=[layer])),
        )

    layer = _layer(model, sha, ["bone", "lung"])
    assert b0_map.validate_declared_map(job(None, layer))["kind"] == "b0-susceptibility-map"
    assert b0_map.validate_declared_map(job(MRSusceptibility({"lung": 0.0}), layer))
    with pytest.raises(b0_map.MapSceneMismatch, match="counted twice"):
        b0_map.validate_declared_map(job(MRSusceptibility(PRIOR), layer))
    with pytest.raises(b0_map.MapSceneMismatch, match="families"):
        b0_map.validate_declared_map(job(None, _layer(model, sha, ["bone"])))
    # a hand-made map without a build record is not checked
    np.savez(
        tmp_path / "hand.npz", field_hz=np.zeros((2, 2, 2)), origin_m=np.zeros(3), spacing_m=0.01
    )
    hand = job(MRSusceptibility(PRIOR), layer)
    hand.protocol.off_resonance = MROffResonance(map_path=str(tmp_path / "hand.npz"))
    assert b0_map.validate_declared_map(hand) is None


def test_the_per_role_path_gives_the_overlay_roles_their_value_not_zero():
    from cardioforger.imaging.mr.susceptibility_roles import effective_role_ppm

    def job(families, lung="protocol", susceptibility=PRIOR_SUSCEPTIBILITY):
        layers = []
        if families:
            layers = [
                SimpleNamespace(
                    chest_interior=object(),
                    chest_interior_record={"families_resolved": families, "lung_chi": lung},
                )
            ]
        return SimpleNamespace(
            protocol=SimpleNamespace(susceptibility=susceptibility),
            prepared=SimpleNamespace(scene=SimpleNamespace(layers=layers)),
        )

    assert effective_role_ppm(job(None)) == PRIOR  # overlay off: exactly the protocol table
    on = effective_role_ppm(job(["bone", "lung"]))
    assert on["lung_density_4"] == 6.0 and on["bone_cortex"] == pytest.approx(-2.25)
    assert effective_role_ppm(job(["lung"], "density"))["lung_density_0"] == pytest.approx(8.704)
    assert effective_role_ppm(job(["lung"], susceptibility=None)) == {}


# ---- receive chain: fold -> zipper -> noise, rhythm independent of both -------------------------


def _options():
    bank, protocol, geometry, coords, _ = fixture()
    return (
        bank,
        protocol,
        dict(
            geometry=geometry,
            slab_coordinates=coords,
            axes_world=torch.eye(3, dtype=torch.float64),
            checkpoint_history=False,
            sigma=0.01,
        ),
    )


def test_fold_and_zipper_are_additive_in_the_receive_chain_in_every_combination():
    bank, protocol, options = _options()
    options["schedule"] = single_pulse_schedule()
    rng = np.random.default_rng(2)
    static = torch.as_tensor(
        rng.normal(size=(1, 8, 8)) + 1j * rng.normal(size=(1, 8, 8)), dtype=torch.complex128
    )
    zipper = MRRFInterference(1000.0, 20.0, seed=4)

    def kspace(fold, tone):
        protocol.rf_interference = zipper if tone else None
        extra = {"static_kspace": static} if fold else {}
        return acquire_cine_history(bank, protocol, **options, **extra).acquisition.kspace

    plain, fold, tone, both = kspace(0, 0), kspace(1, 0), kspace(0, 1), kspace(1, 1)
    assert torch.allclose(both - plain, (fold - plain) + (tone - plain), atol=1e-12)
    assert (fold - plain).abs().max() > 0 and (tone - plain).abs().max() > 0


def test_rhythm_composes_with_fold_and_zipper_under_both_timings():
    from cardioforger.imaging.mr.cine_schedule import build_segmented_cine_schedule

    for timing in ("default", "clinical"):
        values = _protocol_dict(timing)
        tr_s, te_s = values["tr_ms"] * 1e-3, values["te_ms"] * 1e-3
        kw = dict(
            matrix_phase=160,
            phases=20,
            lines_per_segment=values["cine_history"]["lines_per_segment"],
            tr_s=tr_s,
            te_s=te_s,
            cycle_duration_s=0.798,
            startup_cycles=2,
            source_start_s=0.004,
        )
        periodic = build_segmented_cine_schedule(**kw)
        regular = build_rhythm_schedule(MRRhythm(), **kw)
        np.testing.assert_allclose(regular.rf_time_s, periodic.rf_time_s, atol=1e-9)
        irregular = build_rhythm_schedule(
            MRRhythm(rr_sd_fraction=0.08, ectopic_beats=(5,), seed=3), **kw
        )

        # every k-space line of every phase is still read once: the fold and the tone (which add to
        # acquired rows by their phase-encode index) are independent of when the beats fall
        def key(s):
            use = s.acquired
            return sorted(
                zip(s.cine_phase_index[use].tolist(), s.ky_index[use].tolist(), strict=True)
            )

        assert key(irregular) == key(periodic)
        assert len(set(key(irregular))) == 160 * 20
        assert MRPhaseFold().sides == (-1, 1)


# ---- the strips use the scene's materials and the same field map as the image -------------------


def test_strips_read_roles_through_the_scene_assignment_and_the_declared_field_map():
    from cardioforger.imaging.mr import phase_fold
    from cardioforger.imaging.volume import VoxelGrid

    grid = VoxelGrid(
        origin_m=(-0.02, -0.02, -0.002),
        spacing_m=0.002,
        shape=(20, 20, 2),
        rotation=((1, 0, 0), (0, 1, 0), (0, 0, 1)),
    )
    ids = {"scene:chest_interior:marrow_fatty": 7, "other": 8}
    roles = {"marrow_fatty": 0, "soft": 1}

    class Cache:
        def get(self, frame, parts, strip_grid, scene, *, coverage_required=None):
            part = torch.full(strip_grid.shape, 7, dtype=torch.int32)
            part[:, : strip_grid.shape[1] // 2] = 8
            return SimpleNamespace(part_id=part)

    material = torch.tensor(
        [[0.9, 300.0, 60.0, 0.0, 0.0], [0.4, 1000.0, 50.0, 0.0, 0.0]], dtype=torch.float64
    )
    assignment = SimpleNamespace(
        parts={
            "scene:chest_interior:marrow_fatty": SimpleNamespace(role="marrow_fatty"),
            "other": SimpleNamespace(role="soft"),
        }
    )
    job = SimpleNamespace(
        protocol=None,
        frames=[SimpleNamespace(time_s=0.0)],
        used=[0],
        id_count=16,
        ids=ids,
        grid=grid,
        parts=None,
        raster_scene=None,
        raster_texture=None,
        renderer=SimpleNamespace(background_role="soft"),
        prepared=SimpleNamespace(materials=SimpleNamespace(assignment=assignment), cache=Cache()),
    )
    protocol = SimpleNamespace(
        cine_history=SimpleNamespace(transport_margin_m=0.004),
        tr_ms=2.8,
        te_ms=1.4,
        excitation=None,
    )
    adapter = SimpleNamespace(
        job=job,
        protocol=protocol,
        device=torch.device("cpu"),
        role_indices=roles,
        role_count=2,
        effects={"prescribed"},
    )

    def run(field_scale, materials=material):
        controls = {
            "centre_m": torch.zeros(3, dtype=torch.float64),
            "axes": torch.eye(3, dtype=torch.float64),
            "fov_m": (0.04, 0.04),
            "offres_offset_hz": torch.tensor(0.0),
            "offres_linear_hz_per_m": torch.zeros(3),
            "offres_quadratic_hz_per_m2": torch.zeros(3),
            "field_map_hz": torch.full((2, 2, 2), field_scale, dtype=torch.float64),
            "map_origin_m": torch.zeros(3),
            "map_spacing_m": 1.0,
            "flip_deg": 60.0,
            "thickness_m": 0.008,
            "field_t": 1.5,
        }
        xs = torch.linspace(-0.01, 0.01, 4, dtype=torch.float64)
        ys = torch.linspace(-0.02, -0.004, 4, dtype=torch.float64)  # + FOV: 0.02 .. 0.036 m
        yy, xx = torch.meshgrid(ys, xs, indexing="ij")
        pixels = torch.stack((xx, yy, torch.zeros_like(xx)), -1)
        points = pixels[None]
        return phase_fold.fold_kspace(
            adapter,
            controls,
            materials=materials,
            points=points,
            pixels=pixels,
            sensitivities_at=lambda p: None,
            spec=MRPhaseFold(0.02, (1,)),
        )

    kspace_a, record = run(0.0)
    kspace_b, _ = run(60.0)
    assert record["strips"][0]["tissue_voxels"] > 0
    assert not torch.allclose(kspace_a, kspace_b)  # the same field map the image uses is read
    # the overlay role of the part decides the strip signal: change that role's PD only
    changed = material.clone()
    changed[0, 0] = 0.45
    kspace_c, _ = run(0.0, changed)
    assert not torch.allclose(kspace_a, kspace_c)
    changed = material.clone()
    changed[1, 0] = 0.2  # ... and the other role alone moves it too
    assert not torch.allclose(kspace_a, run(0.0, changed)[0])


def test_zero_fill_toggle_is_a_reconstruction_factor_only():
    spec = realism.normalize_spec({"zero_fill": 2})
    values = realism.protocol_values(spec)
    default = json.loads((CONFIGS / "mr_cine_default.json").read_text())
    assert values["cine_history"] == {**default["cine_history"], "zero_fill_factor": 2}
    assert {k: v for k, v in values.items() if k not in ("cine_history", "provenance")} == {
        k: v for k, v in default.items() if k not in ("cine_history", "provenance")
    }
    for bad in (1, 5, True, 2.5):
        with pytest.raises(ValueError):
            realism.normalize_spec({"zero_fill": bad})


def test_an_overlay_for_another_chest_field_or_grid_is_refused_by_name(tmp_path):
    from cardioforger.anatomy.chest_interior import ChestInterior

    model = _Model()
    directory, _ = _overlay_directory(tmp_path, model)
    interior = ChestInterior.load(directory)
    grid = model.document["grid"]
    interior.require_matches("0" * 64, grid)  # the phantom manifest pins field 000...
    with pytest.raises(ValueError, match="chest field"):
        interior.require_matches("1" * 64, grid)
    with pytest.raises(ValueError, match="another grid"):
        interior.require_matches("0" * 64, {**grid, "spacing_mm": 1.0})


def test_fat_spectrum_is_experimental_off_in_the_presets_and_composes_with_map_fold_and_timing():
    presets = realism.load_presets()["presets"]
    for name in ("default", "realism", "difficult"):
        assert realism.resolve(name)["fat_spectrum"] is False
    assert all(
        bool(realism.resolve(name)["fat_spectrum"]) == ("fat-spectrum" in name) for name in presets
    )
    spec = realism.resolve(
        "realism",
        {
            "fat_spectrum": {
                "config": "mr_fat_spectrum_sixpeak_unverified.json",
                "water_fraction": 0.1,
            }
        },
    )
    for base in ("default", "clinical"):
        values = realism.protocol_values({**spec, "base": base}, "/maps/x.npz")
        values.pop("pulmonary")
        protocol = MRProtocol.from_dict(values)
        assert protocol.fat_spectrum.water_fraction == 0.1
        assert protocol.off_resonance.map_path == "/maps/x.npz" and protocol.phase_fold is not None
        assert MRProtocol.from_dict(protocol.to_dict()) == protocol
    with pytest.raises(ValueError):
        realism.normalize_spec({"fat_spectrum": {"water_fraction": 0.1}})  # config is required
    # the spectrum is refused without the chemical shift effect, in every composition
    values = realism.protocol_values(spec, "/maps/x.npz")
    values.pop("pulmonary")
    values["chemical_shift"] = {"enabled": False}
    with pytest.raises(ValueError, match="chemical_shift"):
        MRProtocol.from_dict(values)


def test_realism_map_cache_publishes_one_complete_pair_to_concurrent_callers(tmp_path, monkeypatch):
    from concurrent.futures import ThreadPoolExecutor
    from threading import Barrier

    from cardioforger.anatomy.model import AnatomicalModel
    from cardioforger.imaging.mr import b0_map

    model = type("Model", (), {"document": {"identity": "case-and-scene"}})()
    monkeypatch.setattr(AnatomicalModel, "load", lambda _p: model)
    seen = []

    def build(_model, _position, output, **_options):
        seen.append(output)
        assert not (tmp_path / output.name).exists()
        output.write_bytes(b"map")
        record = {"map": {"file": output.name, "sha256": "test"}}
        output.with_suffix(".record.json").write_text(json.dumps(record))
        return record

    monkeypatch.setattr(b0_map, "build_b0_map", build)
    spec = realism.resolve("only-b0-map")
    barrier = Barrier(2)

    def acquire():
        barrier.wait()
        return realism.ensure_b0_map("model.json", spec, tmp_path)

    with ThreadPoolExecutor(2) as pool:
        arms = [pool.submit(acquire) for _ in range(2)]
        first, second = (arm.result(timeout=10) for arm in arms)
    assert len(seen) == 1
    assert first[:2] == second[:2]
    assert first[0].read_bytes() == b"map"
    assert sorted(path.suffix for path in tmp_path.iterdir()) == [".json", ".lock", ".npz"]


def test_realism_uses_scene_overlay_and_respects_explicit_overlay_override(tmp_path, monkeypatch):
    scene = {
        "layers": [
            {
                "layer": "anatomy",
                "spec": {
                    "model": "/fitted/model.json",
                    "position": "ct_mr",
                    "chest_interior": "measured",
                },
            }
        ],
    }
    path = tmp_path / "scene.json"
    path.write_text(json.dumps(scene))
    monkeypatch.setattr(realism, "default_overlay_directory", lambda: "/registry-overlay")
    actual = realism.scene_values(path, realism.resolve("realism"))
    assert actual["layers"][0]["spec"]["chest_interior"] == str(tmp_path / "measured")
    explicit = realism.resolve(
        "realism", {"chest_interior": {"families": ["lung"], "directory": "/user-overlay"}}
    )
    actual = realism.scene_values(path, explicit)
    assert actual["layers"][0]["spec"]["chest_interior"] == "/user-overlay"
    assert actual["layers"][0]["spec"]["chest_interior_families"] == ["lung"]


def _chest_set(tmp_path, name, field_sha):
    """A chest asset with its field pin, the model that pins it, an overlay built for the field."""
    asset = tmp_path / name / "asset"
    asset.mkdir(parents=True)
    manifest = asset / "manifest.json"
    manifest.write_text(json.dumps({"chest_field": {"decoded_sha256": field_sha}}))
    model = tmp_path / name / "model.json"
    pin = {
        "directory": str(asset),
        "manifest_sha256": hashlib.sha256(manifest.read_bytes()).hexdigest(),
    }
    model.write_text(json.dumps({"chest_asset": pin}))
    overlay = tmp_path / name / "interior"
    overlay.mkdir()
    (overlay / "manifest.json").write_text(json.dumps({"chest_field_decoded_sha256": field_sha}))
    return model, overlay


def _scene_for(tmp_path, model):
    path = tmp_path / f"scene-{model.parent.name}.json"
    path.write_text(
        json.dumps(
            {"layers": [{"layer": "anatomy", "spec": {"model": str(model), "position": "ct_mr"}}]}
        )
    )
    return path


def test_the_default_overlay_follows_the_chest_field_of_the_model(tmp_path, monkeypatch):
    old_model, old_overlay = _chest_set(tmp_path, "old", "a" * 64)
    new_model, new_overlay = _chest_set(tmp_path, "new", "b" * 64)
    presets = {
        **realism.load_presets(),
        "known_overlay_directories": [str(old_overlay), str(new_overlay)],
        "overlay_directory": str(new_overlay),
    }
    monkeypatch.setattr(realism, "load_presets", lambda: presets)
    spec = realism.resolve("realism")
    for model, overlay in ((old_model, old_overlay), (new_model, new_overlay)):
        anatomy = realism.scene_values(_scene_for(tmp_path, model), spec)["layers"][0]["spec"]
        assert anatomy["chest_interior"] == str(overlay)
    # a model that names no chest asset has no field to follow: the registry default
    plain = tmp_path / "v1-model.json"
    plain.write_text(json.dumps({"grid": {}}))
    anatomy = realism.scene_values(_scene_for(tmp_path, plain), spec)["layers"][0]["spec"]
    assert anatomy["chest_interior"] == str(new_overlay)


def test_a_model_whose_chest_field_no_known_overlay_matches_is_refused_by_name(
    tmp_path, monkeypatch
):
    old_model, old_overlay = _chest_set(tmp_path, "old", "a" * 64)
    _, other_overlay = _chest_set(tmp_path, "other", "c" * 64)
    stray_model, _ = _chest_set(tmp_path, "stray", "d" * 64)
    presets = {
        **realism.load_presets(),
        "known_overlay_directories": [
            str(old_overlay),
            str(other_overlay),
            str(tmp_path / "absent"),
        ],
    }
    monkeypatch.setattr(realism, "load_presets", lambda: presets)
    spec = realism.resolve("realism")
    with pytest.raises(ValueError, match="0 known chest interior overlays") as refused:
        realism.scene_values(_scene_for(tmp_path, stray_model), spec)
    text = str(refused.value)
    assert (
        "d" * 12 in text
        and str(old_overlay) in text
        and str(other_overlay) in text
        and "field missing" in text
    )
    # two known overlays for one field are as ambiguous as none
    twin_model, twin_overlay = _chest_set(tmp_path, "twin", "a" * 64)
    presets["known_overlay_directories"] = [str(old_overlay), str(twin_overlay)]
    with pytest.raises(ValueError, match="2 known chest interior overlays"):
        realism.scene_values(_scene_for(tmp_path, twin_model), spec)
    # a tampered asset manifest is refused, not followed
    (tmp_path / "old" / "asset" / "manifest.json").write_text("{}")
    assert realism.model_field_sha(tmp_path / "missing.json") is None
    with pytest.raises(ValueError, match="differs from the chest asset the model pins"):
        realism.model_field_sha(old_model)


def test_an_explicit_overlay_directory_is_not_followed_to_the_model(tmp_path, monkeypatch):
    model, overlay = _chest_set(tmp_path, "old", "a" * 64)
    presets = {**realism.load_presets(), "known_overlay_directories": [str(overlay)]}
    monkeypatch.setattr(realism, "load_presets", lambda: presets)
    explicit = realism.resolve(
        "realism", {"chest_interior": {"families": ["lung"], "directory": "/user-overlay"}}
    )
    anatomy = realism.scene_values(_scene_for(tmp_path, model), explicit)["layers"][0]["spec"]
    assert anatomy["chest_interior"] == "/user-overlay"  # no lookup, so no refusal either way


def test_composer_uses_simulation_case_and_keeps_non_mr_jobs(tmp_path, monkeypatch):
    from cardioforger.anatomy import model
    from cardioforger.imaging.materials import default_config_path

    simulation = tmp_path / "simulation"
    simulation.mkdir()
    case = tmp_path / "data/prepared/mechanics"
    (simulation / "fidelity-run.json").write_text(
        json.dumps(
            {
                "status": "complete",
                "data": str(tmp_path / "data"),
                "stages": [
                    {"kind": "heart", "plan": {"commands": [{"output": str(tmp_path / "beat")}]}}
                ],
            }
        )
    )
    pinned = tmp_path / "prepared/model.json"

    def by_case(explicit, *, case_path):
        assert explicit is None
        assert case_path == case
        return pinned

    monkeypatch.setattr(model, "prepared_model_path", by_case)
    monkeypatch.setattr(
        model.AnatomicalModel,
        "load",
        lambda path: type("Prepared", (), {"path": path, "document": {}})(),
    )
    request = tmp_path / "study.json"
    request.write_text(
        json.dumps(
            {
                "schema": 1,
                "name": "mixed",
                "roles": "roles.json",
                "source": {"simulation_run": "simulation"},
                "scenes": {"body": {"config": "scene_full_default.json"}},
                "jobs": [
                    {
                        "modality": "ct",
                        "id": "ct",
                        "scene": "body",
                        "acquisition": "explicit-ct.json",
                    },
                    {"modality": "mr", "id": "mr", "scene": "body", "materials": "pinned-mr.json"},
                ],
                "output": {"directory": "out"},
            }
        )
    )
    output = realism.compose_request(request, tmp_path / "composition", realism.resolve("default"))
    result = json.loads(Path(output["request"]).read_text())
    ct, mr = result["jobs"]
    assert ct == {
        "modality": "ct",
        "id": "ct",
        "scene": "body",
        "acquisition": str(tmp_path / "explicit-ct.json"),
    }
    assert result["scenes"]["body"] == str(default_config_path("scene_full_default.json"))
    assert mr["materials"] == str(tmp_path / "pinned-mr.json")
    assert mr["scene"] != ct["scene"]
    assert json.loads(Path(output["protocol"]).read_text())["tr_ms"] == 1.6


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_fold_support_covers_every_sampled_voxel_without_needing_raster_padding(device):
    from cardioforger.imaging.mr.phase_fold import trilinear_support
    from cardioforger.imaging.mr.tensor_acquisition import sample_slab

    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA is unavailable")
    shape = (11, 9, 7)
    coords = torch.tensor(
        [
            [[[-0.54, 0.0, 0.23], [0.45, -0.11, 0.77], [0.0, 0.0, 0.0]]],
            [[[0.49, -0.21, 1.02], [0.13, -0.35, -1.05], [1.80, 1.75, 1.80]]],
        ],
        dtype=torch.float32,
        device=device,
    )
    required = trilinear_support(coords, shape)
    assert 0 < int(required.sum()) < required.numel()
    volume = torch.arange(required.numel(), device=device, dtype=torch.float32).reshape(shape)
    torch.testing.assert_close(
        sample_slab(volume, coords),
        sample_slab(torch.where(required, volume, -5000.0), coords),
        rtol=0.0,
        atol=0.0,
    )


def test_scene_fitted_coverage_is_required_for_contributing_strip_voxels():
    from cardioforger.imaging.scene.anatomy import AnatomyLayer
    from cardioforger.imaging.scene.layer import Scene
    from cardioforger.imaging.volume import VoxelGrid

    class MinimalAnatomy(AnatomyLayer):
        identity = "bounded-strip-coverage-test"

        def __init__(self):
            pass

        def _grid_state(self, grid, frame):
            return {"owner": torch.tensor([2, -1, 2])}

        def _part_ids(self):
            return torch.tensor([2])

        @property
        def part_names(self):
            return ("known",)

    scene = Scene((MinimalAnatomy(),))
    grid = VoxelGrid((0, 0, 0), 1, (1, 1, 3))
    bare = torch.zeros(grid.shape, dtype=torch.int32)
    # No invalid category is written, and the untouched voxel cannot contribute.
    painted, counts = scene.paint(
        bare, grid, None, coverage_required=torch.tensor([[[True, False, True]]])
    )
    assert torch.equal(painted, torch.tensor([[[2, 0, 2]]], dtype=torch.int32))
    assert counts == {"known": 2}
    with pytest.raises(ValueError, match="leaves prepared anatomy"):
        scene.paint(bare, grid, None)
    with pytest.raises(ValueError, match="leaves prepared anatomy"):
        scene.paint(bare, grid, None, coverage_required=torch.ones_like(bare, dtype=torch.bool))
