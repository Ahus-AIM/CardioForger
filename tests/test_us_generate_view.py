import argparse
import json
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest
from test_imaging_us import small_protocol

from cardioforger.anatomy.model import _digest
from cardioforger.imaging.materials import default_config_path
from cardioforger.imaging.scene.subvalvular import (
    SubvalvularSpec,
    TricuspidSubvalvularSpec,
)
from cardioforger.imaging.us import generate_view as gv
from cardioforger.imaging.us.fast import frame_window, validate_protocol
from cardioforger.imaging.us.protocol import USProtocol, load_protocol


def arguments(*values):
    parser = argparse.ArgumentParser()
    gv.add_arguments(parser)
    return parser.parse_args(values)


def test_strain_rejects_volume_before_loading_or_rendering(tmp_path):
    with pytest.raises(ValueError, match="--strain requires a 2D"):
        gv.plan(arguments("--output", str(tmp_path / "out"), "--strain", "--dimension", "3d"))
    assert not (tmp_path / "out").exists()


@pytest.fixture
def planned(monkeypatch, tmp_path):
    model_path = tmp_path / "model.json"
    model_path.write_text("{}")
    replay = tmp_path / "replay"
    replay.mkdir()
    (replay / "metrics.json").write_text("{}")
    model = SimpleNamespace(
        path=model_path,
        identity="pinned-anatomy",
        context=SimpleNamespace(input_path=lambda _: tmp_path / "case/case.npz"),
        document={
            "time_s": 0.204,
            "source_frame": {"source_run": str(tmp_path / "run")},
            "attached_detail_specs": {
                "subvalvular": _digest(SubvalvularSpec().recipe()),
                "tricuspid_subvalvular": _digest(TricuspidSubvalvularSpec().recipe()),
            },
        },
    )
    monkeypatch.setattr(gv.AnatomicalModel, "load", lambda _: model)
    monkeypatch.setattr(gv, "default_model_path", lambda _: model_path)
    monkeypatch.setattr(gv, "find_source_frame", lambda _: tmp_path / "source.npz")
    monkeypatch.setattr(gv, "load_source_frame", lambda *_: {})

    class Sampler:
        def __init__(self, _model, _arrays, **kwargs):
            self.settings = {k: v for k, v in kwargs.items() if k != "face"}
            self.face = kwargs.get("face")

        def sample(self, views, levels, **_kwargs):
            return [
                {
                    "view": view,
                    "id": f"{view}-nominal",
                    "status": "clear_central_ray",
                    "probe": {"origin_m": [0, 0, 0], "axis": [0, 0, 1], "lateral_axis": [1, 0, 0]},
                    "audit": self.settings,
                }
                for view in views
            ]

    monkeypatch.setattr(gv, "PoseSampler", Sampler)
    return tmp_path


def test_default_plan_combines_current_source_pose_realism_and_native_generation(planned):
    output, manifest = gv.plan(arguments("--output", str(planned / "out"), "--view", "A4C", "PLAX"))
    assert manifest["anatomy_identity"] == "pinned-anatomy"
    for view, path in zip(("A4C", "PLAX"), manifest["requests"], strict=True):
        request = json.loads(Path(path).read_text())
        p = load_protocol(request["jobs"][0]["protocol"])
        assert p.image_formation == "native" and p.harmonic == 2
        assert (p.gain_db, p.dynamic_range_db, p.tgc_db_per_cm) == (1, 85, -1.5)
        assert p.realism.thorax_coverage == 0
        # owner-approved pericardial surface level (v13): outer face 0.1, inner steps 0.8
        assert (p.realism.pericardial_outer_layer, p.realism.pericardial_inner_layers) == (0.1, 0.8)
        assert p.elevation_focus_m == 0.12 and p.focus_depth_m == 0.12
        assert (p.lung_clutter_strength, p.lung_clutter_decay_m) == (0.2, 0.01)
        assert p.depth_m == (0.22 if view == "A4C" else 0.16)
        assert p.start_time_s == 0.204
        assert p.frame_interval_s == 1 / 30
        assert p.blood_scatterers_per_mm3 == 1 and p.surfaces.density_per_mm2 == 4
        material = json.loads((output / "materials.json").read_text())["roles"]["myocardium"]
        assert (
            material["attenuation_db_cm_at_1mhz"],
            material["diffuse_rms_relative"],
            material["backscatter_anisotropy_db"],
        ) == (0.5, 0.25, 21.3)
    scene = json.loads((output / "scene.json").read_text())
    assert scene["subvalvular"] == SubvalvularSpec().recipe()
    assert scene["tricuspid_subvalvular"] == TricuspidSubvalvularSpec().recipe()


def test_strain_plan_preserves_the_scanner_contract(planned):
    plain, _ = gv.plan(arguments("--output", str(planned / "plain"), "--view", "PLAX"))
    strain, manifest = gv.plan(
        arguments("--output", str(planned / "strain"), "--view", "PLAX", "--strain")
    )
    assert manifest["strain"] is True
    assert json.loads((plain / "PLAX-nominal/protocol.json").read_text()) == json.loads(
        (strain / "PLAX-nominal/protocol.json").read_text()
    )


def test_signed_tgc_and_gain_are_explicit_per_sequence_controls(planned):
    _, manifest = gv.plan(
        arguments(
            "--output",
            str(planned / "out"),
            "--frames",
            "3",
            "--fps",
            "25",
            "--gain-db",
            "2",
            "--tgc-db-per-cm",
            "-0.4",
        )
    )
    request = json.loads(Path(manifest["requests"][0]).read_text())
    p = load_protocol(request["jobs"][0]["protocol"])
    assert (p.frames, p.gain_db, p.tgc_db_per_cm) == (3, 2, -0.4)
    assert p.frame_interval_s == 0.04
    assert USProtocol.from_dict(p.to_dict()).to_dict() == p.to_dict()


def test_native_is_explicit_and_no_default_protocol_identity_changes(planned):
    old = load_protocol(default_config_path("us_realism_default.json"))
    assert "gain_db" not in old.to_dict()["display"]
    assert "image_formation" not in old.to_dict()["acquisition"]
    _, manifest = gv.plan(arguments("--output", str(planned / "out"), "--method", "native"))
    request = json.loads(Path(manifest["requests"][0]).read_text())
    assert load_protocol(request["jobs"][0]["protocol"]).image_formation == "native"


def test_zero_depth_is_rejected_instead_of_silently_using_a_default(planned):
    with pytest.raises(ValueError, match="depth"):
        gv.plan(arguments("--output", str(planned / "out"), "--depth-cm", "0"))
    assert not (planned / "out").exists()


def test_source_windows_are_anchored_to_each_actual_phase():
    frames = [SimpleNamespace(time_s=t) for t in (0.200, 0.202, 0.204, 0.400, 0.402, 0.404)]
    early, lo = frame_window(frames, 0.202, 0.203)
    late, hi = frame_window(frames, 0.402, 0.403)
    assert early[0].time_s == 0.202 and late[0].time_s == 0.402 and hi > lo
    with pytest.raises(ValueError, match="bracket"):
        frame_window(frames, 0.402, 0.405)


def test_fast_path_rejects_unsupported_physics_instead_of_disabling_it():
    p = small_protocol(imaging="tissue_harmonic", exposure_reference=1.0)
    with pytest.raises(ValueError, match="requires harmonic2"):
        validate_protocol(p)
    r = replace(
        p.realism,
        physical_transmit=1,
        receive_shadow=1,
        myocardial_delay=0,
        temporal_mode="frame_snapshot",
    )
    validate_protocol(replace(p, realism=r))
    with pytest.raises(ValueError, match="shared exposure"):
        validate_protocol(replace(p, realism=r, exposure_reference=None))


def test_plan_keeps_model_owned_anatomy_recipes(planned):
    model = gv.AnatomicalModel.load(None)
    recipe = planned / "reduced-texture.json"
    recipe.write_text('{"prepared": "shared anatomy recipe"}')
    scene = json.loads(default_config_path("scene_full_echo_close.json").read_text())
    for layer in scene["layers"]:
        if layer["layer"] == "texture":
            layer["spec"] = recipe.name
        elif isinstance(layer["spec"], str):
            layer["spec"] = str(default_config_path(layer["spec"]))
    path = planned / "prepared-us-scene.json"
    path.write_text(json.dumps(scene))
    model.document["default_scenes"] = {"us": str(path)}
    output, _ = gv.plan(arguments("--output", str(planned / "out")))
    result = json.loads((output / "scene.json").read_text())
    stored = Path(next(x for x in result["layers"] if x["layer"] == "texture")["spec"])
    assert stored.read_bytes() == recipe.read_bytes()


def test_output_recipes_survive_removal_of_the_originating_checkout(planned):
    source = planned / "temporary-checkout"
    source.mkdir()
    recipe = source / "texture.json"
    recipe.write_text(default_config_path("scene_texture_default.json").read_text())
    (source / "scene.json").write_text(
        json.dumps(dict(schema=1, layers=[dict(layer="texture", spec="texture.json")]))
    )
    model = gv.AnatomicalModel.load(None)
    model.document["default_scenes"] = dict(us="temporary-checkout/scene.json")
    output, _ = gv.plan(arguments("--output", str(planned / "out")))
    saved = Path(json.loads((output / "scene.json").read_text())["layers"][0]["spec"])
    original = recipe.read_bytes()
    recipe.unlink()
    assert saved.is_relative_to(output)
    assert saved.read_bytes() == original


def test_noise_floor_version_is_selected_with_owner_levels(planned):
    selected, base = gv.preset(), gv.preset("us-view-default-v6-focus12-lung-clutter")
    v9 = gv.preset("us-view-default-v9-harmonic-pools")
    v12 = gv.preset("us-view-default-v12-face-air-preference")
    assert selected["name"] == "us-view-default-v13-pericardial-surface"
    assert selected["extends"] == base["name"]
    # v12 changes only the pose rule: the acquisition, materials and display are v9's.
    for key in ("protocol_overrides", "material_overrides", "depth_cm", "acoustic_policy"):
        assert v12[key] == v9[key]
    # v13 changes only the two pericardial reflection factors of v12 (owner).
    assert selected["pose_selection"] == v12["pose_selection"]
    for key in ("material_overrides", "depth_cm", "acoustic_policy"):
        assert selected[key] == v12[key]
    changed = selected["protocol_overrides"]["realism"]
    assert {k: v for k, v in changed.items() if k not in v12["protocol_overrides"]["realism"]} == {
        "pericardial_outer_layer": 0.1,
        "pericardial_inner_layers": 0.8,
    }
    assert {k: v for k, v in selected["protocol_overrides"].items() if k != "realism"} == {
        k: v for k, v in v12["protocol_overrides"].items() if k != "realism"
    }
    # the older version keeps the unscaled reflectors and its serialized identity
    base_protocol = json.loads(gv.default_config_path("us_realism_default.json").read_text())
    older = USProtocol.from_dict(gv.merge(base_protocol, v12["protocol_overrides"]))
    assert (older.realism.pericardial_outer_layer, older.realism.pericardial_inner_layers) == (1, 1)
    assert "pericardial_inner_layers" not in older.to_dict()["realism"]
    # v8 weakened and shortened the lung tail on top of the v7 owner levels and window; v9 adds
    # the post-gain (ADC) noise floor and the harmonic-imaging blood backscatter.
    v7 = gv.preset("us-view-default-v7-noise-floor")["protocol_overrides"]
    v8 = gv.preset("us-view-default-v8-lung-ringoff")["protocol_overrides"]
    assert v8["receive"] == {
        **v7["receive"],
        "lung_clutter_strength": 0.2,
        "lung_clutter_decay_m": 0.01,
    }
    overrides = selected["protocol_overrides"]
    assert overrides["receive"] == {**v8["receive"], "noise_floor_post_gain_db": -46.0}
    assert overrides["display"] == v7["display"]
    assert selected["material_overrides"]["blood"] == {"diffuse_rms_relative": 0.005}
    assert selected["material_overrides"]["myocardium"] == base["material_overrides"]["myocardium"]
    _, manifest = gv.plan(arguments("--output", str(planned / "out")))
    assert manifest["preset"]["name"] == selected["name"]
    # The effective protocol carries the selected preset's receive floor, haze and display
    # window (the preset values themselves live in us_view_default.json, not here).
    p = load_protocol(json.loads(Path(manifest["requests"][0]).read_text())["jobs"][0]["protocol"])
    receive, display = (
        selected["protocol_overrides"]["receive"],
        selected["protocol_overrides"]["display"],
    )
    assert p.noise_floor_post_gain_db == receive["noise_floor_post_gain_db"]
    assert (
        p.noise_floor_db,
        p.chest_wall_haze_strength,
        p.lung_clutter_strength,
        p.lung_clutter_decay_m,
    ) == (
        receive["noise_floor_db"],
        receive["chest_wall_haze_strength"],
        receive["lung_clutter_strength"],
        receive["lung_clutter_decay_m"],
    )
    assert (p.gain_db, p.dynamic_range_db) == (display["gain_db"], display["dynamic_range_db"])
    assert p.receive_noise_db == -85  # the RF receiver noise stays on beside the polar floor
    with pytest.raises(ValueError, match="Unknown US view preset"):
        gv.preset("us-view-default-v99")


def test_volume_sampling_requires_explicit_volume_prescription(tmp_path):
    parser = argparse.ArgumentParser()
    gv.add_arguments(parser)
    args = parser.parse_args(["--output", str(tmp_path), "--volume-elevation-lines", "64"])
    with pytest.raises(ValueError, match="requires a volume prescription"):
        gv.plan(args)


@pytest.mark.parametrize("elevation", [None, 45, 80])
def test_two_and_three_dimensional_frontends_share_acquisition_and_materials(
    planned, monkeypatch, elevation
):
    import numpy as np

    from cardioforger.imaging.us import volume_generate as vg
    from cardioforger.imaging.us.volume_request import VolumeRequest

    def support(_case, _run, spec):
        frame = {
            "centre": np.array([0, 0, 0.08]),
            "apex": np.array([0, 0, 0.02]),
            "septal": np.array([-1, 0, 0]),
            "long": np.array([0, 0, -1]),
        }
        return frame, [np.array([[0, 0, 0.14], [0.09, 0, 0.10]]) for _ in spec.times_s], 0.12

    monkeypatch.setattr(vg, "lv_support", support)
    controls = (
        "--frames",
        "3",
        "--fps",
        "25",
        "--sector-deg",
        "60",
        "--depth-cm",
        "15",
        "--gain-db",
        "2",
    )
    two, a = gv.plan(arguments("--output", str(planned / "two"), "--method", "fast", *controls))
    three, b = gv.plan(
        arguments(
            "--output",
            str(planned / "three"),
            "--dimension",
            "3d",
            "--method",
            "fast",
            *controls,
            *([] if elevation is None else ["--volume-elevation-span-deg", str(elevation)]),
        )
    )

    def load(m):
        return json.loads(Path(m["requests"][0]).read_text())

    ra, rb = load(a), load(b)
    pa = json.loads(Path(ra["jobs"][0]["protocol"]).read_text())
    pb = json.loads(Path(rb["jobs"][0]["protocol"]).read_text())
    pa["image"]["lines"] = pb["image"]["lines"]
    assert pa == pb  # no changed materials, propagation, exposure, gain or receiver policies
    assert (two / "materials.json").read_bytes() == (three / "materials.json").read_bytes()
    assert Path(rb["roles"]).is_relative_to(three)
    assert (
        Path(rb["roles"]).read_bytes()
        == default_config_path("roles_karlsruhe_default.json").read_bytes()
    )
    volume = VolumeRequest.load(rb["jobs"][0]["volume"])
    assert b["dimension"] == "3d" and volume.spec.shape == (512, 96, 64)
    assert volume.spec.elevation_span_deg == (60 if elevation is None else elevation)
    assert set(volume.plane_sets) == {"probe", "lv"}
    assert volume.selected_plane_set == "probe"
    np.testing.assert_allclose(volume.planes[0].horizontal, volume.probe.lateral_axis, atol=1e-15)
    assert not volume.prescription["coverage_complete"]
    assert json.loads((three / "volume-coverage.json").read_text())["frames"][0]["covered"] == 1


@pytest.mark.parametrize("method", [[], ["--method", "native"]])
def test_three_dimensional_native_is_rejected_before_creating_output(planned, method):
    with pytest.raises(ValueError, match="native 3D is not implemented"):
        gv.plan(arguments("--output", str(planned / "bad"), "--dimension", "3d", *method))
    assert not (planned / "bad").exists()


def test_saved_snapshot_clock_supplies_48_distinct_native_states_for_60fps():
    import numpy as np

    from cardioforger.imaging.us.fast import snapshot_starts

    p = small_protocol()
    p = replace(
        p,
        image_formation="coherent_psf",
        snapshot_clock="nearest_saved",
        realism=replace(p.realism, temporal_mode="frame_snapshot"),
        start_time_s=0.204,
        frame_interval_s=1 / 60,
        frames=48,
    )
    saved = 0.002 + 0.002 * np.arange(520)
    actual, requested = snapshot_starts(p, saved, 48)
    assert len(np.unique(actual)) == 48 and np.isin(actual, saved).all()
    assert np.max(abs(actual - requested)) <= 0.000667
    assert np.max(np.diff(actual)) == pytest.approx(0.018)
    assert USProtocol.from_dict(p.to_dict()).to_dict() == p.to_dict()
    with pytest.raises(ValueError, match="distinct"):
        snapshot_starts(replace(p, frame_interval_s=0.0001), saved, 48)


def test_saved_snapshot_clock_is_an_explicit_plan_option(planned):
    _, manifest = gv.plan(
        arguments(
            "--output",
            str(planned / "out"),
            "--fps",
            "60",
            "--frames",
            "48",
            "--align-saved-frames",
            "--method",
            "fast",
        )
    )
    request = json.loads(Path(manifest["requests"][0]).read_text())
    p = load_protocol(request["jobs"][0]["protocol"])
    assert p.snapshot_clock == "nearest_saved" and p.frames == 48
    assert p.frame_interval_s == pytest.approx(1 / 60)


def test_explicit_transmit_count_preserves_selected_acquisition_contract(planned):
    _, manifest = gv.plan(arguments("--output", str(planned / "tx40"), "--transmits", "40"))
    request = json.loads(Path(manifest["requests"][0]).read_text())
    p = load_protocol(request["jobs"][0]["protocol"])
    assert p.transmits == 40
    assert p.harmonic == 2 and p.image_formation == "native"
    assert p.gain_db == 1 and p.tgc_db_per_cm == -1.5
    # A maximum-depth 40-transmit packet fits the saved one-beat tail at60fps.
    assert 0.788 + p.pulse_repetition_interval_s * p.transmits < 0.802


def test_pinned_source_frame_can_live_in_declared_shared_assets(tmp_path):
    from cardioforger.core.hashing import file_sha256
    from cardioforger.imaging.us.pose_sampler import find_source_frame

    shared = tmp_path / "shared"
    shared.mkdir()
    frame = shared / "source.npz"
    frame.write_bytes(b"pinned geometry asset")
    model_dir = tmp_path / "model"
    model_dir.mkdir()
    model = SimpleNamespace(
        path=model_dir / "model.json",
        document={
            "source_frame": {"source_frame_sha256": file_sha256(frame)},
            "files": {"../shared/source.npz": file_sha256(frame)},
        },
    )
    assert find_source_frame(model) == frame


def test_both_ventricle_recipes_are_pinned_by_the_prepared_model(planned):
    model = gv.AnatomicalModel.load(planned / "model.json")
    pinned = model.document["attached_detail_specs"]
    pinned["tricuspid_subvalvular"] = _digest({"other": 1})
    with pytest.raises(ValueError, match="differs from the default recipe"):
        gv.plan(arguments("--output", str(planned / "rv-plan")))
    pinned["tricuspid_subvalvular"] = _digest(TricuspidSubvalvularSpec().recipe())
    output, _ = gv.plan(arguments("--output", str(planned / "rv-plan-2")))
    scene = json.loads((output / "scene.json").read_text())
    assert [m["role"] for m in scene["tricuspid_subvalvular"]["muscles"]] == [
        "anterior",
        "posterior",
    ]


def test_shallow_acquisition_uses_explicit_focus_without_weakening_the_guard(planned):
    _, manifest = gv.plan(
        arguments(
            "--output",
            str(planned / "shallow"),
            "--depth-cm",
            "9",
            "--focus-depth-cm",
            "7.2",
            "--elevation-focus-cm",
            "7.2",
        )
    )
    request = json.loads(Path(manifest["requests"][0]).read_text())
    protocol = load_protocol(request["jobs"][0]["protocol"])
    assert protocol.depth_m == pytest.approx(0.09)
    assert protocol.focus_depth_m == pytest.approx(0.072)
    assert protocol.elevation_focus_m == pytest.approx(0.072)
    assert protocol.gain_db == 1 and protocol.harmonic == 2
    with pytest.raises(ValueError, match="focus_depth_m"):
        gv.plan(
            arguments(
                "--output",
                str(planned / "invalid-focus"),
                "--depth-cm",
                "9",
                "--focus-depth-cm",
                "12",
            )
        )


@pytest.mark.parametrize("flag", [["--align-saved-frames"], ["--psf-bank", "bank.npz"]])
def test_fast_only_options_require_explicit_method_without_creating_outputs(tmp_path, flag):
    output = tmp_path / "out"
    with pytest.raises(ValueError, match=r"requires.*--method fast"):
        gv.plan(arguments("--output", str(output), *flag))
    assert not output.exists()


def test_pose_preference_follows_the_preset_version(planned):
    _, current = gv.plan(arguments("--output", str(planned / "current"), "--view", "PLAX"))
    assert current["poses"][0]["audit"]["face_bin_mm"] == 1.5
    _, earlier = gv.plan(
        arguments(
            "--output",
            str(planned / "earlier"),
            "--view",
            "PLAX",
            "--preset",
            "us-view-default-v9-harmonic-pools",
        )
    )
    assert earlier["poses"][0]["audit"]["face_bin_mm"] is None
    assert current["warnings"] == [] and earlier["warnings"] == []
    # the acquisition contract of the two versions is identical; only the pose rule differs
    base = json.loads(gv.default_config_path("us_realism_default.json").read_text())
    resolved = [
        gv.merge(base, gv.preset(name)["protocol_overrides"])
        for name in ("us-view-default-v9-harmonic-pools", "us-view-default-v12-face-air-preference")
    ]
    assert resolved[0] == resolved[1]
    assert gv.preset("us-view-default-v9-harmonic-pools").get("pose_selection") is None
