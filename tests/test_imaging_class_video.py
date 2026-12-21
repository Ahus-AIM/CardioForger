"""Synchronized class composition rejects displaced/missing frame clocks."""

import numpy as np
import pytest

from cardioforger.diagnostics.imaging_class_video import compose


def test_class_panel_keeps_frame_identity_and_colors():
    echoes = np.zeros((3, 20, 40), dtype=np.uint8)
    classes = np.zeros((3, 20, 40, 3), dtype=np.uint8)
    for i, color in enumerate(((255, 0, 0), (0, 255, 0), (0, 0, 255))):
        classes[i] = color
        echoes[i] = i * 80
    times = np.array([0.004, 0.037333333333, 0.070666666667])
    frames = compose(echoes, times, classes, times.copy(), view="PLAX", legend=[])
    assert np.array_equal(frames[:, 38:58, 40:], classes)
    assert np.array_equal(frames[:, 38:58, :40, 0], echoes)


@pytest.mark.parametrize("clock", [[0, 0.1], [0, 0.2, 0.3], [0, np.nan, 0.2]])
def test_reference_clock_cannot_shift_or_drop_frames(clock):
    with pytest.raises(ValueError, match="clocks"):
        compose(
            np.zeros((3, 20, 40), dtype=np.uint8),
            [0, 0.1, 0.2],
            np.zeros((3, 20, 40, 3), dtype=np.uint8),
            clock,
            view="PLAX",
            legend=[],
        )


def test_class_reference_interpolates_real_shell_source_without_changing_exact_default():
    from types import SimpleNamespace

    from cardioforger.diagnostics.imaging_class_video import _ClassShellSource
    from cardioforger.imaging.scene.shell_leaflets import RecordShellSource

    vertices = np.array([[0.0, 0.0, 0.0], [0.01, 0.0, 0.0], [0.0, 0.01, 0.0]])
    frames = [
        SimpleNamespace(
            index=i, position=vertices + i * 0.02, shell_aortic_position_m=vertices + i * 0.02
        )
        for i in range(2)
    ]
    shell = SimpleNamespace(
        triangles=np.array([[0, 1, 2]]),
        triangle_thickness_m=np.array([0.001]),
        chords=np.zeros((0, 2), dtype=int),
    )
    record = SimpleNamespace(
        static=SimpleNamespace(shells={"aortic": shell}),
        times=np.array([0.0, 1.0]),
        series=lambda _name: np.ones(2, dtype=bool),
        frame=lambda i: frames[i],
        layout="unified",
        run="fixture",
    )
    source = RecordShellSource(record)
    positions = vertices + 0.005
    with pytest.raises(ValueError, match="exact"):
        source.sample(0.25, positions)
    result = _ClassShellSource(source).sample(0.25, positions)
    assert np.allclose(result[0].vertices_m, positions)
    assert result[0].provenance["source_times_s"] == [0.0, 1.0]
    assert result[0].provenance["sampling"] == "linear-world-geometry"
    thicker = _ClassShellSource(source, thickness_add_m=0.003).sample(0.25, positions)
    assert np.allclose(thicker[0].triangle_thickness_m, 0.004)
    assert np.allclose(result[0].triangle_thickness_m, 0.001)
    half = _ClassShellSource(source, thickness_add_m=0.0015, thickness_scale=0.5).sample(
        0.25, positions
    )
    assert np.array_equal(half[0].triangle_thickness_m, thicker[0].triangle_thickness_m * 0.5)
    import torch

    from cardioforger.imaging.scene.shell_leaflets import thin_surface_contains

    point = torch.tensor([[0.007, 0.007, 0.0065]], dtype=torch.float64)
    triangles = torch.tensor(thicker[0].vertices_m[thicker[0].triangles])
    assert thin_surface_contains(
        point, triangles, torch.tensor(thicker[0].triangle_thickness_m), backend="torch"
    ).item()
    assert not thin_surface_contains(
        point, triangles, torch.tensor(result[0].triangle_thickness_m), backend="torch"
    ).item()
    with pytest.raises(ValueError, match="exact"):
        source.sample(0.25, positions)


@pytest.mark.parametrize("addition", [-0.001, float("nan"), True])
def test_invalid_valve_class_thickness_is_rejected(addition):
    from cardioforger.diagnostics.imaging_class_video import _ClassShellSource

    with pytest.raises(ValueError, match="thickness"):
        _ClassShellSource(None, addition)


@pytest.mark.parametrize("scale", [0, -1, float("nan"), True])
def test_invalid_valve_class_thickness_scale_is_rejected(scale):
    from cardioforger.diagnostics.imaging_class_video import _ClassShellSource

    with pytest.raises(ValueError, match="scale"):
        _ClassShellSource(None, thickness_scale=scale)


@pytest.mark.parametrize("policy_location", ["execution", "frames"])
def test_native_and_fast_snapshot_clock_contracts(policy_location):
    from cardioforger.diagnostics.imaging_class_video import snapshot_reference_time

    metadata = {"frames": {"source_geometry_times_s": [[0.204, 0.204], [0.244, 0.244]]}}
    if policy_location == "execution":
        metadata["execution"] = {"bmode_source_time_policy": "frame_snapshot"}
        metadata["frames"]["reference_frame_time_s"] = 0.002
        assert snapshot_reference_time(metadata) == 0.002
    else:
        metadata["frames"]["source_time_policy"] = "frame_snapshot"
        assert snapshot_reference_time(metadata) == 0.204


def test_snapshot_reference_rejects_conflicting_policy_and_mixed_clocks():
    from cardioforger.diagnostics.imaging_class_video import snapshot_reference_time

    metadata = {
        "execution": {"bmode_source_time_policy": "linear_saved_state"},
        "frames": {"source_time_policy": "frame_snapshot", "source_geometry_times_s": [[0.2, 0.2]]},
    }
    with pytest.raises(ValueError, match="frame_snapshot"):
        snapshot_reference_time(metadata)
    metadata.pop("execution")
    metadata["frames"]["source_geometry_times_s"] = [[0.2, 0.21]]
    with pytest.raises(ValueError, match="source clock"):
        snapshot_reference_time(metadata)


# --- tissue-class palette: every role of the default models is named ----------------------------


def _config(name):
    import json
    from importlib import resources

    return json.loads((resources.files("cardioforger.imaging") / "configs" / name).read_text())


def _roles_of_default_models():
    """Every role a part of a scene of the registered default models can carry."""
    from cardioforger.imaging import materials

    roles = set(materials.ROLES) | set(materials.US_ONLY_ROLES) | set(materials.MR_ONLY_ROLES)
    for entry in _config("anatomy_materials_default.json")["labels"].values():
        if "material" in entry:
            roles.add(entry["material"])
        roles.update(entry.get("regions", {}).values())
    for name in ("roles_karlsruhe_default.json", "roles_karlsruhe_ct_imagecas.json"):
        roles.update(part["role"] for part in _config(name)["parts"].values())
    roles.add("us_water")  # bone under the default US acoustic policy
    return roles


def test_every_role_of_the_default_models_has_a_named_palette_entry():
    from cardioforger.diagnostics.imaging_class_video import PALETTE, ROLE_LABELS

    missing = sorted(_roles_of_default_models() - set(ROLE_LABELS))
    assert not missing, f"roles without a class-panel colour: {missing}"
    assert set(ROLE_LABELS.values()) <= set(PALETTE)
    assert all(label != "unknown" for label in ROLE_LABELS.values())
    assert len({value.lower() for value in PALETTE.values()}) == len(PALETTE)


def _label_roles(name, entry):
    """Roles a catalog label can take (the scene binding picks one region of a region label)."""
    if name == "Air":
        return ["air"]
    if name in ("Heart (fitted)", "HOLE"):
        return ["soft_tissue"]
    return [entry["material"]] if "material" in entry else list(entry["regions"].values())


def _fake_roles(**roles_by_part):
    from types import SimpleNamespace

    return SimpleNamespace(
        parts={name: SimpleNamespace(role=role) for name, role in roles_by_part.items()}
    )


def test_every_chest_part_of_the_default_models_is_drawn_with_a_plain_class():
    from cardioforger.diagnostics.imaging_class_video import class_label
    from cardioforger.imaging import parts

    catalog = _config("anatomy_materials_default.json")["labels"]
    names = {value: key for key, value in parts.part_ids().items()}
    drawn = {}
    for name, entry in catalog.items():
        part = f"scene:fitted_chest:{name}"
        if part not in parts.CHEST_PART_IDS:
            continue
        pid = parts.CHEST_PART_IDS[part]
        for role in _label_roles(name, entry):
            for effective in {role, "us_water" if role.startswith("bone") else role}:
                label = class_label(pid, _fake_roles(**{part: effective}), names)
                assert label != "unknown", (name, effective)
                drawn[name, effective] = label
    assert drawn["Rib 7", "us_water"] == "rib"
    assert drawn["Vertebra 11", "us_water"] == "bone"
    assert drawn["Liver", "liver"] == "liver"
    assert drawn["Esophagus", "gut_wall"] == "gut (stomach, bowel, esophagus)"
    assert drawn["Spinal canal", "csf"] == drawn["Spinal cord", "cord"] == "spinal canal / cord"


def test_unmapped_role_is_the_failure_signal_and_is_reported(tmp_path, capsys):
    import json

    from cardioforger.diagnostics.imaging_class_video import (
        class_label,
        colour_classes,
        unmapped_parts,
        warn_unmapped,
    )

    pid = 3030  # scene:fitted_chest:Liver
    roles = _fake_roles(**{"scene:fitted_chest:Liver": "no_such_role"})
    ids = np.full((4, 4), pid, dtype=np.int32)
    sector = np.ones((4, 4), dtype=bool)
    assert class_label(pid, roles) == "unknown"
    assert colour_classes(ids, roles, sector)[1] == {"unknown"}
    unmapped = unmapped_parts(ids, roles, sector)
    assert unmapped == {"scene:fitted_chest:Liver": 16}
    run = tmp_path / "A4C-nominal" / "scanner"
    run.mkdir(parents=True)
    generation = tmp_path / "generation.json"
    generation.write_text(json.dumps({"warnings": []}))
    warnings = warn_unmapped(run, "A4C-nominal", unmapped)
    assert warnings[0]["name"] == "class_panel_unmapped_class"
    assert json.loads(generation.read_text())["warnings"] == warnings
    assert "class_panel_unmapped_class" in capsys.readouterr().err
    warn_unmapped(run, "A4C-nominal", unmapped)
    assert len(json.loads(generation.read_text())["warnings"]) == 1
    assert warn_unmapped(run, "A4C-nominal", {}) == []


def test_v1_native_stub_proxies_stay_separate_blood_passage_and_lateral_wall():
    from cardioforger.diagnostics.imaging_class_video import PALETTE, class_label
    from cardioforger.imaging import parts

    ids = parts.part_ids()
    roles = _fake_roles(
        **{
            "38": "closure_unknown",
            "39": "vessel_unknown",
            "lumen:38": "blood",
            "lumen:39": "blood",
        }
    )
    assert class_label(ids["lumen:38"], roles) == class_label(ids["lumen:39"], roles) == "blood"
    assert class_label(ids["38"], roles) == "closure_unknown"
    wall = class_label(ids["39"], roles)
    assert wall.startswith("vessel stub wall")
    assert PALETTE[wall] not in (PALETTE["blood"], PALETTE["vessel_wall"])


def test_legend_with_long_names_keeps_every_label_inside_the_frame():
    from cardioforger.diagnostics.imaging_class_video import PALETTE, compose

    legend = [label for label in PALETTE if label != "background"]
    echoes = np.zeros((1, 40, 100), dtype=np.uint8)
    classes = np.zeros((1, 40, 100, 3), dtype=np.uint8)
    frame = compose(echoes, [0.0], classes, [0.0], view="A4C", legend=legend)
    assert frame.shape[1] >= 40 + 52 + 20  # at least one legend row below the panels
    assert frame.shape[2] == 200


# Installed fixtures: the registered v2 default model and the default simulation.
def _default_model():
    import json

    from cardioforger.anatomy.model import DEFAULT_REGISTRY
    from cardioforger.core.artifacts import artifact_root

    registry = json.loads(DEFAULT_REGISTRY.read_text())
    entry = next(item for item in registry["models"] if item.get("default"))
    path = artifact_root() / entry["model"]
    if not path.is_file():
        pytest.skip(f"prepared default anatomy is not installed: {path}")
    return path, json.loads(path.read_text())


def test_stub_voxels_are_counted_only_where_the_model_excludes_the_stubs(tmp_path):
    import json

    from cardioforger.diagnostics.imaging_class_video import (
        native_stubs_excluded,
        stub_voxels,
        warn_stubs,
    )
    from cardioforger.imaging import parts

    ids = parts.part_ids()
    grid = np.array([[ids["39"], ids["39"], ids["lumen:38"]], [0, ids["31"], ids["39"]]])
    sector = np.array([[True, True, True], [True, True, False]])
    assert stub_voxels(grid, sector) == {"39": 2, "lumen:38": 1}
    for excluded, expected in ((True, True), (False, False)):
        model = tmp_path / f"model-{expected}.json"
        model.write_text(json.dumps({"native": {"excluded": {"codes": [1]} if excluded else None}}))
        scene = tmp_path / f"scene-{expected}.json"
        scene.write_text(
            json.dumps({"layers": [{"layer": "anatomy", "spec": {"model": str(model)}}]})
        )
        assert native_stubs_excluded(scene) is expected
    warnings = warn_stubs(tmp_path / "A4C" / "scanner", "A4C", {"39": 2, "lumen:38": 0})
    assert warnings[0]["name"] == "native_stub_voxels_in_layered_scene"
    assert warnings[0]["parts"] == {"39": 2}
    assert warn_stubs(tmp_path, "A4C", {"39": 0}) == []
