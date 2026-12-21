"""Prepared anatomical default routing; explicit references remain selectable."""

from pathlib import Path
from types import SimpleNamespace

import pytest

from cardioforger.imaging.us.cli import resolve_scene_path


@pytest.mark.parametrize("modality", ["ct", "mr", "us"])
def test_default_resolves_matching_case(monkeypatch, modality):
    from cardioforger.anatomy import model

    calls = []

    def resolve(*, case_path):
        calls.append(case_path)
        return Path("/prepared/model.json")

    monkeypatch.setattr(model, "default_model_path", resolve, raising=False)
    args = SimpleNamespace(scene=Path("@prepared"), case=Path("/case"), anatomy=None)
    from cardioforger.imaging.scene.selection import resolve_cli_scene

    expected = "scene_full_echo_close.json" if modality == "us" else "scene_full_default.json"
    assert resolve_cli_scene(args, modality=modality).name == expected
    assert args.anatomy == Path("/prepared/model.json")
    assert calls == [Path("/case/case.npz")]


def test_explicit_native_and_custom_scene_do_not_select_default():
    args = SimpleNamespace(scene=Path("@prepared"), native_only=True, anatomy=None)
    assert resolve_scene_path(args) is None
    args.scene = Path("/custom.json")
    with pytest.raises(ValueError, match="cannot be combined"):
        resolve_scene_path(args)
    args.native_only = False
    assert resolve_scene_path(args) == Path("/custom.json")


def test_missing_matching_default_is_not_silently_native(monkeypatch):
    from cardioforger.anatomy import model

    def missing(*, case_path):
        raise ValueError("No matching prepared anatomy")

    monkeypatch.setattr(model, "default_model_path", missing, raising=False)
    args = SimpleNamespace(scene=Path("@prepared"), case=Path("/case"), anatomy=None)
    with pytest.raises(ValueError, match="No matching"):
        resolve_scene_path(args)
