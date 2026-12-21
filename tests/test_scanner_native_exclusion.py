"""The scanners' native mesh leaves out the venous stubs that a layered model v2 excludes."""

import os

import pytest

from cardioforger.imaging.scene.layer import Scene

SIMULATION = "/nonexistent/external-fixture"
UNSCALED_RUN = "/nonexistent/external-fixture"
UNSCALED_CASE = "/nonexistent/external-fixture"
STUB_LABELS = (38, 39)
STUB_PART_IDS = (38, 39, 1038, 1039, 3039)


class _Layer:
    def __init__(self, name, owner=None):
        self.name, self.identity, self.part_names = name, name, ()
        if owner is not None:
            self.native_parts = owner


def test_scene_native_parts_is_the_identity_without_an_excluding_layer():
    parts = object()
    assert Scene([_Layer("a"), _Layer("b")]).native_parts(parts) is parts


def test_scene_native_parts_applies_every_excluding_layer_in_order():
    scene = Scene(
        [_Layer("a", lambda parts: [*parts, "a"]), _Layer("b", lambda parts: [*parts, "b"])]
    )
    assert scene.native_parts([]) == ["a", "b"]


def _default_inputs():
    from cardioforger.anatomy.model import default_model_path

    if not os.path.isdir(SIMULATION):
        pytest.skip("default simulation is not installed")
    try:
        return default_model_path(f"{SIMULATION}/mechanics")
    except ValueError as error:
        pytest.skip(str(error))


# ------------------------------------------------- idempotency and non-default behavior


# ------------------------------------------------------- scanner scene against the audit
