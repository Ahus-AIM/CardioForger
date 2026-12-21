"""The lift preflight: the prepared case's reference frame, and its command line."""

import numpy as np
import pytest

from cardioforger.components.ct_mesh import lift_preflight


def test_the_heart_is_the_registered_prefix_of_the_prepared_case_in_its_reference_frame(tmp_path):
    n, m, k = 4, 2, 3
    nodes = np.arange(24, dtype=float).reshape(8, 3)  # 4 heart nodes and 4 appended ones
    parameters = np.zeros((5, 12))
    parameters[:, 10] = [30, 31, 2001, 2001, 2001]
    np.savez(
        tmp_path / "case.npz",
        nodes=nodes + 100.0,
        initial_position=nodes,
        cells=np.arange(20).reshape(5, 4) % 4,
        parameters=parameters,
        triangles=np.arange(12).reshape(4, 3) % 4,
        surface_ids=np.array([130, 131, 132, 133]),
    )
    entry = {"reference": {"nodes": n, "cells": m, "triangles": k}}
    heart, start = lift_preflight.prepared_heart(tmp_path, entry)
    np.testing.assert_array_equal(
        heart["nodes"], nodes[:n] + 100.0
    )  # the reference, not the CT frame
    np.testing.assert_array_equal(start, nodes[:n])
    assert heart["cells"].shape == (m, 4) and heart["labels"].tolist() == [30, 31]
    assert heart["triangles"].shape == (k, 3) and heart["surface_ids"].tolist() == [130, 131, 132]


def test_the_command_needs_a_run_folder_or_both_the_beat_and_the_heart():
    with pytest.raises(SystemExit):
        lift_preflight.main(["--case", "823", "--trees", "t", "--output", "o"])


def _selection(folder, scale):
    """A build folder as the chain leaves it: ``coronary-selection.json`` beside ``trees``."""
    import json

    trees = folder / "coronary" / "trees"
    trees.mkdir(parents=True)
    outcome = {"seed": 5, "generator": "sinus-roots-v2"}
    if scale is not None:
        outcome["qa"] = {"criteria": {"lift_outcome": {"heart_scale": scale}}}
    selection = {"chosen_seed": 5, "chosen_generator": "sinus-roots-v2", "outcomes": [outcome]}
    (folder / "coronary" / "coronary-selection.json").write_text(json.dumps(selection))
    return trees


def _lifted_scale(monkeypatch, tmp_path, trees, **arguments):
    """The scale ``lift_preflight.preflight`` hands the lift, with the heavy steps replaced."""
    from cardioforger.anatomy import coronary_convert
    from cardioforger.anatomy import pericardium_v2_prepare as P
    from cardioforger.components.ct_mesh import beat_screen, coronary_qa

    seen = {}
    heart = {
        "triangles": np.array([[0, 1, 2]]),
        "surface_ids": np.array([130]),
        "nodes": np.zeros((3, 3)),
    }

    def bind_and_convert(case, beat_run, heart_npz, trees, output, reuse_from=()):
        (output / "registry").mkdir()
        (output / "registry" / "a.npz").write_bytes(b"")
        return {
            "heart_sha256": "x",
            "template": "t",
            "static_conversion_status": "r",
            "takeoffs": {},
        }

    def lift(prepared, template, scale, centre, **kwargs):
        seen["lift_scale"] = scale
        return {"pass": True, "heart_scale": scale}

    entry = {"trees": {"arterial": {"file": "a.npz"}}}
    monkeypatch.setattr(beat_screen, "bind_and_convert", bind_and_convert)
    monkeypatch.setattr(beat_screen, "prepared_mechanics", lambda *a: tmp_path)
    monkeypatch.setattr(coronary_convert, "registry_entry", lambda *a: entry)
    monkeypatch.setattr(lift_preflight, "prepared_heart", lambda *a: (heart, np.zeros((3, 3))))
    monkeypatch.setattr(coronary_qa, "_prepare", lambda *a: None)
    monkeypatch.setattr(P, "coronary_template", lambda *a: "template")
    monkeypatch.setattr(coronary_qa, "lift_on_template", lift)
    record = lift_preflight.preflight(
        "1", tmp_path, tmp_path / "heart.npz", trees, tmp_path / "out", **arguments
    )
    return seen, record


@pytest.mark.parametrize("recorded", [0.90, 1.0, None])
def test_every_tree_is_lifted_at_heart_scale_1_whatever_the_build_recorded(
    monkeypatch, tmp_path, recorded
):
    """The scale of the rule (``anatomy.merged.HEART_SCALE``), the screen's and the imaging
    stage's; the build's own record is kept beside it."""
    trees = _selection(tmp_path / "build", recorded)
    seen, record = _lifted_scale(monkeypatch, tmp_path, trees)
    assert seen["lift_scale"] == record["heart_scale"] == 1.0
    assert record["build_recorded_heart_scale"] == recorded
    assert "template_scale" not in seen  # the template is not scaled
