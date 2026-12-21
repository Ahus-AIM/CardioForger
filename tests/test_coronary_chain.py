"""Coronary chain entry point: per-case config and input pins (small synthetic inputs; the case
250 reproduction is recorded in validation/, not run here)."""

import json
from pathlib import Path

import numpy as np
import pytest

from cardioforger.components.ct_mesh import coronary_chain as C
from cardioforger.components.ct_mesh import coronary_seat_check as S
from cardioforger.core.hashing import file_sha256


def test_case250_config_names_every_input_and_the_seat_check_block():
    cfg = json.loads(Path(C.DEFAULT_CONFIG).read_text())
    assert set(cfg["inputs_sha256"]) == {"heart", "bores_json", "cs_stub_json", "tree"}
    sc = cfg["seat_check"]
    assert sc["anchors"] == {"venous": [2401], "arterial": [2401]} and sc["pins"] == ["venous"]
    assert sc["hold_terminal_mm"] == 18.0 and cfg["resample_max_edge_mm"] == 0.3
    assert all(len(v) == 64 for v in cfg["inputs_sha256"].values())


def test_a_pinned_input_that_differs_is_refused(tmp_path):
    files = {}
    for n in ("heart.npz", "bores.json", "stub.json", "tree.json"):
        (tmp_path / n).write_bytes(b"x")
        files[n] = tmp_path / n
    cfg = json.loads(Path(C.DEFAULT_CONFIG).read_text())
    cpath = tmp_path / "cfg.json"
    cpath.write_text(json.dumps(cfg))
    with pytest.raises(C.CoronaryChainError, match="does not match the config sha256"):
        C.run(
            files["heart.npz"],
            files["bores.json"],
            files["stub.json"],
            files["tree.json"],
            cpath,
            tmp_path / "out",
            log=lambda *a: None,
        )


def test_prune_refuses_graphs_of_different_size():
    cond = {"points": np.zeros((3, 3))}
    seated = {"points": np.zeros((4, 3)), "radius": np.ones(4), "edges": np.zeros((0, 2), int)}
    with pytest.raises(C.CoronaryChainError, match="node count"):
        C.prune_connectors({}, None, cond, {"ends": []}, seated, None, None)


def test_seat_check_module_is_the_one_the_chain_calls():
    assert C.S is S and callable(S.run)


def test_the_sinus_connection_option_is_off_by_default_and_validated(tmp_path):
    cfg = json.loads(Path(C.DEFAULT_CONFIG).read_text())
    assert "sinus_connection" not in cfg  # the release config is unchanged
    cfg["sinus_connection"] = "always"
    cpath = tmp_path / "cfg.json"
    cpath.write_text(json.dumps(cfg))
    with pytest.raises(C.CoronaryChainError, match="sinus_connection must be one of"):
        C.run(*(tmp_path / n for n in ("h.npz", "b.json", "s.json", "t.json")), cpath,
              tmp_path / "out", log=lambda *a: None)  # fmt: skip


def test_the_field_cap_is_a_chain_setting_that_enters_the_receipt_key(tmp_path, monkeypatch):
    from cardioforger.components.ct_mesh import coronary_graph as G
    from cardioforger.components.ct_mesh.chain_stages import digest

    heart = tmp_path / "heart.npz"
    np.savez(heart, nodes=np.zeros((1, 3)))
    seen = []

    def solid_field(mesh, voxel_mm, max_distance_mm=None):
        seen.append(max_distance_mm)
        return G.SolidField([0, 0, 0], 0.5, np.zeros((3, 3, 3), bool))

    monkeypatch.setattr(C.S, "solid_field", solid_field)
    _, exact = C.prepare_opening_field(heart, tmp_path / "a", 0.3, log=lambda *a: None)
    _, capped = C.prepare_opening_field(
        heart, tmp_path / "b", 0.3, log=lambda *a: None, max_distance_mm=30.0
    )
    assert seen == [None, 30.0]
    assert exact["key"] == digest(file_sha256(heart), 0.3)  # existing receipts keep their key
    assert capped["key"] != exact["key"]


def test_a_bad_field_cap_is_refused(tmp_path):
    cfg = json.loads(Path(C.DEFAULT_CONFIG).read_text())
    assert "opening_field" not in cfg  # the release config applies no cap
    cfg["opening_field"] = {"max_distance_mm": -1}
    cpath = tmp_path / "cfg.json"
    cpath.write_text(json.dumps(cfg))
    with pytest.raises(C.CoronaryChainError, match="max_distance_mm"):
        C.run(*(tmp_path / n for n in ("h.npz", "b.json", "s.json", "t.json")), cpath,
              tmp_path / "out", log=lambda *a: None)  # fmt: skip


def test_an_unknown_ring_rule_and_a_measured_bounded_arc_are_refused(tmp_path):
    for extra, message in (
        ({"stub_ring_rule": "spline"}, "stub_ring_rule must be one of"),
        ({"stub_ring_rule": "bounded_arc", "fit_measured_venous_calibre": True}, "plain-rule"),
    ):
        cfg = json.loads(Path(C.DEFAULT_CONFIG).read_text()) | extra
        cpath = tmp_path / "cfg.json"
        cpath.write_text(json.dumps(cfg))
        with pytest.raises(C.CoronaryChainError, match=message):
            C.run(*(tmp_path / n for n in ("h.npz", "b.json", "s.json", "t.json")), cpath,
                  tmp_path / "out", log=lambda *a: None)  # fmt: skip
