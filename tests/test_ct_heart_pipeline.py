import json
from pathlib import Path

import numpy as np
import pytest

from cardioforger.components.ct_mesh.heart_pipeline import build as B
from cardioforger.core.hashing import file_sha256

CONFIG = Path(B.__file__).parent / "configs" / "case250.json"


def test_load_params_rejects_missing_keys_and_wrong_hash(tmp_path):
    bad = tmp_path / "p.json"
    bad.write_text(json.dumps({"fit_on": "remesh"}))
    with pytest.raises(ValueError, match="lacks"):
        B.load_params(bad)
    prm = json.loads(CONFIG.read_text())
    f = tmp_path / "x.bin"
    f.write_bytes(b"x")
    for k in ("input_heart", "arch", "arch_wall"):
        prm[k] = str(f)
    bad.write_text(json.dumps(prm))
    with pytest.raises(ValueError, match="hash mismatch"):
        B.load_params(bad)


def test_load_original_drops_fat_and_compacts_nodes(tmp_path):
    nodes = np.arange(18, dtype=float).reshape(6, 3)
    z = dict(
        nodes=nodes,
        cells=np.array([[0, 1, 2, 3], [2, 3, 4, 5]]),
        labels=np.array([31, 2001]),
        groups=np.array(["heart", "fat"]),
        triangles=np.array([[0, 1, 2]]),
        surface_ids=np.array([160]),
        closure_copy=np.array([False]),
        vessel_end_nodes=np.array([3]),
    )
    np.savez(tmp_path / "h.npz", **z)
    m = B.load_original(tmp_path / "h.npz")
    assert len(m["nodes"]) == 4 and m["labels"].tolist() == [31] and m["cells"].max() == 3


def _two_tet_mesh(groups=None):
    # two face-sharing label-40 tets: one component carrying the caps 183 and 176
    nodes = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1], [1, 1, 1]], float) * 1e-3
    m = dict(
        nodes=nodes,
        cells=np.array([[0, 1, 2, 3], [1, 2, 3, 4]]),
        labels=np.array([40, 40]),
        triangles=np.array([[1, 2, 4], [0, 1, 2], [0, 1, 3], [0, 2, 3]]),
        surface_ids=np.array([183, 175, 178, 176]),
        closure_copy=np.zeros(4, bool),
        vessel_end_nodes=np.array([4]),
    )
    if groups is not None:
        m["groups"] = np.array(groups)
    return m


def test_load_original_keeps_stored_groups_and_writes_no_rule_report(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "work").mkdir()
    np.savez(tmp_path / "h.npz", **_two_tet_mesh(["X1", "X2"]))
    out = B.load_original(tmp_path / "h.npz", {"pa_stub_cap_radii": 1e9})
    assert out["groups"].tolist() == ["X1", "X2"]
    assert not (tmp_path / "work" / "groups.json").exists()


def test_group_rule_names_the_stub_component_that_carries_its_cap(tmp_path, monkeypatch):
    from cardioforger.components.ct_mesh.heart_pipeline.groups import assign_groups

    g, rep = assign_groups(_two_tet_mesh())
    assert set(g.tolist()) <= {"PV1", "AO", "PA"}
    assert "PV1" not in rep["no_stub"] and "SVC" in rep["no_stub"]
    monkeypatch.chdir(tmp_path)
    (tmp_path / "work").mkdir()
    np.savez(tmp_path / "h.npz", **_two_tet_mesh())
    B.load_original(tmp_path / "h.npz")
    assert (
        json.loads((tmp_path / "work" / "groups.json").read_text())["rule"]["pa_stub_cap_radii"]
        == 1.5
    )


def test_volume_gate_cannot_be_switched_off():
    with pytest.raises(ValueError, match="always enforced"):
        B.stage_volume_gate({"volume_gate": {"enforce": False}})


def _template_config(tmp_path, **extra):
    h = tmp_path / "h.npz"
    np.savez(h, **_two_tet_mesh())
    cfg = dict(
        input_heart=str(h), input_sha256=file_sha256(h), remesh={}, fill_pits={}, fit_on="remesh",
        stubs=["AO", "PA"], stub_repair_passes=2, **extra,
    )  # fmt: skip
    p = tmp_path / "c.json"
    p.write_text(json.dumps(cfg))
    return p


def test_template_stub_mode_needs_no_arch_and_rejects_aorta_stage_keys(tmp_path):
    prm = B.load_params(_template_config(tmp_path))
    assert B.template_stub(prm)
    with pytest.raises(ValueError, match="template-stub mode"):
        B.load_params(_template_config(tmp_path, collar_s_mm=76))


def test_template_stub_mode_skips_aorta_and_clearance_by_rule(tmp_path, monkeypatch):
    calls = []
    monkeypatch.setattr(B, "_sh", lambda s, *a, env=None, log=None: calls.append((s, a, env)))
    keep = ("stage_env", "stage_stubs", "stage_gates")
    for n in [k for k in dir(B) if k.startswith("stage_") and k not in keep]:
        monkeypatch.setattr(B, n, lambda *a, _n=n, **k: calls.append((_n,)))
    run = tmp_path / "run"
    B.build(_template_config(tmp_path), run)
    names = [c[0] for c in calls]
    assert "stage_aorta" not in names and "stage_clearance" not in names
    stubs = next(c for c in calls if c[0] == "stubs.py")
    assert stubs[1][0] == "work/heart_in.npz" and "ARCH" not in stubs[2]
    assert names.index("centreline250.py") < names.index("area.py")  # lumen centerline for area
    skipped = json.loads((run / "skipped_stages.json").read_text())
    assert "template-stub" in skipped["aorta"] and "template-stub" in skipped["clearance"]


def test_interface_error_is_recognised_and_aortic_stub_has_cap_and_lumen():
    from cardioforger.components.ct_mesh import joint_stub as JS

    assert JS.cap_and_lumen("AO") == (176, 175) and JS.cap_and_lumen("PV1") == (183, 133)
    assert JS.is_interface_error(ValueError("PA: interface has 8 loops, expected 2"))
    assert JS.is_interface_error(ValueError("AO: interface folds at non-vessel cells"))
    assert not JS.is_interface_error(ValueError("PV1: shell folds"))
    from cardioforger.components.ct_mesh import vessel_table as VT

    assert "AO" not in [v.name for v in VT.DEFAULT.stubs]  # venous/pulmonary gates are unchanged


def test_interface_report_counts_loops_and_folds_on_a_tube_and_a_bow_tie():
    from cardioforger.components.ct_mesh import joint_stub as JS

    strip = np.array(
        [[0, 1, 4], [1, 5, 4], [1, 2, 5], [2, 6, 5], [2, 3, 6], [3, 7, 6], [3, 0, 7], [0, 4, 7]]
    )
    assert JS._edge_loops(strip) == {"interface_loops": 2, "interface_fold_edges": 0}
    fold = np.array([[0, 1, 2], [0, 1, 3], [0, 1, 4]])
    assert JS._edge_loops(fold)["interface_fold_edges"] == 1


def test_a_contract_fail_stops_the_build_and_unknowns_do_not(tmp_path):
    p = tmp_path / "gates.json"
    p.write_text(json.dumps({"contract": {"a": "pass", "b": "unknown"}, "contract_fail": {}}))
    B.stage_contract_stop(p)
    p.write_text(
        json.dumps({"contract": {"a": "fail", "b": "unknown"}, "contract_fail": {"a": "why"}})
    )
    with pytest.raises(B.ContractError, match="a"):
        B.stage_contract_stop(p)


def test_self_intersecting_boundary_faces_stop_the_build(tmp_path):
    p = tmp_path / "gates.json"
    p.write_text(json.dumps({"boundary_self_intersections": 0}))
    B.stage_crossing_gate(p)
    p.write_text(json.dumps({"boundary_self_intersections": 10}))  # the v6 build of 28 November
    with pytest.raises(B.BoundaryCrossingError, match="10 self-intersecting"):
        B.stage_crossing_gate(p)


def test_a_vein_tilt_the_bores_stage_cannot_build_is_retried_with_the_next_smaller(
    tmp_path, monkeypatch
):
    from cardioforger.components.ct_mesh import openings as O

    monkeypatch.chdir(tmp_path)
    (tmp_path / "work").mkdir()
    (tmp_path / "work" / "openings-placed.json").write_text(json.dumps({"openings": []}))
    monkeypatch.setattr(B, "_opening_rules", lambda prm: O.OpeningRules(ostia=()))
    placed_at, tried = [], []
    monkeypatch.setattr(B, "stage_openings", lambda prm, tilt_deg=None: placed_at.append(tilt_deg))

    def drill(prm):
        tried.append(len(placed_at))
        if len(tried) < 3:
            raise ValueError("rim is not a set of simple closed loops")

    monkeypatch.setattr(B, "_drill_openings", drill)
    B.stage_opening_bores({})
    assert placed_at == [30.0, 25.0] and tried == [0, 1, 2]  # the rule tilt 35, then 30, then 25
    att = json.loads((tmp_path / "work" / "openings-placed.json").read_text())["tilt_attempts"]
    assert [(a["tilt_deg"], a["built"]) for a in att] == [
        (35.0, False),
        (30.0, False),
        (25.0, True),
    ]

    monkeypatch.setattr(B, "_drill_openings", lambda prm: (_ for _ in ()).throw(RuntimeError("x")))
    with pytest.raises(RuntimeError, match="no vein tilt"):
        B.stage_opening_bores({})


def test_the_gate_summary_names_the_built_vein_tilt_and_every_refusal(tmp_path, capsys):
    p = tmp_path / "openings.json"
    B.stage_opening_summary(p)  # no record: silent
    assert capsys.readouterr().out == ""
    att = [
        dict(
            tilt_deg=35.0, built=False, error="ValueError: rim is not a set of simple closed loops"
        ),
        dict(tilt_deg=0.0, built=True),
    ]
    p.write_text(json.dumps({"vein_tilt_attempts": att}))
    B.stage_opening_summary(p)
    out = capsys.readouterr().out
    assert "built at tilt 0 deg (PERPENDICULAR" in out and "tilt 35: ValueError: rim" in out
    p.write_text(json.dumps({"vein_tilt_attempts": [dict(tilt_deg=35.0, built=True)]}))
    B.stage_opening_summary(p)
    assert "built at tilt 35 deg" in capsys.readouterr().out
