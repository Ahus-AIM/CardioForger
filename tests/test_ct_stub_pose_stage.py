"""Stub pose stage: unchanged heart byte for byte, refusals named, gates compared with the fit."""

import json

import numpy as np
import pytest

from cardioforger.components.ct_mesh import coronary_graph as G
from cardioforger.components.ct_mesh import coronary_seat_check as S
from cardioforger.components.ct_mesh import stub_pose_stage as SP


def _heart_file(tmp_path):
    path = tmp_path / "fitted.npz"
    np.savez(path, nodes=np.zeros((2, 3)), cells=np.zeros((1, 4), int))
    return path


@pytest.fixture
def ring(monkeypatch):
    fake = dict(c=[0.0, 0, 0], axis=[0.0, 0, 1.0], r_in=4.15, margin_mm=0.15)
    monkeypatch.setattr(SP, "inherited_ring", lambda heart, **k: fake)
    monkeypatch.setattr(S, "solid_field_near", lambda *a, **k: None)
    return fake


def test_a_free_inherited_ring_returns_the_heart_byte_for_byte(tmp_path, ring, monkeypatch):
    monkeypatch.setattr(SP.P, "ring_exit_clearance", lambda *a, **k: 0.2)
    path = _heart_file(tmp_path)
    record = SP.run(path, tmp_path / "out", log=lambda *a: None)
    assert record["outcome"] == "unchanged" and record["inherited_exit_clearance_mm"] == 0.2
    assert (tmp_path / "out" / "heart.npz").read_bytes() == path.read_bytes()
    saved = json.loads((tmp_path / "out" / "stub-pose.json").read_text())
    assert saved["heart_sha256"] == record["heart_sha256"] and saved["peak_memory_gb"] > 0


def test_a_blocked_ring_without_a_pose_is_a_named_refusal_with_its_record(
    tmp_path, ring, monkeypatch
):
    monkeypatch.setattr(SP.P, "ring_exit_clearance", lambda *a, **k: -3.0)

    def refuse(*a, **k):
        raise SP.StubPoseError("pose", "no stub pose has a free exit", dict(tried=[1, 2]))

    monkeypatch.setattr(SP, "choose_pose_for_fitted_heart", refuse)
    with pytest.raises(SP.StubPoseError, match="pose") as refusal:
        SP.run(_heart_file(tmp_path), tmp_path / "out", log=lambda *a: None)
    assert refusal.value.numbers["tried"] == [1, 2]
    saved = json.loads((tmp_path / "out" / "stub-pose.json").read_text())
    assert saved["outcome"] == "refused: pose" and saved["inherited_exit_clearance_mm"] == -3.0
    assert not (tmp_path / "out" / "heart.npz").exists()  # the caller keeps the inherited stub


def test_a_blocked_ring_with_a_pose_replaces_the_heart_after_the_gates(tmp_path, ring, monkeypatch):
    monkeypatch.setattr(SP.P, "ring_exit_clearance", lambda *a, **k: -3.0)
    new = dict(nodes=np.ones((3, 3)), cells=np.zeros((1, 4), int))

    def choose(heart, record, **k):
        record["stub_stage"] = dict(end_ring=dict(c=[0, 0, 0]), bore_centre_out_mm=[1, 1, 1])
        return new

    monkeypatch.setattr(SP, "choose_pose_for_fitted_heart", choose)
    monkeypatch.setattr(SP, "heart_gates", lambda before, after, **k: (dict(ok=True), []))
    monkeypatch.setattr(SP, "bore_records", lambda heart, **k: [dict(inscribed_radius_mm=1.0)])
    record = SP.run(_heart_file(tmp_path), tmp_path / "out", log=lambda *a: None)
    assert record["outcome"] == "new stub pose" and record["heart_out_sha256"]
    assert np.array_equal(np.load(tmp_path / "out" / "heart.npz")["nodes"], new["nodes"])
    written = json.loads((tmp_path / "out" / "bores.json").read_text())
    assert written["bores"][0]["inscribed_radius_mm"] == 1.0
    assert written["mesh_sha256"] == record["heart_out_sha256"]
    stub = json.loads((tmp_path / "out" / "cs_stub.json").read_text())
    assert stub["end_ring"]["c"] == [0, 0, 0] and stub["mesh_sha256"] == record["heart_out_sha256"]
    monkeypatch.setattr(SP, "heart_gates", lambda before, after, **k: (dict(), ["bore_throats"]))
    with pytest.raises(SP.StubPoseError, match="heart gates failed: bore_throats"):
        SP.run(_heart_file(tmp_path), tmp_path / "out2", log=lambda *a: None)


def _measures(**changes):
    base = dict(
        contract_failed=[], inverted_cells=0, below_floor_cells=0, crossing_faces=0,
        bore_throats_mm=[1.02, 1.07],
    )  # fmt: skip
    return base | changes


def test_the_heart_gates_compare_with_the_heart_as_fitted(monkeypatch):
    heart = dict(nodes=np.zeros((2, 3)), vessel_end_nodes=np.array([0]))
    other = dict(heart)
    shifted = dict(nodes=np.ones((2, 3)), vessel_end_nodes=np.array([0]))

    def gates(before, after, new, old=None):
        monkeypatch.setattr(
            SP, "_measures", lambda h, *a, **k: (old or _measures()) if h is before else new
        )
        return SP.heart_gates(before, after)

    same = gates(heart, other, _measures())
    assert same[1] == []
    # a gate the fit already withheld on is not this stage's: only new failures count
    withheld = _measures(contract_failed=["epicardium_covers_outer_myocardium"], crossing_faces=9)
    assert gates(heart, other, withheld, old=withheld)[1] == []
    worse = gates(heart, other, _measures(inverted_cells=1, contract_failed=["element_quality"]))
    assert worse[1] == ["inverted_cells", "contract"]
    assert "bore_throats" in gates(heart, other, _measures(bore_throats_mm=[1.02, 1.05]))[1]
    assert "vessel_ends" in gates(heart, shifted, _measures())[1]


def test_a_missing_pre_stub_mesh_names_its_package(tmp_path, monkeypatch):
    from cardioforger.core.artifacts import PackageMissing

    monkeypatch.setenv("CARDIOFORGER_DATA", str(tmp_path))
    with pytest.raises(PackageMissing, match="tagged-before-cs-stub"):
        SP._input(SP.PRESTUB)


def test_a_box_cut_from_the_mask_has_the_distances_of_the_whole_grid_near_its_centre():
    solid = np.zeros((60, 60, 60), bool)
    solid[10:20, 10:50, 10:50] = True
    solid[40:50, 25:35, 25:35] = True
    full = G.SolidField([0, 0, 0], 0.5, solid, max_distance_mm=6.0)
    box = S.crop_field([0, 0, 0], 0.5, solid, [15.0, 15.0, 15.0], 10.0, 6.0)
    probe = np.array(
        [[15.0, 15.0, 15.0], [12.0, 14.0, 16.0], [22.0, 18.0, 13.0], [8.0, 15.0, 15.0]]
    )
    assert np.allclose(box(probe), full(probe), atol=1e-6)
    assert box.sd.shape[0] < full.sd.shape[0]


def test_measure_only_records_the_clearance_and_writes_no_heart(tmp_path, ring, monkeypatch):
    monkeypatch.setattr(SP.P, "ring_exit_clearance", lambda *a, **k: -3.0)
    record = SP.run(_heart_file(tmp_path), tmp_path / "out", measure_only=True, log=lambda *a: None)
    assert record["outcome"] == "measured only" and record["inherited_exit_clearance_mm"] == -3.0
    assert not (tmp_path / "out" / "heart.npz").exists()


def test_the_stage_pins_are_the_hashes_of_the_packaged_template_and_pre_stub_mesh():
    from cardioforger.components.ct_mesh import ct_inputs as pack

    mesh = {e["name"]: e["sha256"] for e in pack.verify(kind="mesh")["files"]}
    assert mesh["joint-vessels-v5-cs.npz"].startswith(SP.TEMPLATE[1])
    assert mesh["tagged-before-cs-stub.npz"].startswith(SP.PRESTUB[1])
    assert SP.TEMPLATE[0] == "data/ct250-mesh/joint-vessels-v5-cs.npz"
    assert SP.PRESTUB[0] == "data/ct250-mesh/tagged-before-cs-stub.npz"


def _stub_heart(orientation):
    """A heart with a stub end cap: 8 rim nodes on a circle of radius 4.5 in the plane z = 0
    (inscribed radius 4.157), a fan of cap triangles, and stub cells behind it (z < 0)."""
    angles = np.arange(8) * np.pi / 4
    rim = np.c_[4.5 * np.cos(angles), 4.5 * np.sin(angles), np.zeros(8)]
    behind = np.array([[0, 0, -6.0], [1, 0, -7.0], [0, 1, -7.0], [-1, -1, -7.0]])
    nodes = np.vstack([rim, [[0, 0, 0.0]], behind]) * 1e-3
    fan = [[8, k, (k + 1) % 8] for k in range(8)]
    triangles = np.array(fan if orientation > 0 else [t[::-1] for t in fan])
    heart = dict(
        nodes=nodes,
        cells=np.array([[9, 10, 11, 12]]),
        groups=np.array(["CS"]),
        triangles=triangles,
    )
    ring_edges = np.array([[k, (k + 1) % 8] for k in range(8)])
    cap = dict(surface_id=187, rim=ring_edges, triangles=np.arange(8))
    return heart, cap


@pytest.mark.parametrize("orientation", [1, -1])
def test_the_inherited_ring_is_read_from_the_stub_cap_with_its_axis_out_of_the_stub(
    monkeypatch, orientation
):
    heart, cap = _stub_heart(orientation)
    monkeypatch.setattr(SP.Bo, "find_bores", lambda mesh, prm, **k: [])
    monkeypatch.setattr(SP.C, "caps", lambda mesh, **k: [cap])
    ring = SP.inherited_ring(heart)
    assert np.allclose(ring["c"], [0, 0, 0], atol=1e-9)
    assert np.allclose(ring["axis"], [0, 0, 1], atol=1e-9)  # away from the cells at z < 0
    assert ring["r_in"] == pytest.approx(4.5 * np.cos(np.pi / 8), rel=1e-6)
    monkeypatch.setattr(SP.C, "caps", lambda mesh, **k: [cap, cap])  # a second cap that is no bore
    with pytest.raises(SP.StubPoseError, match="stub"):
        SP.inherited_ring(heart)


def test_the_pose_search_repairs_the_unfitted_pre_stub_mesh_before_it_moves_the_fit_onto_it(
    tmp_path, monkeypatch
):
    from cardioforger.components.ct_mesh import volume_gate

    cells, labels, triangles = np.zeros((1, 4), int), np.zeros(1, int), np.zeros((1, 3), int)
    template = dict(nodes=np.zeros((3, 3)), cells=cells, labels=labels, triangles=triangles)
    pre = dict(template, nodes=np.full((3, 3), 5.0))
    fitted = dict(template, nodes=np.full((3, 3), 9.0), vessel_end_nodes=np.array([0]))
    np.savez(tmp_path / "template.npz", **template)
    np.savez(tmp_path / "pre.npz", **pre)
    order = []

    def repair(mesh, work, remesh, **kw):
        order.append(("repair", float(mesh["nodes"][0, 0])))
        return dict(mesh, nodes=mesh["nodes"] + 1.0), dict(repaired=[])

    def transfer(pre_nodes, template_nodes, fitted_nodes):
        order.append(("transfer", float(pre_nodes[0, 0])))
        return np.asarray(fitted_nodes), dict(shared_nodes=3, interpolated=[])

    def choose(mesh, field, build, parameters, **kw):
        order.append(("choose", float(mesh["nodes"][0, 0])))
        return dict(mesh), dict(end_ring={}, min_gated_gap_mm=1.0), dict(chosen={}, tried=[])

    monkeypatch.setattr(volume_gate, "repair_clusters", repair)
    monkeypatch.setattr(SP.T, "transfer", transfer)
    monkeypatch.setattr(SP.P, "choose_stub_pose", choose)
    monkeypatch.setattr(
        SP.Bo, "find_bores", lambda mesh, prm, **k: [dict(radius_mm=1.0, c_out=np.zeros(3))]
    )
    monkeypatch.setattr(S, "solid_field_near", lambda *a, **k: None)
    record = dict(seconds={})
    SP.choose_pose_for_fitted_heart(
        fitted, record, template=tmp_path / "template.npz", prestub=tmp_path / "pre.npz",
        log=lambda *a: None,
    )  # fmt: skip
    # the release order is stub, then repair; here the repair of the unfitted mesh comes first
    # (5 -> 6), the transfer receives the repaired nodes, the stub stage the fitted ones, and the
    # repair of the stubbed mesh runs again last
    assert order == [("repair", 5.0), ("transfer", 6.0), ("choose", 9.0), ("repair", 9.0)]
