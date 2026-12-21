"""Fat chain entry point: ported reflection helpers, per-case config, stage reuse and failures.
Small synthetic inputs; the case 250 reproduction is recorded in validation/, not run here."""

import json
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("pyvista")
from cardioforger.components.ct_mesh import chain_stages as CS
from cardioforger.components.ct_mesh import joint_fat as F
from cardioforger.components.ct_mesh import joint_remesh
from cardioforger.components.ct_mesh import vessel_table as VT
from cardioforger.components.ct_mesh.fat_chain import reflection as R
from cardioforger.components.ct_mesh.fat_chain import run as C

FAT_CONFIG = Path(C.DEFAULT_CONFIG)


def test_the_fat_config_is_complete_and_valid():
    cfg = json.loads(FAT_CONFIG.read_text())
    assert set(cfg) == {
        "case",
        "tubes",
        "reflection",
        "grid",
        "shell",
        "ids",
    }
    r = cfg["reflection"]
    assert set(r) == {"rings", "aorta_margin_mm", "pa_stations_mm"}  # vessels: the vessel table
    assert set(r["rings"]) == set(VT.DEFAULT.names)
    kw = {
        k: v
        for k, v in cfg["grid"].items()
        if k not in ("end_exclusion_mm", "seeds", "coronary_groups")
    }
    F.FatParameters(**kw)  # every grid key is a FatParameters field
    assert cfg["grid"]["spacing_mm"] == 0.6
    assert set(cfg["ids"]) == {
        "cs_group",
        "cs_cap_surface_id",
        "lumen_surface_ids",
        "exterior_surface_refs",
    }


def test_boundary_faces_orient_outward_and_volume_is_signed():
    x = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]], float)
    cells = np.array([[0, 1, 2, 3]])
    faces, owner = R.boundary_faces(x, cells)
    assert faces.shape == (4, 3) and (owner == 0).all()
    assert abs(R.signed_volume_ml(x, faces) - 1 / 6 / 1000) < 1e-12


def test_face_tags_lookup_and_untagged_zero():
    tri = np.array([[0, 1, 2], [1, 2, 3]])
    tags = R.face_tags(5, np.array([[2, 1, 0], [3, 2, 1], [0, 1, 4]]), tri, np.array([160, 1]))
    assert tags.tolist() == [160, 1, 0]


def test_boundary_loops_of_a_disc():
    faces = np.array([[0, 1, 2], [0, 2, 3], [0, 3, 4], [0, 4, 1]])
    loops = R.boundary_loops(faces)
    assert len(loops) == 1 and sorted(loops[0].tolist()) == [1, 2, 3, 4]


def test_section_rim_of_a_prism_wall():
    # exterior wall of a cylinder along z: the plane z = 0.45 cuts one loop of its edges
    n = 24
    ang = np.linspace(0, 2 * np.pi, n, endpoint=False)
    ring0 = np.c_[np.cos(ang), np.sin(ang), np.zeros(n)]
    ring1 = np.c_[np.cos(ang), np.sin(ang), np.ones(n)]
    x = np.vstack([ring0, ring1])
    faces = []
    for i in range(n):
        j = (i + 1) % n
        faces += [[i, j, n + j], [i, n + j, n + i]]
    rim = R.section_rim(
        x, np.array(faces), np.array([0, 0, 0.45]), np.array([0, 0, 1.0]), iterations=0
    )
    assert rim["nodes"] == n and abs(abs(rim["normal"][2]) - 1) < 1e-9
    assert rim["planarity_max_mm"] < 1e-9


def test_reflection_files_round_trip_through_load_reflection(tmp_path):
    arrays = {"AO_ring": np.array([0, 1, 2]), "AO_beyond": np.array([5, 6, 7, 8])}
    vessels = {
        "AO": {
            "ring_point_mm": [0.0, 0.0, 1.0],
            "ring_unit_normal_away_from_heart": [0.0, 0.0, 1.0],
            "ring_nodes": 3,
            "beyond_nodes": 4,
        }
    }
    npz = R.write_reflection(tmp_path / "reflection.json", arrays, vessels, "ab" * 32)
    assert Path(npz).name == "reflection.npz"
    rings = F.load_reflection(str(tmp_path / "reflection.json"))
    assert rings[0]["name"] == "AO" and rings[0]["beyond_nodes"].tolist() == [5, 6, 7, 8]
    assert rings[0]["ring_nodes"].tolist() == [0, 1, 2]


def test_input_hash_mismatch_is_a_named_error(tmp_path):
    f = tmp_path / "heart.npz"
    f.write_bytes(b"x")
    with pytest.raises(C.FatChainError, match="does not match the config sha256"):
        CS.check_inputs({"inputs_sha256": {"heart": "0" * 64}}, {"heart": f}, C.FatChainError)
    CS.check_inputs({"inputs_sha256": {"heart": None}}, {"heart": f})  # unpinned input


def test_stage_is_reused_only_for_the_same_key_and_outputs(tmp_path):
    out = tmp_path / "o.txt"
    calls = []

    def work():
        calls.append(1)
        out.write_text("x")
        return {"n": len(calls)}

    log = []
    a = CS.stage(tmp_path, "s", "k1", [out], work, log.append)
    b = CS.stage(tmp_path, "s", "k1", [out], work, log.append)
    assert len(calls) == 1 and b["n"] == a["n"] and "reused" in log[-1]
    CS.stage(tmp_path, "s", "k2", [out], work, log.append)  # changed inputs
    assert len(calls) == 2
    out.unlink()
    CS.stage(tmp_path, "s", "k2", [out], work, log.append)  # output gone
    assert len(calls) == 3


def test_registry_without_the_heart_is_refused(tmp_path):
    heart = tmp_path / "heart.npz"
    np.savez(heart, nodes=np.zeros((4, 3)), cells=np.array([[0, 1, 2, 3]]))
    for nm in ("arterial", "venous"):
        np.savez(
            tmp_path / f"{nm}-graph.npz",
            points=np.zeros((2, 3)),
            radius=np.ones(2),
            edges=np.array([[0, 1]]),
        )
    reg = tmp_path / "registry.json"
    reg.write_text(json.dumps({"meshes": [{"mesh_sha256": "0" * 64}]}))
    cfg = json.loads(FAT_CONFIG.read_text())
    cfg["inputs_sha256"] = {}
    cpath = tmp_path / "cfg.json"
    cpath.write_text(json.dumps(cfg))
    with pytest.raises(C.FatChainError, match="no entry for this heart"):
        C.run(heart, tmp_path, reg, cpath, tmp_path / "out", log=lambda *a: None)


def test_mmgs_executable_resolution(monkeypatch, tmp_path):
    monkeypatch.setenv("CARDIAC_MMG_BIN", str(tmp_path))
    assert joint_remesh.mmgs_executable() == str(tmp_path / "mmgs_O3")
    monkeypatch.delenv("CARDIAC_MMG_BIN")
    monkeypatch.setenv("PATH", str(tmp_path))
    monkeypatch.setitem(__import__("sys").modules, "mmgpy", None)  # not installed
    with pytest.raises(RuntimeError, match="mmgs_O3 not found"):
        joint_remesh.mmgs_executable()
