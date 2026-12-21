"""Pipeline driver of the CT mesh stages on a small analytic shell (no external data)."""

import json

import numpy as np
import pytest

from cardioforger.components.ct_mesh import fibres_validation as V
from cardioforger.components.ct_mesh import pipeline

SETTINGS = """<settings>M</settings>
<Mesh><Type>T4</Type><Format>Tetgen</Format><Tetgen><Unit>1e-3</Unit>
<Nodes>../tetgen/heartT4.node</Nodes><Elements>../tetgen/heartT4.ele</Elements>
<Surfaces>../tetgen/heartT4.sur</Surfaces><Bases>../tetgen/heartT4.bases</Bases></Tetgen></Mesh>
<Materials>
<Mat_Default><Density>1082</Density><Usyk><a>880</a><bff>8</bff><bss>6</bss><bnn>3</bnn><bfs>12</bfs><bfn>3</bfn><bns>3</bns><k>650e3</k></Usyk></Mat_Default>
<Mat_31><Type>Usyk</Type><Usyk><aScale>0.042</aScale><bScale>3.55</bScale></Usyk></Mat_31>
<Mat_37><Type>NeoHooke</Type><NeoHooke><a>1e6</a><k>650e3</k></NeoHooke></Mat_37>
<Mat_60><Type>NeoHooke</Type><NeoHooke><a>1e4</a><k>1e3</k></NeoHooke></Mat_60>
<Mat_61><Type>NeoHooke</Type><NeoHooke><a>1e4</a><k>650e3</k></NeoHooke></Mat_61>
</Materials>
<Solver><Plugins><LoadUnloadedState>true</LoadUnloadedState></Plugins></Solver>
<Plugins><LoadUnloadedState><unloadedNodes>../tetgen/UnloadedState_Final.node</unloadedNodes>
<inflatedNodes>../tetgen/InflatedState.node</inflatedNodes></LoadUnloadedState></Plugins>
"""


@pytest.fixture(scope="module")
def built(tmp_path_factory):
    root = tmp_path_factory.mktemp("built")
    nodes, cells, labels, triangles, ids = V.spheroid_phantom(500, 4)
    labels = np.where(labels == 34, 37, labels)  # the ring is the mitral ring (pad landmark)
    # an older cut-annulus surface 159 on the ring's boundary faces
    ring_nodes = np.unique(cells[labels == 37])
    cut = triangles[np.isin(triangles, ring_nodes).all(axis=1) & (ids == 160)][:6]
    triangles = np.vstack([triangles, cut])
    ids = np.concatenate([ids, np.full(len(cut), 159)])
    folder = root / "case7"
    folder.mkdir()
    np.savez(
        folder / "mesh.npz",
        nodes=nodes,
        cells=cells,
        labels=labels,
        triangles=triangles,
        surface_ids=ids,
        closure_copy=np.zeros(len(ids), bool),
    )
    settings = root / "template.xml"
    settings.write_text(SETTINGS)
    return folder / "mesh.npz", settings, len(cut)


def test_loader_replaces_surface_159_by_vessel_end_nodes(built):
    path, _, count = built
    arrays, note = pipeline.load_built_mesh(path)
    assert note["surface_159_triangles_removed"] == count > 0
    assert 159 not in set(arrays["surface_ids"])
    assert len(arrays["vessel_end_nodes"]) >= 3
    assert "derived" in note["vessel_end_nodes"]


def test_pipeline_runs_every_stage_and_records_the_contract_result(built, tmp_path):
    path, settings, _ = built
    record = pipeline.run_case(
        path, tmp_path / "out", settings, log=lambda *_: None, ep=False, unload=False
    )
    assert record["ok"], {k: v for k, v in record["stages"].items() if v["status"] != "ok"}
    assert list(record["stages"]) == [
        "load",
        "fibres",
        "contract_candidate",
        "pad",
        "unload",
        "contract",
        "export",
        "prepare_case",
        "load_case",
        "ep",
        "coupled_heart",
        "preflight",
    ]
    assert record["stages"]["ep"]["status"] == "skipped"
    assert record["stages"]["unload"]["status"] == "skipped"
    fields = np.load(tmp_path / "out/fibres.npz")
    assert {"node_d_lv", "node_d_rv", "node_lv_fraction"} <= set(fields.files)
    # one ventricle and a ring: far from a whole heart, and the contract says so
    assert not record["contract"]["passed"] and record["contract"]["failed"]
    assert record["fibres"]["quality"]["max_orthonormality_error"] < 1e-10
    assert record["fibres"]["quality"]["n_left_handed"] == 0
    lv = record["fibres"]["helix_rule"]["lv"]
    assert lv["helix_median_endo_deg"] > 45 and lv["helix_median_epi_deg"] < -45
    assert lv["sheet_column_dot_transmural_median"] > 0.97
    assert record["export"]["load_unloaded_state"] is False
    assert record["export"]["material_labels_written"] == [31, 37, 60, 61]
    assert record["pad"]["pad"]["cells"] > 0 and record["pad"]["pad"]["fixed_pad_nodes"] > 0
    assert (tmp_path / "out/pad_mesh.npz").is_file()
    assert "surface_161_pad_face" not in record["contract"]["failed"]
    assert "pad_present" not in record["contract"]["failed"]
    assert record["case"]["labels"] == [31, 37, 60, 61]
    assert 161 in record["case"]["surfaces"]
    assert record["case"]["load_case"] == "ok" and record["case"]["fixed_nodes"] >= 3
    assert record["case"]["start_equals_reference_nodes"] is True
    assert record["case"]["start_equals_ct_nodes"] is True
    saved = json.loads((tmp_path / "out/pipeline.json").read_text())
    assert saved["case"]["cells"] == record["mesh_size_with_pad"]["cells"]
    assert record["mesh_size_with_pad"]["cells"] > record["mesh_size"]["cells"]
    assert (tmp_path / "out/export/tetgen/heartT4.sur").is_file()


def test_stop_after_pad_ends_the_record_before_unload_export_and_launch(built, tmp_path):
    path, settings, _ = built
    record = pipeline.run_case(
        path, tmp_path / "out", settings, log=lambda *_: None, stop_after="pad"
    )
    assert list(record["stages"]) == ["load", "fibres", "contract_candidate", "pad"]
    assert record["ok"] and record["stopped_after"] == "pad"
    assert (tmp_path / "out/pad_mesh.npz").is_file()
    assert not (tmp_path / "out/export").exists()
    assert not record["launch_gate"]["allowed"]  # the gate names the stages that did not run


# ----------------------------------------------------------------------------- pad reuse
def _pad_stage(built, root, name, **options):
    path, settings, _ = built
    return pipeline.run_case(
        path, root / name, settings, log=lambda *_: None, stop_after="pad", **options
    )


def test_a_pad_stage_records_its_key_and_the_sha256_of_its_files(built, tmp_path):
    record = _pad_stage(built, tmp_path, "a")
    piece = record["pieces"]["pad"]
    assert set(piece["key"]["parts"]) == {
        "mesh_arrays_sha256",
        "vessel_table_sha256",
        "material_labels",
        "fibre_parameters",
        "pad_parameters",
        "legacy",
        "implementation_sha256",
    }
    assert piece["key"]["parts"]["vessel_table_sha256"] == "none"
    assert set(piece["outputs"]) == {"pad_mesh.npz", "fibres.npz", "contract_candidate.json"}
    assert "pad_reuse" not in record  # without --reuse-from nothing is added or changed


def test_a_matching_earlier_pad_is_taken_byte_for_byte_and_the_stage_record_says_so(
    built, tmp_path
):
    first = _pad_stage(built, tmp_path, "a")
    second = _pad_stage(built, tmp_path, "b", reuse_from=[tmp_path / "a"])
    assert second["pad_reuse"]["used"] is True, second["pad_reuse"]
    for name in ("fibres", "contract_candidate", "pad"):
        assert second["stages"][name]["reused_from"] == str(tmp_path / "a")
        assert second["stages"][name]["seconds_when_computed"] == first["stages"][name]["seconds"]
    assert second["pieces"]["pad"]["outputs"] == first["pieces"]["pad"]["outputs"]
    assert second["pieces"]["pad"]["key"] == first["pieces"]["pad"]["key"]
    for name in ("pad_mesh.npz", "fibres.npz", "contract_candidate.json"):
        assert (tmp_path / "b" / name).read_bytes() == (tmp_path / "a" / name).read_bytes()
    saved = [json.loads((tmp_path / name / "pipeline.json").read_text()) for name in "ab"]
    for key in ("fibres", "contract_candidate", "pad", "mesh_size_with_pad"):
        assert saved[1][key] == saved[0][key]
    assert second["launch_gate"]["reasons"] == first["launch_gate"]["reasons"]


def test_the_rebuilt_padded_mesh_equals_the_pad_stages_own_with_and_without_fat(built, tmp_path):
    from cardioforger.components.ct_mesh import contract as C
    from cardioforger.components.ct_mesh import pad, pad_reuse

    path, _, _ = built
    arrays, _ = pipeline.load_built_mesh(path)
    labels = arrays["labels"].copy()
    basis = np.random.default_rng(0).normal(size=(len(labels), 3, 3))
    for fat in (False, True):
        lab = labels.copy()
        if fat:
            lab[:: max(len(lab) // 7, 1)] = C.FAT  # some cells are epicardial fat
        mesh = C.CandidateMesh(
            arrays["nodes"],
            arrays["cells"],
            lab,
            arrays["triangles"],
            arrays["surface_ids"],
            basis,
            vessel_end_nodes=arrays["vessel_end_nodes"],
            source="x",
        )
        direct = pad.build_pad(mesh).mesh
        folder = tmp_path / f"fat{fat}"
        folder.mkdir()
        np.savez_compressed(
            folder / "pad_mesh.npz",
            nodes=direct.nodes,
            cells=direct.cells,
            labels=direct.labels,
            triangles=direct.triangles,
            surface_ids=direct.surface_ids,
            markers=direct.markers,
        )
        rebuilt = pad_reuse.rebuild_padded(mesh, folder)
        for field in ("nodes", "cells", "labels", "triangles", "surface_ids", "basis", "markers"):
            assert np.array_equal(getattr(rebuilt, field), getattr(direct, field)), (fat, field)
        assert rebuilt.source == direct.source and rebuilt.unloaded is None
        assert np.array_equal(rebuilt.vessel_end_nodes, direct.vessel_end_nodes)


def test_anything_that_differs_or_is_unknown_recomputes_and_names_why(built, tmp_path):
    from cardioforger.components.ct_mesh import pad

    _pad_stage(built, tmp_path, "a")
    other = _pad_stage(
        built,
        tmp_path,
        "b",
        reuse_from=[tmp_path / "a"],
        pad_parameters=pad.PadParameters(thickness_m=0.012),
    )
    assert other["pad_reuse"]["used"] is False
    (why,) = other["pad_reuse"]["folders"]
    assert why["reason"] == "inputs differ" and why["differs"] == ["pad_parameters"]
    assert "reused_from" not in other["stages"]["pad"]  # recomputed
    missing = _pad_stage(built, tmp_path, "c", reuse_from=[tmp_path / "nowhere"])
    assert missing["pad_reuse"]["used"] is False
    assert missing["pad_reuse"]["folders"][0]["reason"] == "unknown: no pipeline.json"
    old = json.loads((tmp_path / "a/pipeline.json").read_text())
    del old["pieces"]  # an earlier record that holds no key is unknown, never a match
    (tmp_path / "a/pipeline.json").write_text(json.dumps(old))
    unknown = _pad_stage(built, tmp_path, "d", reuse_from=[tmp_path / "a"])
    assert unknown["pad_reuse"]["used"] is False
    assert unknown["pad_reuse"]["folders"][0]["reason"] == "unknown: no record of the piece"


def test_the_pad_key_follows_the_pad_inputs_and_implementation_not_the_rest(
    built, tmp_path, monkeypatch
):
    from cardioforger.components.ct_mesh import pad_reuse, piece_reuse

    path, settings, _ = built
    first = _pad_stage(built, tmp_path, "a")
    # a solver setting (the Usyk stiffness of a chamber) and the whole settings file change:
    # the pad is a function of neither, its key and its reuse are unchanged
    stiffer = tmp_path / "stiffer.xml"
    stiffer.write_text(SETTINGS.replace("<a>880</a>", "<a>1320</a>"))
    assert stiffer.read_bytes() != settings.read_bytes()
    reused = pipeline.run_case(
        path,
        tmp_path / "b",
        stiffer,
        log=lambda *_: None,
        stop_after="pad",
        reuse_from=[tmp_path / "a"],
    )
    assert reused["pad_reuse"]["used"] is True
    assert reused["pieces"]["pad"]["key"]["key"] == first["pieces"]["pad"]["key"]["key"]
    # the label set of the settings is an input of the candidate contract
    fewer = tmp_path / "fewer.xml"
    fewer.write_text(SETTINGS.replace("<Mat_61>", "<Mat_62>").replace("</Mat_61>", "</Mat_62>"))
    key = pad_reuse.pad_key(path, fewer, None, *_pad_arguments())
    assert key["key"] != first["pieces"]["pad"]["key"]["key"]
    assert piece_reuse.differing_parts(first["pieces"]["pad"]["key"], key) == ["material_labels"]
    # the implementation of the pad is an input; the commit and the rest of the source tree are not
    monkeypatch.setattr(
        pad_reuse, "IMPLEMENTATION", {**pad_reuse.IMPLEMENTATION, "roots": ("fibres",)}
    )
    other = pad_reuse.pad_key(path, settings, None, *_pad_arguments())
    assert piece_reuse.differing_parts(first["pieces"]["pad"]["key"], other) == [
        "implementation_sha256"
    ]


def _pad_arguments():
    from cardioforger.components.ct_mesh import fibres as fibres_module

    return fibres_module.FibreParameters(), None, False


def test_changed_files_do_not_match(built, tmp_path):
    _pad_stage(built, tmp_path, "a")
    with (tmp_path / "a" / "pad_mesh.npz").open("ab") as stream:
        stream.write(b"x")
    damaged = _pad_stage(built, tmp_path, "c", reuse_from=[tmp_path / "a"])
    assert damaged["pad_reuse"]["used"] is False
    assert "stages" not in damaged["pad_reuse"]


def test_missing_material_block_is_a_recorded_stage_failure(built, tmp_path):
    path = built[0]
    bad = tmp_path / "bad.xml"
    bad.write_text(SETTINGS.replace("<Mat_37>", "<Mat_99>").replace("</Mat_37>", "</Mat_99>"))
    record = pipeline.run_case(
        path, tmp_path / "out", bad, log=lambda *_: None, ep=False, unload=False
    )
    assert record["stages"]["export"]["status"] == "failed"
    assert "Mat_<label>" in record["stages"]["export"]["error"]
    assert "prepare_case" not in record["stages"]
    assert record["ok"] is False


def test_ep_and_coupled_stages_are_recorded_and_a_failure_does_not_stop_the_cohort(
    built, tmp_path, monkeypatch
):
    path, settings, _ = built
    calls = []

    def fake_prepare(run_dir, output, **options):
        calls.append((run_dir.name, options["level"]))
        if len(calls) == 1:
            return {"status": "failed", "failure": {"error": "RuntimeError: EP broke"}}
        return {"status": "ok", "level": options["level"], "seconds": 1.0}

    def fake_construct(run_dir, ep_dir, device):
        return None, {
            "status": "failed",
            "failure": {"error": "ValueError: unstable", "where": ["a:1 f", "b:2 g"]},
        }

    monkeypatch.setattr(pipeline.ep_module, "prepare_ep", fake_prepare)
    monkeypatch.setattr(pipeline.ep_check_module, "construct_coupled", fake_construct)
    rows = pipeline.run_cohort(
        {"a": path, "b": path},
        tmp_path / "cohort",
        settings,
        log=lambda *_: None,
        ep_level=2,
        unload=False,
    )
    a, b = rows
    assert a["stages"]["ep"] == "failed" and a["stages"]["coupled_heart"] == "skipped"
    assert b["stages"]["ep"] == "ok" and b["stages"]["coupled_heart"] == "failed"
    assert "unstable" in b["coupled_failure"]
    assert calls == [("a", 2), ("b", 2)]
    saved = json.loads((tmp_path / "cohort/a/pipeline.json").read_text())
    assert "EP broke" in saved["stages"]["ep"]["error"] and saved["ok"] is False


def test_a_variant_takes_the_ep_geometry_for_another_cycle_length_and_the_whole_ep_for_the_same(
    built, tmp_path, monkeypatch
):
    """The cycle length enters the key of the whole electrical preparation but not the one of its
    geometry: a rate variant takes the geometry and makes the rest, the same cycle takes everything,
    another level takes nothing."""
    from cardioforger.components.ct_mesh import ep as ep_module

    path, settings, _ = built
    source = tmp_path / "ep-source"
    (source / "source/JPhys/materialFiles").mkdir(parents=True)
    (source / "source/JPhys/settings").mkdir(parents=True)
    (source / "source/cell-fixtures").mkdir(parents=True)
    (source / "source/JPhys/materialFiles/materialIntra.def").write_text("m")
    (source / "source/JPhys/settings/IV.aclt").write_text("s")
    monkeypatch.setattr(ep_module, "DEFAULT_SOURCE", source)
    calls = []

    def fake_prepare(run_dir, output, **options):
        calls.append({"output": output, "level": options["level"], "geometry": options["geometry"]})
        for folder in ep_module.GEOMETRY_FOLDERS:
            (output / folder).mkdir(parents=True)
            (output / folder / "file.bin").write_bytes(folder.encode())
        record = {
            "status": "ok",
            "level": options["level"],
            "seconds": 3.0,
            "chain": {"seconds": {}},
        }
        (output / "ep.json").write_text(json.dumps(record))
        return record

    monkeypatch.setattr(ep_module, "prepare_ep", fake_prepare)
    monkeypatch.setattr(
        pipeline.ep_check_module, "launch_validity", lambda *a, **k: {"status": "ok"}
    )
    monkeypatch.setattr(pipeline.ep_check_module, "construct_coupled", lambda *a, **k: (None, {}))

    def run(name, level=1, **options):
        return pipeline.run_case(
            path,
            tmp_path / name,
            settings,
            log=lambda *_: None,
            unload=False,
            ep_level=level,
            **options,
        )

    first = run("a")
    assert calls[-1]["geometry"] is None
    assert set(first["pieces"]) >= {"ep", "ep_geometry"}
    assert "reused_from" not in first["pieces"]["ep_geometry"]
    # another cycle length: the whole key differs, the geometry key does not
    faster = run("b", reuse_from=[tmp_path / "a"], cycle_length_s=0.6)
    assert calls[-1]["geometry"] == tmp_path / "a/ep"
    assert faster["ep_reuse"]["used"] is False and faster["ep_reuse"]["geometry"]["used"] is True
    assert faster["pieces"]["ep"]["key"]["key"] != first["pieces"]["ep"]["key"]["key"]
    assert (
        faster["pieces"]["ep_geometry"]["key"]["key"]
        == first["pieces"]["ep_geometry"]["key"]["key"]
    )
    assert faster["pieces"]["ep_geometry"]["reused_from"] == str(tmp_path / "a")
    assert faster["pieces"]["ep_geometry"]["seconds_when_computed"] is not None
    # the same cycle length takes everything and calls nothing
    count = len(calls)
    same = run("c", reuse_from=[tmp_path / "a"])
    assert len(calls) == count and same["ep_reuse"]["used"] is True
    assert same["pieces"]["ep_geometry"]["reused_from"] == str(tmp_path / "a")
    # another level is another mesh: nothing is taken, and the reasons say what differs
    other = run("d", level=2, reuse_from=[tmp_path / "a"], cycle_length_s=0.6)
    assert calls[-1]["geometry"] is None and calls[-1]["level"] == 2
    assert other["ep_reuse"]["geometry"]["used"] is False
    (why,) = other["ep_reuse"]["geometry"]["folders"]
    assert why["reason"] == "inputs differ" and why["differs"] == ["level"]
    # a geometry folder changed after the record is not taken
    (tmp_path / "a/ep/prepared/mapping/file.bin").write_bytes(b"changed")
    damaged = run("e", reuse_from=[tmp_path / "a"], cycle_length_s=0.6)
    assert calls[-1]["geometry"] is None and damaged["ep_reuse"]["geometry"]["used"] is False


PREFLIGHT_PASSED = {"passed": True, "target_time_s": 0.26, "last_time_s": 0.26, "steps": 260}


def _launch_stubs(monkeypatch, validity, first_interval, preflight=PREFLIGHT_PASSED):
    calls = []
    monkeypatch.setattr(
        pipeline,
        "run_preflight_launch",
        lambda *a, **k: calls.append(a) or dict(preflight),
    )
    monkeypatch.setattr(
        pipeline.ep_module, "prepare_ep", lambda *a, **k: {"status": "ok", "level": 1}
    )
    if isinstance(validity, Exception):

        def fake_validity(*a, **k):
            raise validity

        monkeypatch.setattr(pipeline.ep_check_module, "launch_validity", fake_validity)
    else:
        monkeypatch.setattr(pipeline.ep_check_module, "launch_validity", lambda *a, **k: validity)
    monkeypatch.setattr(
        pipeline.ep_check_module,
        "construct_coupled",
        lambda *a: (object(), {"status": "constructed"}),
    )
    monkeypatch.setattr(
        pipeline.ep_check_module, "first_step_finite", lambda *a: dict(first_interval)
    )
    return calls


GOOD_INTERVAL = {"voltage_non_finite_after_first_interval": 0}


def test_a_launch_that_would_hard_stop_is_a_failed_stage_not_constructed(
    built, tmp_path, monkeypatch
):
    path, settings, _ = built
    validity = {
        "reference_invalid": 229,
        "current_invalid": 229,
        "launch_would_stop": True,
        "reasons": ["229 EP cells have a non-positive reference volume"],
    }
    _launch_stubs(monkeypatch, validity, {"voltage_non_finite_after_first_interval": 333384})
    record = pipeline.run_case(path, tmp_path / "bad", settings, log=lambda *_: None, unload=False)
    stage = record["stages"]["coupled_heart"]
    assert stage["status"] == "failed" and "launch would stop" in stage["error"]
    assert "229 EP cells" in stage["error"] and "333384 non-finite voltages" in stage["error"]
    assert record["coupled_heart"]["status"] == "launch_invalid"
    assert record["coupled_heart"]["constructed"] is True
    assert record["ep_launch_validity"]["reference_invalid"] == 229 and record["ok"] is False
    row = pipeline.summary_row("bad", record)
    assert row["coupled_heart"] == "launch_invalid" and row["ep_reference_invalid"] == 229


def test_a_valid_launch_stays_constructed_and_an_unavailable_check_is_not_a_pass(
    built, tmp_path, monkeypatch
):
    path, settings, _ = built
    good = {"reference_invalid": 0, "current_invalid": 3, "launch_would_stop": False, "reasons": []}
    _launch_stubs(monkeypatch, good, GOOD_INTERVAL)
    record = pipeline.run_case(path, tmp_path / "good", settings, log=lambda *_: None, unload=False)
    assert record["stages"]["coupled_heart"]["status"] == "ok"
    assert record["coupled_heart"]["status"] == "constructed"
    assert record["ep_launch_validity"]["current_invalid"] == 3
    _launch_stubs(monkeypatch, OSError("no mapping"), GOOD_INTERVAL)
    record = pipeline.run_case(
        path, tmp_path / "unknown", settings, log=lambda *_: None, unload=False
    )
    assert record["ep_launch_validity"]["status"] == "unavailable"
    assert record["stages"]["coupled_heart"]["status"] == "failed"
    assert "unknown" in record["stages"]["coupled_heart"]["error"]


def test_an_exception_outside_the_stages_is_recorded_per_case(built, tmp_path, monkeypatch):
    path, settings, _ = built

    def boom(*args, **kwargs):
        raise OSError("disk full")

    monkeypatch.setattr(pipeline, "run_case", boom)
    rows = pipeline.run_cohort(
        {"a": path}, tmp_path / "c2", settings, log=lambda *_: None, unload=False
    )
    assert rows[0]["stages"] == {"run_case": "failed"}


def _fake_unload(converged, p99=0.004, maximum=0.02):
    from cardioforger.components.ct_mesh import unload as unload_module

    calls = []

    def fake(case_dir, settings, **options):
        calls.append(options)
        with np.load(case_dir / "case.npz") as data:
            x = data["nodes"].astype(float)
        moved = x.copy()
        moved[:, 2] -= 1e-4  # an arbitrary unloaded state: only the bookkeeping is tested
        row = {
            "iteration": 0,
            "p99_mm": p99,
            "max_mm": maximum,
            "mean_mm": 0.001,
            "omega": 1.0,
            "load_complete": converged,
            "load_reached_fraction": 1.0 if converged else 0.8,
        }
        return unload_module.UnloadResult(
            unloaded=moved,
            inflated=x,
            converged=converged,
            history=[row],
            summary={"min_det_F_ct_to_unloaded": 0.9},
        )

    return fake, calls


def test_unload_stage_exports_both_states_and_makes_the_reference_check_real(
    built, tmp_path, monkeypatch
):
    from cardioforger.components.ct_mesh import unload as unload_module

    path, settings, _ = built
    fake, calls = _fake_unload(True)
    monkeypatch.setattr(unload_module, "unload", fake)
    record = pipeline.run_case(path, tmp_path / "out", settings, log=lambda *_: None, ep=False)
    assert record["ok"], {k: v for k, v in record["stages"].items() if v["status"] != "ok"}
    assert calls[0]["tolerance_p99_mm"] == 0.01 and calls[0]["tolerance_max_mm"] == 0.05
    assert record["export"]["load_unloaded_state"] is True
    export = tmp_path / "out/export"
    assert (export / "tetgen/UnloadedState_Final.node").is_file()
    assert (export / "tetgen/InflatedState.node").is_file()
    assert "<LoadUnloadedState>true" in (export / "settings/ultrasound_IV.xml").read_text()
    assert "reference_states" not in record["contract"]["unknown"]
    assert "reference_states" not in record["contract"]["failed"]
    assert record["case"]["loaded_unloaded_state"] is True
    assert record["case"]["start_equals_ct_nodes"] is True
    assert record["case"]["start_equals_reference_nodes"] is False
    assert record["unload"]["converged"] and record["unload"]["p99_mm"] == 0.004


def test_a_non_converged_unload_blocks_the_launch_stages(built, tmp_path, monkeypatch):
    from cardioforger.components.ct_mesh import unload as unload_module

    path, settings, _ = built
    fake, _ = _fake_unload(False, p99=0.4, maximum=2.7)
    monkeypatch.setattr(unload_module, "unload", fake)
    record = pipeline.run_case(path, tmp_path / "out", settings, log=lambda *_: None, ep=False)
    assert record["stages"]["unload"]["status"] == "failed"
    assert "did not converge" in record["stages"]["unload"]["error"]
    assert "reference_states" in record["contract"]["failed"]
    assert record["unload"]["max_mm"] == 2.7 and record["ok"] is False
    for name in ("export", "prepare_case", "load_case", "ep", "coupled_heart", "preflight"):
        assert record["stages"][name]["status"] == "skipped", name
        assert "unloading failed" in record["stages"][name]["reason"]
    assert "launch_blocked" in record and "overrides" not in record
    assert not (tmp_path / "out/export").exists() and not (tmp_path / "out/case").exists()
    gate = record["launch_gate"]
    assert gate["allowed"] is False and any(r.startswith("unload: failed") for r in gate["reasons"])


def test_an_explicit_override_exports_the_best_state_and_records_it(built, tmp_path, monkeypatch):
    from cardioforger.components.ct_mesh import unload as unload_module

    path, settings, _ = built
    fake, _ = _fake_unload(False, p99=0.4, maximum=2.7)
    monkeypatch.setattr(unload_module, "unload", fake)
    record = pipeline.run_case(
        path,
        tmp_path / "out",
        settings,
        log=lambda *_: None,
        ep=False,
        allow_unconverged_unload=True,
    )
    assert record["stages"]["unload"]["status"] == "failed"
    assert record["stages"]["export"]["status"] == "ok"
    assert record["export"]["load_unloaded_state"] is True
    (override,) = record["overrides"]
    assert override["option"] == "allow_unconverged_unload"
    assert override["unload"]["max_mm"] == 2.7 and "did not converge" in override["what"]
    # the override does not make the case launchable by itself: EP and the pre-flight are still due
    gate = record["launch_gate"]
    assert gate["overrides"] == ["allow_unconverged_unload"]
    assert not any(r.startswith("unload") for r in gate["reasons"])
    assert any(r.startswith("ep") for r in gate["reasons"])


def test_a_passed_preflight_opens_the_gate_and_a_failed_one_closes_it(built, tmp_path, monkeypatch):
    path, settings, _ = built
    good = {"reference_invalid": 0, "current_invalid": 0, "launch_would_stop": False, "reasons": []}
    calls = _launch_stubs(monkeypatch, good, GOOD_INTERVAL)
    fake, _ = _fake_unload(True)
    from cardioforger.components.ct_mesh import unload as unload_module

    monkeypatch.setattr(unload_module, "unload", fake)
    record = pipeline.run_case(path, tmp_path / "ok", settings, log=lambda *_: None)
    assert record["stages"]["preflight"]["status"] == "ok" and record["preflight"]["passed"]
    assert record["launch_gate"] == {"allowed": True, "reasons": [], "overrides": []}
    assert calls[0][1:3] == ("cuda:0", pipeline.PREFLIGHT_STEPS)
    failed = {"passed": False, "target_time_s": 0.26, "last_time_s": 0.231, "failure": "boom"}
    _launch_stubs(monkeypatch, good, GOOD_INTERVAL, preflight=failed)
    record = pipeline.run_case(path, tmp_path / "bad", settings, log=lambda *_: None)
    assert record["stages"]["preflight"]["status"] == "failed"
    assert "t = 0.231 s" in record["stages"]["preflight"]["error"]
    assert record["launch_gate"]["allowed"] is False
    assert record["launch_gate"]["reasons"][0].startswith("preflight: failed")
    record = pipeline.run_case(
        path, tmp_path / "off", settings, log=lambda *_: None, preflight=False
    )
    assert record["stages"]["preflight"]["status"] == "skipped"
    assert record["launch_gate"]["allowed"] is False


def test_the_simulate_log_gives_the_preflight_outcome(tmp_path):
    log = tmp_path / "simulate.log"
    rows = [
        {
            "time_s": 0.259,
            "minimum_jacobian": 0.7,
            "solver_retry_count": 0,
            "maximum_tension_pa": 1.0,
        },
        {
            "time_s": 0.26,
            "minimum_jacobian": 0.69,
            "solver_retry_count": 2,
            "maximum_tension_pa": 2.0,
        },
    ]
    log.write_text("noise\n" + "\n".join(json.dumps(r) for r in rows) + "\n")
    out = pipeline.parse_simulate_log(log, 0.26)
    assert out["reached_target"] and out["last_time_s"] == 0.26
    assert out["minimum_jacobian_min"] == 0.69 and out["max_solver_retry_count"] == 2
    log.write_text(
        json.dumps(rows[0]) + "\nRuntimeError: Coupled step rejected: [voltage_nonfinite_count]\n"
    )
    out = pipeline.parse_simulate_log(log, 0.26)
    assert not out["reached_target"] and "rejected" in out["failure"]
    assert pipeline.parse_simulate_log(tmp_path / "missing.log", 0.26)["failure"].startswith("no")


def test_sac_contract_failure_is_named_in_launch_gate(tmp_path):
    record = {
        "stages": {
            "contract_candidate": {"status": "failed", "error": "Failed checks: element_quality"}
        }
    }
    pipeline._finish(record, tmp_path)
    saved = json.loads((tmp_path / "pipeline.json").read_text())
    assert not saved["ok"] and not saved["launch_gate"]["allowed"]
    assert "contract_candidate: Failed checks: element_quality" in saved["launch_gate"]["reasons"]
