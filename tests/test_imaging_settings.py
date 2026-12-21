"""Strict settings ownership, exact schedule binding and portable pinned replay."""

import json
from pathlib import Path

import pytest
from test_imaging_us import small_protocol
from test_us_inputs import fixture

from cardioforger.imaging.materials import default_config_path
from cardioforger.imaging.settings import path_ref, resolve, schema
from cardioforger.imaging.us.protocol import USProbe


def request(tmp_path):
    case, run, _ = fixture(tmp_path)
    protocol = small_protocol(
        frames=1, transmits=2, probe=USProbe((0.04, 0.04, -0.02), (0, 0, 1), (1, 0, 0))
    )
    path = tmp_path / "protocol.json"
    path.write_text(json.dumps(protocol.to_dict()))
    raw = {
        "schema": 1,
        "name": "test",
        "source": {"run": str(run), "case": str(case)},
        "roles": str(default_config_path("roles_karlsruhe_default.json")),
        "execution": {"device": "cpu"},
        "output": {"directory": str(tmp_path / "output")},
        "jobs": [
            {
                "id": "us",
                "modality": "us",
                "protocol": str(path),
                "materials": str(default_config_path("acoustic_materials_default.json")),
            }
        ],
    }
    target = tmp_path / "request.json"
    target.write_text(json.dumps(raw))
    return target, raw


@pytest.mark.parametrize("thickness", [None, 0.0, 0.7, 1.5])
def test_leaflet_thickness_default_and_overrides_reach_native_scanner(tmp_path, thickness):
    from cardioforger.imaging.runner import engine_args

    path, raw = request(tmp_path)
    if thickness is not None:
        raw["jobs"][0]["execution"] = {"shell_min_thickness_mm": thickness}
    path.write_text(json.dumps(raw))
    resolved = resolve(path)
    args = engine_args(resolved.document, resolved.jobs[0], tmp_path / "output")
    assert args.shell_min_thickness_mm == (0.0 if thickness is None else thickness)


def test_canonical_model_and_dependencies_are_pinned(tmp_path, monkeypatch):
    import numpy as np
    from anatomy_model_support import model_fixture

    path, raw = request(tmp_path)
    with np.load(Path(raw["source"]["case"]) / "case.npz") as source:
        model, _, _ = model_fixture(
            tmp_path,
            monkeypatch,
            nodes=source["nodes"],
            cells=source["cells"],
            labels=source["parameters"][:, 10].astype(int),
        )
    raw["source"]["anatomy"] = str(model)
    scene = tmp_path / "scene.json"
    scene.write_text(
        json.dumps(
            {
                "schema": 1,
                "layers": [
                    {
                        "layer": "anatomy",
                        "spec": {"schema": 1, "model": "@prepared", "position": "us"},
                    }
                ],
            }
        )
    )
    raw["scenes"] = {"shared": str(scene)}
    raw["jobs"][0]["scene"] = "shared"
    path.write_text(json.dumps(raw))
    resolved = resolve(path)
    for name in ("model.json", "context.json", "reference.npy", "us.npy"):
        assert str(model.parent / name) in resolved.document["pins"]
    assert not any("/tmp/tmp" in key for key in resolved.document["pins"])
    (model.parent / "labels/labels.json").write_text("changed source labels")
    resolved.verify()  # Source bytes are intentionally not rehashed.
    assert "input_file_checksums_not_revalidated" in resolved.document["input_validation"]


def test_prepared_apical_probe_resolves_only_for_its_native_case(tmp_path, monkeypatch):
    import numpy as np
    from anatomy_model_support import model_fixture, scene_spec

    from cardioforger.core.hashing import file_sha256
    from cardioforger.imaging.us import pose_sampler

    path, raw = request(tmp_path)
    case_path = Path(raw["source"]["case"]) / "case.npz"
    with np.load(case_path) as case:
        model, _, _ = model_fixture(
            tmp_path,
            monkeypatch,
            nodes=case["nodes"],
            cells=case["cells"],
            labels=case["parameters"][:, 10].astype(int),
        )
    frame = model.parent / "source-frame.npz"
    np.savez(frame, position=np.zeros((1, 3)))
    doc = json.loads(model.read_text())
    del doc["identity"]
    doc["native"] = {"case_sha256": file_sha256(case_path)}
    doc["source_frame"] = {"source_frame_sha256": file_sha256(frame)}
    doc["files"][str(frame)] = file_sha256(frame)

    probe = {"origin_m": [0.0, 0.0, 0.0], "axis": [0, 0, 1], "lateral_axis": [1, 0, 0]}

    class Sampler:
        def __init__(self, model, arrays, **kwargs):
            assert model.path == Path(raw["source"]["anatomy"])
            np.testing.assert_equal(arrays["position"], np.zeros((1, 3)))
            assert kwargs["face"] is not None

        def nominal(self, view):
            assert view == "A4C"
            return object()

        def describe(self, view, pose):
            assert view == "A4C"
            return {
                "status": "clear_central_ray",
                "apex_in_sector": True,
                "fan": {"heart_reached_fraction": 1},
                "probe": probe,
            }

    monkeypatch.setattr(pose_sampler, "PoseSampler", Sampler)
    import hashlib

    doc["identity"] = hashlib.sha256(json.dumps(doc, sort_keys=True).encode()).hexdigest()
    model.write_text(json.dumps(doc))
    raw["source"]["anatomy"] = str(model)
    scene = tmp_path / "echo.json"
    scene.write_text(
        json.dumps(
            {
                "schema": 1,
                "layers": [{"layer": "anatomy", "spec": str(scene_spec(tmp_path, model, "us"))}],
            }
        )
    )
    protocol = Path(raw["jobs"][0]["protocol"])
    components = json.loads(protocol.read_text())
    components["probe"] = None
    protocol.write_text(json.dumps(components))
    raw["scenes"] = {"echo": str(scene)}
    raw["views"] = {"apical": {"kind": "prepared_apical"}}
    raw["jobs"][0].update(scene="echo", view="apical")
    path.write_text(json.dumps(raw))
    result = resolve(path)
    job = result.jobs[0]
    effective = json.loads(result.document["components"][job["scene"]]["text"])
    assert effective["layers"][0]["spec"]["position"] == "us"
    assert job["view"] == {
        "origin_m": [0.0, 0.0, 0.0],
        "axis": [0, 0, 1],
        "lateral_axis": [1, 0, 0],
    }
    assert result.document["pins"][str(frame)] == file_sha256(frame)

    with case_path.open("ab") as stream:
        stream.write(b"not the exact bound native case")
    with pytest.raises(
        ValueError, match="Prepared apical probe belongs to a different native case"
    ):
        resolve(path)

    explicit = USProbe((0.02, 0.03, -0.015), (0, 0, 1), (1, 0, 0)).to_dict()
    components["probe"] = explicit
    protocol.write_text(json.dumps(components))
    assert resolve(path).jobs[0]["view"] == explicit


def test_model_validation_is_shared_only_within_one_resolve(tmp_path, monkeypatch):
    import numpy as np
    from anatomy_model_support import model_fixture

    from cardioforger.anatomy.model import AnatomicalModel

    path, raw = request(tmp_path)
    with np.load(Path(raw["source"]["case"]) / "case.npz") as case:
        model, _, _ = model_fixture(
            tmp_path,
            monkeypatch,
            nodes=case["nodes"],
            cells=case["cells"],
            labels=case["parameters"][:, 10].astype(int),
        )
    raw["source"]["anatomy"] = str(model)
    scene = tmp_path / "duplicate-scenes.json"
    scene.write_text(
        json.dumps(
            {
                "schema": 1,
                "layers": [
                    {
                        "layer": "anatomy",
                        "spec": {"schema": 1, "model": ref, "position": "us"},
                    }
                    for ref in ("@prepared", "anatomy/model.json")
                ],
            }
        )
    )
    raw["scenes"] = {"first": str(scene), "second": str(scene)}
    raw["jobs"][0]["scene"] = "first"
    path.write_text(json.dumps(raw))
    original = AnatomicalModel.load
    calls = []

    def load(selected):
        calls.append(Path(selected).resolve())
        return original(selected)

    monkeypatch.setattr(AnatomicalModel, "load", load)
    first = resolve(path)
    assert calls == [model.resolve()]
    second = resolve(path)
    assert calls == [model.resolve(), model.resolve()]
    assert first.document["pins"] == second.document["pins"]
    assert first.document["components"] == second.document["components"]
    for dependency in original(model).dependencies():
        assert str(dependency.resolve()) in first.document["pins"]
    # A new resolution still reads the manifest and checks volume headers, but trailing byte changes
    # do not trigger a full-file checksum scan.
    volume = model.parent / "reference.npy"
    with volume.open("ab") as output:
        output.write(b"changed model-bound input")
    resolve(path)
    assert len(calls) == 3
    first.verify()
    volume.unlink()
    with pytest.raises(FileNotFoundError, match="input missing"):
        first.verify()


def test_resolve_and_pinned_replay_are_identical(tmp_path):
    path, _ = request(tmp_path)
    resolved = resolve(path)
    assert resolved.jobs[0]["source_interval_s"][0] == 0
    assert resolved.jobs[0]["sample_times_s"][0][0] == 0
    assert len(resolved.document["identity"]) == 64
    saved = tmp_path / "resolved.json"
    resolved.write(saved)
    assert resolve(saved).document == resolved.document
    assert schema()["$defs"]["root"]["additionalProperties"] is False
    protocol = tmp_path / "protocol.json"
    protocol.write_text(protocol.read_text() + "\n")
    assert resolve(saved).document == resolved.document


def test_ct_refinement_pins_weights_and_resolves_relative_paths(tmp_path):
    from test_imaging_runner import multimodal_request

    path = multimodal_request(tmp_path)
    raw = json.loads(path.read_text())
    raw["jobs"] = [j for j in raw["jobs"] if j["modality"] == "ct"]
    weights = tmp_path / "weights.pt"
    weights.write_bytes(b"test checkpoint")
    config = tmp_path / "refinement.json"
    config.write_text(
        json.dumps(
            {
                "schema": 1,
                "checkpoint": "weights.pt",
                "strength": 1,
                "sha256": "0" * 64,
                "tile": 16,
                "provenance": "test",
            }
        )
    )
    raw["jobs"][0]["property_refinement"] = str(config)
    path.write_text(json.dumps(raw))
    resolved = resolve(path)
    component = resolved.jobs[0]["property_refinement"]
    spec = json.loads(resolved.document["components"][component]["text"])
    assert spec["checkpoint"] == str(weights.resolve())
    weights.write_bytes(b"changed checkpoint")
    resolved.verify()  # Source bytes are intentionally not rehashed.
    assert "input_file_checksums_not_revalidated" in resolved.document["input_validation"]


@pytest.mark.parametrize(
    "change,match",
    [
        (lambda x: x.update(typo=1), "unknown"),
        (lambda x: x["jobs"][0].update(roles="wrong"), "unknown"),
        (lambda x: x["jobs"][0].update(seed=True), "seed"),
        (lambda x: x["jobs"].append(x["jobs"][0].copy()), "Duplicate job"),
        (lambda x: x["jobs"][0].update(modes=[{"kind": "tissue_cw"}]), "unsupported"),
        (lambda x: x["jobs"][0].update(timing={"phases": 1}), "timing"),
        (lambda x: x["jobs"][0].update(timing={"frames": 50}), "outside"),
        (lambda x: x["jobs"][0].update(timing={"frames": True}), "positive"),
        (lambda x: x["execution"].update(cache_budget_bytes=-1), "integer bytes"),
    ],
)
def test_invalid_requests_fail_before_any_device_load(tmp_path, change, match):
    path, raw = request(tmp_path)
    change(raw)
    path.write_text(json.dumps(raw))
    with pytest.raises(ValueError, match=match):
        resolve(path)


def test_duplicate_json_and_artifact_traversal_are_rejected(tmp_path):
    path = tmp_path / "bad.json"
    path.write_text('{"schema": 1, "schema": 1}')
    with pytest.raises(ValueError, match="Duplicate JSON"):
        resolve(path)
    with pytest.raises(ValueError, match="cannot contain"):
        path_ref({"artifact": "../escape"}, tmp_path)


def test_window_is_assertion_not_an_acquisition_override(tmp_path):
    path, raw = request(tmp_path)
    raw["window"] = {"start_s": 0, "end_s": 0.001}
    path.write_text(json.dumps(raw))
    resolved = resolve(path)
    assert (
        json.loads(resolved.document["components"][resolved.jobs[0]["protocol"]]["text"])["frames"]
        == 1
    )
    raw["window"]["end_s"] = 0.00001
    path.write_text(json.dumps(raw))
    with pytest.raises(ValueError, match="window"):
        resolve(path)


def test_modality_fields_and_mode_fields_cannot_be_silently_ignored(tmp_path):
    path, raw = request(tmp_path)
    raw["jobs"][0]["modes"] = [{"kind": "bmode", "gate_depth_m": 0.04}]
    path.write_text(json.dumps(raw))
    with pytest.raises(ValueError, match="unknown fields"):
        resolve(path)
    raw["jobs"][0].pop("modes")
    raw["jobs"][0]["raster"] = {"spacing_m": 0.001}
    path.write_text(json.dumps(raw))
    with pytest.raises(ValueError, match="fields invalid"):
        resolve(path)


def test_clock_check_requires_exact_flow_samples():
    from cardioforger.imaging.schedules import _coverage

    with pytest.raises(ValueError, match=r"no exact saved sample at 0\.001"):
        _coverage([0, 0.002, 0.004], [0, 0.001, 0.002], "MR.flow", exact=True)
    _coverage([0, 0.002, 0.004], [0.001], "US.geometry")


def test_editor_schema_matches_its_single_runtime_owner():
    stored = json.loads(default_config_path("imaging_schema_v1.json").read_text())
    assert stored == schema()


def test_shared_flow_decode_preserves_both_existing_boundary_policies(tmp_path, monkeypatch):
    import numpy as np

    from cardioforger.imaging import flow_input, frames
    from cardioforger.imaging.session import ImagingSession
    from cardioforger.imaging.us.flow import load_field

    path = tmp_path / "flow-LH-000000.npz"
    np.savez(
        path,
        time_s=0.0,
        velocity_m_s=np.ones((3, 2, 2, 2), np.float32),
        fluid_mask=np.ones((2, 2, 2), bool),
        origin_m=np.zeros(3),
        spacing_m=0.001,
        velocity_layout="mac-lower-faces",
    )
    original, calls = flow_input._read, []

    def counted(p):
        calls.append(p)
        return original(p)

    monkeypatch.setattr(flow_input, "_read", counted)
    with ImagingSession().activate():
        mr = frames.load_flow_field(path)
        us = load_field(path, "cpu")
    assert len(calls) == 1
    # Existing MR convention uses zero at the missing upper crop face; US keeps
    # its lower face. They are not silently equated during loading unification.
    assert mr.velocity_m_s[0, -1, 0, 0] == 0.5
    assert us.velocity[0, -1, 0, 0] == 1


def test_video_interval_override_is_recorded_in_effective_protocol(tmp_path):
    path, raw = request(tmp_path)
    raw["jobs"][0]["timing"] = {"frames": 2, "frame_interval_s": 0.01}
    path.write_text(json.dumps(raw))
    resolved = resolve(path)
    job = resolved.jobs[0]
    protocol = json.loads(resolved.document["components"][job["protocol"]]["text"])
    assert protocol["frames"] == 2
    assert protocol["frame_interval_s"] == 0.01
    assert job["sample_times_s"][1][0] == pytest.approx(0.01)
    assert job["source_interval_s"][1] < 0.02


def test_pinned_zarr_chunk_uses_record_writer_tree_digest(tmp_path):
    from cardioforger.core.record_zarr import _tree_digest
    from cardioforger.imaging.settings import pinned_digest

    chunk = tmp_path / "record.zarr" / "c000000"
    chunk.mkdir(parents=True)
    (chunk / "zarr.json").write_text('{"zarr_format":3}')
    (chunk / "payload").write_bytes(b"accepted source")
    original = pinned_digest(chunk)
    assert original == _tree_digest(chunk)[0]
    (chunk / "payload").write_bytes(b"changed source")
    assert pinned_digest(chunk) != original


def test_virtual_flow_clocks_record_the_store_without_visiting_payload_chunks(
    tmp_path, monkeypatch
):
    from cardioforger.imaging.settings import _pin_flow_field

    store = tmp_path / "replay.zarr"
    (store / "field" / "c").mkdir(parents=True)
    files = [store / "zarr.json", store / "field" / "c" / "0", tmp_path / "flow-static.npz"]
    for index, path in enumerate(files):
        path.write_bytes(bytes([index, 17]))
    original, visits = Path.rglob, []

    def counted(path, pattern):
        if path == store:
            visits.append(path)
        return original(path, pattern)

    monkeypatch.setattr(Path, "rglob", counted)
    pins = {}

    def pin(path):
        pins[str(path.resolve())] = None

    scanned = set()
    for clock in (2, 4, 6, 2):
        _pin_flow_field(tmp_path / f"flow-FH-{clock:06d}.npz", pins, pin, scanned)
    assert pins == {str(store.resolve()): None, str(files[-1].resolve()): None}
    assert visits == []
    with pytest.raises(FileNotFoundError):
        _pin_flow_field(tmp_path / "missing" / "flow-FH-000002.npz", pins, pin, scanned)


def test_independent_chest_scene_is_rejected_in_resolved_requests(tmp_path):
    path, raw = request(tmp_path)
    scene = tmp_path / "scene.json"
    scene.write_text(
        json.dumps(
            {
                "schema": 1,
                "layers": [
                    {
                        "layer": "chest",
                        "spec": {"schema": 1, "directory": "independent", "regions": {}},
                    }
                ],
            }
        )
    )
    raw["scenes"] = {"old": str(scene)}
    raw["jobs"][0]["scene"] = "old"
    path.write_text(json.dumps(raw))
    with pytest.raises(ValueError, match="retired"):
        resolve(path)


def test_pulmonary_sidecars_are_resolved_and_pinned(tmp_path):
    from test_imaging_runner import multimodal_request

    path = multimodal_request(tmp_path)
    raw = json.loads(path.read_text())
    raw["jobs"] = [j for j in raw["jobs"] if j["modality"] == "mr"]
    job = raw["jobs"][0]
    protocol_path = tmp_path / "pulmonary.json"
    protocol = json.loads(Path(job["protocol"]).read_text())
    protocol.update(sequence="bssfp_flow", flow={"t_inflow_s": 0.01, "v_dephase_m_s": 0.5})
    protocol["pulmonary"] = {"tree_directory": "tree", "waveforms": "wave.json"}
    protocol_path.write_text(json.dumps(protocol))
    tree = tmp_path / "tree"
    tree.mkdir()
    (tree / "manifest.json").write_text("{}")
    (tree / "lung-vessels.npz.xz").write_bytes(b"fixture")
    wave = tmp_path / "wave.json"
    wave.write_text("{}")
    job["protocol"] = str(protocol_path)
    # Preflight requires a real saved-flow binding; this fixture has none.
    # Patch schedule validation only, retaining the actual component pinning code.
    from unittest.mock import patch

    import cardioforger.imaging.schedules as schedules

    with patch.object(schedules, "resolve_job", side_effect=lambda j, *a, **kw: [j]):
        path.write_text(json.dumps(raw))
        resolved = resolve(path)
    text = resolved.document["components"][resolved.jobs[0]["protocol"]]["text"]
    assert json.loads(text)["pulmonary"]["waveforms"] == str(wave.resolve())
    wave.write_text('{"changed":true}')
    resolved.verify()  # Source bytes are intentionally not rehashed.
    assert "input_file_checksums_not_revalidated" in resolved.document["input_validation"]


def test_apical_view_rule_gets_past_the_renderer_to_the_anatomy(tmp_path):
    path, raw = request(tmp_path)
    protocol = json.loads(Path(raw["jobs"][0]["protocol"]).read_text())
    protocol.pop("probe", None)
    Path(raw["jobs"][0]["protocol"]).write_text(json.dumps(protocol))
    raw["views"] = {"apical": {"kind": "apical"}}
    raw["jobs"][0].update(view="apical", seed=7)
    path.write_text(json.dumps(raw))
    # The toy heart has no valve labels, so the probe rule itself stops at the anatomy.
    with pytest.raises(ValueError, match="No elements with label"):
        resolve(path)


def test_simulation_run_finds_a_replay_without_a_flow_folder(tmp_path):
    path, raw = request(tmp_path)
    folder, replay = tmp_path / "study", tmp_path / "study" / "replay"
    replay.mkdir(parents=True)
    run = {
        "status": "complete",
        "data": str(tmp_path),
        "stages": [
            {"kind": "heart", "plan": {"commands": [{"output": raw["source"]["run"]}]}},
            {"kind": "replay", "output": str(replay)},
        ],
    }
    (folder / "fidelity-run.json").write_text(json.dumps(run))
    (replay / "metrics.json").write_text("{}")
    raw["source"]["simulation_run"] = str(folder)
    path.write_text(json.dumps(raw))
    with pytest.raises(ValueError, match="No flow-"):
        resolve(path)


def test_default_ct_schedule_loads_the_frame_before_its_first_projection():
    # Each projection takes its nearest saved frame, which can lie just outside the scan.
    request = json.loads(default_config_path("imaging_current_v1.json").read_text())
    ct = next(job for job in request["jobs"] if job["modality"] == "ct")
    assert ct["timing"]["phase_schedule"]["placement"]["source_padding_s"] >= 0.002


def test_ct_schedule_phases_draw_independent_detector_noise(tmp_path):
    # The detector uses seed and seed + 1; identical seeds would repeat the noise in every phase.
    path, raw = request(tmp_path)
    acquisition = json.loads(default_config_path("ct_acquisition_default.json").read_text())
    acquisition.update(projections=4, rotation_time_s=0.002)
    (tmp_path / "ct.json").write_text(json.dumps(acquisition))
    raw["jobs"] = [
        {
            "id": "ct",
            "modality": "ct",
            "seed": 11,
            "acquisition": str(tmp_path / "ct.json"),
            "materials": str(default_config_path("ct_materials_default.json")),
            "raster": {"spacing_m": 0.01},
            "timing": {"phase_schedule": {"centres_s": [0.002, 0.003, 0.004]}},
        }
    ]
    path.write_text(json.dumps(raw))
    jobs = resolve(path).jobs
    assert [job["id"] for job in jobs] == ["ct-0000", "ct-0001", "ct-0002"]
    assert [job["seed"] for job in jobs] == [11, 13, 15]


def test_current_catalog_selects_the_implicit_mr_preset_and_keeps_v1_available():
    current = json.loads(default_config_path("imaging_current_v2.json").read_text())
    previous = json.loads(default_config_path("imaging_current_v1.json").read_text())
    before = {job["modality"]: job for job in previous["jobs"]}
    after = {job["modality"]: job for job in current["jobs"]}
    assert before["mr"].pop("protocol") == {"config": "mr_cine_default.json"}
    assert before == after
    from cardioforger.imaging.settings import US_NATIVE_DEVICE_MEMORY_LIMIT_BYTES

    assert current["execution"]["device_memory_limit_bytes"] == US_NATIVE_DEVICE_MEMORY_LIMIT_BYTES
    assert previous["execution"]["device_memory_limit_bytes"] == 20_000_000_000
    assert current["output"]["directory"] != previous["output"]["directory"]
    assert after["mr"]["timing"]["start_s"] >= 0.002  # first saved frame
    assert after["us"]["timing"]["start_s"] >= 0.004  # first saved flow field


@pytest.mark.parametrize("missing", [False, True])
def test_shell_preflight_checks_selected_poses_without_decoding_full_frames(
    tmp_path, monkeypatch, missing
):
    from cardioforger.imaging.inputs import open_record
    from cardioforger.imaging.schedules import resolve_job

    path, raw = request(tmp_path)
    resolved = resolve(path)
    record = open_record(raw["source"]["run"], raw["source"]["case"])
    record.static.shells.update({"mitral": object(), "aortic": object()})
    calls = []

    def rows(names, start=0, stop=None):
        calls.append((tuple(names), start, stop))
        yield {
            "time_s": float(record.times[start]),
            "shell_mitral_position_m": None if missing else [[0.0, 0.0, 0.0]],
            "shell_aortic_position_m": [[1.0, 0.0, 0.0]],
        }

    monkeypatch.setattr(record, "iter_arrays", rows)
    monkeypatch.setattr(record, "frame", lambda *args: pytest.fail("decoded unrelated full frame"))
    args = (
        resolved.jobs[0].copy(),
        resolved.document["components"],
        record,
        resolved.document["source"],
        {},
    )
    if missing:
        with pytest.raises(ValueError, match="missing actual mitral"):
            resolve_job(*args, roles=resolved.document["roles"])
    else:
        resolve_job(*args, roles=resolved.document["roles"])
    assert calls
    assert calls[0][0] == ("shell_mitral_position_m", "shell_aortic_position_m")


def test_resolve_never_calls_payload_digest_and_labels_the_changed_policy(tmp_path, monkeypatch):
    from cardioforger.imaging import settings

    path, _ = request(tmp_path)
    monkeypatch.setattr(settings, "pinned_digest", lambda path: pytest.fail("payload was hashed"))
    resolved = resolve(path)
    resolved.verify()
    assert resolved.document["input_validation"] == settings.INPUT_VALIDATION
    resolved.document.pop("input_validation")
    with pytest.raises(ValueError, match="resolve anew"):
        resolved.verify()


def test_saved_snapshot_schedule_brackets_the_rounded_last_listen_packet():
    from dataclasses import replace
    from types import SimpleNamespace

    import numpy as np

    from cardioforger.imaging.schedules import resolve_job
    from cardioforger.imaging.us.fast import frame_window, snapshot_starts

    p = small_protocol()
    p = replace(
        p,
        frames=48,
        start_time_s=0.204,
        frame_interval_s=1 / 60,
        transmits=72,
        depth_m=0.22,
        speed_of_sound_m_s=1540,
        listen_guard_s=0.00002,
        image_formation="coherent_psf",
        snapshot_clock="nearest_saved",
        realism=replace(p.realism, temporal_mode="frame_snapshot"),
        probe=USProbe((0, 0, 0), (0, 0, 1), (1, 0, 0)),
    )
    saved = 0.002 + 0.002 * np.arange(530)
    record = SimpleNamespace(times=saved, static=SimpleNamespace(shells={}))
    job = resolve_job(
        {"id": "echo", "modality": "us", "protocol": "p"},
        {"p": {"text": json.dumps(p.to_dict())}},
        record,
        {},
        {},
        roles=None,
    )[0]
    actual, _ = snapshot_starts(p, saved, 48)
    assert job["sample_times_s"][-1][0] == pytest.approx(actual[-1])
    assert job["load_interval_s"][1] == pytest.approx(1.012)
    loaded = [
        SimpleNamespace(time_s=t)
        for t in saved
        if job["load_interval_s"][0] <= t <= job["load_interval_s"][1]
    ]
    for start in actual:
        frame_window(loaded, start, start + p.transmits * p.pulse_repetition_interval_s)


def test_per_valve_thickness_is_explicit_ct_execution_geometry(tmp_path):
    from cardioforger.imaging.runner import engine_args

    path, raw = request(tmp_path)
    acquisition = json.loads(default_config_path("ct_acquisition_default.json").read_text())
    acquisition["rotation_time_s"] = 0.01
    acquisition_path = tmp_path / "ct-acquisition.json"
    acquisition_path.write_text(json.dumps(acquisition))
    raw["jobs"] = [
        {
            "id": "ct",
            "modality": "ct",
            "acquisition": str(acquisition_path),
            "materials": str(default_config_path("ct_materials_default.json")),
            "raster": {"spacing_m": 0.002},
            "execution": {"shell_thickness_mm_by_valve": {"mitral": 1.97}},
        }
    ]
    path.write_text(json.dumps(raw))
    resolved = resolve(path)
    args = engine_args(resolved.document, resolved.jobs[0], tmp_path / "output")
    assert args.shell_thickness_mm_by_valve == {"mitral": 1.97}
    for invalid in ({"unknown": 1}, {"mitral": -1}, {"mitral": True}):
        raw["jobs"][0]["execution"]["shell_thickness_mm_by_valve"] = invalid
        path.write_text(json.dumps(raw))
        with pytest.raises(ValueError, match=r"valve|thickness"):
            resolve(path)


def test_implicit_mr_preset_matches_named_and_keeps_explicit_sources(tmp_path, monkeypatch):
    import numpy as np
    from anatomy_model_support import model_fixture

    from cardioforger.imaging import schedules
    from cardioforger.imaging.mr import defaults, realism

    path, raw = request(tmp_path)
    with np.load(Path(raw["source"]["case"]) / "case.npz") as case:
        model, _, _ = model_fixture(
            tmp_path,
            monkeypatch,
            nodes=case["nodes"],
            cells=case["cells"],
            labels=case["parameters"][:, 10].astype(int),
        )
    raw["source"]["anatomy"] = str(model)
    scene = tmp_path / "ct-mr.json"
    scene.write_text(
        json.dumps(
            {
                "schema": 1,
                "layers": [
                    {
                        "layer": "anatomy",
                        "spec": {
                            "schema": 1,
                            "model": "@prepared",
                            "position": "ct_mr",
                        },
                    }
                ],
            }
        )
    )
    raw["scenes"] = {"body": str(scene)}
    overlay = tmp_path / "overlay"
    overlay.mkdir()
    (overlay / "manifest.json").write_text("{}")
    (overlay / "overlay.npy").touch()
    map_file = tmp_path / "field.npz"
    map_file.touch()
    calls = []

    def map_for(model_path, spec, _maps, *, materials):
        calls.append((Path(model_path), spec["b0_map"]["shim_order"], materials))
        return map_file, {"map": {"sha256": "0" * 64}, "scene_state": {}}, 0.0

    tree = tmp_path / "vessel-tree"
    tree.mkdir()
    for name in ("manifest.json", "lung-vessels.npz.xz", "waveforms.json"):
        (tree / name).touch()

    def fixture_pulmonary(values, **_source):
        values["pulmonary"].update(tree_directory=str(tree), waveforms=str(tree / "waveforms.json"))

    monkeypatch.setattr(realism, "default_overlay_directory", lambda: overlay)
    monkeypatch.setattr(realism, "ensure_b0_map", map_for)
    monkeypatch.setattr(defaults, "bind_sources", fixture_pulmonary)
    # The archived-beat preflight covers the source clocks. This fixture isolates
    # prescription resolution without manufacturing spatial-flow snapshots.
    monkeypatch.setattr(schedules, "resolve_job", lambda job, *_a, **_kw: [job])
    common = {
        "modality": "mr",
        "scene": "body",
        "seed": 31,
        "materials": {"config": "mr_materials_default.json"},
        "raster": {"spacing_m": 0.0015},
    }
    custom = tmp_path / "frozen-materials.json"
    custom.write_bytes(default_config_path("mr_materials_default.json").read_bytes())
    raw["jobs"] = [
        {"id": "implicit", **common},
        {"id": "named", **common, "preset": "realism"},
        {
            "id": "frozen",
            **common,
            "protocol": {"config": "mr_cine_default.json"},
            "materials": str(custom),
        },
    ]
    path.write_text(json.dumps(raw))
    resolved = resolve(path)
    implicit, named, frozen = resolved.jobs
    for key in ("scene", "protocol", "materials", "seed"):
        assert implicit[key] == named[key]
    components = resolved.document["components"]
    values = json.loads(components[implicit["protocol"]]["text"])
    assert (values["tr_ms"], values["te_ms"]) == (2.8, 1.4)
    assert values["phase_fold"]["extent_m"] == 0.06
    assert values["rhythm"]["seed"] == 1
    assert values["off_resonance"]["map_path"] == str(map_file)
    assert "susceptibility" not in values and "rf_interference" not in values
    anatomy = json.loads(components[implicit["scene"]]["text"])["layers"][0]["spec"]
    assert anatomy["model"] == str(model)
    assert anatomy["chest_interior_families"] == ["bone", "lung", "wall"]
    assert {str(map_file), str(overlay / "manifest.json"), str(custom)} <= set(
        resolved.document["pins"]
    )
    assert json.loads(components[frozen["protocol"]]["text"])["tr_ms"] == 1.6
    assert (
        "chest_interior" not in json.loads(components[frozen["scene"]]["text"])["layers"][0]["spec"]
    )
    assert len(calls) == 2
    assert all(model_path == model and order == 2 for model_path, order, _ in calls)


def test_direct_mr_arguments_lower_implicit_and_explicit_settings(tmp_path, monkeypatch):
    from cardioforger.imaging import cli, runner
    from cardioforger.imaging.mr import realism

    scene = tmp_path / "scene.json"
    scene.write_text(
        json.dumps(
            {
                "layers": [
                    {
                        "layer": "anatomy",
                        "spec": {
                            "model": str(tmp_path / "model.json"),
                            "position": "ct_mr",
                        },
                    }
                ]
            }
        )
    )
    map_file = tmp_path / "field.npz"
    monkeypatch.setattr(
        realism,
        "ensure_b0_map",
        lambda *a, **k: (map_file, {"map": {"sha256": "test"}, "scene_state": {}}, 0),
    )
    argv = [
        "run",
        "--case",
        "case",
        "--roles",
        "roles",
        "--output",
        "out",
        "--spacing-m",
        "0.0015",
        "--seed",
        "31",
        "--scene",
        str(scene),
    ]
    parsed = runner._parser("mr").parse_args(argv)
    with cli.mr_acquisition_inputs(parsed) as (protocol, effective_scene):
        values = json.loads(protocol.read_text())
        assert (values["tr_ms"], values["te_ms"]) == (2.8, 1.4)
        assert values["off_resonance"]["map_path"] == str(map_file)
        assert "susceptibility" not in values
        assert parsed.seed == 31
        assert json.loads(effective_scene.read_text())["layers"][0]["spec"][
            "chest_interior_families"
        ] == [
            "bone",
            "lung",
            "wall",
        ]
    invalid = runner._parser("mr").parse_args([*argv, "--preset", ""])
    with pytest.raises(ValueError, match="unknown preset"), cli.mr_acquisition_inputs(invalid):
        pass
    frozen = default_config_path("mr_cine_default.json")
    parsed = runner._parser("mr").parse_args([*argv, "--protocol", str(frozen)])
    with cli.mr_acquisition_inputs(parsed) as pair:
        assert pair == (frozen, scene)
