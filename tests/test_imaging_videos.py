"""The video driver delegates acquisition and validation to the JSON runner."""

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from cardioforger.diagnostics import imaging_videos as video
from cardioforger.imaging import schedules
from cardioforger.imaging.us.protocol import USProtocol


@pytest.fixture
def resolved_driver(monkeypatch):
    requests = []

    def resolve(path):
        request = json.loads(Path(path).read_text())
        requests.append(request)
        job = request["jobs"][0]
        kind = job["modality"]
        field = "acquisition" if kind == "ct" else "protocol"
        ref = job.get(field)
        if ref is None:
            from cardioforger.imaging.mr import realism

            raw = realism.protocol_values(realism.resolve(realism.default_preset()))
        else:
            component = video.CONFIGS / ref["config"] if isinstance(ref, dict) else Path(ref)
            raw = json.loads(component.read_text())
        raw["start_time_s"] = job["timing"].get("start_s", 0.8)
        raw.update({k: v for k, v in job["timing"].items() if k in ("frames", "phases")})
        if kind == "ct":
            phase = job["timing"]["phase_schedule"]
            jobs = [
                dict(job, id=f"ct-{i:04d}", nominal_phase_s=t)
                for i, t in enumerate(
                    schedules.ct_phases(phase["start_s"], phase["end_s"], phase["step_s"])
                )
            ]
        else:
            jobs = [dict(job, source_interval_s=[0.8, 1.6])]
        for j in jobs:
            j[field] = "component"
        return SimpleNamespace(
            jobs=jobs,
            document={
                "identity": "fixture",
                "output": request["output"],
                "components": {"component": {"text": json.dumps(raw)}},
            },
        )

    monkeypatch.setattr(video, "resolve", resolve)
    return requests


def arguments(tmp_path, *extra):
    return [
        "--beat",
        str(tmp_path),
        "--run",
        str(tmp_path),
        "--case",
        str(tmp_path / "case.npz"),
        "--output",
        str(tmp_path / "movie"),
        *extra,
    ]


def test_dry_run_emits_requests_not_parallel_acquisition_configs(tmp_path, resolved_driver):
    video.main(arguments(tmp_path, "--dry-run"))
    assert len(resolved_driver) == 3
    (ct,) = [r["jobs"][0] for r in resolved_driver if r["jobs"][0]["modality"] == "ct"]
    assert ct["acquisition"] == {"config": "ct_acquisition_video_v1.json"}
    assert ct["timing"]["phase_schedule"]["placement"]["kind"] == "video-v1"
    (us,) = [r["jobs"][0] for r in resolved_driver if r["jobs"][0]["modality"] == "us"]
    assert us["protocol"] == {"config": "us_realism_default.json"}
    us_request = next(r for r in resolved_driver if r["jobs"][0]["modality"] == "us")
    assert us["scene"] == "echo"
    assert us_request["scenes"]["echo"] == {"config": "scene_full_echo_close.json"}
    assert us_request["execution"]["device_memory_limit_bytes"] == 30_000_000_000
    assert us_request["views"][us["view"]] == {"kind": "prepared_apical"}
    assert us["materials"] == {"config": "acoustic_materials_realism.json"}
    assert us["timing"] == {"start_s": 0.8, "frames": 40, "frame_interval_s": 0.02}
    assert len(list((tmp_path / "movie/configs").glob("*-request.json"))) == 3


def test_default_us_movie_resolves_native_realism_on_its_video_clock(tmp_path, resolved_driver):
    video.main(arguments(tmp_path, "--dry-run", "--modalities", "us"))
    (request,) = resolved_driver
    (job,) = request["jobs"]
    protocol_file = video.CONFIGS / job["protocol"]["config"]
    components = {"protocol": {"text": protocol_file.read_text()}}
    pose = {"origin_m": [0, 0, 0], "axis": [0, 0, 1], "lateral_axis": [1, 0, 0]}
    record = SimpleNamespace(times=np.linspace(0.8, 1.6, 401), static=SimpleNamespace(shells={}))
    (resolved,) = schedules.resolve_job(
        dict(job, protocol="protocol", view=pose), components, record, {}, None, roles=None
    )
    protocol = USProtocol.from_dict(json.loads(components[resolved["protocol"]]["text"]))
    assert protocol.image_formation == "native"
    assert protocol.motion_sampling == "linear_saved_state"
    assert protocol.realism.temporal_mode == "frame_snapshot"
    assert protocol.realism.physical_transmit == protocol.realism.receive_shadow == 1
    assert (protocol.start_time_s, protocol.frame_interval_s, protocol.frames) == (0.8, 0.02, 40)
    np.testing.assert_allclose(
        np.asarray(resolved["sample_times_s"])[:, 0], 0.8 + 0.02 * np.arange(40)
    )


def test_us_video_preserves_an_explicit_device_budget(tmp_path, resolved_driver):
    video.main(
        arguments(
            tmp_path, "--dry-run", "--modalities", "us", "--device-memory-limit-bytes", "6000000000"
        )
    )
    (request,) = resolved_driver
    assert request["execution"]["device_memory_limit_bytes"] == 6_000_000_000


def test_reference_and_flow_are_explicit(tmp_path, resolved_driver):
    video.main(
        arguments(
            tmp_path,
            "--dry-run",
            "--flow",
            "--no-shell-leaflets",
            "--mr-phases",
            "24",
            "--modalities",
            "mr",
            "us",
        )
    )
    mr, us = resolved_driver
    assert "protocol" not in mr["jobs"][0]
    assert "preset" not in mr["jobs"][0]
    assert mr["jobs"][0]["timing"]["phases"] == 24
    assert mr["source"]["flow"] == str(tmp_path / "flow")
    assert us["jobs"][0]["execution"] == {"no_shell_leaflets": True}


def test_video_can_pin_an_explicit_mr_protocol(tmp_path, resolved_driver):
    protocol = tmp_path / "frozen-mr.json"
    protocol.write_bytes((video.CONFIGS / "mr_cine_default.json").read_bytes())
    video.main(
        arguments(tmp_path, "--dry-run", "--modalities", "mr", "--mr-protocol", str(protocol))
    )
    (request,) = resolved_driver
    assert request["jobs"][0]["protocol"] == str(protocol)


@pytest.mark.parametrize("speed", [1, 0.1])
def test_video_uses_runner_and_retains_physical_clocks(
    tmp_path, monkeypatch, resolved_driver, speed
):
    (tmp_path / "case.npz").write_bytes(b"fixture")
    calls = []

    def run(resolved, *, session):
        calls.append(session)
        target = Path(resolved.document["output"]["directory"]) / "us"
        target.mkdir(parents=True)
        np.savez(target / "bmode.npz", frames=np.ones((2, 3, 4)), frame_times_s=[0.8, 0.82])
        (target / "metadata.json").write_text("{}")

    monkeypatch.setattr(video, "run", run)
    monkeypatch.setattr(video, "encode", lambda *args: None)
    video.main(arguments(tmp_path, "--modalities", "us", "--playback-speed", str(speed)))
    status = json.loads((tmp_path / "movie/status.json").read_text())
    assert status["us"]["physical_frame_times_s"] == [0.8, 0.82]
    assert status["us"]["display_times_s"] == [0, 0.02 / speed]
    assert len(calls) == 1
    assert status["commands"][0]["settings_identity"] == "fixture"


def test_invalid_source_is_not_ignored_in_dry_run(tmp_path):
    with pytest.raises(SystemExit):
        video.main(arguments(tmp_path, "--dry-run", "--modalities", "us"))


def test_existing_output_is_preserved(tmp_path):
    (tmp_path / "movie").mkdir()
    sentinel = tmp_path / "movie/keep.txt"
    sentinel.write_text("keep")
    with pytest.raises(FileExistsError, match="fresh"):
        video.main(arguments(tmp_path, "--dry-run"))
    assert sentinel.read_text() == "keep"


@pytest.mark.parametrize(
    "extra", [("--end-s", "0.1"), ("--start-s", "nan"), ("--ct-step-s", "0"), ("--mr-phases", "0")]
)
def test_invalid_window(tmp_path, extra):
    with pytest.raises(ValueError, match="finite"):
        video.main(arguments(tmp_path, "--dry-run", *extra))


def test_legacy_shell_registration_flags_are_removed(tmp_path):
    with pytest.raises(SystemExit):
        video.main(arguments(tmp_path, "--shell-run", "old"))


def test_display_rejects_invalid_values():
    with pytest.raises(ValueError, match="finite"):
        video.to_uint8(np.array([np.nan]), 0, 1)
    with pytest.raises(ValueError, match="width"):
        video.to_uint8(np.zeros(1), 0, 0)


@pytest.mark.parametrize("rgb", [False, True])
def test_encoder_roundtrip_preserves_frame_order_and_rgb(tmp_path, rgb):
    import shutil
    import subprocess

    if not shutil.which("ffmpeg"):
        pytest.skip("ffmpeg is required for the native movie roundtrip")
    shape = (3, 18, 20, 3) if rgb else (3, 18, 20)
    frames = np.zeros(shape, dtype=np.uint8)
    for i in range(3):
        if rgb:
            frames[i, :, :, i] = 220
        else:
            frames[i] = i * 90
    output = tmp_path / "roundtrip.mp4"
    video.encode(frames, 30, output, scale=1)
    raw = subprocess.check_output(
        ["ffmpeg", "-v", "error", "-i", str(output), "-f", "rawvideo", "-pix_fmt", "rgb24", "-"]
    )
    decoded = np.frombuffer(raw, dtype=np.uint8).reshape(3, 18, 20, 3)
    expected = frames if rgb else np.repeat(frames[..., None], 3, axis=-1)
    assert np.max(abs(decoded.astype(float) - expected.astype(float))) < 12
