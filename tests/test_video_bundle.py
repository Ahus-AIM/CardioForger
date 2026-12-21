"""Archived display inputs survive loss of transient source paths."""

from argparse import Namespace

import numpy as np
import pytest

from cardioforger.diagnostics.video_bundle import read_bundle, write_bundle


@pytest.fixture
def bundle(tmp_path):
    anatomy = tmp_path / "anatomy"
    anatomy.mkdir()
    for name in (
        "slice_geometry.py",
        "native_geometry.py",
        "fixed-views.json",
        "reference-frame.npz",
        "regions.json",
    ):
        (anatomy / name).write_bytes(b"fixture")
    settings = tmp_path / "original.xml"
    settings.write_bytes(b"settings")
    case = tmp_path / "case.npz"
    case.write_bytes(b"case")
    output = tmp_path / "bundle"
    output.mkdir()
    args = Namespace(anatomy=anatomy, settings=settings, fps=40, playback_speed=0.25)
    source = {
        "time_s": np.array(19.201),
        "position": np.array([[1.0, 2.0, 3.0]]),
        "unused_state": np.ones(4),
    }
    tracer = {
        "position_m": np.array([[0.001, 0.002, 0.003]]),
        "status": np.array([0]),
        "speed_m_s": np.array([0.7]),
    }
    cuts = {"A2C": (np.array([[2.0, 3.0]]), np.array([[0.6, 0.8]]), np.array([1.2]))}
    cache = [(source, tracer, cuts)]
    producer = {
        "scope": "fixture",
        "source_provenance": {"source_frame_sha256": {"frame-019201.npz": "native-hash"}},
    }
    manifest = write_bundle(
        output,
        args,
        cache,
        np.array([19.201, 20.001]),
        np.ones((2, 4)),
        np.ones((2, 12)),
        producer,
        {"producer_metrics_sha256": "producer-hash"},
        case,
    )
    settings.unlink()  # replay uses the archived settings, not this original path
    return manifest, cache, anatomy, case


def test_lossless_bundle_uses_no_transient_inputs_or_pickle(bundle):
    manifest, original, _, _ = bundle
    metadata, cache, times, chambers, states = read_bundle(manifest)
    assert metadata["source_frames"]["beat-us-019201000"] == "native-hash"
    assert "unused_state" not in cache[0][0]
    for key in ("time_s", "position"):
        np.testing.assert_array_equal(cache[0][0][key], original[0][0][key])
    for key, value in original[0][1].items():
        np.testing.assert_array_equal(cache[0][1][key], value)
    for archived, value in zip(cache[0][2]["A2C"], original[0][2]["A2C"], strict=True):
        np.testing.assert_array_equal(archived, value)
    np.testing.assert_array_equal(times, [19.201, 20.001])
    assert chambers.shape == (2, 4) and states.shape == (2, 12)


@pytest.mark.parametrize("changed", ["archive", "anatomy", "case"])
def test_changed_bundle_inputs_are_rejected(bundle, changed):
    manifest, _, anatomy, case = bundle
    target = {
        "archive": manifest.with_suffix(".npz"),
        "anatomy": anatomy / "regions.json",
        "case": case,
    }[changed]
    target.write_bytes(b"changed")
    with pytest.raises(ValueError, match="changed"):
        read_bundle(manifest)


def test_explicit_restyle_retains_data_hash_checks(bundle):
    import json

    manifest, _, _, _ = bundle
    metadata = json.loads(manifest.read_text())
    metadata["renderer_sha256"]["connected_flow_video.py"] = "previous-renderer"
    manifest.write_text(json.dumps(metadata))
    with pytest.raises(ValueError, match="Renderer changed"):
        read_bundle(manifest)
    read_bundle(manifest, allow_renderer_change=True)
    manifest.with_suffix(".npz").write_bytes(b"bad data")
    with pytest.raises(ValueError, match="input changed"):
        read_bundle(manifest, allow_renderer_change=True)


def test_new_native_cuts_share_existing_source_arrays_losslessly(bundle, tmp_path):
    manifest, _, anatomy, case = bundle
    metadata, cache, times, chambers, states = read_bundle(manifest)
    source, tracer, cuts = cache[0]
    values = (*cuts["A2C"], np.zeros((1, 12, 2)), np.array([[1, 2, 3]]))
    output = tmp_path / "native"
    output.mkdir()
    args = Namespace(anatomy=anatomy, settings=manifest.parent / "settings.xml")
    producer = {
        "scope": "fixture",
        "source_provenance": {"source_frame_sha256": {"frame-019201.npz": "native-hash"}},
    }
    new = write_bundle(
        output,
        args,
        [(source, tracer, {"A2C": values})],
        times,
        chambers,
        states,
        producer,
        metadata["tracer_manifest"],
        case,
        source_archive=manifest.with_suffix(".npz"),
    )
    _, restored, *_ = read_bundle(new)
    assert len(restored[0][2]["A2C"]) == 5
    np.testing.assert_array_equal(restored[0][0]["position"], source["position"])
    with np.load(new.with_suffix(".npz"), allow_pickle=False) as data:
        assert "0/source/position" not in data and "times" not in data
    manifest.with_suffix(".npz").write_bytes(b"changed")
    with pytest.raises(ValueError, match="source archive changed"):
        read_bundle(new)


def test_wrong_shared_anatomy_is_rejected_before_publishing_archive(bundle, tmp_path):
    manifest, _, anatomy, case = bundle
    metadata, cache, times, chambers, states = read_bundle(manifest)
    cache[0][0]["position"] += 1
    output = tmp_path / "wrong-source"
    output.mkdir()
    producer = {
        "scope": "fixture",
        "source_provenance": {"source_frame_sha256": {"frame-019201.npz": "native-hash"}},
    }
    args = Namespace(anatomy=anatomy, settings=manifest.parent / "settings.xml")
    with pytest.raises(ValueError, match="Shared video source differs"):
        write_bundle(
            output,
            args,
            cache,
            times,
            chambers,
            states,
            producer,
            metadata["tracer_manifest"],
            case,
            source_archive=manifest.with_suffix(".npz"),
        )
    assert not (output / "render-bundle.npz").exists()


def test_partial_window_mode_survives_raw_bundle_roundtrip(bundle, tmp_path):
    manifest, _, _, _ = bundle
    metadata, cache, times, chambers, states = read_bundle(manifest)
    args = Namespace(**metadata["configuration"])
    args.settings = manifest.parent / "settings.xml"
    args.allow_partial_window = True
    args.duration_ms = 200
    output = tmp_path / "partial"
    output.mkdir()
    producer = dict(
        scope="Partial actual recording",
        source_provenance=dict(source_frame_sha256={"frame-019201.npz": "native-hash"}),
    )
    partial = write_bundle(
        output,
        args,
        cache,
        times,
        chambers,
        states,
        producer,
        metadata["tracer_manifest"],
        metadata["case"],
    )
    restored, *_ = read_bundle(partial)
    assert restored["configuration"]["allow_partial_window"] is True
    assert restored["configuration"]["duration_ms"] == 200


def test_native_wall_source_binding_survives_existing_video_bundle_losslessly(bundle, tmp_path):
    manifest, _, anatomy, case = bundle
    metadata, cache, times, chambers, states = read_bundle(manifest)
    source = cache[0][0]
    wall = {
        "native_wall_aortic_source_node_ids": np.array([0]),
        "native_wall_aortic_boundary_triangles": np.array([[0, 0, 0]]),
        "native_wall_aortic_physical_face_mask": np.array([True]),
        "native_wall_aortic_boundary_source_triangle_ids": np.array([17]),
        "native_wall_aortic_position_m": source["position"].copy(),
    }
    # This tests data transport only; inspection validation separately rejects
    # degenerate geometry and incomplete four-valve physical-wall payloads.
    source.update(wall)
    output = tmp_path / "native-wall"
    output.mkdir()
    args = Namespace(
        anatomy=anatomy,
        settings=manifest.parent / "settings.xml",
        world_shell_protocol={"fixture": True},
    )
    producer = {
        "scope": "fixture",
        "source_provenance": {"source_frame_sha256": {"frame-019201.npz": "native-hash"}},
    }
    new = write_bundle(
        output, args, cache, times, chambers, states, producer, metadata["tracer_manifest"], case
    )
    restored_metadata, restored, *_ = read_bundle(new)
    assert restored_metadata["configuration"]["world_shell_protocol"] == {"fixture": True}
    for key, value in wall.items():
        assert restored[0][0][key].dtype == value.dtype
        np.testing.assert_array_equal(restored[0][0][key], value)
