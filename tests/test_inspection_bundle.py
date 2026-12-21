"""Portable geometry and immutable native histories survive removal of sources."""

import json
import shutil

import numpy as np
import pytest

from cardioforger.core.hashing import file_sha256
from cardioforger.diagnostics.inspection_bundle import (
    VIEW_NAMES,
    polygon_mesh,
    read_inspection_bundle,
    write_inspection_bundle,
)


@pytest.fixture
def inspection_data():
    triangle = np.array([[-30.0, -30], [30, -30], [0, 30]])
    points, faces, colors = polygon_mesh([triangle], [[211, 120, 110]], [0.02])
    arrays = {
        "frame_times_s": np.array([1.0, 1.006, 1.012]),
        "history_times_s": np.array([1.0, 1.006, 1.012, 1.02]),
        "chambers_mmhg": np.array([[-2, -1, 0, 1], [3, 2, 1, 0], [5, 3, 2, 1], [2, 1, 0, -1.0]]),
        "ecg_times_s": np.array([1.001, 1.002, 1.003]),
        "ecg_ii_mv": np.array([-2.0, 3, 1]),
        "surface_triangles": np.array([[0, 1, 2]]),
        "surface_rgb": colors,
    }
    for i in range(3):
        prefix = f"frame/{i}"
        arrays[f"{prefix}/position_mm"] = points + np.array([i, 0, 0])
        arrays[f"{prefix}/tracer_mm"] = np.array([[0.0, i, 0]])
        arrays[f"{prefix}/tracer_status"] = np.array([0])
        for name in VIEW_NAMES:
            base = f"{prefix}/{name}"
            arrays.update(
                {
                    f"{base}/points": points,
                    f"{base}/faces": faces,
                    f"{base}/rgb": colors,
                    f"{base}/flow_points": points,
                    f"{base}/flow_faces": faces,
                    f"{base}/flow_direction": np.array([[0.0, -1]]),
                    f"{base}/flow_speed": np.array([0.2 + i * 0.1]),
                    f"{base}/flow_polygons": np.array([triangle]),
                    f"{base}/lines": np.array([[[-30.0, 0], [30, 0]]]),
                    f"{base}/line_rgb": np.array([[20, 200, 200]], dtype=np.uint8),
                    f"{base}/tracer_xy": np.array([[0.0, i]]),
                    f"{base}/tracer_alpha": np.array([1.0]),
                    f"{base}/wall_xy": np.empty((0, 2)),
                }
            )
    plane = {
        "origin": [0, 0, 0],
        "normal": [0, 0, 1],
        "u": [1, 0, 0],
        "v": [0, 1, 0],
        "limits_mm": [[-50, -50], [50, 50]],
        "mirror_x": False,
    }
    metadata = {
        "views": list(VIEW_NAMES),
        "planes": {name: {**plane, "mirror_x": name == "A3C"} for name in VIEW_NAMES},
        "fps": 40.0,
        "valves": {},
        "scope": "Synthetic display fixture",
        "limitations": "Synthetic geometry; no physiological validation.",
    }
    return metadata, arrays


def test_portable_archive_is_lossless_after_moving_and_removing_sources(tmp_path, inspection_data):
    metadata, arrays = inspection_data
    source = tmp_path / "source"
    source.mkdir()
    path = write_inspection_bundle(source, arrays, metadata)
    shutil.copytree(source, tmp_path / "moved")
    shutil.rmtree(source)
    restored_metadata, restored = read_inspection_bundle(tmp_path / "moved" / path.name)
    assert restored_metadata["capabilities"]["arbitrary_flow_slices"] is False
    for key, value in arrays.items():
        np.testing.assert_array_equal(restored[key], value)


def test_coarse_field_bundle_does_not_claim_native_voxel_capability(tmp_path, inspection_data):
    metadata, arrays = inspection_data
    metadata["flow_kind"] = "coarse_harmonic"
    path = write_inspection_bundle(tmp_path, arrays, metadata)
    saved, _ = read_inspection_bundle(path)
    assert saved["capabilities"]["fixed_native_flow_cuts"] == []
    assert saved["capabilities"]["fixed_coarse_flow_cuts"] == list(VIEW_NAMES)


def test_padding_removal_retains_original_polygon_order_and_physical_coordinates():
    polygon = np.array([[1, 1], [4, 1], [4, 5], [1, 1], [1, 1]])
    points, faces, colors = polygon_mesh([polygon], [[255, 0, 0]], [0.01])
    np.testing.assert_array_equal(points[:, :2], polygon[:3])
    np.testing.assert_array_equal(faces, [3, 0, 1, 2])
    np.testing.assert_array_equal(colors, [[255, 0, 0]])


def test_tampered_arrays_are_rejected(tmp_path, inspection_data):
    metadata, arrays = inspection_data
    path = write_inspection_bundle(tmp_path, arrays, metadata)
    (tmp_path / "inspection.npz").write_bytes(b"changed")
    with pytest.raises(ValueError, match="archive changed"):
        read_inspection_bundle(path)


@pytest.mark.parametrize(
    "bad", [np.array([1, 1, 2]), np.array([1, np.nan, 2]), np.array([2, 1, 3])]
)
def test_invalid_native_clocks_fail_before_archive_write(tmp_path, inspection_data, bad):
    metadata, arrays = inspection_data
    arrays["frame_times_s"] = bad
    with pytest.raises(ValueError, match="clocks"):
        write_inspection_bundle(tmp_path, arrays, metadata)
    assert not (tmp_path / "inspection.npz").exists()


def test_object_arrays_are_never_written(tmp_path, inspection_data):
    metadata, arrays = inspection_data
    arrays["untrusted"] = np.array([object()])
    with pytest.raises(ValueError, match="data-only"):
        write_inspection_bundle(tmp_path, arrays, metadata)


def test_unknown_schema_is_rejected_without_loading_arrays(tmp_path):
    path = tmp_path / "manifest.json"
    path.write_text(json.dumps({"schema": "future"}))
    with pytest.raises(ValueError, match="schema"):
        read_inspection_bundle(path)


def test_committed_ecg_keeps_sign_units_native_times_and_chunk_hashes(tmp_path):
    from cardioforger.diagnostics.inspection_bundle import read_ecg

    values = np.zeros((3, 12))
    values[:, 1] = [-0.002, 0.001, 0.003]
    chunk = tmp_path / "chunk.npz"
    np.savez(chunk, time_s=[1.0001, 1.0011, 1.0021], leads_v=values)
    (tmp_path / "manifest.json").write_text(
        json.dumps(
            {
                "chunks": [{"path": chunk.name, "sha256": file_sha256(chunk)}],
            }
        )
    )
    trace = read_ecg(tmp_path, 1, 1.002)
    assert trace["time_s"] == [1.0001, 1.0011]
    assert trace["lead_ii_mv"] == [-2, 1]
    assert trace["leads"][1] == "II" and len(trace["leads_mv"][0]) == 12
    assert [row[1] for row in trace["leads_mv"]] == [-2, 1]
    chunk.write_bytes(b"changed")
    with pytest.raises(ValueError, match="checksum"):
        read_ecg(tmp_path, 1, 2)


@pytest.mark.parametrize("heart", ["left", "both"])
def test_portable_limitations_follow_verified_fluid_heart_scope(heart):
    from cardioforger.diagnostics.inspection_bundle import flow_limitations

    region = "left plus right heart" if heart == "both" else "left-heart"
    scope = f"Connected prescribed-wall {region} viscous 3D flow qualification"
    limitations = flow_limitations(scope)
    assert "valve-free fluid" in limitations
    assert "Leaflets are anatomy, not fluid obstacles" in limitations
    assert "developed periodic flow" in limitations and "calibrated physiology" in limitations
    assert ("right-heart flow" in limitations) == (heart == "left")
    if heart == "both":
        assert "No resolved two-way fluid coupling" in limitations
    else:
        assert limitations == (
            "Prescribed-wall diagnostic; valve-free fluid. Leaflets are anatomy, not fluid "
            "obstacles. No developed periodic flow, right-heart flow or calibrated physiology. "
            "Fixed native cuts only; no spatial/temporal interpolation."
        )


def test_merged_segments_join_frames_histories_and_record_sources(tmp_path, inspection_data):
    from cardioforger.diagnostics.inspection_bundle import (
        merge_inspection_bundles,
        read_inspection_bundle,
    )

    metadata, arrays = inspection_data
    (tmp_path / "a").mkdir()
    (tmp_path / "b").mkdir()
    first = write_inspection_bundle(tmp_path / "a", arrays, metadata)
    shifted = dict(arrays)
    for key in ("frame_times_s", "history_times_s", "ecg_times_s"):
        shifted[key] = arrays[key] + 0.012  # starts on the first segment's last frame
    shifted["chambers_mmhg"] = arrays["chambers_mmhg"] + 100
    second = write_inspection_bundle(tmp_path / "b", shifted, metadata)
    merged_metadata, merged = read_inspection_bundle(
        merge_inspection_bundles([first, second], tmp_path / "merged")
    )
    np.testing.assert_allclose(merged["frame_times_s"], [1.0, 1.006, 1.012, 1.018, 1.024])
    # The shared boundary frame keeps the earlier segment's copy.
    np.testing.assert_array_equal(merged["frame/2/tracer_mm"], arrays["frame/2/tracer_mm"])
    np.testing.assert_array_equal(merged["frame/3/tracer_mm"], arrays["frame/1/tracer_mm"])
    # Histories span both segments on one clock, keeping first occurrences.
    assert merged["history_times_s"][0] == 1.0
    assert merged["history_times_s"][-1] == pytest.approx(1.032)
    assert len(merged["history_times_s"]) == len(set(np.rint(merged["history_times_s"] * 1e6)))
    assert merged["chambers_mmhg"][2, 0] == arrays["chambers_mmhg"][2, 0]
    assert len(merged["ecg_times_s"]) == 6
    assert [row["frames_kept"] for row in merged_metadata["merged_segments"]] == [3, 2]
    assert "re-seeded" in merged_metadata["limitations"]
