"""Annular flow uses native velocities, moving-plane transport and explicit jet cores."""

import json

import numpy as np
import pytest

from cardioforger.diagnostics import inspection_valve_flow as flow


class Field:
    spacing_m = np.full(3, 0.002)

    def __init__(self, velocity=2.0, mask=None, inside=None):
        self.velocity = velocity
        self.mask = mask
        self.inside = inside

    def inside_grid(self, points):
        return np.ones(len(points), bool) if self.inside is None else self.inside(points)

    def contains(self, points):
        return np.ones(len(points), bool) if self.mask is None else self.mask(points)

    def sample(self, points):
        result = np.zeros_like(points)
        result[:, 2] = self.velocity(points) if callable(self.velocity) else self.velocity
        return result


def measure(grid=None, speed=0):
    ring = np.array([[-1, -1, 0], [1, -1, 0], [1, 1, 0], [-1, 1, 0]]) * 0.01
    velocity = np.tile([0, 0, speed], (4, 1))
    return flow.measure_annulus(
        grid or Field(),
        ring,
        velocity,
        np.zeros(3),
        np.eye(3)[:2],
        np.array([0, 0, 1]),
        spacing_m=0.002,
    )


def test_uniform_flow_is_area_times_relative_velocity_but_jet_is_sampled_lab_velocity():
    result = measure(speed=0.5)
    assert result["annular_area_m2"] == pytest.approx(0.0004)
    assert result["volume_flow_ml_s"] == pytest.approx(600)
    assert result["jet_core_axial_velocity_m_s"] == pytest.approx(2)
    assert result["annular_centroid_axial_velocity_m_s"] == pytest.approx(2)
    assert result["core_present"]
    np.testing.assert_allclose(result["jet_core_position_m"], [0, 0, 0], atol=0.001)
    assert measure(speed=2)["volume_flow_ml_s"] == pytest.approx(0, abs=1e-12)
    assert measure(speed=2)["jet_core_axial_velocity_m_s"] == pytest.approx(2)


def test_reverse_flow_retains_signed_jet_core_without_forward_only_filter():
    result = measure(Field(-2))
    assert result["volume_flow_ml_s"] == pytest.approx(-800)
    assert result["annular_centroid_axial_velocity_m_s"] == -2
    assert result["jet_core_axial_velocity_m_s"] == -2
    assert result["core_present"]
    assert result["jet_core_direction"] == -1
    assert np.isfinite(result["jet_core_position_m"]).all()


def test_linear_plane_velocity_uses_right_interval_then_final_left_interval():
    points = np.zeros((3, 4, 3))
    points[:, :, 2] = np.array([0, 1, 5])[:, None]
    slopes = flow._slopes(points, np.array([0, 1, 3]))
    np.testing.assert_array_equal(slopes[:, 0, 2], [1, 2, 2])


def jets(points):
    return np.where(points[:, 0] > 0.004, 6, np.where(points[:, 0] < -0.004, 5, 1))


def test_core_selects_strongest_connected_forward_component_not_annular_centre_or_q_over_area():
    result = measure(Field(jets))
    assert result["jet_core_position_m"][0] > 0.004
    assert result["jet_core_axial_velocity_m_s"] == 6
    assert result["annular_peak_forward_axial_velocity_m_s"] == 6
    assert result["annular_centroid_axial_velocity_m_s"] == 1
    assert result["volume_flow_ml_s"] / (1e6 * result["annular_area_m2"]) != pytest.approx(6)


def test_mask_excludes_exterior_jet_peak_but_flux_does_not_silently_zero_masked_samples():
    result = measure(Field(jets, mask=lambda points: points[:, 0] < 0.004))
    assert result["jet_core_position_m"][0] < -0.004
    assert result["jet_core_axial_velocity_m_s"] == 5
    assert 0 < result["quadrature_fluid_mask_fraction"] < 1
    assert result["volume_flow_ml_s"] == pytest.approx(measure(Field(jets))["volume_flow_ml_s"])
    with pytest.raises(ValueError, match="no saved-fluid-mask"):
        measure(Field(mask=lambda points: np.zeros(len(points), bool)))


def test_no_extrapolation_when_annulus_or_jet_lattice_leaves_interpolation_support():
    with pytest.raises(ValueError, match="outside valid native interpolation support"):
        measure(Field(inside=lambda points: np.abs(points[:, 0]) < 0.002))


@pytest.fixture
def source(tmp_path, monkeypatch):
    replay, prepared = tmp_path / "replay", tmp_path / "prepared"
    replay.mkdir()
    prepared.mkdir()
    times = np.array([1.601, 1.602])
    arrays = {
        "frame_times_s": times,
        **{f"frame/{i}/position_mm": np.zeros((4, 3)) for i in range(2)},
    }
    metadata = {
        "archive_sha256": None,
        "physiology": {
            "provenance": {
                "source": str(tmp_path / "heart"),
                "case": str(prepared / "mechanics/case.npz"),
                "case_sha256": "accepted-case",
            }
        },
    }
    producer = {
        "source_motion": "linear",
        "source": str(tmp_path / "heart"),
        "source_provenance": {"source_case_sha256": "accepted-case"},
        "steps": [],
    }
    for index, stamp in enumerate(times):
        name = f"field-{index}.npz"
        (replay / name).touch()
        producer["steps"].append({"time_s": float(stamp), "field_file": name})
    (replay / "metrics.json").write_text(json.dumps(producer))
    np.savez(replay / "prepared-connected-boundary.npz", source_node_ids=np.arange(4))
    ring = np.array([[-1, -1, 0], [1, -1, 0], [1, 1, 0], [-1, 1, 0]]) * 0.01
    history = (
        np.tile(ring, (2, 1, 1)),
        np.tile(np.eye(3)[:2], (2, 1, 1)),
        np.tile([0, 0, 1], (2, 1)),
    )
    monkeypatch.setattr(
        flow, "_rings", lambda *args, **kwargs: {name: history for name in flow.VALVES}
    )
    reads = []

    def reader(path):
        reads.append(path.name)
        index = int(path.stem.split("-")[-1])
        return (
            times[index],
            Field(),
            np.zeros((4, 3)),
            {
                "storage_dtype": "float16",
                "layout": "mac-lower-faces",
                "interpolation_kernel": "cbs4-3",
            },
        )

    monkeypatch.setattr(flow, "_read_field", reader)
    return metadata, arrays, prepared, replay, producer, reads


def test_build_streams_each_exact_field_once_and_roundtrips_small_sidecar(source, tmp_path):
    metadata, arrays, prepared, replay, _, reads = source
    info, result = flow.build_valve_flow(metadata, arrays, prepared, replay)
    assert reads == ["field-0.npz", "field-1.npz"]
    assert info["valves"] == ["mitral", "aortic"]
    assert info["field_precision"]["storage_dtype"] == "float16"
    np.testing.assert_allclose(result["volume_flow_ml_s"], 800)
    np.testing.assert_array_equal(result["time_s"], arrays["frame_times_s"])
    path = flow.save_valve_flow(tmp_path / "flow.json", info, result)
    _, loaded = flow.load_valve_flow(path, frame_times_s=arrays["frame_times_s"])
    np.testing.assert_array_equal(loaded["volume_flow_ml_s"], result["volume_flow_ml_s"])
    assert not loaded["volume_flow_ml_s"].flags.writeable
    with pytest.raises(ValueError, match="Fresh"):
        flow.save_valve_flow(path, info, result)
    with pytest.raises(ValueError, match="native frame clocks"):
        flow.load_valve_flow(path, frame_times_s=arrays["frame_times_s"] + 0.001)


@pytest.mark.parametrize(
    "defect", ["missing_clock", "duplicate_file", "wrong_source", "wrong_case", "motion"]
)
def test_build_rejects_missing_native_coverage_or_source_substitution_before_reading_fields(
    source, defect
):
    metadata, arrays, prepared, replay, producer, reads = source
    if defect == "missing_clock":
        producer["steps"][1]["time_s"] += 0.0005
    elif defect == "duplicate_file":
        producer["steps"][1]["field_file"] = producer["steps"][0]["field_file"]
    elif defect == "wrong_source":
        producer["source"] += "-other"
    elif defect == "wrong_case":
        producer["source_provenance"]["source_case_sha256"] = "wrong"
    else:
        producer["source_motion"] = "hermite"
    (replay / "metrics.json").write_text(json.dumps(producer))
    with pytest.raises(ValueError):
        flow.build_valve_flow(metadata, arrays, prepared, replay)
    assert reads == []


def test_payload_clock_and_body_geometry_are_not_replaced_by_metrics_clock(source, monkeypatch):
    metadata, arrays, prepared, replay, _, _ = source
    monkeypatch.setattr(flow, "_read_field", lambda path: (9, Field(), np.zeros((4, 3)), {}))
    with pytest.raises(ValueError, match="payload clock"):
        flow.build_valve_flow(metadata, arrays, prepared, replay)
    monkeypatch.setattr(flow, "_read_field", lambda path: (1.601, Field(), np.ones((4, 3)), {}))
    with pytest.raises(ValueError, match="geometry differs"):
        flow.build_valve_flow(metadata, arrays, prepared, replay)


def test_real_saved_mac_cbs_reader_keeps_quantization_and_uniform_flux(tmp_path):
    path = tmp_path / "field.npz"
    velocity = np.zeros((3, 32, 32, 32), np.float16)
    velocity[2] = 2
    np.savez(
        path,
        time_s=1.601,
        velocity_m_s=velocity,
        fluid_mask=np.ones((32, 32, 32), bool),
        origin_m=np.full(3, -0.024),
        spacing_m=0.002,
        source_position_m=np.zeros((4, 3)),
        velocity_layout="mac-lower-faces",
        interpolation_kernel="cbs4-3",
        velocity_storage="float16 rounding of float32 solver velocity",
    )
    stamp, grid, _, precision = flow._read_field(path)
    assert stamp == 1.601 and precision["storage_dtype"] == "float16"
    result = measure(grid)
    assert result["volume_flow_ml_s"] == pytest.approx(800)
    assert result["jet_core_axial_velocity_m_s"] == pytest.approx(2)


def test_native_source_weighted_ring_kabsch_plane_and_cap_orientation(monkeypatch, tmp_path):
    from types import SimpleNamespace

    from cardioforger.flow import coarse_flow_geometry
    from cardioforger.valves.valve_geometry import SourceAttachment

    reference = np.array([[-1, -1, 0], [1, -1, 0], [1, 1, 0], [-1, 1, 0]]) * 0.01
    theta = np.pi / 6
    rotation = np.array(
        [[1, 0, 0], [0, np.cos(theta), np.sin(theta)], [0, -np.sin(theta), np.cos(theta)]]
    )
    moved = reference @ rotation + [0.001, 0.002, 0.003]
    attachment = SourceAttachment(np.arange(4), np.arange(4)[:, None], np.ones((4, 1)), "native")
    definition = SimpleNamespace(
        annulus=attachment,
        reference_source_nodes_m=reference,
        vertices_m=reference,
        pressure_normal=np.array([0, 0, 1]),
    )
    geometry = SimpleNamespace(
        source_node_ids=np.arange(4),
        triangles=np.array([[0, 1, 2], [0, 2, 3], [0, 1, 2], [0, 2, 3]]),
        boundary_group_ids=np.array([1, 1, 2, 2]),
        reference_source_nodes_m=reference,
        provenance={"source_case_sha256": "native"},
    )
    monkeypatch.setattr(flow, "load_valve_geometry", lambda path: definition)
    monkeypatch.setattr(coarse_flow_geometry, "load_coarse_flow_geometry", lambda path: geometry)
    arrays = {
        "frame_times_s": np.array([0, 1]),
        "frame/0/position_mm": reference * 1000,
        "frame/1/position_mm": moved * 1000,
    }
    rings = flow._rings(arrays, tmp_path, case_identity="native")
    np.testing.assert_allclose(rings["aortic"][2][1], np.array([0, 0, 1]) @ rotation, atol=1e-12)
    np.testing.assert_allclose(rings["mitral"][2], -rings["aortic"][2], atol=1e-12)
    np.testing.assert_allclose(rings["aortic"][0][1].mean(0), moved.mean(0), atol=1e-12)
    with pytest.raises(ValueError, match="another mechanics case"):
        flow._rings(arrays, tmp_path, case_identity="wrong")


def test_zero_axial_field_has_no_core_but_reverse_dominant_component_is_measured():
    zero = measure(Field(0))
    assert not zero["core_present"] and zero["jet_core_direction"] == 0
    assert zero["jet_core_axial_velocity_m_s"] == 0
    assert np.isnan(zero["jet_core_position_m"]).all()
    mixed = measure(Field(lambda points: np.where(points[:, 0] > 0.004, -8, 3)))
    assert mixed["jet_core_direction"] == -1
    assert mixed["jet_core_axial_velocity_m_s"] == -8
    assert mixed["jet_core_position_m"][0] > 0.004
    assert mixed["annular_peak_forward_axial_velocity_m_s"] == 3


def test_data_root_is_normalized_to_prepared_subdirectory(source):
    metadata, arrays, prepared, replay, _, _ = source
    info, result = flow.build_valve_flow(metadata, arrays, prepared.parent, replay)
    assert info["prepared"] == str(prepared.resolve())
    np.testing.assert_allclose(result["volume_flow_ml_s"], 800)
