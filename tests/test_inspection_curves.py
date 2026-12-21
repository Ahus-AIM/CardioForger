"""Small observers bind the saved bundle and retain exact native samples."""

import json
from types import SimpleNamespace

import numpy as np
import pytest

from cardioforger.core.hashing import file_sha256
from cardioforger.diagnostics.inspection_curves import (
    NativeTimePanel,
    prepare_observers,
    relative_curve_paths,
)


@pytest.fixture
def observers(tmp_path, monkeypatch):
    from cardioforger.diagnostics import inspection_strain, inspection_valve_flow

    bundle = tmp_path / "inspection-bundle.json"
    bundle.write_text('{"schema":"cardiac-inspection-1"}')
    case = tmp_path / "prepared" / "case.npz"
    case.parent.mkdir()
    case.write_bytes(b"builder stub must not open a geometry cache")
    times = np.array([1.601, 1.602, 1.603])
    arrays = {"frame_times_s": times}
    metadata = {"physiology": {"provenance": {"case": str(case), "case_sha256": "recorded"}}}
    calls = []
    values = {
        "strain": {"time_s": times.copy(), "strain_percent": np.arange(9).reshape(3, 3)},
        "flow": {
            "time_s": times.copy(),
            "volume_flow_ml_s": np.array([[1, 2], [-3, 4], [5, -6.0]]),
            "jet_core_axial_velocity_m_s": np.array([[0.1, 0.2], [0.3, 0.4], [0.5, 0.6]]),
        },
    }

    def install(module, kind, suffix):
        def build(meta, data, *inputs, **kwargs):
            calls.append((kind, inputs, kwargs))
            assert meta is metadata and data is arrays
            return {"reference_time_s": 1.601}, values[kind]

        def save(path, info, data):
            path.write_text(
                json.dumps({"info": info, "values": {k: v.tolist() for k, v in data.items()}})
            )

        def load(path, *, frame_times_s):
            document = json.loads(path.read_text())
            data = {k: np.asarray(v) for k, v in document["values"].items()}
            if not np.array_equal(frame_times_s, data["time_s"]):
                raise ValueError("Native observer clocks differ")
            return document["info"], data

        for prefix, fn in (("build", build), ("save", save), ("load", load)):
            monkeypatch.setattr(module, f"{prefix}_{suffix}", fn, raising=False)

    install(inspection_strain, "strain", "longitudinal_strain")
    install(inspection_valve_flow, "flow", "valve_flow")
    return SimpleNamespace(
        bundle=bundle,
        case=case,
        times=times,
        arrays=arrays,
        metadata=metadata,
        calls=calls,
        values=values,
        root=tmp_path,
    )


def test_prepare_builds_small_bound_sidecars_without_rewriting_geometry(observers):
    o = observers
    before = o.bundle.read_bytes()
    paths = prepare_observers(
        SimpleNamespace(
            strain_prepared=o.case.parent, valve_flow_prepared="valves", valve_flow_replay="replay"
        ),
        o.bundle,
        o.metadata,
        o.arrays,
        o.root,
    )
    assert set(paths) == {"strain_curves", "valve_flow_curves"}
    assert o.bundle.read_bytes() == before and not (o.root / "inspection.npz").exists()
    for kind in ("longitudinal_strain", "valve_flow"):
        assert o.metadata[kind]["inspection_bundle_sha256"] == file_sha256(o.bundle)
    np.testing.assert_array_equal(
        o.arrays["lv_longitudinal_strain_percent"], o.values["strain"]["strain_percent"]
    )
    np.testing.assert_array_equal(
        o.arrays["valve_volume_flow_ml_s"], o.values["flow"]["volume_flow_ml_s"]
    )
    assert o.calls[0][2]["case_identity"]["recorded_sha256"] == "recorded"
    assert o.calls[1][1] == ("valves", "replay")
    o.calls.clear()
    again = prepare_observers(SimpleNamespace(), o.bundle, o.metadata, o.arrays, o.root, paths)
    assert again == paths and not o.calls


@pytest.mark.parametrize("defect", ["binding", "clock"])
def test_loaded_observer_rejects_another_bundle_or_native_clock(observers, defect):
    o = observers
    paths = prepare_observers(
        SimpleNamespace(strain_prepared=o.case), o.bundle, o.metadata, o.arrays, o.root
    )
    path = o.root / "longitudinal-strain.json"
    document = json.loads(path.read_text())
    if defect == "binding":
        document["info"]["inspection_bundle_sha256"] = "other"
    else:
        document["values"]["time_s"][1] += 0.0005
    path.write_text(json.dumps(document))
    with pytest.raises(ValueError, match=r"different inspection bundle|clocks differ"):
        prepare_observers(SimpleNamespace(**paths), o.bundle, o.metadata, o.arrays, o.root)


@pytest.mark.parametrize(
    "arguments",
    [
        {"strain_prepared": "case", "strain_curves": "saved.json"},
        {"valve_flow_prepared": "valves", "valve_flow_curves": "saved.json"},
        {"valve_flow_prepared": "valves"},
        {"valve_flow_replay": "replay"},
    ],
)
def test_observer_cli_requires_one_complete_source(observers, arguments):
    o = observers
    with pytest.raises(ValueError):
        prepare_observers(SimpleNamespace(**arguments), o.bundle, o.metadata, o.arrays, o.root)
    assert not o.calls


def test_strain_prepared_case_must_match_recorded_bundle(observers):
    o = observers
    with pytest.raises(ValueError, match="match the bundle"):
        prepare_observers(
            SimpleNamespace(strain_prepared=o.root / "different.npz"),
            o.bundle,
            o.metadata,
            o.arrays,
            o.root,
        )
    assert not o.calls


def test_relative_sidecar_paths_bind_small_files_without_mutating_recipe(tmp_path):
    folder = tmp_path / "observer"
    folder.mkdir()
    sidecar = folder / "strain.json"
    sidecar.write_text('{"reference_time_s":1.6}')
    recipe = {"strain_curves": str(sidecar)}
    relative = relative_curve_paths(recipe, tmp_path)
    assert relative["strain_curves"] == "observer/strain.json"
    assert relative["strain_curves_sha256"] == file_sha256(sidecar)
    assert recipe == {"strain_curves": str(sidecar)}
    assert relative_curve_paths(relative, tmp_path) == relative


@pytest.mark.parametrize(
    "times,values",
    [
        ([1, 1], [2, 3]),
        ([2, 1], [2, 3]),
        ([1, 2], [2]),
        ([1, float("nan")], [2, 3]),
        ([1, 2], [2, float("inf")]),
    ],
)
def test_native_panel_rejects_missing_nonfinite_or_unordered_samples(times, values):
    pytest.importorskip("pyvista")
    with pytest.raises(ValueError, match="finite values"):
        NativeTimePanel(None, times, values, title="MV FLOW", units="ml/s", color="teal")


def test_native_panel_updates_exact_marker_without_replacing_curve():
    pytest.importorskip("pyvista")
    charts = []
    panel = NativeTimePanel(
        SimpleNamespace(add_chart=charts.append),
        [1.601, 1.602, 1.603],
        [10, -20, 30],
        title="MV FLOW",
        units="ml/s",
        color="teal",
    )
    curve, marker = panel.curve, panel.marker
    assert panel.update(1.602 + 2e-13) == -20
    assert panel.curve is curve and panel.marker is marker and charts == [panel.chart]
    np.testing.assert_array_equal(curve.x, [1.601, 1.602, 1.603])
    np.testing.assert_array_equal(curve.y, [10, -20, 30])
    np.testing.assert_array_equal(marker.x, [1.602])
    np.testing.assert_array_equal(marker.y, [-20])
    for stamp in (1.6015, 1.604, float("nan"), float("inf")):
        with pytest.raises(ValueError, match=r"exact saved sample|finite native time"):
            panel.update(stamp)
    np.testing.assert_array_equal(marker.x, [1.602])


def test_native_marker_moves_in_rendered_pixels_after_same_length_updates():
    pv = pytest.importorskip("pyvista")
    plotter = pv.Plotter(off_screen=True, window_size=[640, 480])
    plotter.render_window.SetMultiSamples(0)
    panel = NativeTimePanel(
        plotter, [1.601, 1.602, 1.603], [-20, 40, -10], title="MV FLOW", units="ml/s", color="teal"
    )
    panel.marker.color = "#00ff00"
    marker = panel.marker

    def center(stamp):
        panel.update(stamp)
        plotter.render()
        pixels = plotter.screenshot(return_img=True)
        green = (pixels[:, :, 1] > 200) & (pixels[:, :, 0] < 100) & (pixels[:, :, 2] < 100)
        y, x = np.where(green)
        assert len(x) > 5
        return np.array([x.mean(), y.mean()])

    try:
        first, second, restored = center(1.601), center(1.602), center(1.601)
        assert abs(second[0] - first[0]) > 100 and abs(second[1] - first[1]) > 100
        np.testing.assert_allclose(first, restored, atol=1, rtol=0)
        assert panel.marker is marker
    finally:
        plotter.close()
