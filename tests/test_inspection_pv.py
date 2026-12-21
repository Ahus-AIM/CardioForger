"""Pressure-volume views retain chamber ownership, signed pressure and native clocks."""

from types import SimpleNamespace

import numpy as np
import pytest

from cardioforger.diagnostics.inspection_pv import PressureVolumePanel, pv_histories


@pytest.fixture
def histories():
    return {
        "history_times_s": np.array([1.601, 1.602, 1.603]),
        "chambers_mmhg": np.array([[1, 21, 31, -4], [120, 22, 32, 8], [5, 23, 33, -2.0]]),
        "chambers_volume_ml": np.array(
            [[140, 220, 330, 60], [70, 221, 331, 80], [135, 222, 332, 65.0]]
        ),
    }


def test_pv_histories_keep_correct_chambers_signed_pressure_and_unclosed_endpoints(histories):
    curves = pv_histories(histories)
    np.testing.assert_array_equal(curves["LV"]["volume_ml"], [140, 70, 135])
    np.testing.assert_array_equal(curves["LA"]["volume_ml"], [60, 80, 65])
    np.testing.assert_array_equal(curves["LA"]["pressure_mmhg"], [-4, 8, -2])
    assert len(curves["LV"]["time_s"]) == 3
    assert curves["LV"]["volume_ml"][0] != curves["LV"]["volume_ml"][-1]
    assert not curves["LV"]["volume_ml"].flags.writeable
    np.testing.assert_array_equal(histories["chambers_volume_ml"][:, 0], [140, 70, 135])


@pytest.mark.parametrize("missing", ["history_times_s", "chambers_mmhg", "chambers_volume_ml"])
def test_pv_requires_both_saved_histories(histories, missing):
    del histories[missing]
    with pytest.raises(ValueError, match="require saved"):
        pv_histories(histories)


@pytest.mark.parametrize("defect", ["unordered", "shape", "nonfinite", "negative_volume"])
def test_pv_rejects_invalid_clock_or_physical_volume_history(histories, defect):
    if defect == "unordered":
        histories["history_times_s"][1] = histories["history_times_s"][0]
    elif defect == "shape":
        histories["chambers_volume_ml"] = histories["chambers_volume_ml"][:, :2]
    elif defect == "nonfinite":
        histories["chambers_mmhg"][0, 0] = np.nan
    else:
        histories["chambers_volume_ml"][1, 3] = -1
    with pytest.raises(ValueError, match="PV histories need"):
        pv_histories(histories)


def test_pv_panel_keeps_chart_actors_fixed_and_updates_only_exact_native_marker(histories):
    pytest.importorskip("pyvista", reason="optional visualization extra is not installed")
    charts = []
    panel = PressureVolumePanel(SimpleNamespace(add_chart=charts.append), histories, "LA")
    curve, marker, chart = panel.curve, panel.marker, panel.chart
    before_x, before_y = np.array(curve.x).copy(), np.array(curve.y).copy()
    native = panel.update(1.602 - 2e-13)
    assert native == {"time_s": 1.602, "volume_ml": 80, "pressure_mmhg": 8}
    assert charts == [chart] and panel.curve is curve and panel.marker is marker
    np.testing.assert_array_equal(marker.x, [80])
    np.testing.assert_array_equal(marker.y, [8])
    np.testing.assert_array_equal(curve.x, before_x)
    np.testing.assert_array_equal(curve.y, before_y)
    assert panel.chart.x_label == "LA volume / ml"
    assert panel.chart.y_label == "LA pressure / mmHg"
    assert panel.chart.y_range[0] < -4
    assert chart.title == "LA PV"  # Units stay on axes; native values remain in update().
    for stamp in (1.6015, 1.604, float("nan")):
        with pytest.raises(ValueError, match="PV marker"):
            panel.update(stamp)
    np.testing.assert_array_equal(marker.x, [80])


def test_pv_panel_rejects_unknown_chamber_before_rendering(histories):
    with pytest.raises(ValueError, match="LV or LA"):
        PressureVolumePanel(None, histories, "RV")


def test_pv_marker_really_moves_in_rendered_pixels_after_same_length_updates(histories):
    pv = pytest.importorskip("pyvista", reason="optional visualization extra is not installed")
    plotter = pv.Plotter(off_screen=True, window_size=[640, 480])
    plotter.render_window.SetMultiSamples(0)
    panel = PressureVolumePanel(plotter, histories, "LV")
    # An unmistakable test color separates marker pixels from grid, curve and text.
    panel.marker.color = "#00ff00"
    marker = panel.marker

    def rendered_center(stamp):
        panel.update(stamp)
        plotter.render()
        image = plotter.screenshot(return_img=True)
        mask = (image[:, :, 1] > 200) & (image[:, :, 0] < 100) & (image[:, :, 2] < 100)
        rows, columns = np.where(mask)
        assert len(rows) > 10
        return np.array([columns.mean(), rows.mean()])

    try:
        resting = rendered_center(1.601)
        contracted = rendered_center(1.602)
        returned = rendered_center(1.601)
        # Lower volume and higher pressure move the rendered marker up and left.
        assert contracted[0] < resting[0] - 100
        assert contracted[1] < resting[1] - 100
        np.testing.assert_allclose(returned, resting, atol=1)
        assert panel.marker is marker
    finally:
        plotter.close()
