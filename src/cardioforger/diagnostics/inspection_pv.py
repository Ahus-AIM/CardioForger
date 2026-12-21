"""Native LA/LV pressure-volume histories and synchronized PyVista chart panels.

These curves use saved chamber state only. Endpoints stay open when the recorded
history is not periodic, and the current marker never interpolates a sample.
"""

import numpy as np

CHAMBER_COLUMNS = {"LV": 0, "LA": 3}  # Bundle columns: LV, RA, RV, LA.
CHAMBER_COLORS = {"LV": "#ef8377", "LA": "#e5bc73"}
CLOCK_TOLERANCE_S = 1e-10


def pv_histories(arrays):
    """Return immutable LA/LV native curves in ml and signed mmHg.

    ``chambers_volume_ml`` and ``chambers_mmhg`` share the bundle's
    ``history_times_s`` clock and LV/RA/RV/LA column order. Missing volume state is
    unavailable; pressure or geometry is never used to invent it.
    """
    required = ("history_times_s", "chambers_mmhg", "chambers_volume_ml")
    if any(key not in arrays for key in required):
        raise ValueError(
            "Pressure-volume panels require saved chamber volume and pressure histories"
        )
    times, pressure, volume = (np.asarray(arrays[key], dtype=float) for key in required)
    if (
        times.ndim != 1
        or len(times) < 2
        or not np.isfinite(times).all()
        or np.any(np.diff(times) <= 0)
        or pressure.shape != (len(times), 4)
        or volume.shape != (len(times), 4)
        or not np.isfinite(pressure).all()
        or not np.isfinite(volume).all()
        or np.any(volume < 0)
    ):
        raise ValueError(
            "PV histories need finite native clocks, four chamber columns and nonnegative ml"
        )
    result = {}
    for chamber, column in CHAMBER_COLUMNS.items():
        history = {
            "time_s": times.copy(),
            "pressure_mmhg": pressure[:, column].copy(),
            "volume_ml": volume[:, column].copy(),
        }
        for values in history.values():
            values.flags.writeable = False
        result[chamber] = history
    return result


def _native_index(times, time_s):
    if not np.isfinite(time_s):
        raise ValueError("PV marker needs a finite native time")
    index = int(np.argmin(np.abs(times - time_s)))
    if abs(times[index] - time_s) > CLOCK_TOLERANCE_S:
        raise ValueError("PV marker time has no matching native pressure-volume sample")
    return index


def _limits(values):
    low, high = float(values.min()), float(values.max())
    margin = max((high - low) * 0.08, 1.0)
    return low - margin, high + margin


class PressureVolumePanel:
    """One stable native PV curve and current-sample marker in the active subplot.

    Select the desired subplot before constructing the panel. Optional ``size``
    and ``loc`` use PyVista's fractions of that viewport. The caller retains all
    camera/layout ownership and calls ``update`` with each displayed native time.
    """

    def __init__(self, plotter, arrays, chamber, *, size=(1, 1), loc=(0, 0)):
        if chamber not in CHAMBER_COLUMNS:
            raise ValueError("Pressure-volume panels support LV or LA")
        self.chamber = chamber
        self.history = pv_histories(arrays)[chamber]
        import pyvista as pv

        self.chart = pv.Chart2D(
            size=size,
            loc=loc,
            x_label=f"{chamber} volume / ml",
            y_label=f"{chamber} pressure / mmHg",
        )
        self.chart.background_color = "#0f1620"
        self.chart.border_color = "#344251"
        self.chart.border_width = 1
        self.chart.legend_visible = False
        self.chart.x_range = _limits(self.history["volume_ml"])
        self.chart.y_range = _limits(self.history["pressure_mmhg"])
        foreground = (0.86, 0.91, 0.95)
        self.chart.GetTitleProperties().SetColor(*foreground)
        self.chart.GetTitleProperties().SetFontSize(18)
        for axis in (self.chart.x_axis, self.chart.y_axis):
            axis.label_size = 16
            axis.tick_size = 13
            axis.pen.color = "#8b9bab"
            axis.grid_pen.color = "#253445"
            axis.GetTitleProperties().SetColor(*foreground)
            axis.GetLabelProperties().SetColor(*foreground)
        self.curve = self.chart.line(
            self.history["volume_ml"],
            self.history["pressure_mmhg"],
            color=CHAMBER_COLORS[chamber],
            width=2,
        )
        self.marker = self.chart.scatter([], [], color="#f4f7fb", size=11)
        plotter.add_chart(self.chart)
        self.update(float(self.history["time_s"][0]))

    def update(self, time_s):
        """Move the existing marker to an exact saved sample and show its units."""
        index = _native_index(self.history["time_s"], time_s)
        pressure = float(self.history["pressure_mmhg"][index])
        volume = float(self.history["volume_ml"][index])
        native_time = float(self.history["time_s"][index])
        self.marker.update([volume], [pressure])
        # VTK keeps a point-sprite graphics cache after same-length table updates.
        # Rebuild both caches so exported markers follow the native sample too.
        self.marker.UpdateCache()
        # ReleaseGraphicsCache dereferences the scene; before the first render
        # (or when testing data without a renderer) there is no graphics cache.
        if self.marker.GetScene() is not None:
            self.marker.ReleaseGraphicsCache()
        self.chart.title = f"{self.chamber} PV"
        return {"time_s": native_time, "volume_ml": volume, "pressure_mmhg": pressure}
