"""Small, source-bound mechanics/flow observers beside saved inspection geometry."""

import os
from pathlib import Path

import numpy as np

from cardioforger.core.hashing import file_sha256

CURVE_INPUTS = ("strain_curves", "valve_flow_curves")


def prepare_observers(args, bundle, metadata, arrays, output, inherited=None):
    """Derive once or load small observers; never rewrite the large geometry cache."""
    from cardioforger.diagnostics import inspection_strain as strain
    from cardioforger.diagnostics import inspection_valve_flow as flow

    binding = None
    paths = {}
    specifications = (
        ("strain_curves", "strain_prepared", "longitudinal_strain", strain),
        ("valve_flow_curves", "valve_flow_prepared", "valve_flow", flow),
    )
    for key, prepared_key, kind, module in specifications:
        prepared = getattr(args, prepared_key, None)
        selected = getattr(args, key, None) or (
            (inherited or {}).get(key) if not prepared else None
        )
        if prepared and selected:
            raise ValueError(f"Choose {prepared_key} or {key}, not both")
        if not prepared and not selected:
            if kind == "valve_flow" and getattr(args, "valve_flow_replay", None):
                raise ValueError("Valve-flow replay requires matching prepared valves")
            continue
        if binding is None:
            binding = file_sha256(bundle)  # Small metadata manifest; no bulk-array digest.
        if kind == "longitudinal_strain":
            build, save, load = (
                module.build_longitudinal_strain,
                module.save_longitudinal_strain,
                module.load_longitudinal_strain,
            )
            filename = "longitudinal-strain.json"
        else:
            build, save, load = (
                module.build_valve_flow,
                module.save_valve_flow,
                module.load_valve_flow,
            )
            filename = "valve-flow.json"
        if prepared:
            if kind == "longitudinal_strain":
                case = Path(prepared)
                if case.is_dir():
                    case = (
                        case / "case.npz"
                        if (case / "case.npz").is_file()
                        else case / "prepared/mechanics/case.npz"
                    )
                provenance = metadata.get("physiology", {}).get("provenance", {})
                declared = provenance.get("case")
                if declared and Path(declared).resolve() != case.resolve():
                    raise ValueError("Strain topology must match the bundle's prepared case")
                identity = {
                    "path": str(case.resolve()),
                    "recorded_sha256": provenance.get("case_sha256"),
                    "policy": "Existing prepared identity; no bulk case rehash",
                }
                info, values = build(metadata, arrays, case, case_identity=identity)
            else:
                replay = getattr(args, "valve_flow_replay", None)
                if replay is None:
                    raise ValueError("Valve-flow preparation requires --valve-flow-replay")
                info, values = build(metadata, arrays, prepared, replay)
            info["inspection_bundle_sha256"] = binding
            selected = Path(output) / filename
            save(selected, info, values)
        else:
            selected = Path(selected).resolve()
            info, values = load(selected, frame_times_s=arrays["frame_times_s"])
            if info.get("inspection_bundle_sha256") != binding:
                raise ValueError("Derived curves belong to a different inspection bundle")
        metadata[kind] = info
        if kind == "longitudinal_strain":
            arrays["strain_times_s"] = values["time_s"]
            arrays["lv_longitudinal_strain_percent"] = values["strain_percent"]
        else:
            arrays["valve_flow_times_s"] = values["time_s"]
            arrays["valve_volume_flow_ml_s"] = values["volume_flow_ml_s"]
            arrays["valve_jet_core_axial_velocity_m_s"] = values["jet_core_axial_velocity_m_s"]
        paths[key] = str(Path(selected).resolve())
    return paths


def relative_curve_paths(recipe, directory):
    """Keep recipe/observer files relocatable together, without copying geometry."""
    result = dict(recipe)
    for key in CURVE_INPUTS:
        if key in result:
            path = Path(result[key])
            if not path.is_absolute():
                path = Path(directory) / path
            result[key] = os.path.relpath(path.resolve(), directory)
            result[key + "_sha256"] = file_sha256(path)
    return result


class NativeTimePanel:
    """One fixed-scale native-time observer and exact current-sample marker."""

    def __init__(self, plotter, times, values, *, title, units, color, labels=None):
        import pyvista as pv

        self.times = np.asarray(times, dtype=float)
        self.values = np.asarray(values, dtype=float)
        if (
            self.times.ndim != 1
            or self.values.ndim not in (1, 2)
            or self.values.shape[0] != len(self.times)
            or len(self.times) < 2
            or not np.isfinite(self.times).all()
            or not np.isfinite(self.values).all()
            or np.any(np.diff(self.times) <= 0)
        ):
            raise ValueError("Observer plots require finite values on increasing native clocks")
        low, high = min(float(self.values.min()), 0), max(float(self.values.max()), 0)
        margin = max((high - low) * 0.08, 0.1 if units == "m/s" else 1)
        self.chart = pv.Chart2D(x_label="Time / s", y_label=units)
        self.chart.title = title
        self.chart.background_color = "#0f1620"
        self.chart.border_color = "#344251"
        self.chart.legend_visible = labels is not None
        self.chart.x_range = (self.times[0], self.times[-1])
        self.chart.y_range = (low - margin, high + margin)
        foreground = (0.86, 0.91, 0.95)
        self.chart.GetTitleProperties().SetColor(*foreground)
        self.chart.GetTitleProperties().SetFontSize(18)
        if labels is not None:
            self.chart.GetLegend().GetLabelProperties().SetColor(*foreground)
            self.chart.GetLegend().GetLabelProperties().SetFontSize(14)
            self.chart.GetLegend().GetBrush().SetColorF(15 / 255, 22 / 255, 32 / 255, 0.9)
        for axis in (self.chart.x_axis, self.chart.y_axis):
            axis.label_size, axis.tick_size = 16, 13
            axis.pen.color = "#8b9bab"
            axis.grid_pen.color = "#253445"
            axis.GetTitleProperties().SetColor(*foreground)
            axis.GetLabelProperties().SetColor(*foreground)
        series = self.values[:, None] if self.values.ndim == 1 else self.values
        colors = [color] if self.values.ndim == 1 else list(color)
        if len(colors) != series.shape[1] or (labels is not None and len(labels) != len(colors)):
            raise ValueError("Each observer series requires its own color and label")
        self.curves, self.markers = [], []
        for column, selected in enumerate(colors):
            self.curves.append(
                self.chart.line(
                    self.times,
                    series[:, column],
                    color=selected,
                    width=2,
                    label=labels[column] if labels else "",
                )
            )
            self.markers.append(
                self.chart.scatter(
                    [],
                    [],
                    color=selected if labels else "#f4f7fb",
                    size=9,
                )
            )
        self.curve, self.marker = self.curves[0], self.markers[0]
        plotter.add_chart(self.chart)
        self.update(float(self.times[0]))

    def update(self, time_s):
        if not np.isfinite(time_s):
            raise ValueError("Observer marker requires a finite native time")
        index = int(np.argmin(np.abs(self.times - time_s)))
        if abs(self.times[index] - time_s) > 1e-10:
            raise ValueError("Observer marker requires an exact saved sample")
        values = np.atleast_1d(self.values[index])
        for marker, value in zip(self.markers, values, strict=True):
            marker.update([self.times[index]], [value])
            marker.UpdateCache()
            if marker.GetScene() is not None:
                marker.ReleaseGraphicsCache()
        return float(values[0]) if self.values.ndim == 1 else values.copy()


class RecordedECGPanel(NativeTimePanel):
    """Actual ECG samples with an independent movie cursor; no resampling of leads."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        for marker in self.markers:
            marker.update([], [])
        self.cursor = self.chart.line([], [], color="#ffb03b", width=2)

    def update(self, time_s):
        if not hasattr(self, "cursor"):
            return super().update(time_s)
        if not np.isfinite(time_s):
            raise ValueError("ECG cursor requires finite physical time")
        self.cursor.update([time_s, time_s], list(self.chart.y_range))
