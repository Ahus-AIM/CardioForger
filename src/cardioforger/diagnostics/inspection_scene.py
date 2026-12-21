"""Persistent PyVista scenes for the same saved native frames in browser and export."""

import numpy as np

from cardioforger.diagnostics.inspection_bundle import VIEW_NAMES
from cardioforger.flow.flow_tracers import TracerStatus

BACKGROUND = "#101720"
FOREGROUND = "#dce6ef"
PRESETS = ("standard-views", "anatomy-3d", "flow", "single-slice", "electrical-wave")
# Cabrera limb order (aVL, I, -aVR, II, aVF, III) followed by V1-V6, as on a clinical printout.
CABRERA = ("aVL", "I", "-aVR", "II", "aVF", "III", "V1", "V2", "V3", "V4", "V5", "V6")
ECG_COLUMN_WEIGHT = 0.75
# Optional leaflet overlay (recipe "valve_overlay"), as connected-flow-video --valve-overlay.
OVERLAY_BAND_MM = 1.5
LEAFLET_EDGE = "#0b0d10"
# Optional "lumen_proxies": mechanics labels that are solid lumen proxies, not tissue
# (34 pulmonary and 35 aortic valve region, 37 mitral connector, 39 truncated vessels).
# 35-37 are already left out of the tissue fill; the others are found by their unique
# region color (packaged mechanics REGIONS, or the bundle's "region_colors").
LUMEN_PROXY_LABELS = {34: "#66c2a5", 35: "#009e73", 37: "#a6d854", 39: "#d3c47d"}
LUMEN_COLOR = "#3a4d63"
LUMEN_OPACITY = 0.35


def flow_rgb(direction, speed, maximum, *, mirror=False, mode="direction"):
    """Preserve the direction wheel and fixed whole-cycle brightness."""
    from cardioforger.diagnostics.connected_flow_video import direction_colors

    if mode == "direction":
        return np.rint(direction_colors(direction, speed, maximum, mirror_x=mirror) * 255).astype(
            np.uint8
        )
    # Retain the existing scientific plasma/log-speed alternative.
    from matplotlib import colormaps
    from matplotlib.colors import LogNorm

    return np.rint(
        colormaps["plasma"](LogNorm(1e-4, max(maximum, 1e-3), clip=True)(speed))[:, :3] * 255
    ).astype(np.uint8)


def in_pool(xy, polygons, neighbours=6):
    """Points inside the saved convex fluid-voxel cut polygons of one view (exact test).

    Slab tracers are projected onto the plane; this keeps only those that land in the
    blood pool of that cut, so no tracer is drawn over myocardium or valve tissue.
    """
    xy = np.asarray(xy, dtype=float).reshape(-1, 2)
    if not len(xy) or not len(polygons):
        return np.zeros(len(xy), dtype=bool)
    from scipy.spatial import cKDTree

    centres = polygons.mean(axis=1)
    k = min(neighbours, len(centres))
    _, nearest = cKDTree(centres).query(xy, k=k)
    nearest = np.asarray(nearest).reshape(len(xy), k)
    corners = polygons[nearest]  # (points, k, vertices, 2)
    edges = np.roll(corners, -1, axis=2) - corners
    offset = xy[:, None, None, :] - corners
    cross = edges[..., 0] * offset[..., 1] - edges[..., 1] * offset[..., 0]
    tolerance = 1e-9
    inside = np.all(cross >= -tolerance, axis=2) | np.all(cross <= tolerance, axis=2)
    return inside.any(axis=1)


def band_triangles(points_mm, triangles, plane, band_mm):
    """Leaflet triangles with every vertex within ``band_mm`` of the plane, projected onto it."""
    distance = (points_mm[triangles] - plane["origin"]) @ plane["normal"]
    near = np.all(np.abs(distance) <= band_mm, axis=1)
    delta = points_mm[triangles[near]] - plane["origin"]
    return list(np.stack((delta @ plane["u"], delta @ plane["v"]), axis=-1))


def closed_loops(polygons, depth):
    """Line connectivity of closed polygon outlines at one display depth."""
    if not polygons:
        return np.empty((0, 3)), np.empty(0, dtype=np.int64)
    points = np.concatenate([np.column_stack((p, np.full(len(p), depth))) for p in polygons])
    lines, start = [], 0
    for polygon in polygons:
        count = len(polygon)
        lines.append(np.r_[count + 1, start + np.arange(count), start])
        start += count
    return points, np.concatenate(lines)


class InspectionScene:
    def __init__(self, metadata, arrays, recipe):
        import pyvista as pv

        self.pv, self.metadata, self.arrays, self.recipe = pv, metadata, arrays, recipe
        self.index = recipe["frame"]
        self.layers = {}
        self.cursors = []
        self.ecg_cursors = []
        single = recipe["preset"] in ("anatomy-3d", "single-slice")
        # A full-height twelve-lead column joins the layout only when the bundle carries all leads.
        self.twelve_lead = "ecg_leads_mv" in arrays and recipe["preset"] in (
            "standard-views",
            "flow",
        )
        self.physiology = (
            recipe.get("physiology_panels", False) and recipe["preset"] == "standard-views"
        )
        self.valve_closeups = (
            recipe.get("valve_closeups", False) and recipe["preset"] == "standard-views"
        )
        self.longitudinal_strain = (
            recipe.get("longitudinal_strain", False) and recipe["preset"] == "standard-views"
        )
        self.valve_flow = recipe.get("valve_flow", False) and recipe["preset"] == "standard-views"
        self.content_columns = 4 if self.physiology or self.valve_closeups or self.valve_flow else 3
        self.stacked_dashboard = (
            self.physiology and self.valve_flow and self.longitudinal_strain and self.twelve_lead
        )
        self.trace_row = 3 if self.valve_closeups else 2
        self.pv_row = self.trace_row
        self.trace_columns = 2 if self.physiology else self.content_columns
        self.trace_height = (
            (0.20 if self.valve_closeups else 0.24)
            if self.valve_flow
            else 0.24
            if self.valve_closeups
            else 0.26
            if self.physiology
            else 0.22
        )
        self.flow_row = self.trace_row + 1
        self.valve_slots = {"aortic": (2, 0), "mitral": (2, 2)}
        self.valve_top_slots = {"aortic": (2, 1), "mitral": (2, 3)}
        groups = (
            [] if self.stacked_dashboard else [([self.trace_row], list(range(self.trace_columns)))]
        )
        if single:
            groups.append(([0, 1], [0, 1, 2]))
        layout = {}
        rows = self.trace_row + 1 + int(self.valve_flow)
        if self.twelve_lead:
            groups.append((list(range(rows)), [self.content_columns]))
            layout = {"col_weights": [1] * self.content_columns + [ECG_COLUMN_WEIGHT]}
        self.plotter = pv.Plotter(
            shape=(rows, self.content_columns + int(self.twelve_lead)),
            groups=groups,
            row_weights=[0.19, 0.19, 0.22, 0.20, 0.20]
            if self.stacked_dashboard and self.valve_closeups
            else [0.27, 0.27, 0.23, 0.23]
            if self.stacked_dashboard
            else [0.20, 0.20, 0.23, 0.20, 0.17]
            if self.valve_flow and self.valve_closeups
            else [0.28, 0.28, 0.24, 0.20]
            if self.valve_flow
            else [0.24, 0.24, 0.28, 0.24]
            if self.valve_closeups
            else [0.37, 0.37, 0.26]
            if self.physiology
            else [0.39, 0.39, 0.22],
            window_size=recipe["window_size"],
            off_screen=True,
            border=False,
            **layout,
        )
        if self.stacked_dashboard:
            # Upper anatomy keeps four equal columns; lower charts get a wider left column.
            content_right = self.plotter.renderers[0].GetViewport()[2] * self.content_columns
            edges = np.array([0, 0.4, 0.6, 0.8, 1.0]) * content_right
            for row in (self.trace_row, self.flow_row):
                for column in range(4):
                    self.plotter.subplot(row, column)
                    _, bottom, _, top = self.plotter.renderer.GetViewport()
                    self.plotter.renderer.SetViewport(edges[column], bottom, edges[column + 1], top)
        self.plotter.set_background(BACKGROUND, all_renderers=True)
        self.plotter.render_window.SetMultiSamples(0)
        self.panels = self._panels()
        self.panel_slots = {name: (slot // 3, slot % 3) for slot, name in enumerate(self.panels)}
        self.field_panels = {}
        self.pv_panels = []
        self.flow_panels = []
        self.time_panels = []
        self.valve_panels = {}
        self.valve_top_panels = {}
        for name in self.panels:
            self.plotter.subplot(*self.panel_slots[name])
            self._text(name if name != "3D" else "ANATOMY / 3D", (0.035, 0.90), 11)
            if name != "3D":
                self._text("Lateral / depth · mm", (0.035, 0.035), 8, "#8b9bab")
            self._initialize_camera(name)
        if self.physiology:
            from cardioforger.diagnostics.inspection_fields import ScalarHeartPanel
            from cardioforger.diagnostics.inspection_pv import PressureVolumePanel

            for row, field in enumerate(("voltage_mv", "active_tension_kpa")):
                self.plotter.subplot(row, 3)
                self._initialize_camera("3D")
                self.field_panels[field] = ScalarHeartPanel(
                    self.plotter, metadata, arrays, recipe, field
                )
            for column, chamber in ((2, "LV"), (3, "LA")):
                self.plotter.subplot(
                    self.trace_row + (chamber == "LA"), 3
                ) if self.stacked_dashboard else self.plotter.subplot(self.pv_row, column)
                self.pv_panels.append(PressureVolumePanel(self.plotter, arrays, chamber))
        if self.valve_closeups:
            from cardioforger.diagnostics.inspection_valves import ValveCloseupPanel

            for valve, slot in self.valve_slots.items():
                self.plotter.subplot(*slot)
                self.valve_panels[valve] = ValveCloseupPanel(
                    self.plotter, metadata, arrays, recipe, valve
                )
                self.plotter.subplot(*self.valve_top_slots[valve])
                self.valve_top_panels[valve] = ValveCloseupPanel(
                    self.plotter, metadata, arrays, recipe, valve, view="top"
                )
        if self.valve_flow:
            from cardioforger.diagnostics.inspection_curves import NativeTimePanel

            for column, (valve, metric) in enumerate(
                (("MV", "flow"), ("MV", "jet"), ("AV", "flow"), ("AV", "jet"))
            ):
                self.plotter.subplot(
                    self.trace_row + (metric == "jet"), 1 + column // 2
                ) if self.stacked_dashboard else self.plotter.subplot(self.flow_row, column)
                values = arrays[
                    "valve_volume_flow_ml_s"
                    if metric == "flow"
                    else "valve_jet_core_axial_velocity_m_s"
                ][:, column // 2]
                self.flow_panels.append(
                    NativeTimePanel(
                        self.plotter,
                        arrays["valve_flow_times_s"],
                        values,
                        title=f"{valve} ANNULAR Q" if metric == "flow" else f"{valve} JET CORE",
                        units="ml/s" if metric == "flow" else "m/s",
                        color="#72c6b8" if metric == "flow" else "#e5bc73",
                    )
                )
        self._traces()
        if self.twelve_lead:
            self._twelve_leads()
        self.update(self.index)
        self.restore_cameras(recipe.get("cameras", {}))

    def _panels(self):
        preset = self.recipe["preset"]
        if preset in ("standard-views", "flow"):
            return [*VIEW_NAMES, "3D"]
        return ["3D"] if preset == "anatomy-3d" else [self.recipe["view"]]

    def _text(self, text, position, size=10, color=FOREGROUND):
        return self.plotter.add_text(
            text, position=position, viewport=True, font_size=size, color=color, font="arial"
        )

    def _initialize_camera(self, name, *, reserve_legend=False):
        camera = self.plotter.camera
        camera.parallel_projection = True
        if name == "3D":
            position = self.arrays["frame/0/position_mm"]
            center = (position.min(axis=0) + position.max(axis=0)) / 2
            span = np.max(np.ptp(position, axis=0))
            camera.position = center + np.array([1.5, -2, 1.0]) * span
            camera.focal_point = center
            camera.up = (0, 0, 1)
            camera.parallel_scale = span * 0.62
            if reserve_legend:
                # Keep the enhanced layout's anatomy above its flow/scope legend.
                direction = np.asarray(camera.direction)
                up = np.asarray(camera.up, dtype=float)
                up -= direction * np.dot(up, direction)
                shift = up / np.linalg.norm(up) * span * 0.12
                camera.position = np.asarray(camera.position) - shift
                camera.focal_point = np.asarray(camera.focal_point) - shift
                camera.parallel_scale *= 1.25
        else:
            plane = self.metadata["planes"][name]
            lo, hi = np.asarray(plane["limits_mm"])
            center = (lo + hi) / 2
            sign = -1 if plane["mirror_x"] else 1
            # Depth increases down; A3C alone mirrors lateral coordinates.
            camera.position = (*center, -sign * 1000)
            camera.focal_point = (*center, 0)
            camera.up = (0, -1, 0)
            camera.parallel_scale = (hi[1] - lo[1]) * 0.56

    def _camera_slots(self):
        slots = dict(self.panel_slots)
        slots.update({field: (row, 3) for row, field in enumerate(self.field_panels)})
        slots.update({f"valve_{valve}": self.valve_slots[valve] for valve in self.valve_panels})
        slots.update(
            {f"valve_{valve}_top": self.valve_top_slots[valve] for valve in self.valve_top_panels}
        )
        return slots

    def cameras(self):
        result = {}
        for name, slot in self._camera_slots().items():
            self.plotter.subplot(*slot)
            camera = self.plotter.camera
            result[name] = {
                "position": list(camera.position),
                "focal_point": list(camera.focal_point),
                "up": list(camera.up),
                "parallel_scale": camera.parallel_scale,
                "parallel_projection": camera.parallel_projection,
            }
        return result

    def restore_cameras(self, cameras):
        for name, slot in self._camera_slots().items():
            if name in cameras:
                self.plotter.subplot(*slot)
                for key, value in cameras[name].items():
                    setattr(self.plotter.camera, key, value)

    def _lumen_rgb(self):
        colors = self.metadata.get("region_colors", {})
        return np.array(
            [
                [int(h.lstrip("#")[i : i + 2], 16) for i in (0, 2, 4)]
                for h in (colors.get(str(tag), color) for tag, color in LUMEN_PROXY_LABELS.items())
            ]
        )

    def _mesh(self, key, points, *, faces=None, lines=None, colors=None, color=None, **kwargs):
        if key.split("/")[0] in VIEW_NAMES:
            points = np.array(points, copy=True)
            points[:, 2] *= 1 if key.startswith("A3C/") else -1
        mesh = self.pv.PolyData(points, faces=faces, lines=lines)
        if colors is not None and mesh.n_cells:
            mesh.cell_data["rgb"] = colors
        lumen = kwargs.pop("split_lumen", False)
        if lumen and mesh.n_cells:
            proxy = np.any(np.all(colors[:, None, :] == self._lumen_rgb()[None], axis=-1), axis=1)
            self._mesh_object(
                key.rsplit("/", 1)[0] + "/lumen",
                mesh.remove_cells(~proxy) if proxy.any() else self.pv.PolyData(),
                color=LUMEN_COLOR,
                opacity=LUMEN_OPACITY,
            )
            if proxy.any():
                mesh = mesh.remove_cells(proxy)
        return self._mesh_object(key, mesh, colors=colors, color=color, **kwargs)

    def _mesh_object(self, key, mesh, *, colors=None, color=None, **kwargs):
        if key not in self.layers:
            # The actor survives frame changes, including an empty fluid/tracer state.
            if not mesh.n_points:
                seed = self.pv.PolyData(np.zeros((1, 3)))
                if colors is not None:
                    seed.cell_data["rgb"] = np.zeros((1, colors.shape[1]), dtype=np.uint8)
            else:
                seed = mesh
            actor = self.plotter.add_mesh(
                seed,
                scalars="rgb" if colors is not None else None,
                rgb=colors is not None,
                color=color,
                show_scalar_bar=False,
                reset_camera=False,
                lighting=key.startswith("3D/"),
                ambient=0.25,
                diffuse=0.75,
                specular=0.15,
                render=False,
                **kwargs,
            )
            self.layers[key] = actor
        actor = self.layers[key]
        actor.mapper.SetInputData(mesh)
        actor.visibility = bool(mesh.n_points)
        return actor

    def _dashboard_traces(self):
        from cardioforger.diagnostics.inspection_curves import NativeTimePanel

        history = self.arrays["history_times_s"]
        self.time_bounds = (float(history[0]), float(history[-1]))
        self.trace_x = (0.0, 1.0)  # Older cursors are absent; charts own their native markers.
        pressure = self.arrays["chambers_mmhg"][:, [0, 2, 3, 1]]
        specifications = (
            (
                history,
                pressure,
                "Pressure",
                "mmHg",
                ("#ef8377", "#6ab9ed", "#e5bc73", "#bd9ded"),
                ("LV", "RV", "LA", "RA"),
            ),
            (
                self.arrays["strain_times_s"],
                self.arrays["lv_longitudinal_strain_percent"],
                "LV longitudinal strain",
                "%",
                ("#e5bc73", "#72c6b8", "#bd9ded"),
                ("A2C", "A3C", "A4C"),
            ),
        )
        for row, (times, values, title, units, colors, labels) in enumerate(specifications):
            self.plotter.subplot(self.trace_row + row, 0)
            self.time_panels.append(
                NativeTimePanel(
                    self.plotter,
                    times,
                    values,
                    title=title,
                    units=units,
                    color=colors,
                    labels=labels,
                )
            )
        self.plotter.subplot(self.trace_row, 0)
        self.clock = self._text("", (0.65, 0.96), 8)

    def _traces(self):
        if self.stacked_dashboard:
            self._dashboard_traces()
            return
        self.plotter.subplot(self.trace_row, 0)
        history = self.arrays["history_times_s"]
        pressure = self.arrays["chambers_mmhg"]
        self.time_bounds = (float(history[0]), float(history[-1]))
        strips = [
            (
                "VENTRICLES / mmHg",
                history,
                [(pressure[:, 0], "#ef8377"), (pressure[:, 2], "#6ab9ed")],
            ),
            ("ATRIA / mmHg", history, [(pressure[:, 3], "#e5bc73"), (pressure[:, 1], "#bd9ded")]),
        ]
        if self.longitudinal_strain:
            values = self.arrays["lv_longitudinal_strain_percent"]
            reference = self.metadata["longitudinal_strain"]["reference_time_s"]
            strips.append(
                (
                    f"LV LS / % · ref {reference:.3f} s · A2C amber / A3C teal / A4C violet",
                    self.arrays["strain_times_s"],
                    [
                        (values[:, 0], "#e5bc73"),
                        (values[:, 1], "#72c6b8"),
                        (values[:, 2], "#bd9ded"),
                    ],
                )
            )
        if "ecg_times_s" in self.arrays:
            strips.append(
                ("ECG II / mV", self.arrays["ecg_times_s"], [(self.arrays["ecg_ii_mv"], "#64d6c1")])
            )
        else:
            strips.append(("ECG II / unavailable", history, []))
        count = len(strips)
        width, height = self.recipe["window_size"]
        aspect = (
            width
            * self.trace_columns
            / (self.content_columns + (ECG_COLUMN_WEIGHT if self.twelve_lead else 0))
            / (height * self.trace_height)
        )
        self.trace_extent = (count + 0.2) * aspect
        self.trace_x = (self.trace_extent * 0.07, self.trace_extent * 0.92)
        for strip, (label, times, curves) in enumerate(strips):
            values = np.concatenate([curve for curve, _ in curves]) if curves else np.array([0, 1])
            low, high = min(0, values.min()), max(0, values.max())
            if high == low:
                high = low + 1
            base = count - 1 - strip

            def y(value, base=base, low=low, high=high):
                return base + 0.12 + 0.65 * (value - low) / (high - low)

            self._text(f"{label}  [{low:.2g}, {high:.2g}]", (0.015, (base + 0.70) / count), 9)
            x = self.trace_x[0] + (times - history[0]) / (history[-1] - history[0]) * np.ptp(
                self.trace_x
            )
            for curve, color in curves:
                self._polyline(
                    f"trace/{strip}/{color}",
                    np.column_stack((x, y(curve), np.zeros(len(x)))),
                    color,
                )
            self._polyline(
                f"zero/{strip}",
                np.array([[self.trace_x[0], y(0), 0], [self.trace_x[1], y(0), 0]]),
                "#344251",
            )
            cursor = self._polyline(
                f"cursor/{strip}",
                np.array(
                    [[self.trace_x[0], base + 0.08, 0.1], [self.trace_x[0], base + 0.83, 0.1]]
                ),
                "#e8eef5",
            )
            self.cursors.append(cursor)
        self._text("LV coral · RV blue · LA amber · RA violet", (0.015, 0.01), 8)
        self.clock = self._text("", (0.69, 0.01), 9)
        camera = self.plotter.camera
        camera.parallel_projection = True
        camera.position = (self.trace_extent / 2, count / 2, 100)
        camera.focal_point = (self.trace_extent / 2, count / 2, 0)
        camera.up = (0, 1, 0)
        camera.parallel_scale = (count + 0.2) / 2
        self.plotter.subplot(1, 2 if len(self.panels) > 1 else 0)
        self._text("Prescribed-wall flow · experimental model", (0.035, 0.035), 7, "#8b9bab")
        if self.recipe["flow_colors"] == "direction":
            self._text(
                f"Flow direction · display cap {self.recipe['maximum_speed_m_s']:.2g} m/s",
                (0.035, 0.085),
                7,
                "#8b9bab",
            )

    def _twelve_leads(self):
        """Cabrera-ordered leads on one shared signed scale, synced to the frame cursor."""
        from cardioforger.ecg.leads import LEADS

        self.plotter.subplot(0, self.content_columns)
        times = self.arrays["ecg_times_s"]
        values = self.arrays["ecg_leads_mv"]
        rows = len(CABRERA)
        width, height = self.recipe["window_size"]
        aspect = width * ECG_COLUMN_WEIGHT / (self.content_columns + ECG_COLUMN_WEIGHT) / height
        top, bottom = rows + 1.4, -0.6
        extent = (top - bottom) * aspect
        self.ecg_x = (0.17 * extent, 0.95 * extent)
        peak = max(float(np.abs(values).max()), 1e-6)
        gain = 0.8 / peak  # the largest excursion fills most of a row, as on paper
        span = self.time_bounds[1] - self.time_bounds[0]
        x = self.ecg_x[0] + (times - self.time_bounds[0]) / span * np.ptp(self.ecg_x)
        for grid_s in np.arange(np.ceil(self.time_bounds[0] / 0.2) * 0.2, self.time_bounds[1], 0.2):
            gx = self.ecg_x[0] + (grid_s - self.time_bounds[0]) / span * np.ptp(self.ecg_x)
            self._polyline(
                f"ecg12/grid/{grid_s:.1f}", np.array([[gx, 0.3, -0.1], [gx, rows, -0.1]]), "#22303d"
            )
        for row, name in enumerate(CABRERA):
            base = rows - 0.5 - row
            sign = -1 if name.startswith("-") else 1
            curve = sign * values[:, LEADS.index(name.lstrip("-"))]
            self._polyline(
                f"ecg12/zero/{name}",
                np.array([[self.ecg_x[0], base, 0], [self.ecg_x[1], base, 0]]),
                "#2b3946",
            )
            self._polyline(
                f"ecg12/trace/{name}",
                np.column_stack((x, base + gain * curve, np.zeros(len(x)))),
                "#64d6c1",
            )
            label = name.replace("-", "\u2212")
            self._text(label, (0.015, (base - bottom - 0.15) / (top - bottom)), 9)
        bar = 0.2 if peak >= 0.2 else 0.1 if peak >= 0.1 else 0.05
        bx = 0.975 * extent
        self._polyline(
            "ecg12/calibration", np.array([[bx, 0.05, 0], [bx, 0.05 + gain * bar, 0]]), "#e8eef5"
        )
        self._text("12-LEAD ECG · CABRERA", (0.03, 0.965), 10)
        self._text(
            f"Bar {bar:g} mV · synthetic ECG",
            (0.03, 0.005),
            7,
            "#8b9bab",
        )
        self.ecg_cursors.append(
            self._polyline(
                "ecg12/cursor",
                np.array([[self.ecg_x[0], 0.2, 0.1], [self.ecg_x[0], rows, 0.1]]),
                "#e8eef5",
            )
        )
        camera = self.plotter.camera
        camera.parallel_projection = True
        center = (extent / 2, (top + bottom) / 2)
        camera.position = (*center, 100)
        camera.focal_point = (*center, 0)
        camera.up = (0, 1, 0)
        camera.parallel_scale = (top - bottom) / 2

    def _polyline(self, key, points, color):
        lines = np.r_[len(points), np.arange(len(points))]
        self._mesh(key, points, lines=lines, color=color, line_width=1.5)
        return self.layers[key].mapper.GetInput()

    def update(self, index):
        if not 0 <= index < len(self.arrays["frame_times_s"]):
            raise ValueError("Frame index outside the saved native timeline")
        self.index = int(index)
        prefix = f"frame/{index}"
        for name in self.panels:
            self.plotter.subplot(*self.panel_slots[name])
            if name == "3D":
                self._update_3d(prefix)
                continue
            base = f"{prefix}/{name}"
            if self.recipe["tissue"]:
                self._mesh(
                    f"{name}/tissue",
                    self.arrays[f"{base}/points"],
                    faces=self.arrays[f"{base}/faces"],
                    colors=self.arrays[f"{base}/rgb"],
                    split_lumen=self.recipe.get("lumen_proxies", False),
                )
                lines = self.arrays[f"{base}/lines"]
                xyz = np.column_stack((lines.reshape(-1, 2), np.full(lines.size // 2, 0.05)))
                connectivity = np.column_stack(
                    (np.full(len(lines), 2), np.arange(len(lines) * 2).reshape(-1, 2))
                ).ravel()
                self._mesh(
                    f"{name}/lines",
                    xyz,
                    lines=connectivity,
                    colors=self.arrays[f"{base}/line_rgb"],
                    line_width=1,
                )
            if self.recipe["flow"]:
                colors = flow_rgb(
                    self.arrays[f"{base}/flow_direction"],
                    self.arrays[f"{base}/flow_speed"],
                    self.recipe["maximum_speed_m_s"],
                    mirror=name == "A3C",
                    mode=self.recipe["flow_colors"],
                )
                self._mesh(
                    f"{name}/flow",
                    self.arrays[f"{base}/flow_points"],
                    faces=self.arrays[f"{base}/flow_faces"],
                    colors=colors,
                )
            if self.recipe["tracers"]:
                xy = self.arrays[f"{base}/tracer_xy"]
                alpha = self.arrays[f"{base}/tracer_alpha"]
                if self.recipe.get("tracers_in_pool", False):
                    keep = in_pool(xy, self.arrays[f"{base}/flow_polygons"])
                    xy, alpha = xy[keep], alpha[keep]
                colors = np.column_stack((np.full((len(xy), 3), 255), np.rint(alpha * 255))).astype(
                    np.uint8
                )
                self._mesh(
                    f"{name}/tracers",
                    np.column_stack((xy, np.full(len(xy), 0.07))),
                    colors=colors,
                    point_size=5,
                )
                xy = self.arrays[f"{base}/wall_xy"]
                self._mesh(
                    f"{name}/walls",
                    np.column_stack((xy, np.full(len(xy), 0.08))),
                    color="#ff5555",
                    point_size=6,
                )
            if self.recipe.get("valve_overlay", False):
                self._leaflet_overlay(prefix, name)
            # Camera side changes for A3C; use display depth rather than world z ordering.
            self.plotter.renderer.ResetCameraClippingRange()
        stamp = float(self.arrays["frame_times_s"][index])
        for row, panel in enumerate(self.field_panels.values()):
            self.plotter.subplot(row, 3)
            panel.update(index)
            self.plotter.renderer.ResetCameraClippingRange()
        for panels, slots in (
            (self.valve_panels, self.valve_slots),
            (self.valve_top_panels, self.valve_top_slots),
        ):
            for valve, panel in panels.items():
                self.plotter.subplot(*slots[valve])
                panel.update(index)
                self.plotter.renderer.ResetCameraClippingRange()
        for panel in (*self.pv_panels, *self.flow_panels, *self.time_panels):
            panel.update(stamp)
        x = self.trace_x[0] + (stamp - self.time_bounds[0]) / np.ptp(self.time_bounds) * np.ptp(
            self.trace_x
        )
        for cursor in self.cursors:
            points = self.pv.wrap(cursor).points
            points[:, 0] = x
            cursor.GetPoints().Modified()
        if self.ecg_cursors:
            ecg_x = self.ecg_x[0] + (stamp - self.time_bounds[0]) / np.ptp(
                self.time_bounds
            ) * np.ptp(self.ecg_x)
            for cursor in self.ecg_cursors:
                points = self.pv.wrap(cursor).points
                points[:, 0] = ecg_x
                cursor.GetPoints().Modified()
        clock = f"t = {stamp:.3f} s · native {index + 1}/{len(self.arrays['frame_times_s'])}"
        if f"{prefix}/shell_time_s" in self.arrays:
            delta_ms = (float(self.arrays[f"{prefix}/shell_time_s"]) - stamp) * 1000
            clock += f" · shell Δt {delta_ms:+.0f} ms"
        self.clock.SetInput(clock)
        # Toggle existing actors without rebuilding the scene.
        for key, actor in self.layers.items():
            category = key.rsplit("/", 1)[-1]
            if category in ("tissue", "lines", "surface", "lumen") or category.startswith(
                ("valve_", "native_wall_")
            ):
                actor.visibility = self.recipe["tissue"] and bool(
                    actor.mapper.GetInput().GetNumberOfPoints()
                )
            elif category == "flow":
                actor.visibility = self.recipe["flow"] and bool(
                    actor.mapper.GetInput().GetNumberOfPoints()
                )
            elif category in ("tracers", "walls"):
                actor.visibility = self.recipe["tracers"] and bool(
                    actor.mapper.GetInput().GetNumberOfPoints()
                )

    def _leaflet_overlay(self, prefix, name):
        """High-contrast leaflets above flow and tracers: exact shell cut filled white with a
        dark rim, plus triangles within 1.5 mm of the plane as a translucent white band."""
        from cardioforger.diagnostics.anatomy import SHELL_THICKNESS_MM, leaflet_sections
        from cardioforger.diagnostics.inspection_bundle import polygon_mesh

        plane = {
            key: np.asarray(self.metadata["planes"][name][key], dtype=float)
            for key in ("origin", "u", "v", "normal")
        }
        cuts, bands = [], []
        marker = f"{prefix}/valve_"
        for key in self.arrays:
            if not (key.startswith(marker) and key.endswith("_position_m")):
                continue
            valve = key[len(marker) : -len("_position_m")]
            triangles = self.arrays.get(f"{marker}{valve}_triangles")
            if triangles is None or not len(triangles):
                continue
            points = self.arrays[key] * 1000
            thickness = self.arrays.get(f"{marker}{valve}_triangle_thickness_m")
            thickness = SHELL_THICKNESS_MM if thickness is None else thickness * 1000
            cuts.extend(leaflet_sections(points, triangles, plane, thickness))
            bands.extend(band_triangles(points, triangles, plane, OVERLAY_BAND_MM))
        white = np.array([255, 255, 255], dtype=np.uint8)
        points, faces, colors = polygon_mesh(bands, [white] * len(bands), [0.086] * len(bands))
        self._mesh(f"{name}/leaflet_band", points, faces=faces, colors=colors, opacity=0.35)
        points, lines = closed_loops(cuts, 0.088)
        self._mesh(f"{name}/leaflet_rim", points, lines=lines, color=LEAFLET_EDGE, line_width=6)
        points, faces, colors = polygon_mesh(cuts, [white] * len(cuts), [0.09] * len(cuts))
        self._mesh(f"{name}/leaflet_cut", points, faces=faces, colors=colors)
        points, lines = closed_loops(cuts, 0.092)
        self._mesh(f"{name}/leaflet_edge", points, lines=lines, color="white", line_width=2.5)

    def _update_3d(self, prefix):
        triangles = self.arrays["surface_triangles"]
        faces = np.column_stack((np.full(len(triangles), 3), triangles)).ravel()
        self._mesh(
            "3D/surface",
            self.arrays[f"{prefix}/position_mm"],
            faces=faces,
            colors=self.arrays["surface_rgb"],
            opacity=self.metadata.get("anatomy_opacity", 1.0),
            split_lumen=self.recipe.get("lumen_proxies", False),
        )
        for valve, color in self.metadata["valves"].items():
            triangles = self.arrays[f"{prefix}/valve_{valve}_triangles"]
            faces = np.column_stack((np.full(len(triangles), 3), triangles)).ravel()
            self._mesh(
                f"3D/valve_{valve}",
                self.arrays[f"{prefix}/valve_{valve}_position_m"] * 1000,
                faces=faces,
                color=color,
            )
        for name in self.metadata.get("native_walls", {}):
            key = f"{prefix}/native_wall_{name}_"
            tri = self.arrays[key + "boundary_triangles"]
            tri = tri[self.arrays[key + "physical_face_mask"]]
            self._mesh(
                f"3D/native_wall_{name}",
                self.arrays[key + "position_m"] * 1000,
                faces=np.column_stack((np.full(len(tri), 3), tri)).ravel(),
                color="#9ab4ca",
                opacity=0.25,
            )
        if self.recipe["tracers"]:
            active = self.arrays[f"{prefix}/tracer_status"] == TracerStatus.ACTIVE
            self._mesh(
                "3D/tracers",
                self.arrays[f"{prefix}/tracer_mm"][active],
                color="white",
                point_size=5,
            )
        if self.recipe["flow"] and f"{prefix}/coarse_velocity_m_s" in self.arrays:
            velocity = self.arrays[f"{prefix}/coarse_velocity_m_s"]
            points = self.arrays[f"{prefix}/coarse_velocity_points_mm"]
            speed = np.linalg.norm(velocity, axis=1)
            keep = speed > 1e-4
            points, velocity, speed = points[keep], velocity[keep], speed[keep]
            direction = velocity / speed[:, None]
            length = 7 * np.sqrt(np.clip(speed / self.recipe["maximum_speed_m_s"], 0, 1))
            tip = points + length[:, None] * direction
            wing = np.cross(direction, np.eye(3)[np.argmin(abs(direction), axis=1)])
            wing /= np.linalg.norm(wing, axis=1)[:, None]
            back = tip - 0.25 * length[:, None] * direction
            spread = 0.12 * length[:, None] * wing
            segments = np.concatenate(
                (
                    np.stack((points, tip), 1),
                    np.stack((tip, back + spread), 1),
                    np.stack((tip, back - spread), 1),
                )
            )
            lines = np.column_stack(
                (np.full(len(segments), 2), np.arange(len(segments) * 2).reshape(-1, 2))
            ).ravel()
            colors = flow_rgb(
                np.tile([0, -1], (len(speed), 1)),
                speed,
                self.recipe["maximum_speed_m_s"],
                mode="speed",
            )
            self._mesh(
                "3D/flow",
                segments.reshape(-1, 3),
                lines=lines,
                colors=np.tile(colors, (3, 1)),
                line_width=1.5,
            )
        self.plotter.renderer.ResetCameraClippingRange()

    def render(self):
        self.plotter.render()
        return self.plotter.screenshot(return_img=True)

    def close(self):
        self.plotter.close()


class PrescribedGeometryScene:
    """Opt-in design review using the inspection movie interface, with no cardiac traces."""

    def __init__(self, metadata, arrays, *, root_visible=True, window_size=(1920, 800)):
        import pyvista as pv

        from cardioforger.diagnostics.inspection_bundle import (
            validate_prescribed_geometry,
        )
        from cardioforger.diagnostics.inspection_valves import (
            LEAFLET_PALETTE,
            _connectivity,
            _normals,
        )

        validate_prescribed_geometry(arrays)
        self.arrays, self.metadata = arrays, metadata
        self._normals = _normals
        self.plotter = pv.Plotter(shape=(1, 3), off_screen=True, window_size=window_size)
        self.plotter.set_background(BACKGROUND)
        bounds = (
            np.concatenate(
                [arrays[key] for key in ("root_vertices_m", "closed_vertices_m", "open_vertices_m")]
            )
            * 1000
        )
        center = (bounds.min(0) + bounds.max(0)) / 2
        radius = float(np.linalg.norm(bounds - center, axis=1).max())
        self.parts, self.root_actors, self.annotations = [], [], []
        self.camera_records = {}
        views = [
            ("End-on", [0, 0, 1], [0, 1, 0]),
            ("Side", [0, -1, 0], [0, 0, 1]),
            ("Oblique", [1, -1, 0.7], [0, 0, 1]),
        ]
        for col, (name, direction, up) in enumerate(views):
            self.plotter.subplot(0, col)
            self.plotter.renderer.SetTwoSidedLighting(True)
            root = pv.PolyData(
                arrays["root_vertices_m"] * 1000, _connectivity(arrays["root_triangles"])
            )
            _normals(root, arrays["root_triangles"])
            actor = self.plotter.add_mesh(
                root, color="#9ab4ca", opacity=0.42, ambient=0.5, diffuse=0.5, smooth_shading=False
            )
            actor.SetVisibility(root_visible)
            self.root_actors.append(actor)
            mesh = pv.PolyData(
                arrays["closed_vertices_m"] * 1000, _connectivity(arrays["leaflet_triangles"])
            )
            mesh.cell_data["leaflet_rgb"] = LEAFLET_PALETTE[arrays["triangle_leaflet_ids"]]
            _normals(mesh, arrays["leaflet_triangles"])
            self.plotter.add_mesh(
                mesh,
                scalars="leaflet_rgb",
                rgb=True,
                show_scalar_bar=False,
                show_edges=True,
                edge_color="#39434b",
                line_width=0.4,
                ambient=0.5,
                diffuse=0.5,
                smooth_shading=False,
            )
            attached = pv.PolyData(
                arrays["closed_vertices_m"][arrays["attachment_leaflet_vertex_ids"]] * 1000
            )
            self.plotter.add_mesh(
                attached, color="#00dce5", point_size=5, render_points_as_spheres=True
            )
            self.parts.append(mesh)
            text = self.plotter.add_text(
                name + "\nGeometry prototype — prescribed opening, not a simulated beat",
                position="upper_left",
                font_size=10,
                color=FOREGROUND,
            )
            self.annotations.append((name, text))
            vector = np.asarray(direction, float)
            vector /= np.linalg.norm(vector)
            camera = {
                "position": (center + vector * radius * 6).tolist(),
                "focal_point": center.tolist(),
                "up": up,
                "parallel_scale": radius * 1.3,
            }
            self.plotter.camera_position = (camera["position"], camera["focal_point"], up)
            self.plotter.camera.parallel_projection = True
            self.plotter.camera.parallel_scale = camera["parallel_scale"]
            self.plotter.reset_camera_clipping_range()
            self.camera_records[name] = camera
        self.update(0)

    def update(self, index):
        if not isinstance(index, (int, np.integer)) or not 0 <= index < len(
            self.arrays["opening_fraction"]
        ):
            raise ValueError("Design frame index outside prescribed sequence")
        fraction = float(self.arrays["opening_fraction"][index])
        points = self.arrays["pose_vertices_m"][index] * 1000
        for mesh in self.parts:
            mesh.points = points.copy()
            self._normals(mesh, self.arrays["leaflet_triangles"])
        for name, text in self.annotations:
            text.SetText(
                2,
                f"{name} | design opening {fraction:.0%}\n"
                "Geometry prototype — prescribed opening, not a simulated beat",
            )
        self.index = int(index)
        return {"index": self.index, "opening_fraction": fraction}

    def set_root_visible(self, visible):
        for actor in self.root_actors:
            actor.SetVisibility(bool(visible))

    def render(self):
        self.plotter.render()
        return self.plotter.screenshot(return_img=True)

    def close(self):
        self.plotter.close()
