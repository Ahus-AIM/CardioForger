"""Inspection voltage surfaces and recorded ECG, with persistent VTK actors."""

import numpy as np

VOLTAGE_LIMITS_MV = (-90.0, 40.0)
BACKGROUND = "#15171c"
INK = "#e8eaee"


def _poly(points, faces):
    import pyvista as pv

    return pv.PolyData(points, np.column_stack([np.full(len(faces), 3), faces]).ravel())


def _lines(points, edges):
    import pyvista as pv

    return pv.PolyData(points, lines=np.column_stack([np.full(len(edges), 2), edges]).ravel())


def _colormap():
    from matplotlib import colormaps
    from matplotlib.colors import ListedColormap

    # Perceptually uniform, resting tissue dark violet (not black, so the shape stays legible).
    return ListedColormap(colormaps["inferno"](np.linspace(0.2, 1.0, 256)))


class ElectricalWaveScene:
    """The 3D panels; ``update`` sets one voltage frame and returns the image."""

    def __init__(self, scene, size, times, ecg_times, ecg_leads, sample):
        import pyvista as pv

        pv.OFF_SCREEN = True
        self.data = dict(np.load(scene))
        d = self.data
        cmap = _colormap()
        width, height = size
        self.plotter = pv.Plotter(
            shape=(3, 2),
            groups=[([2], [0, 1])],
            row_weights=(0.4, 0.4, 0.2),
            window_size=(width, height),
            border=False,
        )
        self.plotter.set_background(BACKGROUND)
        self.outer = [_poly(d["outer_points"], d["outer_faces"]) for _ in range(2)]
        self.cut = _poly(d["cut_points"], d["cut_faces"])
        for mesh in [*self.outer, self.cut]:
            mesh.point_data["v"] = np.full(mesh.n_points, VOLTAGE_LIMITS_MV[0])
        self.network = []
        if "network_points" in d:
            proximal = d["network_edge_class"] < 3
            for keep in (proximal, ~proximal):
                lines = _lines(d["network_points"], d["network_edges"][keep])
                lines.point_data["v"] = np.full(lines.n_points, VOLTAGE_LIMITS_MV[0])
                self.network.append(lines)
        style = dict(scalars="v", cmap=cmap, clim=VOLTAGE_LIMITS_MV, show_scalar_bar=False)
        surface = dict(smooth_shading=True, ambient=0.3, diffuse=0.75, specular=0.15)
        axis, septal, across = d["axis"], d["septal"], d["across"]
        panels = [
            ("Anterior", self.outer[0], across),
            ("Posterior", self.outer[1], -across),
            ("Four-chamber cut-away (inside)", self.cut, across),
            ("His-Purkinje network", None, (across - septal) / np.sqrt(2)),
        ]
        for number, (title, mesh, direction) in enumerate(panels):
            self.plotter.subplot(number // 2, number % 2)
            if mesh is not None:
                self.plotter.add_mesh(mesh, **surface, **style)
            elif self.network:
                ventricles = _poly(d["ventricle_points"], d["ventricle_faces"])
                self.plotter.add_mesh(ventricles, color="#8c93a0", opacity=0.12)
                for lines, width in zip(self.network, (4.0, 1.6), strict=True):
                    self.plotter.add_mesh(lines, line_width=width, **style)
            else:
                title, direction = "Left lateral", -septal
                self.outer.append(_poly(d["outer_points"], d["outer_faces"]))
                self.outer[-1].point_data["v"] = np.full(len(d["outer_points"]), -90.0)
                self.plotter.add_mesh(self.outer[-1], **surface, **style)
            centre = d["cut_origin"] if mesh is self.cut else d["centre"]
            self.plotter.camera.focal_point = centre
            self.plotter.camera.position = centre + 400 * direction
            self.plotter.camera.up = tuple(axis)
            self.plotter.reset_camera()
            self.plotter.camera.zoom(
                {"Four-chamber cut-away (inside)": 1.05, "His-Purkinje network": 1.4}.get(
                    title, 1.15
                )
            )
            self.plotter.add_text(title, font_size=10, color=INK, position="upper_left")

        from cardioforger.diagnostics.inspection_curves import RecordedECGPanel

        self.plotter.subplot(2, 0)
        self.ecg = RecordedECGPanel(
            self.plotter,
            ecg_times,
            ecg_leads[:, [1, 6, 11]],
            title="Recorded ECG II / V1 / V6; mV (uncalibrated)",
            units="mV",
            color=["#64d6c1", "#e3b56b", "#a8a3ee"],
            labels=["II", "V1", "V6"],
        )
        self.sample = sample
        self.arrays = {"frame_times_s": np.asarray(times)}
        self.index = 0

    def update(self, index):
        self.index = index
        time_s = float(self.arrays["frame_times_s"][index])
        frame, moved = self.sample(index, time_s)
        d = self.data
        if moved is not None:
            for mesh in self.outer:
                mesh.points = moved[d["outer_values"]]
                mesh.compute_normals(cell_normals=False, point_normals=True, inplace=True)
            self.cut.points = moved[d["cut_values"]]
            self.cut.compute_normals(cell_normals=False, point_normals=True, inplace=True)
        self.ecg.update(time_s)
        d = self.data
        for mesh in self.outer:
            mesh.point_data["v"][:] = frame["tissue"][d["outer_values"]]
        self.cut.point_data["v"][:] = frame["tissue"][d["cut_values"]]
        if self.network and "purkinje" in frame:
            for lines in self.network:
                lines.point_data["v"][:] = frame["purkinje"]
        self.plotter.subplot(2, 0)
        self.plotter.add_text(
            f"Accepted source time {time_s:.6f} s",
            name="clock",
            position="upper_left",
            font_size=9,
            color=INK,
        )

    def render(self):
        self.plotter.render()
        return self.plotter.screenshot(return_img=True)[:, :, :3].copy()

    def close(self):
        self.plotter.close()
