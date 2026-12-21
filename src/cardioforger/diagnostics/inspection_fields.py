"""Synchronized native myocardial scalar surfaces with fixed physical scales."""

import numpy as np


class ScalarHeartPanel:
    """One persistent cell-scalar surface; ownership is prepared and archived upstream."""

    def __init__(self, plotter, metadata, arrays, recipe, field):
        import pyvista as pv

        self.arrays, self.field = arrays, field
        self.node_ids = arrays["physiology_node_ids"]
        triangles = arrays["physiology_triangles"]
        faces = np.column_stack((np.full(len(triangles), 3), triangles)).ravel()
        self.mesh = pv.PolyData(arrays["frame/0/position_mm"][self.node_ids].copy(), faces)
        self.mesh.cell_data[field] = arrays[f"frame/0/{field}"].copy()
        electrical = field == "voltage_mv"
        limits = recipe["voltage_clim_mv" if electrical else "active_tension_clim_kpa"]
        self.actor = plotter.add_mesh(
            self.mesh,
            scalars=field,
            preference="cell",
            cmap="magma",
            clim=limits,
            interpolate_before_map=False,
            lighting=False,
            show_scalar_bar=False,
            reset_camera=False,
            render=False,
        )
        plotter.add_text(
            "ELECTRICAL ACTIVATION" if electrical else "ACTIVE FIBRE TENSION",
            position=(0.035, 0.90),
            viewport=True,
            font_size=11,
            color="#dce6ef",
            font="arial",
        )
        plotter.add_scalar_bar(
            title="Vm / mV" if electrical else "Active tension / kPa",
            mapper=self.actor.mapper,
            vertical=False,
            position_x=0.12,
            position_y=0.05,
            width=0.76,
            height=0.11,
            color="#dce6ef",
            title_font_size=11,
            label_font_size=10,
            n_labels=4,
            fmt="%.1f",
            shadow=False,
        )

    def update(self, index):
        self.mesh.points = self.arrays[f"frame/{index}/position_mm"][self.node_ids].copy()
        self.mesh.cell_data[self.field] = self.arrays[f"frame/{index}/{self.field}"].copy()
