"""Static review figures of a built mesh (pyvista, off-screen; gray, little color, no bold).

The mesh is in LPS metres (x patient left, y posterior, z superior): the anterior view looks
from -y, the posterior view from +y, the superior (atrial) view from +z.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

GREY = {30: 0.42, 31: 0.62, 32: 0.78, 33: 0.52, 34: 0.2, 35: 0.2, 36: 0.2, 37: 0.2, 40: 0.9}
SURFACE_GREY = {130: 0.35, 131: 0.55, 132: 0.7, 133: 0.45, 175: 0.8, 178: 0.88}
DISK_COLOUR = (0.62, 0.3, 0.3)


def _grid(mesh):
    import pyvista as pv

    cells = mesh["cells"]
    flat = np.hstack([np.full((len(cells), 1), 4), cells]).ravel()
    grid = pv.UnstructuredGrid(flat, np.full(len(cells), 10, np.uint8), mesh["nodes"] * 1e3)
    grid.cell_data["label"] = mesh["labels"]
    return grid


def _surface(mesh, ids):
    import pyvista as pv

    sel = np.isin(mesh["surface_ids"], ids) & ~mesh["closure_copy"]
    tri = mesh["triangles"][sel]
    faces = np.hstack([np.full((len(tri), 1), 3), tri]).ravel()
    poly = pv.PolyData(mesh["nodes"] * 1e3, faces)
    poly.cell_data["sid"] = mesh["surface_ids"][sel]
    return poly


def _grey_rgb(values, table, default=0.6):
    g = np.array([table.get(int(v), default) for v in values])
    return (np.stack([g, g, g], 1) * 255).astype(np.uint8)


def render(mesh, model, vol, out_dir: Path, case) -> dict:
    import pyvista as pv

    pv.OFF_SCREEN = True
    out = Path(out_dir)
    grid = _grid(mesh)
    paths = {}
    centre = grid.center
    # axes from the data: long axis of the LV cavity surface
    lv = mesh["nodes"][np.unique(mesh["triangles"][mesh["surface_ids"] == 131])] * 1e3
    lv_c = lv.mean(0)

    def views(pl, i, j, grid_, **kw):
        pl.subplot(i, j)
        pl.add_mesh(grid_, **kw)

    # exterior ---------------------------------------------------------------------
    # the outer faces of the tissue: surface 160 light, every outer face without a surface id
    # (root wall, rings, venous and caval stub walls, annular cut faces) dark; the cavity
    # walls are not part of the exterior
    surf = grid.extract_surface()
    orig = surf.point_data["vtkOriginalPointIds"]
    tri = np.sort(orig[surf.faces.reshape(-1, 4)[:, 1:]], axis=1)
    row_id = {
        tuple(r): int(i)
        for r, i in zip(
            np.sort(mesh["triangles"], axis=1).tolist(), mesh["surface_ids"].tolist(), strict=True
        )
    }
    ids_out = np.array([row_id.get(tuple(r), 0) for r in tri.tolist()])
    surf.cell_data["tone"] = np.where(ids_out == 160, 0.80, 0.45)
    outer = surf.extract_cells(np.flatnonzero((ids_out == 160) | (ids_out == 0))).extract_surface()
    labels = grid.cell_data["label"]
    pl = pv.Plotter(shape=(1, 2), off_screen=True, window_size=(1800, 900))
    for j, (direction, tag) in enumerate(
        (((0.0, -1.0, 0.25), "anterior view"), ((0.0, 1.0, 0.25), "posterior view"))
    ):
        pl.subplot(0, j)
        pl.add_mesh(
            outer, scalars="tone", cmap="gray", clim=(0, 1), show_scalar_bar=False, show_edges=False
        )
        pl.add_text(tag + " (dark: no surface id)", font_size=9, color="black")
        pl.camera_position = [tuple(centre + 380 * np.array(direction)), tuple(centre), (0, 0, 1)]
        pl.reset_camera()
    pl.screenshot(out / "exterior.png")
    pl.close()
    paths["exterior"] = str(out / "exterior.png")

    # sections: three orthogonal clips through the LV center ------------------------
    pl = pv.Plotter(shape=(1, 3), off_screen=True, window_size=(2100, 800))
    for j, (normal, up, tag) in enumerate(
        (
            ((0, 0, 1), (0, -1, 0), "axial, seen from below, anterior up"),
            ((0, 1, 0), (0, 0, 1), "coronal, seen from the front"),
            ((1, 0, 0), (0, 0, 1), "sagittal, seen from the right"),
        )
    ):
        sl = grid.clip(normal=normal, origin=lv_c, invert=False)
        rgb = _grey_rgb(sl.cell_data["label"], GREY)
        sl.cell_data["rgb"] = rgb
        pl.subplot(0, j)
        pl.add_mesh(sl, scalars="rgb", rgb=True, show_edges=False)
        pl.add_text(tag, font_size=9, color="black")
        pl.camera_position = [tuple(lv_c - 420 * np.array(normal)), tuple(lv_c), up]
        pl.reset_camera()
    pl.screenshot(out / "sections.png")
    pl.close()
    paths["sections"] = str(out / "sections.png")

    # cavities with orifice/outlet disks --------------------------------------------
    cav = _surface(mesh, tuple(SURFACE_GREY))
    disks = _surface(mesh, (171, 172, 173, 174, 176, 177, 181, 182, 183, 184, 185, 186))
    pl = pv.Plotter(shape=(1, 2), off_screen=True, window_size=(1800, 900))
    for j, (direction, tag) in enumerate(
        (((0.0, -1.0, 0.25), "anterior view"), ((0.0, 1.0, 0.25), "posterior view"))
    ):
        pl.subplot(0, j)
        pl.add_text(tag, font_size=9, color="black")
        if cav.n_cells:
            pl.add_mesh(cav, scalars=None, color=(0.7, 0.7, 0.7), smooth_shading=True)
        if disks.n_cells:
            pl.add_mesh(disks, color=DISK_COLOUR, show_edges=True, line_width=1)
        pl.camera_position = [tuple(centre + 380 * np.array(direction)), tuple(centre), (0, 0, 1)]
        pl.reset_camera()
    pl.screenshot(out / "cavities.png")
    pl.close()
    paths["cavities"] = str(out / "cavities.png")

    # cutaway of the valve rings: tissue labels 34-37 and 40 with the open surface ------
    rings = (
        grid.threshold([34, 40], scalars="label")
        if False
        else grid.extract_cells(np.isin(labels, (34, 35, 36, 37, 40)))
    )
    pl = pv.Plotter(off_screen=True, window_size=(1100, 900))
    pl.add_mesh(outer, color=(0.85, 0.85, 0.85), opacity=0.25)
    if rings.n_cells:
        rgb = _grey_rgb(rings.cell_data["label"], {34: 0.15, 35: 0.3, 36: 0.45, 37: 0.0, 40: 0.7})
        rings.cell_data["rgb"] = rgb
        pl.add_mesh(rings, scalars="rgb", rgb=True)
    pl.add_text("valve rings, anterior view", font_size=9, color="black")
    pl.camera_position = [
        tuple(centre + 380 * np.array((0.3, -1.0, 0.6))),
        tuple(centre),
        (0, 0, 1),
    ]
    pl.screenshot(out / "rings.png")
    pl.close()
    paths["rings"] = str(out / "rings.png")

    # left atrium: its cavity surface seen from behind and from above, with the vein caps
    la_ids = (133, 183, 184, 185, 186, 199)
    la = _surface(mesh, la_ids)
    caps = _surface(mesh, (183, 184, 185, 186, 199))
    if la.n_cells:
        la_c = np.asarray(la.center)
        cap_ids = np.unique(caps.cell_data["sid"]) if caps.n_cells else []
        cap_pts = pv.PolyData(
            np.array([caps.extract_cells(caps.cell_data["sid"] == k).center for k in cap_ids])
            if len(cap_ids)
            else np.zeros((0, 3))
        )
        cap_pts["sid"] = [str(int(k)) for k in cap_ids]
        pl = pv.Plotter(shape=(1, 2), off_screen=True, window_size=(1800, 900))
        for j, (direction, up, tag) in enumerate(
            (
                ((0.0, 1.0, 0.15), (0, 0, 1), "left atrium, posterior view"),
                ((0.0, 0.0, 1.0), (0, -1, 0), "left atrium, superior view, anterior up"),
            )
        ):
            pl.subplot(0, j)
            pl.add_mesh(la, color=(0.75, 0.75, 0.75), smooth_shading=True)
            if caps.n_cells:
                pl.add_mesh(caps, color=DISK_COLOUR, show_edges=True, line_width=1)
            pl.add_text(tag, font_size=9, color="black")
            pl.camera_position = [tuple(la_c + 220 * np.array(direction)), tuple(la_c), up]
            pl.reset_camera()
            if cap_pts.n_points:
                pl.add_point_labels(
                    cap_pts,
                    "sid",
                    font_size=12,
                    shape=None,
                    text_color="black",
                    always_visible=True,
                )
        pl.screenshot(out / "left_atrium.png")
        pl.close()
        paths["left_atrium"] = str(out / "left_atrium.png")
    return paths
