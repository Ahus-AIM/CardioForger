"""3D view of a prepared His-Purkinje network over the ventricular endocardium.

Network lines are colored by the cable activation time from an ``ecg-trace``
``activation-times.pt`` (ms after the first His activation) or, without a trace, by
the class (His, bundle, fascicle, distal). Junctions are small dots. Requires the
``visualization`` extra (PyVista, off-screen).

usage: python -m cardioforger.diagnostics.conduction_view --network <prepared EP>
  --case <prepared mechanics> --output view.png [--activation-times trace/activation-times.pt]
  [--stack-below activation-map.png]   (centered below the views, as the gallery image)
"""

import argparse
from pathlib import Path

import numpy as np

from cardioforger.electrical.activation import CAVITY_SURFACES, MITRAL_LABEL
from cardioforger.electrical.purkinje import CLASS_NAMES, NETWORK_FILE

CLASS_COLOURS = ("#111111", "#b0179a", "#1f5fd6", "#3a9a5b")
# Directions in the LV frame (septal, anterior); the long axis points up.
VIEWS = {"anterior": (0, 1), "left lateral": (-1, 0), "posterior": (0, -1)}


def lv_frame(case):
    """Apex, long axis (apex to mitral), septal and anterior directions, as in
    :class:`VentricularCoordinates`, from the mechanics case alone."""
    nodes = case["original_nodes"] * 1000.0
    labels = case["parameters"][:, 10].round().astype(int)
    mitral = nodes[np.unique(case["cells"][labels == MITRAL_LABEL])].mean(0)
    cavity = {
        name: nodes[np.unique(case["triangles"][case["surface_ids"] == sid])]
        for name, sid in CAVITY_SURFACES.items()
    }
    apex = cavity["LV"][np.argmax(np.linalg.norm(cavity["LV"] - mitral, axis=1))]
    axis = (mitral - apex) / np.linalg.norm(mitral - apex)
    septal = cavity["RV"].mean(0) - apex
    septal -= (septal @ axis) * axis
    septal /= np.linalg.norm(septal)
    across = np.cross(axis, septal)
    if across[1] > 0:
        across = -across
    return axis, septal, across


def _lines(edges):
    return np.column_stack([np.full(len(edges), 2), edges]).ravel()


def stack(top, below, output):
    """Center ``below`` under ``top`` on white (both PNG paths) and save to ``output``."""
    from PIL import Image

    upper, lower = Image.open(top).convert("RGB"), Image.open(below).convert("RGB")
    width = max(upper.width, lower.width)
    out = Image.new("RGB", (width, upper.height + lower.height), "white")
    out.paste(upper, ((width - upper.width) // 2, 0))
    out.paste(lower, ((width - lower.width) // 2, upper.height))
    out.save(output)


def render(network_dir, case_npz, output, activation_times=None, vmax_ms=None):
    import pyvista as pv
    import torch

    pv.OFF_SCREEN = True
    network = np.load(Path(network_dir) / NETWORK_FILE)
    points, edges = network["points_mm"], network["edges"]
    case = np.load(case_npz)
    nodes = case["original_nodes"] * 1000.0
    surfaces = {}
    for name, sid in CAVITY_SURFACES.items():
        triangles = case["triangles"][case["surface_ids"] == sid]
        faces = np.column_stack([np.full(len(triangles), 3), triangles]).ravel()
        surfaces[name] = pv.PolyData(nodes, faces).clean()
    axis, septal, across = lv_frame(case)
    lines = pv.PolyData(points, lines=_lines(edges))
    scalars, label = None, None
    if activation_times is not None:
        saved = torch.load(activation_times, map_location="cpu", weights_only=True)
        times = saved["purkinje_last_activation_s"].double().numpy()
        times = (times - np.nanmin(times)) * 1000.0
        lines.point_data["activation_ms"] = times
        scalars, label = "activation_ms", "cable activation after His (ms)"
    plotter = pv.Plotter(shape=(1, len(VIEWS)), window_size=(600 * len(VIEWS), 640))
    for column, (title, direction) in enumerate(VIEWS.items()):
        plotter.subplot(0, column)
        for name, colour in (("LV", "#d9a7a0"), ("RV", "#a0b7d9")):
            plotter.add_mesh(surfaces[name], color=colour, opacity=0.18, smooth_shading=True)
        if scalars:
            plotter.add_mesh(
                lines,
                scalars=scalars,
                cmap="viridis_r",
                clim=(0, vmax_ms or float(np.nanpercentile(lines[scalars], 99))),
                line_width=2,
                scalar_bar_args={"title": label, "n_labels": 5} if column == 0 else None,
                show_scalar_bar=column == 0,
            )
        else:
            for index, colour in enumerate(CLASS_COLOURS):
                keep = network["edge_class"] == index
                if keep.any():
                    plotter.add_mesh(
                        pv.PolyData(points, lines=_lines(edges[keep])),
                        color=colour,
                        line_width=4 if index < 3 else 1.5,
                        label=CLASS_NAMES[index],
                    )
            if column == 0:
                plotter.add_legend(bcolor="white", size=(0.25, 0.2))
        junctions = points[network["junction_nodes"]]
        plotter.add_points(junctions, color="#d62728", point_size=3, render_points_as_spheres=True)
        centre = np.vstack([surfaces["LV"].points, surfaces["RV"].points]).mean(0)
        view = direction[0] * septal + direction[1] * across
        plotter.camera.focal_point = centre
        plotter.camera.position = centre + 400 * view
        plotter.camera.up = tuple(axis)
        plotter.reset_camera()
        plotter.camera.zoom(1.1)
        plotter.add_text(title, font_size=11)
    plotter.screenshot(str(output))
    plotter.close()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--network", type=Path, required=True, help="prepared EP directory")
    parser.add_argument("--case", type=Path, required=True, help="prepared mechanics directory")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--activation-times", type=Path)
    parser.add_argument("--vmax-ms", type=float)
    parser.add_argument("--stack-below", type=Path, help="image placed below the views")
    args = parser.parse_args(argv)
    render(args.network, args.case / "case.npz", args.output, args.activation_times, args.vmax_ms)
    if args.stack_below:
        stack(args.output, args.stack_below, args.output)


if __name__ == "__main__":
    main()
