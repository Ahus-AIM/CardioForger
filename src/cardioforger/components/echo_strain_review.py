"""Overlay material grids on canonical echo and synchronized tissue diagnostics."""

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from cardioforger.components.echo_strain_dataset import CHAMBERS
from cardioforger.diagnostics.imaging_class_video import (
    PALETTE,
    colour_classes,
    compose,
)
from cardioforger.diagnostics.imaging_class_video import (
    render as render_classes,
)
from cardioforger.diagnostics.imaging_videos import encode, to_uint8
from cardioforger.imaging.materials import load_role_assignment
from cardioforger.imaging.publication import require_scanner_result

COLOURS = {"LV": "#52e5f4", "RV": "#ffb255", "LA": "#ff80c5", "RA": "#8bff9c"}


def grid_overlay(pixels, support, connected, colour, shape, *, clip=None):
    """Draw complete material rows first, then clip only the echo overlay's alpha."""
    height, width = shape
    layer = Image.new("RGBA", (width, height))
    draw = ImageDraw.Draw(layer)
    for row in range(len(pixels)):
        for depth in range(pixels.shape[1]):
            x, y = pixels[row, depth]
            if not np.isfinite([x, y]).all():
                continue
            fill = colour if support[row, depth] else "#62707e"
            draw.ellipse((x - 1.5, y - 1.5, x + 1.5, y + 1.5), fill=fill)
            if depth + 1 < pixels.shape[1] and support[row, depth : depth + 2].all():
                draw.line([tuple(pixels[row, depth]), tuple(pixels[row, depth + 1])], fill=colour)
            if row + 1 < len(pixels) and connected[row] and support[row : row + 2, depth].all():
                draw.line([tuple(pixels[row, depth]), tuple(pixels[row + 1, depth])], fill=colour)
    if clip is not None:
        rgba = np.array(layer)
        rgba[..., 3] *= np.asarray(clip, dtype=np.uint8)
        layer = Image.fromarray(rgba)
    return layer


def overlay_points(image, grids, i, shape, *, offsets):
    """Draw the shared chamber/valve layout on a still or a review panel."""
    inplane = any(key.startswith("inplane_") for key in grids)
    for chamber in CHAMBERS:
        prefix = f"inplane_{chamber}" if inplane else chamber
        if f"{prefix}_points_xy_pixel" not in grids:
            continue
        pixels = grids[f"{prefix}_points_xy_pixel"][i]
        support = (
            np.isfinite(pixels).all(-1)
            if inplane
            else (grids[f"{chamber}_elevation_relative_amplitude"][i] >= 0.1)
        )
        connected = (
            grids[f"{prefix}_connected_rows"][i]
            if inplane
            else (grids[f"{chamber}_connected_rows"])
        )
        for offset_x, offset_y, clip in offsets:
            overlay = grid_overlay(pixels, support, connected, COLOURS[chamber], shape, clip=clip)
            image.paste(overlay, (offset_x, offset_y), overlay)
    for key in grids:
        if not key.startswith("inplane_valve_" if inplane else "valve_") or not key.endswith(
            "_points_xy_pixel"
        ):
            continue
        prefix = key.removesuffix("_points_xy_pixel")
        pixels = grids[key][i, :, None, :]
        support = (
            np.isfinite(pixels).all(-1)
            if inplane
            else (grids[prefix + "_elevation_relative_amplitude"][i, :, None] >= 0.1)
        )
        connected = (
            grids[prefix + "_connected_rows"][i] if inplane else grids[prefix + "_connected_rows"]
        )
        if inplane and prefix + "_curve_order" in grids:
            order = grids[prefix + "_curve_order"][i]
            pixels, support = pixels[order], support[order]
            connected = grids[prefix + "_curve_connected_rows"][i]
        for offset_x, offset_y, clip in offsets:
            overlay = grid_overlay(pixels, support, connected, "#ffe65c", shape, clip=clip)
            image.paste(overlay, (offset_x, offset_y), overlay)
    return image


def review(request_path, references, output, *, device="cuda:0"):
    request = json.loads(Path(request_path).read_text())
    job = request["jobs"][0]
    root = Path(request["output"]["directory"])
    folder = require_scanner_result(root, job["id"])
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    metadata = json.loads((folder / "metadata.json").read_text())
    with np.load(folder / "bmode.npz") as data:
        count = len(data["frame_times_s"])
    if not count:
        raise ValueError("Contour review requires acquired frames")
    plain = output.with_name(output.stem + "-classes.mp4")
    if not plain.with_suffix(".reference.json").exists():
        render_classes(root, job["id"], plain, device=device)
    metadata = json.loads((folder / "metadata.json").read_text())
    roles = load_role_assignment(plain.with_suffix(".roles.json"))
    with np.load(folder / "bmode.npz") as data:
        echoes, times = to_uint8(data["frames"], 0, 1), data["frame_times_s"]
    with np.load(plain.with_suffix(".classes.npz")) as data:
        labels, sector = data["part_id"], data["sector"]
        if not np.array_equal(data["frame_times_s"], times):
            raise ValueError("Class and scanner clocks differ")
    coloured, seen = [], set()
    for ids in labels:
        rgb, names = colour_classes(ids, roles, np.ones_like(sector))
        coloured.append(rgb)
        seen.update(names)
    frames = compose(
        echoes,
        times,
        np.stack(coloured),
        times,
        view=job["id"].upper(),
        legend=[name for name in PALETTE if name in seen and name != "background"],
        class_title="Complete idealised map (model diagnostic)",
    )
    width = echoes.shape[2]
    grids = np.load(references)
    inplane = any(key.startswith("inplane_") for key in grids.files)
    if not np.array_equal(grids["time_s"], times):
        raise ValueError("Material and scanner clocks differ")
    rendered = []
    for i, frame in enumerate(frames):
        image = Image.fromarray(frame)
        overlay_points(
            image, grids, i, echoes.shape[1:], offsets=((0, 38, sector), (width, 38, None))
        )
        if any(key.startswith("valve_") for key in grids.files):
            ImageDraw.Draw(image).text(
                (8, image.height - 16),
                (
                    "Smooth current-section tracks; yellow: valve leaflets"
                    if inplane
                    else "Yellow: valve material trackers; gray: low elevation support"
                ),
                fill="#ffe65c",
                font=ImageFont.load_default(size=12),
            )
        rendered.append(np.asarray(image))
    fps = 1 / metadata["protocol"]["frame_interval_s"]
    encode(np.stack(rendered), fps, output, scale=1)
    for index in sorted({0, len(rendered) // 2, len(rendered) - 1}):
        Image.fromarray(rendered[index]).save(
            output.with_name(output.stem + f"-frame-{index:03d}.png")
        )
    grids.close()
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("request", type=Path)
    parser.add_argument("references", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    print(review(args.request, args.references, args.output, device=args.device))


if __name__ == "__main__":
    main()
