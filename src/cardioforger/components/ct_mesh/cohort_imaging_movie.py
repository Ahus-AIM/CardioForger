"""Matched MR and native-class movies of a cohort cine: the accepted compositor."""

import hashlib
import json
import subprocess
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from cardioforger.diagnostics import imaging_class_video as classes
from cardioforger.diagnostics.imaging_videos import encode, to_uint8  # noqa: F401

from . import cohort_registry as reg

DISPLAY_WINDOW = (0.0, 0.5)
PLAYBACK_FPS = 25
VIEWS = ("A4C", "A2C")
BG = "#101820"
PANEL = "#0a1018"
WHITE = "#edf3fb"
MUTED = "#b1bfcf"
FONT = Path("/usr/share/fonts/truetype/dejavu")
CHAMBER_PALETTE = {
    "LV cavity": "#437df0",
    "RV cavity": "#36b99a",
    "LA cavity": "#70d5fd",
    "RA cavity": "#bd9bfe",
}
PALETTE = classes.PALETTE | CHAMBER_PALETTE


def read(path):
    return json.loads(Path(path).read_text())


def identity(path):
    p = Path(path).resolve(strict=True)
    with p.open("rb") as handle:
        sha = hashlib.file_digest(handle, "sha256").hexdigest()
    return {"path": str(p), "sha256": sha, "bytes": p.stat().st_size}


def write(path, data):
    with path.open("x") as handle:
        json.dump(data, handle, indent=2, allow_nan=False)
        handle.write("\n")


def scanner_centres(protocol, plane):
    ny, nx = protocol["matrix"]
    fovy, fovx = protocol["fov_m"]
    center = np.asarray(plane["center_m"])
    readout = np.asarray(plane["readout_axis"])
    phase = np.cross(plane["normal"], readout)
    u = (np.arange(nx) - (nx - 1) / 2) * (fovx / nx)
    v = (np.arange(ny) - (ny - 1) / 2) * (fovy / ny)
    return center + v[:, None, None] * phase + u[None, :, None] * readout


def font(size, bold=False):
    name = "DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf"
    return ImageFont.truetype(str(FONT / name), size)


def panel_pixels(picture, size):
    """The picture on a panel of ``size``: nearest neighbor up (class labels are never blended),
    box average when a zero-filled picture is finer than the panel (factors above 2)."""
    image = Image.fromarray(picture)
    finer = image.width > size[0] or image.height > size[1]
    method = Image.Resampling.BOX if finer else Image.Resampling.NEAREST
    return image.resize(size, method).convert("RGB")


def compose(case, view_names, views):
    first = views[view_names[0]]
    # The panels stay at twice the native grid. ``views[view]["zero_fill"]`` (default 1) says the
    # MR picture is a k-space zero-filled reconstruction on a grid that many times finer (factor 2
    # fills the panel one to one); the class picture is always the native grid, nearest neighbor.
    count, h, w = first["anatomy"].shape[:3]
    zoom = 2
    w, h = w * zoom, h * zoom
    margin, gutter, header = 18, 12, 61
    pane_h = h + 36
    body_w = 2 * w + gutter + 2 * margin
    present = set.union(*(views[name]["classes"] for name in view_names))
    legend = [label for label in PALETTE if label in present]
    # Fit the longest labels without reducing the anatomical panel widths.
    legend_font = font(13)
    maxw = max((legend_font.getlength(label.replace("_", " ")) for label in legend), default=0)
    cols = max(1, min(4, int((body_w - 2 * margin) / (maxw + 24))))
    legend_rows = (len(legend) + cols - 1) // cols
    footer_y = header + len(view_names) * pane_h
    height = footer_y + 31 + 22 * legend_rows + 13
    frames = []
    for phase in range(count):
        canvas = Image.new("RGB", (body_w, height), BG)
        draw = ImageDraw.Draw(canvas)
        draw.text(
            (margin, 12), f"{reg.label(case['case'])}   /   Cardiac MR", WHITE, font=font(21, True)
        )
        timeline = f"{phase + 1:02d}/{count:02d}  •  {first['clock'][phase]:.3f} s"
        draw.text((body_w - margin, 16), timeline, MUTED, font=font(15), anchor="ra")
        clip_note = case.get("clip_note")
        if clip_note:
            note_font = font(13)
            if note_font.getlength(clip_note) > body_w - 2 * margin:
                raise ValueError("The source/beat caption exceeds the downloadable video header")
            draw.text((margin, 40), clip_note, MUTED, font=note_font)
        for row, view in enumerate(view_names):
            top = header + row * pane_h
            current = views[view]
            fill = current.get("zero_fill", 1)
            names = (
                "MRI" if fill == 1 else f"MRI, zero filled x{fill}",
                "Simulated anatomy (GT)",
            )
            images = (current["mr"][phase], current["anatomy"][phase])
            for slot, (title, image) in enumerate(zip(names, images, strict=True)):
                x = margin + slot * (w + gutter)
                draw.rounded_rectangle((x, top, x + w - 1, top + h + 27), radius=5, fill=PANEL)
                draw.text((x + 9, top + 5), f"{view}  ·  {title}", WHITE, font=font(15, True))
                drawn = panel_pixels(image, (w, h))
                canvas.paste(drawn, (x, top + 25))
        draw.text(
            (margin, footer_y + 1),
            "Simulated tissue and chamber classes",
            MUTED,
            font=font(13, True),
        )
        draw.text(
            (body_w - margin, footer_y + 1),
            f"{PLAYBACK_FPS} fps playback",
            MUTED,
            font=font(13),
            anchor="ra",
        )
        for i, label in enumerate(legend):
            row, col = divmod(i, cols)
            x = margin + (body_w - 2 * margin) * col // cols
            y = footer_y + 26 + 22 * row
            draw.rounded_rectangle((x, y, x + 12, y + 12), radius=2, fill=PALETTE[label])
            draw.text((x + 18, y - 2), label.replace("_", " "), WHITE, font=legend_font)
        frames.append(np.asarray(canvas))
    return np.stack(frames)


def checked_encode(frames, path):
    encode(frames, PLAYBACK_FPS, path, scale=1)
    readback = subprocess.run(
        [
            "ffprobe",
            "-v",
            "error",
            "-select_streams",
            "v:0",
            "-count_frames",
            "-show_entries",
            "stream=codec_name,pix_fmt,width,height,avg_frame_rate,nb_read_frames,duration",
            "-of",
            "json",
            str(path),
        ],
        check=True,
        text=True,
        capture_output=True,
    )
    (stream,) = json.loads(readback.stdout)["streams"]
    if (
        stream["codec_name"] != "h264"
        or stream["pix_fmt"] != "yuv420p"
        or int(stream["nb_read_frames"]) != len(frames)
        or stream["avg_frame_rate"] != f"{PLAYBACK_FPS}/1"
        or not np.isclose(float(stream["duration"]), len(frames) / PLAYBACK_FPS, rtol=0, atol=1e-5)
    ):
        raise ValueError(f"Encoded stream failed native frame count/timing/desktop codec: {stream}")
    return {
        "mp4": identity(path),
        "poster": identity(path.with_suffix(".jpg")),
        "media_probe": stream,
    }


def class_reference(ids, ground_truth):
    """``(rgb, seen, unmapped)``: the class pictures (phases, ny, nx, 3) of the native part ids, the
    classes seen and the parts without a class, as the qualification draws them: the role classes of
    the ground truth's parts, then the four chamber lumens in the chamber palette. ``unmapped`` is
    read before the coloring, so that the qualification can name it as a failed check and the
    display can refuse it."""
    from types import SimpleNamespace

    from cardioforger.imaging.parts import part_ids

    roles = SimpleNamespace(
        parts={
            row["name"]: SimpleNamespace(role=row["role"])
            for row in ground_truth["parts"].values()
            if row["role"] is not None
        }
    )
    mask = np.ones_like(ids, dtype=bool)
    unmapped = list(classes.unmapped_parts(ids, roles, mask))
    rgb, seen = classes.colour_classes(ids, roles, mask)
    for label, hex_rgb in CHAMBER_PALETTE.items():
        selected = ids == part_ids()["lumen:" + label.split()[0]]
        if selected.any():
            rgb[selected] = tuple(bytes.fromhex(hex_rgb[1:]))
            seen.add(label)
    return rgb, seen, unmapped
