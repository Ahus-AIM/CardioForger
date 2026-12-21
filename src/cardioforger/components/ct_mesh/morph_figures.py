"""Overlay figures: target label contours over the morphed mesh in three planes (static, gray)."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.collections import LineCollection

from .morph_target import LPS, Target
from .morph_template import Template

MESH_GREY = "#2b2b2b"
TARGET_TONE = "#b0642a"
POOLS = ("LV", "RV", "LA", "RA", "AO", "PA")


def plane_sections(nodes_ras, tris, axis: int, value: float):
    """Segments (K, 2, 2) of the triangles cut by the plane x_axis = value (2D, other axes)."""
    p = nodes_ras[tris]  # (T, 3, 3)
    d = p[:, :, axis] - value
    keep = (d.min(1) < 0) & (d.max(1) > 0)
    p, d = p[keep], d[keep]
    other = [a for a in range(3) if a != axis]
    segs = []
    for i, j in ((0, 1), (1, 2), (2, 0)):
        cross = (d[:, i] * d[:, j]) < 0
        t = d[cross, i] / (d[cross, i] - d[cross, j])
        pt = p[cross, i] + t[:, None] * (p[cross, j] - p[cross, i])
        segs.append((np.flatnonzero(cross), pt[:, other]))
    out = []
    # pair the two crossing points of each triangle
    tri_pts: dict[int, list] = {}
    for idx, pts in segs:
        for k, q in zip(idx, pts, strict=True):
            tri_pts.setdefault(int(k), []).append(q)
    out.extend(v for v in tri_pts.values() if len(v) == 2)
    return np.asarray(out) if out else np.zeros((0, 2, 2))


def render(tpl: Template, nodes_mm, tgt: Target, out: Path, case, name="overlay.png") -> str:
    out = Path(out)
    nodes_ras = nodes_mm * LPS
    rows = np.flatnonzero(~tpl.closure)
    tris = tpl.tris[rows]
    # target planes through the same anatomical points: take the morphed mesh's own centroids
    fig, axes = plt.subplots(2, 3, figsize=(15, 9.6))
    names = {0: "sagittal (x)", 1: "coronal (y)", 2: "axial (z)"}
    # recompute the centers from the deformed nodes (the template centroids are undeformed)
    from .morph_template import closed_volume_centroid

    cen = {
        n: closed_volume_centroid(nodes_mm, tpl.cavity_closed_surface(n))[1] * LPS for n in POOLS
    }
    rows_c = {
        "ventricles": (cen["LV"] + cen["RV"]) / 2,
        "atria": (cen["LA"] + cen["RA"]) / 2,
    }
    for r, (rname, c) in enumerate(rows_c.items()):
        for k, axis in enumerate((0, 1, 2)):
            ax = axes[r, k]
            segs = plane_sections(nodes_ras, tris, axis, c[axis])
            if len(segs):
                ax.add_collection(
                    LineCollection(segs[:, :, ::-1], colors=MESH_GREY, linewidths=0.6)
                )
            vox = (c[axis] - tgt.origin[axis]) / tgt.h
            i = int(np.clip(round(vox), 0, tgt.blood.shape[axis] - 1))
            sl = [slice(None)] * 3
            sl[axis] = i
            other = [a for a in range(3) if a != axis]
            ext_x = tgt.origin[other[0]] + np.arange(tgt.blood.shape[other[0]]) * tgt.h
            ext_y = tgt.origin[other[1]] + np.arange(tgt.blood.shape[other[1]]) * tgt.h
            for nme in POOLS:
                m = tgt.mask(nme)[tuple(sl)].astype(float)
                if m.any():
                    ax.contour(ext_y, ext_x, m, levels=[0.5], colors=TARGET_TONE, linewidths=0.7)
            body = tgt.mask("BODY")[tuple(sl)].astype(float)
            ax.contour(
                ext_y,
                ext_x,
                body,
                levels=[0.5],
                colors="#8a8a8a",
                linewidths=0.6,
                linestyles="dashed",
            )
            ax.set_aspect("equal")
            ax.set_xlim(ext_y.min() + 5, ext_y.max() - 5)
            ax.set_ylim(ext_x.min() + 5, ext_x.max() - 5)
            # the image arrays are (first other axis, second other axis): plot transposed
            ax.set_xlabel(f"{'xyz'[other[1]]} (mm)", fontsize=8)
            ax.set_ylabel(f"{'xyz'[other[0]]} (mm)", fontsize=8)
            ax.set_title(
                f"{names[axis]} at {'xyz'[axis]} = {c[axis]:.0f} mm, {rname}",
                fontsize=9,
                fontweight="normal",
            )
            ax.tick_params(labelsize=7)
    fig.suptitle(
        f"case {case}: morphed template sections (dark grey) over target pool contours (brown) "
        "and body outline (dashed grey)",
        fontsize=10,
        fontweight="normal",
    )
    fig.tight_layout()
    path = out / name
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return str(path)
