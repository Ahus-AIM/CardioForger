"""Assemble a CT heart mesh and its simulated epicardial fat into one pipeline input.

The fat build chain (``epicardial_fat``, ``joint_fat`` and successors) writes a rooted fat file
with ``points`` (millimetres; the heart's nodes first, then the fat's own) and ``fat_cells``
(indices into ``points``). The pipeline reads one mesh file in metres. The assembly keeps every
array of the heart file, appends the fat points and the fat cells (label 2001, group ``fat``) behind
the heart's, and leaves the heart's cells, triangles, surfaces and vessel-end nodes untouched, so
the heart's node numbers are those of the heart file.

    python -m cardioforger.components.ct_mesh.fat_assembly HEART.npz FAT.npz OUTPUT.npz
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from cardioforger.components.ct_mesh.contract import FAT
from cardioforger.core.hashing import file_sha256

POINT_UNIT_M = 1e-3  # unit of the fat file's points
MAXIMUM_HEART_DEVIATION_M = 1e-9


def assemble(heart_file, fat_file, output_file):
    """Write ``output_file`` (heart first, fat label 2001, group ``fat``); returns the record."""
    heart = dict(np.load(heart_file))
    fat = np.load(fat_file)
    count = len(heart["nodes"])
    deviation = float(np.abs(fat["points"][:count] * POINT_UNIT_M - heart["nodes"]).max())
    if not deviation < MAXIMUM_HEART_DEVIATION_M:
        raise ValueError(f"the fat file's first {count} points are not the heart's nodes")
    cells = np.asarray(fat["fat_cells"])
    out = dict(heart)
    out["nodes"] = np.vstack((heart["nodes"], fat["points"][count:] * POINT_UNIT_M))
    out["cells"] = np.vstack((heart["cells"], cells))
    out["labels"] = np.r_[heart["labels"], np.full(len(cells), FAT)]
    out["groups"] = np.r_[heart["groups"], np.full(len(cells), "fat")]
    used = np.zeros(len(out["nodes"]), bool)
    used[out["cells"].ravel()] = True
    if not used.all():
        raise ValueError(f"{int((~used).sum())} nodes belong to no cell")
    p = out["nodes"][cells]
    volume = (
        np.einsum("ij,ij->i", p[:, 1] - p[:, 0], np.cross(p[:, 2] - p[:, 0], p[:, 3] - p[:, 0]))
        / 6.0
    )
    np.savez(output_file, **out)
    return {
        "nodes": len(out["nodes"]),
        "cells": len(out["cells"]),
        "fat_cells": len(cells),
        "max_heart_node_deviation_m": deviation,
        "fat_volume_ml": float(abs(volume).sum() * 1e6),
        "fat_cells_positive_volume": int((volume > 0).sum()),
        "fat_cells_negative_volume": int((volume < 0).sum()),
        "fat_share_of_cells": len(cells) / len(out["cells"]),
        "heart_file": str(heart_file),
        "heart_sha256": file_sha256(heart_file),
        "fat_file": str(fat_file),
        "fat_sha256": file_sha256(fat_file),
        "output_file": str(output_file),
        "output_sha256": file_sha256(output_file),
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("heart", type=Path)
    parser.add_argument("fat", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args(argv)
    print(json.dumps(assemble(args.heart, args.fat, args.output), indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
