"""Compute the disjoint pad while coronaries and fat are being built.

Only geometry crosses the process boundary. Fiber frames, the fat overlap
check, candidate contract and the pad pair checks still run at assembly.
"""

from __future__ import annotations

import json
import sys
from dataclasses import asdict, replace

import numpy as np

from . import contract, pad, piece_reuse


def _identity(mesh, n, params):
    # Assembly can promote integer labels and indices when appending the fat.
    arrays = [("nodes", np.asarray(mesh.nodes[:n], dtype=np.float64))]
    for name in ("cells", "labels", "triangles", "surface_ids", "vessel_end_nodes"):
        value = getattr(mesh, name)
        arrays.append((name, np.asarray([] if value is None else value, dtype=np.int64)))
    return piece_reuse.make_key(
        "pad_geometry",
        {
            "heart": piece_reuse.digest_arrays(arrays),
            "parameters": asdict(params),
        },
    )["key"]


def save(path, heart, params, result):
    n, c, t = len(heart.nodes), len(heart.cells), len(heart.triangles)
    mesh = result.mesh
    np.savez(
        path,
        key=_identity(heart, n, params),
        n=n,
        record=json.dumps(result.record, default=float),
        nodes=mesh.nodes[n:],
        cells=mesh.cells[c:] - n,
        labels=mesh.labels[c:],
        triangles=mesh.triangles[t:] - n,
        surface_ids=mesh.surface_ids[t:],
        markers=mesh.markers[n:],
    )


def attach(path, heart, params):
    """Offset local pad indices past the assembled heart and its extra fat nodes."""
    with np.load(path, allow_pickle=False) as data:
        n = int(data["n"])
        if n > len(heart.nodes) or str(data["key"]) != _identity(heart, n, params):
            raise ValueError("The precomputed pad belongs to another heart or pad rule")
        record = json.loads(str(data["record"]))
        points = data["nodes"]
        cells, triangles = data["cells"], data["triangles"]
        if any(idx.min() < 0 or idx.max() >= len(points) for idx in (cells, triangles)):
            raise ValueError("Pad indices are outside its local node range")
        offset = len(heart.nodes)
        markers = (
            np.zeros(offset, dtype=np.int64) if heart.markers is None else heart.markers.copy()
        )
        if heart.vessel_end_nodes is not None:
            markers[heart.vessel_end_nodes] = pad.FIXED_MARKER
        result = replace(
            heart,
            nodes=np.vstack((heart.nodes, points)),
            cells=np.vstack((heart.cells, cells + offset)),
            labels=np.r_[heart.labels, data["labels"]],
            triangles=np.vstack((heart.triangles, triangles + offset)),
            surface_ids=np.r_[heart.surface_ids, data["surface_ids"]],
            markers=np.r_[markers, data["markers"]],
            basis=np.vstack((heart.basis, np.tile(np.eye(3), (len(cells), 1, 1)))),
        )
    return pad.PadResult(result, record)


def compute(source, output, rule):
    from .pipeline import load_built_mesh

    arrays, _ = load_built_mesh(source)
    heart = contract.CandidateMesh(
        **{
            k: arrays[k]
            for k in ("nodes", "cells", "labels", "triangles", "surface_ids", "vessel_end_nodes")
        },
        basis=np.broadcast_to(np.eye(3), (len(arrays["cells"]), 3, 3)),
    )
    params = pad.PadParameters(rule=rule)
    result = pad.build_pad(heart, params)
    save(output, heart, params, result)
    print(f"Parallel pad geometry took {result.record['seconds']:.1f} s", flush=True)


if __name__ == "__main__":
    compute(*sys.argv[1:])
