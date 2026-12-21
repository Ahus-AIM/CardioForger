"""Old vessel body that no tube reaches (fragments), found once per asset and replaced zone.

Inside the replaced zone the old body of a vessel is removed and the tube takes over; the body
beyond the hand-over continues from the tube. Pieces of the old body that are not connected to
the hand-over interface of any tube (graph branches dropped with their root, thin pieces cut off
by the removal, pieces of the mask that never joined the tree) would float as separate lumens.
``orphan_voxels`` labels the lumen of every body that remains after the removal (in the patient
frame, on the body's own grid), keeps the connected pieces that touch the removed zone of a tube
vessel and returns the voxels of the others, widened by the wall, as the part of the body to
remove. The result depends on the body set and the replaced nodes only and is cached beside the
asset (``tube-orphans-<hash>.npz``).
"""

from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
from scipy import ndimage
from scipy.spatial import cKDTree

from cardioforger.anatomy.vessel_body import graph_identity

FORMAT = "vessel-tube-orphans-v1"
WIDEN_MM = 3.0
"""The wall and the smoothed edge of a removed piece go with it."""


def orphan_voxels(graph, bodies, replaced, tube_vessels):
    """``{system: (origin_mm, spacing_mm, shape, flat_indices)}`` of the body voxels to remove.

    ``replaced``: bool per graph node (old body removed); ``tube_vessels``: graph vessel names
    that are tubes (their removed zone is the interface a kept piece must touch)."""
    names = [v.name for v in graph.vessels]
    is_tube_vessel = np.array([n in tube_vessels for n in names])
    out = {}
    for system, body in bodies.bodies.items():
        in_body = np.nonzero(np.isin(graph.vessel, [i for i, n in enumerate(names)
                                                    if n in set(body.vessels)]))[0]  # fmt: skip
        if not len(in_body) or not replaced[in_body].any():
            continue
        lumen = np.asarray(body.sdf) < 0
        if not lumen.any():
            continue
        sl = tuple(slice(max(int(a.min()) - 1, 0), int(a.max()) + 2) for a in np.nonzero(lumen))
        lum = lumen[sl]
        corner = np.array([s.start for s in sl])
        idx = np.argwhere(lum)
        pts = body.origin_mm + (idx + corner) * body.spacing_mm
        nearest = cKDTree(graph.position_mm[in_body]).query(pts)[1]
        node = in_body[nearest]
        gone = replaced[node]
        gone_tube = gone & is_tube_vessel[graph.vessel[node]]
        removed = np.zeros(lum.shape, bool)
        removed[tuple(idx[gone].T)] = True
        interface = np.zeros(lum.shape, bool)
        interface[tuple(idx[gone_tube].T)] = True
        keep = lum & ~removed
        labels, count = ndimage.label(keep)
        touch = keep & ndimage.binary_dilation(interface, iterations=2)
        seeded = np.zeros(count + 1, bool)
        seeded[np.unique(labels[touch])] = True
        seeded[0] = False
        piece = keep & ~seeded[labels]
        if not piece.any():
            continue
        grow = round(WIDEN_MM / body.spacing_mm)
        zone = ndimage.binary_dilation(piece, iterations=grow) & ~(keep & seeded[labels])
        flat = np.flatnonzero(zone)
        full = np.unravel_index(flat, lum.shape)
        full_idx = np.ravel_multi_index(
            tuple(a + c for a, c in zip(full, corner, strict=True)), body.shape
        )
        out[system] = (
            np.asarray(body.origin_mm, float),
            float(body.spacing_mm),
            tuple(int(n) for n in body.shape),
            full_idx.astype(np.int64),
            float(piece.sum() * body.spacing_mm**3 / 1000.0),
        )
    return out


def checksum(graph, bodies, replaced, tube_vessels):
    """Key of an orphan result: the graph (node positions, vessel assignment, vessel table), every
    body with its frame, the replaced nodes, the tube vessels and the widening."""
    h = hashlib.sha256(graph_identity(graph).encode())
    h.update(repr(WIDEN_MM).encode())
    h.update(np.packbits(np.asarray(replaced, bool)).tobytes())
    h.update(",".join(sorted(tube_vessels)).encode())
    for system in sorted(bodies.bodies):
        h.update(system.encode())
        h.update(bodies.bodies[system].identity().encode())
    h.update(FORMAT.encode())
    return h.hexdigest()


def cached_orphans(asset_directory, graph, bodies, replaced, tube_vessels):
    """``orphan_voxels`` read from ``<asset>.cache/tube-orphans-<hash>.npz`` or computed and
    written there. Returns ``(fields, computed)``."""
    digest = checksum(graph, bodies, replaced, tube_vessels)
    directory = Path(asset_directory)
    cache = directory.parent / (directory.name + ".cache")
    path = cache / f"tube-orphans-{digest[:16]}.npz"
    if path.exists():
        with np.load(path) as z:
            if str(z["digest"]) == digest:
                fields = {}
                for system in [str(s) for s in z["systems"]]:
                    fields[system] = (
                        z[f"{system}.origin"],
                        float(z[f"{system}.spacing"]),
                        tuple(int(n) for n in z[f"{system}.shape"]),
                        z[f"{system}.flat"],
                        float(z[f"{system}.ml"]),
                    )
                return fields, False
    fields = orphan_voxels(graph, bodies, replaced, tube_vessels)
    try:
        cache.mkdir(parents=True, exist_ok=True)
        arrays = {"digest": digest, "systems": list(fields)}
        for system, (o, sp, shape, flat, ml) in fields.items():
            arrays.update({f"{system}.origin": o, f"{system}.spacing": sp,
                           f"{system}.shape": np.asarray(shape), f"{system}.flat": flat,
                           f"{system}.ml": ml})  # fmt: skip
        np.savez_compressed(path, **arrays)
    except OSError:
        pass
    return fields, True
