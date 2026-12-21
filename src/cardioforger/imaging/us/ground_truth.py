"""Model-derived medial-slice labels on the exact ultrasound Cartesian grid.

These are geometric references, not independent clinical annotations. Chamber
ownership beyond endocardial seeds is explicitly inferred; CAMUS papillary/LVOT
and epicardial tracing conventions are not guaranteed by a generic heart mesh.
"""

import numpy as np
import torch

from cardioforger.imaging.parts import CHAMBERS
from cardioforger.imaging.us.engine import USEngine


def cartesian_geometry(protocol, probe, *, device="cpu"):
    """Pixel sample centers and valid sector, matching engine linspace endpoints."""
    engine = USEngine.display_only(protocol, device=device)
    height, width = engine.cartesian_mask.shape
    left, right, bottom, top = engine.cartesian_extent_m
    # Match Torch float32 linspace used in scan conversion before conversion to FP64.
    x = torch.linspace(left, right, width, device=device).cpu().numpy().astype(np.float64)
    z = torch.linspace(top, bottom, height, device=device).cpu().numpy().astype(np.float64)
    zz, xx = np.meshgrid(z, x, indexing="ij")
    local = np.stack((xx, np.zeros_like(xx), zz), -1)
    world = local @ probe.rotation() + np.asarray(probe.origin_m)
    return x, z, world, engine.cartesian_mask.cpu().numpy()


def dominant_transmit(protocol, *, device="cpu"):
    """Dominant focused hat contribution after Cartesian bilinear scan conversion.

    Neighboring receive lines are interpolated before taking the largest beam
    weight. The returned fraction records that a B-mode pixel generally combines
    multiple acquisition instants; selecting one instant remains an approximation.
    """
    if protocol.scheme != "focused":
        raise ValueError("Dominant transmit labels currently require focused B-mode")
    engine = USEngine.display_only(protocol, device=device)
    half = np.deg2rad(protocol.sector_angle_deg) / 2
    beam = torch.linspace(
        -np.deg2rad(protocol.transmit_span_deg) / 2,
        np.deg2rad(protocol.transmit_span_deg) / 2,
        protocol.transmits,
        dtype=torch.float64,
        device=device,
    ).float()
    line = torch.linspace(-half, half, protocol.lines, device=device)
    radial = torch.linspace(
        protocol.near_m, protocol.depth_m, protocol.samples_axial, device=device
    )
    rr, aa = torch.meshgrid(radial, line, indexing="ij")
    phi = torch.atan2(rr * aa.sin(), (rr * aa.cos()).clamp_min(1e-9))
    if protocol.transmits == 1:
        weights = torch.ones((1, protocol.samples_axial, protocol.lines), device=device)
    else:
        spacing = np.deg2rad(protocol.transmit_span_deg) / (protocol.transmits - 1)
        phi = phi.clamp(float(beam[0]), float(beam[-1]))
        weights = (1 - (phi[None] - beam[:, None, None]).abs() / spacing).clamp_min(0)
    # Use the engine polar sample coordinates and actual engine
    # interpolation grid so float32 coordinate rounding and line interpolation match.
    planes = weights[:, None]
    grid = engine.scan_grid.expand(protocol.transmits, -1, -1, -1)
    mixed = torch.nn.functional.grid_sample(planes, grid, align_corners=True)[:, 0]
    fraction, index = mixed.max(0)
    return (
        index.cpu().numpy().astype(np.int16),
        fraction.cpu().numpy(),
        engine.cartesian_mask.cpu().numpy(),
    )


def infer_ventricular_ownership(parts, reference_positions):
    """Face-graph distance extension of LV/RV endocardial seeds, fixed in material.

    Edge lengths are reference-tet centroid distances in metres. Unseeded
    components stay unresolved. Septal ownership is an inferred LV/RV partition,
    not CAMUS's entire-septum LV epicardial trace.
    """
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import dijkstra

    cells = parts.cells.cpu().numpy()
    labels = parts.labels.cpu().numpy()
    seeds = parts.element_chamber.cpu().numpy()
    selected = np.flatnonzero(np.isin(labels, (30, 31)))
    local = cells[selected]
    faces = np.concatenate([local[:, [a for a in range(4) if a != k]] for k in range(4)])
    faces.sort(1)
    owners = np.tile(np.arange(len(selected)), 4)
    order = np.lexsort(faces.T[::-1])
    ordered = faces[order]
    same = np.flatnonzero(np.all(ordered[:-1] == ordered[1:], axis=1))
    a, b = owners[order[same]], owners[order[same + 1]]
    centres = np.asarray(reference_positions)[local].mean(1)
    length = np.linalg.norm(centres[a] - centres[b], axis=1)
    graph = coo_matrix(
        (np.r_[length, length], (np.r_[a, b], np.r_[b, a])),
        shape=(len(selected), len(selected)),
    ).tocsr()
    distances = []
    for chamber in ("LV", "RV"):
        source = np.flatnonzero(seeds[selected] == CHAMBERS.index(chamber))
        distances.append(
            dijkstra(graph, indices=source, min_only=True)
            if len(source)
            else np.full(len(selected), np.inf)
        )
    lv, rv = distances
    resolved = np.isfinite(lv) | np.isfinite(rv)
    ownership = np.full(len(cells), -1, dtype=np.int8)
    ownership[selected[resolved & (lv <= rv)]] = CHAMBERS.index("LV")
    ownership[selected[resolved & (lv > rv)]] = CHAMBERS.index("RV")
    info = {
        "method": (
            "reference-centroid weighted face graph, multi-source distance from existing "
            "cavity-adjacent LV/RV seeds; equal distance resolves LV"
        ),
        "ventricular_elements": len(selected),
        "seed_lv": int((seeds[selected] == CHAMBERS.index("LV")).sum()),
        "seed_rv": int((seeds[selected] == CHAMBERS.index("RV")).sum()),
        "inferred_lv": int((ownership == CHAMBERS.index("LV")).sum()),
        "inferred_rv": int((ownership == CHAMBERS.index("RV")).sum()),
        "unresolved_ventricular": int((~resolved).sum()),
        "septum_limit": (
            "LV/RV material partition is inferred; CAMUS epicardial septal frontier "
            "at RV cavity is not guaranteed"
        ),
    }
    return ownership, info


def cavity_slice_mask(vertices_local, faces, x, z):
    """Closed triangle-surface intersection at elevation zero, even/odd fill.

    Half-open edge and row crossings avoid double counting shared vertices.
    This is the center medial plane, without acoustic elevational integration.
    """
    tri = np.asarray(vertices_local)[np.asarray(faces)]
    segments = []
    for first, second in ((0, 1), (1, 2), (2, 0)):
        a, b = tri[:, first], tri[:, second]
        crossing = (a[:, 1] > 0) != (b[:, 1] > 0)
        rows = np.flatnonzero(crossing)
        fraction = -a[rows, 1] / (b[rows, 1] - a[rows, 1])
        hit = a[rows] + fraction[:, None] * (b[rows] - a[rows])
        segments.append((rows, hit[:, [0, 2]]))
    indices = np.concatenate([item[0] for item in segments])
    hits = np.concatenate([item[1] for item in segments])
    order = np.argsort(indices, kind="stable")
    indices, hits = indices[order], hits[order]
    if len(indices) % 2 or (len(indices) and not np.all(indices[::2] == indices[1::2])):
        raise ValueError("Triangle/plane intersection did not produce paired segment ends")
    a, b = hits[::2], hits[1::2]
    mask = np.zeros((len(z), len(x)), dtype=bool)
    for row, depth in enumerate(z):
        crossing = (a[:, 1] > depth) != (b[:, 1] > depth)
        aa, bb = a[crossing], b[crossing]
        cuts = aa[:, 0] + (depth - aa[:, 1]) * (bb[:, 0] - aa[:, 0]) / (bb[:, 1] - aa[:, 1])
        cuts.sort()
        mask[row] = (np.searchsorted(cuts, x, side="right") % 2) == 1
    return mask


def tetra_slice_labels(vertices_local, cells, labels, x, z, *, tolerance=1e-10):
    """FP64 barycentric tetrahedron containment at exact medial pixel samples.

    Only tetrahedra crossing the medial plane and their projected bounding boxes
    are queried. Ascending input element order owns shared boundary pixels.
    Zero-volume cells are reported, never silently treated as valid tissue.
    """
    tetra = np.asarray(vertices_local)[np.asarray(cells)]
    labels = np.asarray(labels)
    chosen = np.flatnonzero(
        (tetra[:, :, 1].min(1) <= 0) & (tetra[:, :, 1].max(1) >= 0) & (labels != 0)
    )
    output = np.zeros((len(z), len(x)), dtype=np.uint8)
    if not len(chosen):
        return output, {"plane_intersecting_tets": 0, "degenerate_tets": 0}
    corner = tetra[chosen, 0]
    matrix = np.transpose(tetra[chosen, 1:] - corner[:, None], (0, 2, 1))
    det = np.linalg.det(matrix)
    valid = det != 0
    inverse = np.linalg.inv(matrix[valid])
    degenerate = int((~valid).sum())
    chosen, corner = chosen[valid], corner[valid]
    for index, origin, inv in zip(chosen, corner, inverse, strict=True):
        tri = tetra[index]
        xmin, xmax = np.searchsorted(x, [tri[:, 0].min(), tri[:, 0].max()], side="left")
        zmin, zmax = np.searchsorted(z, [tri[:, 2].min(), tri[:, 2].max()], side="left")
        xmax, zmax = min(xmax + 1, len(x)), min(zmax + 1, len(z))
        if xmin >= xmax or zmin >= zmax:
            continue
        zz, xx = np.meshgrid(z[zmin:zmax], x[xmin:xmax], indexing="ij")
        query = np.stack((xx, np.zeros_like(xx), zz), -1)
        bary = (query - origin) @ inv.T
        inside = (bary >= -tolerance).all(-1) & (bary.sum(-1) <= 1 + tolerance)
        region = output[zmin:zmax, xmin:xmax]
        region[inside & (region == 0)] = labels[index]
    return output, {
        "plane_intersecting_tets": len(chosen) + degenerate,
        "degenerate_tets": degenerate,
    }
