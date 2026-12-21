"""Pericardial material ownership at arbitrary world points.

This uses the Euclidean closest-triangle, interpolated normal sign, cumulative
thresholds and base-label rules of ``paint_pericardium``. It does not make the
normal-offset scatterer prisms identical to the painted material in grooves.
CUDA auto uses the existing conservative triangle CSR and assignment kernels;
``reference`` is an explicitly dense, chunked oracle for small controls only.
"""

import torch

from cardioforger.imaging import parts as mesh_parts
from cardioforger.imaging.scene.epicardium import device_positions, vertex_normals
from cardioforger.imaging.scene.paint import (
    BOUND_SLACK_M,
    CELL_M,
    PAIR_BUDGET,
    _block_triangles,
    nearest_triangle,
)


def _assign_torch(points, candidates, triangles, positions, normals, cumulative, ids, contact):
    """Dense nearest reference on a bounded candidate list, lowest global ID wins."""
    assigned = torch.zeros(len(points), dtype=torch.int32, device=points.device)
    on_contact = torch.zeros(len(points), dtype=torch.bool, device=points.device)
    if not len(candidates):
        return assigned, on_contact
    candidates = candidates.sort().values
    triangle_xyz = positions[triangles[candidates]]
    chunk = max(1, PAIR_BUDGET // len(candidates))
    for start in range(0, len(points), chunk):
        query = points[start : start + chunk]
        distance2, local, bary = nearest_triangle(query, triangle_xyz)
        winner = candidates[local]
        corner = triangles[winner]
        closest = (bary[..., None] * positions[corner]).sum(1)
        normal = (bary[..., None] * normals[corner]).sum(1)
        side = ((query - closest) * normal).sum(1)
        threshold = (bary[..., None] * cumulative[corner]).sum(1)
        distance = distance2.sqrt()
        layer = (distance[:, None] < threshold).int().argmax(1)
        hit = (distance < threshold[:, 3]) & (side >= -1e-7)
        assigned[start : start + len(query)] = torch.where(hit, ids[layer], 0)
        if contact is not None:
            on_contact[start : start + len(query)] = hit & contact[winner]
    return assigned, on_contact


def material_at(points_m, frame, base_part_id, scene, *, backend="auto"):
    """Return int32 material IDs, preserving unpainted/nonwritable supplied IDs.

    ``auto`` selects conservative CSR CUDA queries or blocked Torch on CPU.
    ``torch`` forces blocked Torch; ``csr`` requires CUDA. ``reference`` searches
    every triangle and is intended only for small independent geometry controls.
    All variants use the painter's float32 arithmetic after a common translation,
    with strict distance thresholds, side tolerance1e-7m and lowest-index ties.
    No nearest-k approximation or raster lookup is used.
    """
    if backend not in ("auto", "torch", "csr", "reference"):
        raise ValueError("Pericardial query backend must be auto, torch, csr or reference")
    if (
        points_m.ndim != 2
        or points_m.shape[1] != 3
        or points_m.dtype not in (torch.float32, torch.float64)
        or base_part_id.shape != points_m.shape[:1]
        or base_part_id.dtype != torch.int32
        or base_part_id.device != points_m.device
    ):
        raise ValueError("Material query needs world float points and same-device int32 base IDs")
    if backend == "csr" and not points_m.is_cuda:
        raise ValueError("CSR pericardial material queries require CUDA")
    out = base_part_id.clone()
    if not len(points_m) or not len(scene.triangles):
        return out
    device = points_m.device
    vertices = device_positions(frame.positions_m, device)
    triangles = scene.triangles.to(device)
    cumulative = scene.cumulative_m.to(device).float()
    depth = float(cumulative[:, 3].max())
    corners = vertices[triangles]
    # The translation is geometry-owned rather than query-batch-owned. Bounding
    # the query to this box also keeps block keys nonnegative, as painter CSR
    # expects, without clipping points or modifying their physical coordinates.
    origin = corners.amin((0, 1)) - depth - BOUND_SLACK_M
    high = corners.amax((0, 1)) + depth + BOUND_SLACK_M
    writable = (base_part_id == 0) | (base_part_id == 60) | (base_part_id == 61)
    writable &= ((points_m >= origin) & (points_m <= high)).all(1)
    rows = torch.nonzero(writable).flatten()
    if not len(rows):
        return out
    positions = (vertices - origin).float()
    points = (points_m[rows].double() - origin).float()
    normals = vertex_normals(triangles, vertices, scene.surface.node_count).float()
    contact_vertices = getattr(scene, "interatrial_contact", None)
    contact = None if contact_vertices is None else contact_vertices.to(device)[triangles].any(1)
    ids = torch.tensor(
        [mesh_parts.SCENE_PART_IDS[name] for name in mesh_parts.SCENE_PART_NAMES],
        dtype=torch.int32,
        device=device,
    )
    if backend == "reference":
        assigned, on_contact = _assign_torch(
            points,
            torch.arange(len(triangles), device=device),
            triangles,
            positions,
            normals,
            cumulative,
            ids,
            contact,
        )
    else:
        use_csr = points_m.is_cuda and backend != "torch"
        xyz = positions[triangles]
        centroid = xyz.mean(1)
        radius = (xyz - centroid[:, None]).norm(dim=2).amax(1)
        low, high = xyz.amin(1), xyz.amax(1)
        tri_depth = cumulative[triangles][:, :, 3].amax(1)
        blocks, block = torch.unique(
            torch.floor(points / CELL_M).long(),
            dim=0,
            return_inverse=True,
        )
        start, count, flat = _block_triangles(
            blocks,
            CELL_M,
            (centroid, radius, low, high, tri_depth),
            depth,
            PAIR_BUDGET,
            backend="csr" if use_csr else "torch",
        )
        if use_csr:
            from cardioforger.imaging.scene.query_fused import pericardial_assignment

            assigned, on_contact = pericardial_assignment(
                points,
                triangles,
                positions,
                normals,
                cumulative,
                (block, start, count, flat),
                (
                    torch.cat([centroid, radius[:, None], tri_depth[:, None]], 1),
                    torch.cat([low, high], 1),
                ),
                ids,
                contact,
            )
        else:
            assigned = torch.zeros(len(points), dtype=torch.int32, device=device)
            on_contact = torch.zeros(len(points), dtype=torch.bool, device=device)
            for index in range(len(blocks)):
                local = torch.nonzero(block == index).flatten()
                candidates = flat[start[index] : start[index] + count[index]]
                values, touches = _assign_torch(
                    points[local],
                    candidates,
                    triangles,
                    positions,
                    normals,
                    cumulative,
                    ids,
                    contact,
                )
                assigned[local], on_contact[local] = values, touches
    connective = mesh_parts.SCENE_PART_IDS["scene:connective"]
    allowed = (assigned != connective) | (base_part_id[rows] != 0) | on_contact
    write = (assigned != 0) & allowed
    out[rows[write]] = assigned[write]
    return out
