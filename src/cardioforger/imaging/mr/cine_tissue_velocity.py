"""Saved nodal tissue velocity on existing tetrahedral raster ownership.

No proximity search or motion invention: ownership must be requested during the
canonical rasterization. Numerical interpolation follows the raster's device.
"""

import torch

from cardioforger.imaging.parts import MYOCARDIUM_LABELS


def _nodal_velocity(frame, previous_frame, next_frame, device):
    saved = frame.velocities_m_s
    if saved is not None:
        values = torch.as_tensor(saved, dtype=torch.float64, device=device)
        provenance = {"method": "saved_solver_nodal_velocity", "source_times_s": [frame.time_s]}
    else:
        available = [f for f in (previous_frame, next_frame) if f is not None]
        if not available:
            raise ValueError(
                "tissue velocity needs saved nodal velocity or explicit adjacent frames"
            )
        for other in available:
            if (
                other.mesh_identity != frame.mesh_identity
                or other.positions_m.shape != frame.positions_m.shape
            ):
                raise ValueError("finite-difference tissue velocity needs identical nodal topology")
        low = previous_frame if previous_frame is not None else frame
        high = next_frame if next_frame is not None else frame
        if not low.time_s < high.time_s or low.time_s > frame.time_s or high.time_s < frame.time_s:
            raise ValueError("finite-difference frames must bracket the source time")
        values = (
            torch.tensor(high.positions_m, dtype=torch.float64, device=device)
            - torch.tensor(low.positions_m, dtype=torch.float64, device=device)
        ) / (high.time_s - low.time_s)
        provenance = {
            "method": "nodal_position_finite_difference",
            "source_times_s": [low.time_s, high.time_s],
            "limitation": "secant velocity; temporal truncation error not qualified",
        }
    if values.shape != frame.positions_m.shape or not torch.isfinite(values).all():
        raise ValueError("finite nodal velocities matching source vertex order required")
    return values, provenance


def raster_tissue_velocity(
    volume,
    parts,
    frame,
    base_velocity_m_s,
    *,
    previous_frame=None,
    next_frame=None,
    chunk_voxels=65536,
):
    """Return (velocity [nx,ny,nz,3], provenance); preserve blood/background exactly.

    Call canonical ``rasterize_grid(..., element_labels=MYOCARDIUM_LABELS)`` first.
    World-space linear tetrahedral interpolation uses the current deformed mesh.
    Only native myocardium labels30..33 are replaced; shells, proxy bands and
    scene tissues remain untouched. Absent tracked ownership fails explicitly.
    No implicit periodic finite difference is made at the recorded beat boundary.
    """
    if volume.elements is None:
        raise ValueError("tissue velocity requires raster element_labels=MYOCARDIUM_LABELS")
    if volume.frame_source_identity != frame.source_identity:
        raise ValueError("tissue velocity raster/frame source identity differs")
    if isinstance(chunk_voxels, bool) or not isinstance(chunk_voxels, int) or chunk_voxels < 1:
        raise ValueError("chunk_voxels must be a positive integer")
    device = volume.part_id.device
    base = torch.as_tensor(base_velocity_m_s, device=device)
    if base.shape != (*volume.grid.shape, 3) or not base.is_floating_point():
        raise ValueError("base velocity must be floating [nx,ny,nz,3]")
    linear, elements = (v.to(device=device, dtype=torch.long) for v in volume.elements)
    labels = torch.tensor(MYOCARDIUM_LABELS, device=device)
    myocardial = torch.isin(volume.part_id.reshape(-1), labels)
    selected = myocardial[linear]
    untracked = int(myocardial.sum()) - int(selected.sum())
    if untracked and not volume.layer_owned_myocardium:
        raise ValueError("tracked ownership does not cover every native myocardial voxel")
    replacements = getattr(volume, "native_replacement_labels", ())
    if replacements:
        selected |= torch.isin(
            volume.part_id.reshape(-1)[linear], torch.tensor(replacements, device=device)
        )
    linear, elements = linear[selected], elements[selected]
    cell_labels = parts.labels.to(device)[elements]
    if not torch.isin(cell_labels, labels).all():
        raise ValueError("tracked tissue owner is not a native myocardial tetrahedron")
    nodal, provenance = _nodal_velocity(frame, previous_frame, next_frame, device)
    positions = torch.tensor(frame.positions_m, dtype=torch.float64, device=device)
    cells = parts.cells.to(device)
    velocity = base.clone()
    flat = velocity.reshape(-1, 3)
    ny, nz = volume.grid.shape[1:]
    for start in range(0, len(linear), chunk_voxels):
        index = linear[start : start + chunk_voxels]
        ids = cells[elements[start : start + chunk_voxels]]
        corners = positions[ids]
        ijk = torch.stack((index // (ny * nz), (index // nz) % ny, index % nz), -1)
        query = volume.grid.to_world((ijk.to(torch.float64) + 0.5) * volume.grid.spacing_m)
        edges = (corners[:, 1:] - corners[:, :1]).transpose(-1, -2)
        bary = torch.linalg.solve(edges, (query - corners[:, 0])[..., None]).squeeze(-1)
        weights = torch.cat((1 - bary.sum(-1, keepdim=True), bary), -1)
        if not torch.isfinite(weights).all() or (weights < -1e-3).any() or (weights > 1.001).any():
            raise ValueError("tracked myocardial voxel is outside its source tetrahedron")
        flat[index] = (nodal[ids] * weights[..., None]).sum(-2).to(base.dtype)
    provenance.update(
        units="m/s",
        coordinates="world",
        interpolation="linear current-tetrahedron barycentric",
        labels=list(MYOCARDIUM_LABELS),
        interpolated_voxels=len(linear),
        frame_source_identity=frame.source_identity,
        mesh_identity=frame.mesh_identity,
        device=str(device),
        blood_and_surround_preserved=True,
        native_replacement_labels=list(replacements),
        layer_owned_myocardial_voxels_without_tracked_motion=untracked,
        limitation_scope="native myocardial owners and explicitly declared "
        "attached partitions only (atrial muscle that a scene layer owns outside the native mesh "
        "keeps the base velocity and is counted); "
        "no shell/proxy or other scene-tissue motion assigned",
    )
    return velocity, provenance
