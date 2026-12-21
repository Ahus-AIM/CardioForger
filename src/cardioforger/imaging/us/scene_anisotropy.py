"""Opt-in scene material backscatter using declared, lazy fiber attachments."""

from dataclasses import dataclass

import torch

from cardioforger.imaging import parts as mesh_parts
from cardioforger.imaging.scene.fibres import LayerAxialFibreAttachment
from cardioforger.imaging.us import anisotropy


@dataclass
class _Source:
    layer: int
    role: str
    output: torch.Tensor
    local: torch.Tensor
    attachment: object
    unique_owned: int
    valid_rows: torch.Tensor
    owners: torch.Tensor
    owner_inverse: torch.Tensor
    reference_reason: str
    direct_indices: torch.Tensor | None = None


class SceneFibreAnisotropy:
    """Owner-F orientation extension, separate from the layer's position mapping."""

    def __init__(self, prepared):
        self.roles = prepared.materials.properties.roles
        self.sources = []
        self.results = {}
        state = prepared.scene
        offset = state["tissue"].count + state["blood"].count
        names = mesh_parts.part_ids()
        assignment = prepared.materials.assignment
        for layer_index, (cloud, kept, amplitude) in enumerate(state["layer_clouds"]):
            requested = {}
            for name in prepared.imaging_scene.layers[layer_index].part_names:
                role = assignment.parts[name].role
                if self.roles[role].backscatter_anisotropy_db > 0:
                    requested.setdefault(role, []).append(names[name])
            if not requested:
                offset += len(amplitude)
                continue  # In particular A=0 never calls the provider.
            attachment = cloud.fibre_attachment()
            direct = isinstance(attachment, LayerAxialFibreAttachment)
            if attachment is not None and (
                attachment.count if direct else len(attachment.element)
            ) != len(cloud.part_id):
                raise ValueError("Layer fibre attachment must retain the original cloud row order")
            for role, ids in requested.items():
                local = torch.nonzero(
                    torch.isin(cloud.part_id[kept], torch.tensor(ids, device=kept.device))
                ).flatten()
                if not len(local):
                    continue
                valid_rows = local.new_empty(0)
                owners = local.new_empty(0)
                inverse = local.new_empty(0)
                unique_owned = 0
                reason = "no declared fibre attachment"
                if direct:
                    valid_rows = torch.arange(len(local), device=local.device)
                    reason = attachment.model
                elif attachment is not None:
                    parts = attachment.parts
                    element = attachment.element[kept[local]]
                    owned = (element >= 0) & (element < len(parts.cells))
                    unique_owned = int(owned.sum())
                    fibre, gradient = parts.fibre_reference, parts.reference_gradient
                    reason = "missing or mismatched reference fibre/gradient"
                    if (
                        fibre is not None
                        and gradient is not None
                        and fibre.shape == (len(parts.cells), 3)
                        and gradient.shape == (len(parts.cells), 4, 3)
                        and len(parts.cells)
                    ):
                        safe = element.clamp(0, len(parts.cells) - 1)
                        valid = (
                            owned
                            & torch.isfinite(fibre[safe]).all(1)
                            & (fibre[safe].norm(dim=1) > anisotropy.MIN_STRETCH)
                            & torch.isfinite(gradient[safe]).all((1, 2))
                        )
                        valid_rows = torch.nonzero(valid).flatten()
                        owners, inverse = torch.unique(element[valid_rows], return_inverse=True)
                        reason = "invalid/ambiguous owner or unavailable reference direction"
                self.sources.append(
                    _Source(
                        layer_index,
                        role,
                        local + offset,
                        local,
                        attachment,
                        unique_owned,
                        valid_rows,
                        owners,
                        inverse,
                        reason,
                        kept[local] if direct else None,
                    )
                )
            offset += len(amplitude)

    def factors(
        self,
        vertices,
        layer_positions,
        origin,
        frame_index,
        *,
        frame=None,
        independent_vertices=None,
        role_strengths=None,
    ):
        role_strengths = {} if role_strengths is None else role_strengths
        updates, statistics = [], []
        for source in self.sources:
            count = len(source.local)
            factor = torch.ones(count, dtype=torch.float32, device=vertices.device)
            transported = effective = 0
            if len(source.valid_rows):
                if source.direct_indices is not None:
                    direction = source.attachment.directions(
                        vertices, frame=frame, independent_vertices=independent_vertices
                    )[source.direct_indices]
                else:
                    parts = source.attachment.parts
                    direction = anisotropy.transport_fibre(
                        vertices,
                        parts.cells[source.owners],
                        parts.reference_gradient[source.owners],
                        parts.fibre_reference[source.owners],
                    )[source.owner_inverse]
                points = layer_positions[source.layer][source.local[source.valid_rows]]
                beam = anisotropy.insonification_direction(points, origin)
                good = torch.isfinite(direction).all(1) & (
                    direction.norm(dim=1) > anisotropy.MIN_STRETCH
                )
                transported = good.sum()
                effective = (good & (beam.norm(dim=1) > anisotropy.MIN_STRETCH)).sum()
                material = self.roles[source.role]
                factor[source.valid_rows] = anisotropy.anisotropy_factor(
                    direction,
                    beam,
                    material.backscatter_anisotropy_db,
                    material.backscatter_anisotropy_model,
                    strength=role_strengths.get(source.role, 1.0),
                ).float()
                updates.append((source.output, factor))
            diagnostic = factor.detach()
            statistics.append(
                torch.stack(
                    [
                        factor.new_tensor(count),
                        factor.new_tensor(source.unique_owned),
                        factor.new_tensor(len(source.valid_rows)),
                        torch.as_tensor(transported, device=factor.device),
                        torch.as_tensor(effective, device=factor.device),
                        count - torch.as_tensor(effective, device=factor.device),
                        diagnostic.mean(),
                        diagnostic.min(),
                        diagnostic.max(),
                    ]
                )
            )
        self.results[frame_index] = statistics
        return updates

    def describe(self):
        fields = [
            "requested",
            "unique_myocardial_owner",
            "valid_reference",
            "valid_transported",
            "valid_transport_and_beam",
            "unavailable_unity",
            "factor_mean",
            "factor_min",
            "factor_max",
        ]
        return {
            "enabled": True,
            "orientation": "Supporting myocardial owner-tet material extension: f=F f0/|F f0|; "
            "F from the owner tet. No eigenvector inferred from a smoothed axis tensor.",
            "geometry": "Existing triangle/barycentric/fixed-normal-offset positions unchanged; "
            "owner F is not that map's exact Jacobian under general strain. Structural "
            "trabecular shape retains its existing smoothed nodal fibre-tensor field.",
            "law": "Existing role law and strength, point-to-array-centre angle as mesh tissue",
            "unavailable": "Absent/ambiguous owner, missing/invalid reference or transported "
            "direction uses unity; coverage is reported separately from efficacy.",
            "sources": [
                {
                    "layer_index": source.layer,
                    "role": source.role,
                    "requested": len(source.local),
                    "unique_owner": source.unique_owned,
                    "valid_reference": len(source.valid_rows),
                    "unavailable_reference_reason": source.reference_reason,
                    **(
                        {"explicit_geometry_axes": True}
                        if source.direct_indices is not None
                        else {}
                    ),
                }
                for source in self.sources
            ],
            "per_saved_frame": {
                str(frame): [
                    dict(zip(fields, values.cpu().tolist(), strict=True)) for values in rows
                ]
                for frame, rows in sorted(self.results.items())
            },
        }
