"""Fixed reference ownership for added echoes overlapping native fluid passages.

Normal-offset pericardial source prisms are excluded like the native parts the voxel painter
protects. Filtering retains continuous movement of kept sources, without differentiating discrete
visibility changes.
"""

import hashlib
import json
from dataclasses import replace

import torch

from cardioforger.imaging.scene.epicardium import (
    _cell_faces,
    _face_keys,
    device_positions,
)
from cardioforger.imaging.scene.layer import LayerScatterers
from cardioforger.imaging.scene.solids import cavity_contains


class PassageExclusion:
    def __init__(self, parts, frame, labels, *, vessel_layers=()):
        selected = torch.isin(parts.labels, parts.labels.new_tensor(sorted(labels)))
        faces, _ = _cell_faces(parts.cells[selected])
        key = _face_keys(faces, parts.node_count)
        _, inverse, counts = torch.unique(key, return_inverse=True, return_counts=True)
        self.faces = faces[counts[inverse] == 1]
        points = device_positions(frame.positions_m, parts.cells.device)
        self.triangles = points[self.faces]
        self.index = None
        if self.triangles.is_cuda and len(self.triangles):
            from cardioforger.imaging.scene.cavity_index import CavityIndex

            self.index = CavityIndex(self.triangles)
        payload = {
            "mesh": parts.mesh_identity,
            "frame": getattr(frame, "source_identity", None),
            "labels": sorted(labels),
            "faces": self.faces.cpu().tolist(),
        }
        self.vessel_layers = tuple(vessel_layers)
        if self.vessel_layers:
            payload["vessel_material_exclusion"] = [layer.identity for layer in self.vessel_layers]
        self.identity = hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()
        self.reference_frame = frame
        self.interface_keep = {}
        self.summary = {
            "labels": sorted(labels),
            "reference_frame": payload["frame"],
            "boundary_faces": len(self.faces),
            **(
                {
                    "added_vessels": [layer.name for layer in self.vessel_layers],
                    "added_vessel_ownership": "sampled capsule blood and vessel wall",
                }
                if self.vessel_layers
                else {}
            ),
            "removed_scatterers": {},
            "removed_interface_faces": {},
            "policy": "fixed reference ownership; continuous kept-source motion; "
            "moving boundary crossings need renewed qualification",
        }

    def contains(self, points):
        result = None if self.index is None else self.index.contains(points)
        if result is None:
            result = cavity_contains(points, self.triangles)
        for layer in self.vessel_layers:
            result |= layer.contains_material(points, self.reference_frame, include_wall=True)
        return result

    def filter_cloud(self, cloud):
        kept = torch.nonzero(~self.contains(cloud.move(self.reference_frame))).flatten()
        ids = cloud.part_id[kept]
        # Original pericardial names use reserved scene IDs, not numeric suffixes.
        from cardioforger.imaging.parts import part_ids

        table = part_ids()
        counts = {name: int((ids == table[name]).sum()) for name in cloud.counts_by_part}
        self.summary["removed_scatterers"][str(cloud.seed)] = len(cloud.part_id) - len(kept)
        return LayerScatterers(ids, counts, cloud.seed, lambda frame: cloud.move(frame)[kept])

    def filter_interfaces(self, items, reference_items):
        reference = {x.name: x for x in reference_items}
        result = []
        for item in items:
            if item.name not in self.interface_keep:
                ref = reference[item.name]
                tri = ref.positions[ref.triangles]
                hit = self.contains(torch.cat((tri.reshape(-1, 3), tri.mean(1))))
                blocked = hit[: 3 * len(tri)].reshape(-1, 3).any(1) | hit[3 * len(tri) :]
                self.interface_keep[item.name] = ~blocked
                self.summary["removed_interface_faces"][item.name] = int(blocked.sum())
            keep = self.interface_keep[item.name]
            provider = item._normal_valid_provider
            result.append(
                replace(
                    item,
                    triangles=item.triangles[keep],
                    _normal_valid_provider=None
                    if provider is None
                    else lambda provider=provider, keep=keep: provider()[keep],
                )
            )
        return result
