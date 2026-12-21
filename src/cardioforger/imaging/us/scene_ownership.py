"""Optional removal of synthetic surround echoes where a scene owns material.

This consumes scene queries; it neither changes geometry/material IDs nor adds or
deletes particles. Only original mesh labels60/61 are eligible. Classification is
evaluated at saved endpoints and final amplitudes follow existing interpolation.
"""

import torch


class SceneMaterialOwnership:
    """Per-render policy and small endpoint-count history; no persistent point masks."""

    def __init__(self, parts, tissue, imaging_scene, device):
        labels = parts.labels.to(device)[tissue.element]
        selected = (labels == 60) | (labels == 61)
        self.indices = torch.nonzero(selected).flatten()
        self.original_ids = labels[self.indices].to(torch.int32)
        layers = () if imaging_scene is None else imaging_scene.layers
        self.providers = tuple(
            layer for layer in layers if callable(getattr(layer, "material_at", None))
        )
        self.without_provider = tuple(
            layer.name for layer in layers if not callable(getattr(layer, "material_at", None))
        )
        self.scene_present = imaging_scene is not None
        self.records = {}
        self.evaluations = 0

    @property
    def has_queries(self):
        return bool(len(self.indices) and self.providers)

    def replacement_mask(self, frame_index, frame, tissue_world):
        """Bool for eligible rows only; source points and input IDs are not modified."""
        self.evaluations += 1
        removed = torch.zeros(len(self.indices), dtype=torch.bool, device=tissue_world.device)
        provider_counts = {}
        if self.has_queries:
            points = tissue_world[self.indices]
            current = self.original_ids.clone()
            for provider in self.providers:
                # A provider owns this disposable ID buffer, not source labels.
                previous = current.clone()
                current = provider.material_at(points, frame, current, backend="auto")
                if (
                    not isinstance(current, torch.Tensor)
                    or current.shape != self.original_ids.shape
                    or current.dtype != torch.int32
                    or current.device != points.device
                ):
                    raise ValueError(
                        f"{provider.name}: material_at must return same-device int32 (N,)"
                    )
                provider_counts[provider.name] = (current != previous).sum()
            removed = current != self.original_ids
        self.records[int(frame_index)] = {
            "time_s": float(frame.time_s),
            "source_identity": getattr(frame, "source_identity", None),
            "removed_sources": removed.sum(),
            "provider_changed_ids": provider_counts,
        }
        return removed

    def metadata(self):
        """Counts describe endpoint source slots, not pixels or RF power."""
        return {
            "mode": "replace_surround",
            "original_mesh_labels": [60, 61],
            "eligible_mesh_sources": len(self.indices),
            "scene_present": self.scene_present,
            "providers_in_order": [layer.name for layer in self.providers],
            "provider_count": len(self.providers),
            "layers_without_provider": list(self.without_provider),
            "layers_without_provider_count": len(self.without_provider),
            "query_available": bool(self.providers),
            "policy": "Sequential scene material_at queries start from original mesh IDs; "
            "suppress only labels60/61 rows whose final material ID differs. "
            "All other source rows, draws and positions are retained.",
            "unclaimed": "Original amplitudes retained; absent providers mean no suppression, "
            "not universal material coverage.",
            "query_evaluations": self.evaluations,
            "source_frames": [
                {
                    "frame_index": index,
                    "time_s": row["time_s"],
                    "source_identity": row["source_identity"],
                    "queried_sources": len(self.indices) if self.has_queries else 0,
                    "removed_sources": int(row["removed_sources"]),
                    "provider_changed_ids": {
                        name: int(count) for name, count in row["provider_changed_ids"].items()
                    },
                }
                for index, row in sorted(self.records.items())
            ],
            "count_scope": "Geometrically replaced mesh source slots before shadowing; "
            "not necessarily previously nonzero echoes. Provider counts are sequential ID changes.",
            "temporal_policy": "Cached with saved frame state. linear_saved_state interpolates "
            "FINAL suppressed endpoint amplitudes, not exact intermediate ownership.",
            "limits": "US source suppression only, not CT/MR paint, geometry, flow or complete "
            "scene ownership correction. Unsupported providers/regions retain the reference. "
            "Counts are of the geometrically replaced source slots.",
        }
