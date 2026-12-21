"""Explicit experimental fat subvolumes attached to native myocardial elements."""

import hashlib
import json

import torch

from cardioforger.imaging.volume import VoxelGrid, _rasterize_tets


class NativePartitionLayer:
    name = "native_partition"
    part_names = ("scene:epicardial_fat",)
    epicardial_outside_role = None
    native_replacement_labels = (2001,)

    def __init__(self, parts, spec):
        required = {"schema", "provenance", "mesh_identity", "source_cells", "barycentric_tets"}
        if set(spec) != required or spec["schema"] != 1:
            raise ValueError("native_partition: explicit schema 1 recipe required")
        if spec["mesh_identity"] != parts.mesh_identity:
            raise ValueError("native_partition: source mesh identity differs")
        self.parts = parts
        device = parts.cells.device
        self.owners = torch.as_tensor(spec["source_cells"], dtype=torch.long, device=device)
        self.weights = torch.as_tensor(spec["barycentric_tets"], dtype=torch.float64, device=device)
        if (
            self.owners.ndim != 1
            or self.weights.shape != (len(self.owners), 4, 4)
            or not len(self.owners)
        ):
            raise ValueError(
                "native_partition: nonempty per-tetrahedron owners and barycentric"
                " vertices required"
            )
        if (self.owners < 0).any() or (self.owners >= len(parts.cells)).any():
            raise ValueError("native_partition: source cell index outside mesh")
        if not torch.isin(
            parts.labels[self.owners], torch.tensor([30, 31, 32, 33], device=device)
        ).all():
            raise ValueError("native_partition: only native myocardial owners may be partitioned")
        if (
            not torch.isfinite(self.weights).all()
            or (self.weights < -1e-8).any()
            or (self.weights > 1 + 1e-8).any()
            or not torch.allclose(
                self.weights.sum(-1), torch.ones_like(self.weights[..., 0]), atol=1e-8, rtol=0
            )
        ):
            raise ValueError("native_partition: vertices must be inside their original tetrahedra")
        self.identity = hashlib.sha256(json.dumps(spec, sort_keys=True).encode()).hexdigest()
        self.provenance = spec["provenance"]

    @classmethod
    def build(cls, parts, reference_positions, spec_path):
        del reference_positions
        if spec_path is None:
            raise ValueError(
                "native_partition has no default; a prepared experimental recipe is required"
            )
        return cls(parts, json.loads(spec_path.read_text()))

    def paint(self, part_id, grid, frame):
        device = part_id.device
        positions = torch.tensor(frame.positions_m, dtype=torch.float64, device=device)
        corners = positions[self.parts.cells.to(device)[self.owners.to(device)]]
        points = torch.einsum("tij,tjk->tik", self.weights.to(device), corners).reshape(-1, 3)
        cells = torch.arange(len(points), device=device).reshape(-1, 4)
        local = VoxelGrid((0.0, 0.0, 0.0), grid.spacing_m, grid.shape)
        proposed, _, _ = _rasterize_tets(
            grid.to_grid(points),
            cells,
            torch.full((len(cells),), 2001, device=device),
            local,
            1 << 22,
        )
        eligible = torch.isin(part_id, torch.tensor([30, 31, 32, 33], device=device))
        selected = (proposed == 2001) & eligible
        result = torch.where(selected, 2001, part_id)
        return result, {"scene:epicardial_fat": int(selected.sum())}

    def scatterers(self, density_per_mm3, seed):
        raise ValueError(
            "Experimental native partition is CT/MR-only; US source replacement is unqualified"
        )

    def interfaces(self, frame):
        raise ValueError("Experimental native partition has no qualified acoustic interface model")

    def metadata(self):
        return {
            "name": self.name,
            "identity": self.identity,
            "provenance": self.provenance,
            "status": "experimental imaging-only partition",
            "sub_tetrahedra": len(self.owners),
            "native_replacement_labels": list(self.native_replacement_labels),
            "solver_changed": False,
            "supported_modalities": ["ct", "mr"],
            "motion": "barycentric attachment to original saved myocardial elements",
        }
