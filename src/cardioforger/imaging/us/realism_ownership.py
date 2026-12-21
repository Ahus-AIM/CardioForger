"""Scene source replacement confined to explicitly sampled material support."""

import torch

from cardioforger.imaging.us.realism_scattering import validate_strength
from cardioforger.imaging.us.scene_ownership import SceneMaterialOwnership


class RealismSceneOwnership(SceneMaterialOwnership):
    """Persistent native rows, endpoint material queries, independent controls."""

    def __init__(
        self,
        parts,
        tissue,
        imaging_scene,
        device,
        *,
        pericardial_ownership=False,
        thorax_coverage=0.0,
    ):
        super().__init__(parts, tissue, imaging_scene, device)
        if not isinstance(pericardial_ownership, bool):
            raise ValueError("pericardial_ownership must be bool")
        self.pericardial_ownership = pericardial_ownership
        self.coverage = validate_strength(thorax_coverage, "thorax_coverage")
        if self.coverage > 1:
            raise ValueError(
                "thorax_coverage must be in [0,1]: replacement cannot exceed full ownership"
            )
        self.providers = (
            tuple(
                x
                for x in self.providers
                if x.name == "pericardium" or hasattr(x, "anatomy_identity")
            )
            if pericardial_ownership
            else tuple(x for x in self.providers if hasattr(x, "anatomy_identity"))
        )
        self.coverage_records = {}

    @property
    def has_queries(self):
        return bool(len(self.indices) and self.providers)

    def factors(self, frame_index, frame, tissue_world):
        """Return native source row indices and multiplicative endpoint factors."""
        removed = self.replacement_mask(frame_index, frame, tissue_world)
        factor = torch.ones(len(self.indices), device=tissue_world.device, dtype=torch.float32)
        factor[removed] = 0
        extra = torch.zeros_like(removed)
        self.coverage_records[int(frame_index)] = int(extra.sum())
        return self.indices, factor

    def metadata(self):
        data = super().metadata()
        data.update(
            mode="realism_scene_ownership",
            pericardial_ownership=self.pericardial_ownership,
            thorax_coverage=self.coverage,
            thorax_additional_rows=self.coverage_records,
            limits=(
                "Native60/61 only. Prepared anatomical material ownership; no presumed "
                "gap filling or general layer overlap "
                "resolution. Final endpoint amplitudes interpolate under existing motion "
                "policy."
            ),
        )
        return data
