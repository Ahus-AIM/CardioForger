"""Opt-in per-region electrical summary of accepted coupled steps.

Regions are anatomical and mesh-independent, so a fine and a coarse EP run report
the same quantities: chamber (LV, RV by nearest ventricular cavity surface; RA, LA by
nearest atrial cavity surface) and ventricular layer (endo/mid/epi cell models).
Each value is the lumped-mass weighted mean of voltage (mV), free cytosolic calcium
(uM) and troponin-bound calcium fraction. Only reporting: no solver state changes.
"""

from pathlib import Path

import numpy as np
import torch

from cardioforger.electrical.activation import CAVITY_SURFACES
from cardioforger.electrical.ep_prepare import CELL_MODELS

ATRIAL_SURFACES = {"RA": 132, "LA": 133}
CHAMBERS = ("LV", "RV", "RA", "LA")
LAYERS = {"endo": (1,), "mid": (2, 34, 35), "epi": (3,)}


def region_labels(points_mm, material, case_npz):
    """Chamber index (into CHAMBERS, -1 none) and layer index (into LAYERS, -1 none)."""
    from scipy.spatial import cKDTree

    points_mm = np.asarray(points_mm, dtype=np.float64)
    material = np.asarray(material)
    with np.load(case_npz) as case:
        nodes = case["original_nodes"] * 1000.0
        triangles, surface_ids = case["triangles"], case["surface_ids"]
    trees = {
        name: cKDTree(nodes[np.unique(triangles[surface_ids == sid])])
        for name, sid in {**CAVITY_SURFACES, **ATRIAL_SURFACES}.items()
    }
    ohara = np.isin(material, [k for k, (_, m) in CELL_MODELS.items() if m == "ohara"])
    courtemanche = np.isin(
        material, [k for k, (_, m) in CELL_MODELS.items() if m == "courtemanche"]
    )
    chamber = np.full(len(points_mm), -1, dtype=np.int64)
    for selected, names in ((ohara, ("LV", "RV")), (courtemanche, ("RA", "LA"))):
        if selected.any():
            distance = np.stack([trees[n].query(points_mm[selected])[0] for n in names], 1)
            chamber[selected] = [CHAMBERS.index(names[i]) for i in distance.argmin(1)]
    layer = np.full(len(points_mm), -1, dtype=np.int64)
    for index, ids in enumerate(LAYERS.values()):
        layer[np.isin(material, ids)] = index
    return chamber, layer


class ElectricalRegions:
    def __init__(self, electrical, case_npz):
        from scipy import sparse

        mass = sparse.load_npz(Path(electrical.root) / "mass.npz")
        weight = np.asarray(mass.sum(axis=1)).ravel()
        chamber, layer = region_labels(
            electrical.points.detach().cpu().numpy(),
            electrical.material_ids.detach().cpu().numpy(),
            case_npz,
        )
        # Region k < 4: chambers; 4 + j: ventricular layers.
        self.names = (*CHAMBERS, *(f"ventricle_{name}" for name in LAYERS))
        rows, cols = [], []
        for offset, labels in ((0, chamber), (len(CHAMBERS), layer)):
            selected = np.flatnonzero(labels >= 0)
            rows.append(offset + labels[selected])
            cols.append(selected)
        rows, cols = np.concatenate(rows), np.concatenate(cols)
        total = np.bincount(rows, weight[cols], minlength=len(self.names))
        if (total <= 0).any():
            missing = [n for n, t in zip(self.names, total, strict=True) if t <= 0]
            raise ValueError(f"Empty electrical regions: {missing}")
        device = electrical.voltage.device
        self.matrix = torch.sparse_coo_tensor(
            torch.as_tensor(np.stack([rows, cols])),
            torch.as_tensor(weight[cols] / total[rows]),
            size=(len(self.names), electrical.count),
            device=device,
        ).coalesce()
        self.counts = np.bincount(rows, minlength=len(self.names)).tolist()

    def observe(self, electrical):
        values = torch.stack(
            [electrical.voltage * 1000, electrical.calcium * 1000, electrical.troponin_calcium],
            dim=1,
        )
        means = torch.sparse.mm(self.matrix, values).cpu().numpy()
        return {
            name: {
                "voltage_mv": float(row[0]),
                "calcium_um": float(row[1]),
                "troponin_calcium": float(row[2]),
            }
            for name, row in zip(self.names, means, strict=True)
        }
