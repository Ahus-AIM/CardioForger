"""Where the chest's great-vessel tubes lie inside the native heart, per structure (a measure).

The layered anatomy's vessel scene (``LayeredAnatomyLayer.vessel_scene``) classifies every point of
the chest into the lumen and wall classes of the aorta, the pulmonary artery, the pulmonary veins
and the cavae. The native raster of the same frame (before any layer) says what the heart is at that
point. A tube *occupies* a voxel of another structure where its lumen or wall class and the native
class of that structure coincide, whichever of the two the painted raster finally shows: the
question is whether the vessel was built through the heart, not what the raster made of it.

``measure_frame`` records, per tube, the volume of its lumen and wall in each native class (blood of
the chambers and of the two arterial roots, atrial and ventricular wall, valve blocks, the root
walls) with the largest depth inside the class. It is nominal geometry: the scanner layer writes
a vessel only into background voxels, so native tissue and chamber blood win over an overlapping
tube (the artery is flattened, the circuits stay apart). The overlap is therefore reported with
its depth and volume (``summary``), not judged; what is judged is the painted raster
(``scene.circuits``).
"""

from __future__ import annotations

import numpy as np
import torch

from cardioforger.anatomy.labels import VESSEL_LUMENS, VESSEL_WALLS

FRAME_MARGIN_M = 0.012
OWN_BLOOD = {
    "aorta": ("LV_chamber", "aortic_root"),
    "pulmonary_artery": ("RV_chamber", "pulmonary_root"),
    "pulmonary_vein": ("LA",),
    "ivc": ("RA",),
    "svc": ("RA",),
}
"""Native blood a tube's lumen may lie in: its own chamber and root (a vein's mouth reaches into its
atrium)."""
OWN_TISSUE = {
    "aorta": ("aortic_root_wall",),
    "pulmonary_artery": ("pulmonary_root_wall",),
}
"""Native tissue a tube replaces: its own root's wall (the retained part below the collar is the
tube's own start)."""
BLOOD = ("RA", "LA", "RV_chamber", "LV_chamber", "pulmonary_root", "aortic_root")
TISSUE = (
    "RA_wall", "LA_wall", "ventricular_myocardium", "valve_block", "pulmonary_root_wall",
    "aortic_root_wall",
)  # fmt: skip
DEFINITION = (
    "tube occupancy: a voxel where the vessel scene's lumen (or wall) class of a chest tube and "
    "the native raster's class of the heart (blood of a chamber or root, atrial or ventricular "
    "wall, valve block, root wall) coincide, before the raster decides"
)


def native_classes(native, roots, owner):
    """Boolean volumes of the native classes of the heart box: ``native`` the part ids, ``roots``
    the ``{raster id: volume}`` of the closed root lumens (131 aortic, 130 pulmonary), ``owner`` an
    int volume with the root (0 aortic, 1 pulmonary) whose lateral surface is nearest to each
    voxel (used for the root wall)."""
    aortic, pulmonary = roots[131], roots[130]
    wall40 = native == 40
    return {
        "RA": native == 132,
        "LA": native == 133,
        "RV_chamber": (native == 130) & ~pulmonary,
        "LV_chamber": (native == 131) & ~aortic,
        "pulmonary_root": (native == 130) & pulmonary,
        "aortic_root": (native == 131) & aortic,
        "RA_wall": native == 32,
        "LA_wall": native == 33,
        "ventricular_myocardium": (native == 30) | (native == 31),
        "valve_block": np.isin(native, (34, 35, 36, 37)),
        "pulmonary_root_wall": wall40 & (owner == 1),
        "aortic_root_wall": wall40 & (owner == 0),
    }


def overlap(codes, classes, spacing_mm):
    """``{tube: {lumen_ml, wall_ml, lumen_in, wall_in}}`` of the vessel ``codes`` volume against the
    native ``classes``; each ``*_in`` maps a class to ``{voxels, ml, max_depth_mm}``."""
    from cardioforger.components.ct_mesh import edt_cuda

    voxel_ml = spacing_mm**3 / 1000.0
    depth = {}
    out = {}
    for tube in VESSEL_LUMENS:
        lumen, wall = codes == VESSEL_LUMENS[tube], codes == VESSEL_WALLS[tube]
        row = {
            "lumen_ml": float(lumen.sum() * voxel_ml),
            "wall_ml": float(wall.sum() * voxel_ml),
            "lumen_in": {},
            "wall_in": {},
        }
        for key, mask in (("lumen_in", lumen), ("wall_in", wall)):
            for name, volume in classes.items():
                hit = mask & volume
                if not hit.any():
                    continue
                if name not in depth:
                    # on the card where there is one, equal to scipy in every voxel (``edt_cuda``)
                    depth[name] = edt_cuda.distance_transform_edt(volume, spacing_mm)
                row[key][name] = {
                    "voxels": int(hit.sum()),
                    "ml": float(hit.sum() * voxel_ml),
                    "max_depth_mm": float(depth[name][hit].max()),
                }
        out[tube] = row
    return out


def measure_frame(prepared, frame, spacing_m=0.0015, *, layer=None, cache=None, device=None):
    """The tube occupancy of one frame of a prepared scanner job (``cli.prepare_mr``'s
    ``prepared``), on the heart box at ``spacing_m``: a dict with ``spacing_mm``, ``tubes`` and
    ``lumen_in_other_blood_voxels``."""
    from scipy.spatial import cKDTree

    from cardioforger.imaging.volume import VoxelGrid

    parts, scene = prepared.parts, prepared.scene
    device = device or prepared.device
    cache = cache or prepared.cache
    layer = layer or next(item for item in scene.layers if hasattr(item, "_root_lumens"))
    positions = np.asarray(frame.positions_m, np.float64)
    grid = VoxelGrid.from_bounds(
        (positions.min(0) - FRAME_MARGIN_M, positions.max(0) + FRAME_MARGIN_M), spacing_m
    )
    with torch.no_grad():
        cache.clear()
        native_t = cache.get(frame, parts, grid, None).part_id
        cache.clear()
        native = native_t.cpu().numpy()
        roots = {
            surface: volume.reshape(grid.shape).cpu().numpy()
            for surface, volume in layer._root_lumen_volumes(grid, frame, native_t.device).items()
        }
        centres = grid.world_centres(native_t.device).reshape(-1, 3)
        vessels = layer.vessel_scene(layer._frame_positions(frame))
        codes = torch.zeros(len(centres), dtype=torch.int32, device=centres.device)
        chest = layer.scene.transform.to_chest(centres, layer.device)
        lo, hi = vessels.bounds()
        near = torch.nonzero(((chest >= lo) & (chest <= hi)).all(1))[:, 0]
        codes[near] = vessels.classify(chest[near])[0].to(torch.int32)
        codes = codes.reshape(grid.shape).cpu().numpy()
    # the root wall (40) belongs to the root whose lateral surface is nearest
    owner = np.zeros(native.shape, np.int8)
    wall = np.argwhere(native == 40)
    if len(wall):
        lateral = [
            positions[np.unique(layer._root_lumens[name].lateral_triangles.cpu().numpy())]
            for name in ("aortic", "pulmonary")
        ]
        points = (wall + 0.5) * grid.spacing_m + np.asarray(grid.origin_m)
        nearest = np.stack([cKDTree(nodes).query(points)[0] for nodes in lateral])
        owner[tuple(wall.T)] = np.argmin(nearest, axis=0)
    classes = native_classes(native, roots, owner)
    # a native root beyond its collar is replaced by the tube: not a structure a tube occupies
    for name in ("pulmonary_root", "aortic_root", "pulmonary_root_wall", "aortic_root_wall"):
        index = np.argwhere(classes[name])
        if not len(index):
            continue
        points = torch.as_tensor(
            (index + 0.5) * grid.spacing_m + np.asarray(grid.origin_m), device=layer.device
        )
        beyond = layer._root_beyond(points, positions).cpu().numpy()
        classes[name][tuple(index[beyond].T)] = False
    tubes = overlap(codes, classes, spacing_m * 1e3)
    other = 0
    for tube, row in tubes.items():
        for name, entry in row["lumen_in"].items():
            if name in BLOOD and name not in OWN_BLOOD[tube]:
                other += entry["voxels"]
    return {"spacing_mm": spacing_m * 1e3, "tubes": tubes, "lumen_in_other_blood_voxels": other}


def summary(frames):
    """The worst numbers over the ``measure_frame`` records of the frames of a cine: voxels of a
    tube's lumen inside the blood of a chamber or root that is not the tube's own, and the wall and
    lumen inside native tissue with their depth (reported, not judged)."""
    worst = max(f["lumen_in_other_blood_voxels"] for f in frames)
    wall = {}
    lumen_tissue = {}
    for f in frames:
        for tube, row in f["tubes"].items():
            for key, bucket in (("wall_in", wall), ("lumen_in", lumen_tissue)):
                for name, entry in row[key].items():
                    if name in OWN_BLOOD[tube] or name in OWN_TISSUE.get(tube, ()):
                        continue
                    if key == "lumen_in" and name in BLOOD:
                        continue
                    slot = bucket.setdefault(
                        f"{tube} in {name}", {"max_ml": 0.0, "max_depth_mm": 0.0}
                    )
                    slot["max_ml"] = max(slot["max_ml"], entry["ml"])
                    slot["max_depth_mm"] = max(slot["max_depth_mm"], entry["max_depth_mm"])
    return {
        "worst_lumen_in_other_blood_voxels": worst,
        "wall_in_native_tissue_worst": wall,
        "lumen_in_native_tissue_worst": lumen_tissue,
    }
