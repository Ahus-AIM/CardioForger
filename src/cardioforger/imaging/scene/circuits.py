"""The two circuits of the painted heart stay apart: no left-circuit blood voxel shares a face with
a right-circuit blood voxel (tube classes included), and both coronary ostia open into aortic blood.

The scanner raster is the native mesh painted over by the scene layers. The left circuit is the
blood of the left ventricle and atrium, the aortic and pulmonary-vein lumens of the vessel layer and
the blood of the aortic root; the right circuit that of the right chamber and atrium, the
pulmonary-artery and caval lumens and the blood of the pulmonary root. Two bloods of different
circuits in face contact have no wall between them: a short between the circuits. The raster is
painted at ``SPACING_M`` (a wall thinner than a voxel is not resolved on a coarser lattice) in
slabs of ``SLAB`` layers, so that the heart box and the vessels beside it fit the card.
"""

import numpy as np
import torch

SPACING_M = 0.0005
SLAB = 48
MARGIN_M = 0.025
LEFT_NAMES = (
    "lumen:LV", "lumen:LA", "scene:vessel_lumen", "scene:vessel_lumen_pulmonary_vein",
    "scene:fitted_chest_left_blood",
)  # fmt: skip
RIGHT_NAMES = (
    "lumen:RV", "lumen:RA", "scene:vessel_lumen_pulmonary_artery", "scene:vessel_lumen_vena_cava",
    "scene:fitted_chest_right_blood",
)  # fmt: skip
CORONARY_LUMEN = "scene:coronary_lumen"
FACES_TOLERANCE = 0
DEFINITION = (
    "faces between a left-circuit blood voxel (LV, LA, aortic and pulmonary-vein lumens, aortic "
    "root blood) and a right-circuit blood voxel (RV, RA, pulmonary-artery and caval lumens, "
    "pulmonary root blood) of the painted raster at 0.5 mm over the heart box and 25 mm beyond it"
)


def face_pairs(volume, left, right, layers=None):
    """Faces between a ``left`` and a ``right`` voxel of the integer ``volume`` [X,Y,Z]: ``{"faces",
    "pairs": {"left id|right id": count}}``. Along the last axis only the first ``layers`` pairs
    count (a slab carries one layer of the next as overlap)."""
    from cardioforger.imaging import parts as mp

    is_left, is_right = mp.ids_in(volume, left), mp.ids_in(volume, right)
    faces, pairs = 0, {}
    for axis in range(3):
        a, b = [slice(None)] * 3, [slice(None)] * 3
        a[axis], b[axis] = slice(0, -1), slice(1, None)
        for first, second in ((is_left, is_right), (is_right, is_left)):
            hit = first[tuple(a)] & second[tuple(b)]
            if axis == 2 and layers is not None:
                hit = hit[:, :, :layers]
            if not hit.any():
                continue
            index = np.argwhere(hit)
            step = np.eye(3, dtype=int)[axis]
            one = volume[tuple(index.T)]
            two = volume[tuple((index + step).T)]
            faces += len(index)
            for u, v in zip(one.tolist(), two.tolist(), strict=True):
                key = f"{u}|{v}" if u in left else f"{v}|{u}"
                pairs[key] = pairs.get(key, 0) + 1
    return {"faces": faces, "pairs": pairs}


def ostium_points_m(scene, frame_positions):
    """``{segment: point (native m)}`` where each coronary connector leaves the aortic root at
    the frame (the layer's own ``ostial_controls``), or ``{}`` without a coronary layer."""
    from types import SimpleNamespace

    tree = next((item for item in scene.layers if item.name.startswith("coronary")), None)
    spec = getattr(tree, "spec", None)
    ostia = (spec or {}).get("ostia") if isinstance(spec, dict) else None
    if not ostia:
        return {}
    controls = tree.ostial_controls(SimpleNamespace(positions_m=np.asarray(frame_positions)))
    return {
        item["segment"]: control[-1].detach().cpu().numpy().astype(np.float64)
        for item, control in zip(ostia, controls, strict=True)
    }


def measure_frame(prepared, frame, spacing_m=SPACING_M, *, layer=None, cache=None):
    """The circuit faces of one frame of a prepared scanner job and the faces of each coronary
    ostium's lumen to aortic blood: ``{"spacing_mm", "faces", "pairs", "ostia"}``."""
    from cardioforger.imaging import parts as mp
    from cardioforger.imaging.volume import VoxelGrid

    cache = cache or prepared.cache
    parts, scene = prepared.parts, prepared.scene
    ids = mp.part_ids()
    left = {ids[n] for n in LEFT_NAMES}
    right = {ids[n] for n in RIGHT_NAMES}
    positions = np.asarray(frame.positions_m, np.float64)
    low, high = positions.min(0) - MARGIN_M, positions.max(0) + MARGIN_M
    shape = tuple(int(n) for n in np.ceil((high - low) / spacing_m - 1e-9))
    total = {"faces": 0, "pairs": {}}
    with torch.no_grad():
        for z0 in range(0, shape[2], SLAB):
            last = z0 + SLAB >= shape[2]
            n = shape[2] - z0 if last else SLAB + 1
            grid = VoxelGrid((low[0], low[1], low[2] + z0 * spacing_m), spacing_m, (*shape[:2], n))
            cache.clear()
            painted = cache.get(frame, parts, grid, scene).part_id.cpu().numpy()
            cache.clear()
            found = face_pairs(painted.astype(np.int32), left, right, None if last else SLAB)
            total["faces"] += found["faces"]
            for key, count in found["pairs"].items():
                total["pairs"][key] = total["pairs"].get(key, 0) + count
        ostia = {}
        for name, point in ostium_points_m(scene, positions).items():
            half = 0.006
            origin = np.round((point - half) / spacing_m) * spacing_m
            m = round(2 * half / spacing_m)
            grid = VoxelGrid(tuple(origin), spacing_m, (m, m, m))
            cache.clear()
            painted = cache.get(frame, parts, grid, scene).part_id.cpu().numpy().astype(np.int32)
            cache.clear()
            coronary = painted == ids[CORONARY_LUMEN]
            found = face_pairs(
                painted, {ids[CORONARY_LUMEN]}, {ids["scene:fitted_chest_left_blood"]}
            )
            ostia[name] = {
                "coronary_lumen_voxels": int(coronary.sum()),
                "faces_to_aortic_blood": found["faces"],
            }
    return {"spacing_mm": spacing_m * 1e3, **total, "ostia": ostia}


def verdict(frames):
    """Pass, or raise ``AssertionError``, for the ``measure_frame`` records of the frames of a cine:
    no face between the circuits in any frame and every coronary ostium with its lumen in face
    contact with aortic blood. Returns the worst numbers."""
    worst = max(f["faces"] for f in frames)
    shut = sorted(
        {name for f in frames for name, o in f["ostia"].items() if o["faces_to_aortic_blood"] == 0}
    )
    if worst > FACES_TOLERANCE or shut:
        by_frame = [f["faces"] for f in frames]
        raise AssertionError(
            f"{worst} faces between the left and right circuits in a frame (tolerance "
            f"{FACES_TOLERANCE}), per frame {by_frame}; ostia without aortic blood in some "
            f"frame: {shut}"
        )
    return {"worst_faces": worst, "frames": len(frames)}
