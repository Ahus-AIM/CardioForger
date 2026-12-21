"""Anatomical material interpretation of native proxies and attached pericardium.

Source solid element numbers are not tissue classes. This diagnostic adapter
reuses the canonical native-outlet wall and pericardial material owners, while
keeping saved meshes and scanner defaults immutable.
"""

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from cardioforger.core.hashing import file_sha256
from cardioforger.diagnostics.anatomy_completion import fill_attachment_gaps
from cardioforger.imaging import parts as mp
from cardioforger.imaging.materials import default_config_path, load_role_assignment
from cardioforger.imaging.scene.layer import PericardiumLayer
from cardioforger.imaging.scene.native_outlets import NativeOutletLayer
from cardioforger.imaging.volume import VoxelGrid

NATIVE_WALL_CODE = 3039
DISPLAY_SEMANTICS = "native-blood-passages-pericardium-v1"


def geometry_parts(context):
    """Topology bridge for canonical geometry owners, using the pinned case only."""
    case = context.case
    triangles, ids = case["triangles"], case["surface_ids"]
    outlet = triangles[ids == mp.DISTAL_OUTLET_SURFACE]
    return SimpleNamespace(
        cells=torch.as_tensor(case["cells"].astype(np.int64)),
        labels=torch.as_tensor(case["parameters"][:, 10].astype(np.int32)),
        node_count=len(case["nodes"]),
        mesh_identity=context.identity,
        cavity_triangles={
            name: torch.as_tensor(triangles[ids == sid].astype(np.int64))
            for name, sid in mp.CHAMBER_SURFACES.items()
        },
        outlet_triangles=torch.as_tensor(outlet.astype(np.int64)) if len(outlet) else None,
        wall_band_m=load_role_assignment(
            default_config_path("roles_karlsruhe_default.json")
        ).wall_bands_m(),
    )


def split_vessel_wall(context, arrays, field, parts=None):
    """Interior 1039 is blood; only the canonical lateral wall becomes 3039."""
    parts = geometry_parts(context) if parts is None else parts
    result = field.copy()
    rows = np.argwhere((field == 1039) | (field == NATIVE_WALL_CODE))
    if not len(rows):
        return result, {"blood_voxels": 0, "wall_voxels": 0}
    layer = NativeOutletLayer(parts, SimpleNamespace(positions_m=context.case["nodes"]), "cpu")
    ct = context.labels.origin_mm + rows * context.labels.spacing_mm
    points = torch.tensor(context.to_native_m(ct), dtype=torch.float64)
    wall = layer.solid_occupancy(points, SimpleNamespace(positions_m=arrays["position"])).numpy()
    result[tuple(rows.T)] = 1039
    result[tuple(rows[wall].T)] = NATIVE_WALL_CODE
    return result, {
        "blood_voxels": int((~wall).sum()),
        "wall_voxels": int(wall.sum()),
        "owner": layer.metadata(),
        "closure38": "Blood passage; no invented closure membrane.",
    }


def add_pericardium(context, arrays, field, parts=None):
    """Fill a thin outward band in construction/generic surround with canonical layers.

    Real organs, lung, bone, native tissues, blood and valves retain ownership. Numerical padding
    itself is never exposed as biological tissue.
    """
    parts = geometry_parts(context) if parts is None else parts
    spec_path = default_config_path("scene_pericardium_anatomy_review.json")
    layer = PericardiumLayer.build(parts, context.case["nodes"], spec_path)
    generic = {"Soft tissue (body)", "Soft tissue (other)", "Mediastinum", "Subcutaneous tissue"}
    eligible_ids = [k for k, v in context.labels.parts.items() if v in generic]
    eligible = (field == 9000) | np.isin(field, eligible_ids)
    base = np.full(field.shape, -1, np.int32)
    base[eligible] = 61  # the canonical painter permits connective on declared surround
    for label in mp.MYOCARDIUM_LABELS:
        base[field == 1000 + label] = label
    # VoxelGrid uses a corner origin, whereas the source NIfTI records voxel-0 center.
    corner_ct = context.labels.origin_mm - context.labels.spacing_mm / 2
    origin = context.to_native_m(corner_ct)
    rotation = context.chest.placement.heart_rotation @ context.chest.placement.ct_rotation.T
    grid = VoxelGrid(
        tuple(origin), context.labels.spacing_mm / 1000, field.shape, tuple(map(tuple, rotation))
    )
    painted, counts = layer.paint(
        torch.tensor(base), grid, SimpleNamespace(positions_m=arrays["position"])
    )
    ids = painted.numpy()
    write = eligible & np.isin(ids, list(mp.SCENE_PART_IDS.values()))
    result = field.copy()
    result[write] = ids[write].astype(np.uint16)
    protected = ~eligible
    if not np.array_equal(result[protected], field[protected]):
        raise AssertionError("Pericardium overwrote protected anatomy")
    return result, {
        "owner": layer.metadata(),
        "voxel_counts": counts,
        "filled_construction_voxels": int((write & (field == 9000)).sum()),
        "unresolved_construction_voxels": int((result == 9000).sum()),
        "protected_voxels_changed": 0,
        "ownership": "Outward layers on construction/generic surround only; "
        "CT organs, lung, bone and native anatomy protected.",
        "limits": "Illustrative reference pericardial geometry; layers follow "
        "epicardium, not a sliding/contact model. Organ contact can clip the sac.",
    }


def augment(context, arrays, field):
    parts = geometry_parts(context)
    field, wall = split_vessel_wall(context, arrays, field, parts)
    print("native 39 blood / lateral wall separated", flush=True)
    field, pericardium = add_pericardium(context, arrays, field, parts)
    print("pericardial layers assigned", flush=True)
    field, gaps = fill_attachment_gaps(field, context.labels.spacing_mm)
    return field, {
        "version": DISPLAY_SEMANTICS,
        "owner_code_sha256": file_sha256(Path(__file__)),
        "native_vessel_wall": wall,
        "pericardium": pericardium,
        "attachment_reconstruction": gaps,
    }
