"""The heart's own space in a painted scene: no class of another tissue inside it.

A scanner raster is the native mesh raster (tetrahedra, closed cavity surfaces) painted over by the
scene layers. Whatever a layer opens in the native raster or leaves unclaimed falls through to the
chest field or the pericardial fluid. This module measures that on one frame, by two definitions
that do not depend on any heart:

``heart_owned_table`` names the classes by their part names, so that a new heart class is a
decision here and not a silent pass.
"""

import numpy as np
import torch
from scipy import ndimage as ndi

from cardioforger.imaging import parts as mp

DEFINITION = (
    "foreign voxel: a painted voxel inside the native heart's envelope (myocardium, valve blocks, "
    "chamber lumens and epicardial fat of the native raster, outside the native root lumens, "
    "every hole of the native mesh's own closed surfaces filled, eroded by 1 voxel) whose class "
    "the heart does not own"
)
CLOSING_VOXELS = 0
EROSION_VOXELS = 1
FOREIGN_TOLERANCE_VOXELS = 0
LUMEN_RELATIVE_TOLERANCE = 0.00313
"""Level above which the raster's lumen volume against the closed cavity surface is flagged (not
refused): the largest relative difference over the 4 chambers and 20 cine frames of case 250's
default scene (0.003123 at 1.5 mm; median 0.00045, 99th percentile 0.0023), measured before this
check existed, on a scene that has none of the faults it looks for. Which of the two (the raster
or the painting) differs from the mesh is told by ``native_over_mesh`` against
``painted_over_mesh``."""
LUMEN_FLAG_TEXT = (
    "rasterisation of the mesh at the scene's voxel size; the painting cannot change it"
)
LABEL_OUTSIDE_TOLERANCE_ML = 0.2
"""Native-labelled blood (a chamber's lumen id) outside that chamber's closed cavity surface, per
chamber and frame (the owner's figure of 6 December 2026): what a root or a tail of the native
mesh carried under the ventricle's label before the root blood had a class of its own."""
ROOT_LEFT_TOLERANCE_VOXELS = 0
"""Native root lumen or root wall left standing beyond the collar of its tube."""
HEART_NATIVE_IDS = (30, 31, 32, 33, 34, 35, 36, 37, 130, 131, 132, 133, 2001)
CHAMBER_IDS = {"RV": 130, "LV": 131, "RA": 132, "LA": 133}
VESSEL_KEYWORDS = ("aorta", "artery", "vein", "vena", "heart")
"""Chest classes named after a vessel or the fitted heart: tubes and the patient's vessels may lie
where the native wall was opened for them (vein mouths, artery collars)."""
FRAME_MARGIN_M = 0.012


def heart_owned_table(part_ids):
    """Boolean lookup (65536,) of the part ids the heart (and its vessels) own: the native mesh
    labels, the chamber lumens and their proxies, the epicardial fat, the leaflets, the
    subvalvular apparatus, the trabeculae, the coronaries, the vessel lumens and walls the scene
    draws, and the chest's vessel classes."""
    owned = np.zeros(65536, bool)
    for name, value in part_ids.items():
        if name.isdigit():
            owned[value] = 30 <= value <= 42
        elif name.startswith("lumen:"):
            owned[value] = True
        elif name.startswith("scene:fitted_chest:"):
            label = name.split(":", 2)[2].lower()
            owned[value] = any(key in label for key in VESSEL_KEYWORDS)
    for table in (
        mp.SHELL_PART_IDS, mp.SUBVALVULAR_PART_IDS, mp.TRABECULAR_PART_IDS,
        mp.CORONARY_PART_IDS, mp.VESSEL_PART_IDS,
    ):  # fmt: skip
        for value in table.values():
            owned[value] = True
    owned[mp.NATIVE_EPICARDIAL_FAT_LABEL] = True
    owned[2830] = owned[2831] = True  # the blood of the chest's left and right vessels
    return owned


SAC_CONTENT_IDS = (2001, 2002, 2003)
"""Epicardial fat, pericardial fluid and the sac: what the model puts inside the sac where the heart
does not own the place (a fixed sac: every place inside it to 20 mm depth that the moving heart
leaves). Inside the envelope it is heart-side where it is the sac's own, that is where it is
connected (26 neighbours, through sac content) to the sac outside the envelope: a recess of the
heart's surface that the raster closes. A pocket of it that touches no sac outside is not (a
pocket in the heart, at a valve plane for instance); the chest classes never are."""


def sac_content_table():
    """Boolean lookup (65536,) of the part ids that are the sac's content."""
    table = np.zeros(65536, bool)
    table[list(SAC_CONTENT_IDS)] = True
    return table


def connected_sac_content(painted, inside):
    """Bool volume: the voxels of ``painted`` that are sac content and connected, through sac
    content (26 neighbors), to sac content outside the envelope ``inside``."""
    sac = sac_content_table()[painted]
    labels, count = ndi.label(sac, structure=np.ones((3, 3, 3)))
    reach = np.zeros(count + 1, bool)
    reach[np.unique(labels[sac & ~inside])] = True
    reach[0] = False
    return reach[labels]


def _extent(mask):
    """``(first, last)`` index of the true voxels of a boolean volume along each axis (the least and
    greatest row of ``np.argwhere(mask)``, from the three projections instead of a list of every
    true voxel)."""
    first, last = [], []
    for axis in range(mask.ndim):
        used = np.flatnonzero(mask.any(axis=tuple(a for a in range(mask.ndim) if a != axis)))
        first.append(used[0])
        last.append(used[-1])
    return np.array(first), np.array(last)


def envelope(heart, closing=CLOSING_VOXELS, erosion=EROSION_VOXELS):
    """Closed, filled and eroded hull of a boolean volume (numpy), computed on its bounding box."""
    out = np.zeros_like(heart)
    if not heart.any():
        return out
    first, last = _extent(heart)
    low = np.maximum(first - closing - 1, 0)
    high = np.minimum(last + closing + 2, heart.shape)
    box = tuple(slice(a, b) for a, b in zip(low, high, strict=True))
    ball = ndi.generate_binary_structure(3, 1)
    hull = heart[box]
    if closing:  # ``iterations=0`` would repeat to convergence
        hull = ndi.binary_closing(hull, ball, iterations=closing, border_value=0)
    hull = ndi.binary_fill_holes(hull)
    if erosion:
        hull = ndi.binary_erosion(hull, ball, iterations=erosion, border_value=0)
    out[box] = hull
    return out


def cavity_volume_ml(positions_m, triangles):
    """Volume (mL) enclosed by a closed oriented triangle surface (divergence theorem)."""
    corners = np.asarray(positions_m, np.float64)[np.asarray(triangles)]
    signed = np.einsum("ni,ni->n", corners[:, 0], np.cross(corners[:, 1], corners[:, 2])).sum() / 6
    return abs(float(signed)) * 1e6


FINE_SPACING_M = 0.0005
FINE_BOX_M = 0.030
"""A candidate pocket of the envelope is looked at again on a repaint of a box of this size around
it at ``FINE_SPACING_M`` (the audit raster): at the check's 1.5 mm a recess narrower than a voxel is
closed, and whether a place is isolated from the sac outside the envelope is asked where the recess
is resolved, by the same criterion. The limit stays zero and a pocket that is isolated there stays
foreign."""


def refine_pockets(foreign, inside, spacing_m, origin_m, paint_fine, owned):
    """The candidate pockets ``foreign`` (bool volume at ``spacing_m`` from ``origin_m``, inside the
    envelope ``inside``) that stay foreign when the same criterion is applied to a repaint at
    ``FINE_SPACING_M`` of a box of ``FINE_BOX_M`` around each: ``paint_fine(origin_m, spacing_m,
    shape)`` gives the native and the painted part ids of that box, ``owned`` is
    ``heart_owned_table``. On the fine raster the envelope of the native heart voxels of the box
    is taken again (a recess that the coarse raster closes is open there, and what it holds is
    outside the envelope), and a pocket stays foreign where, in its own voxels, a class that is
    neither the heart's nor sac content connected to the sac outside that envelope is painted
    inside it."""
    labels, count = ndi.label(foreign, structure=np.ones((3, 3, 3)))
    keep = np.zeros_like(foreign)
    n = round(FINE_BOX_M / FINE_SPACING_M)
    origin = np.asarray(origin_m, np.float64)
    for k in range(1, count + 1):
        member = labels == k
        centre = origin + (np.argwhere(member).mean(0) + 0.5) * spacing_m
        fine_origin = np.round((centre - FINE_BOX_M / 2) / FINE_SPACING_M) * FINE_SPACING_M
        native, painted = paint_fine(tuple(fine_origin), FINE_SPACING_M, (n, n, n))
        native, painted = np.asarray(native), np.asarray(painted)
        fine_inside = envelope(mp.ids_in(native, HEART_NATIVE_IDS))
        fine_foreign = fine_inside & ~owned[painted] & ~connected_sac_content(painted, fine_inside)
        points = fine_origin + (np.indices(painted.shape).reshape(3, -1).T + 0.5) * FINE_SPACING_M
        coarse = np.floor((points - origin) / spacing_m).astype(int)
        valid = ((coarse >= 0) & (coarse < np.array(foreign.shape))).all(1)
        in_member = np.zeros(len(points), bool)
        in_member[valid] = member[tuple(coarse[valid].T)]
        if (fine_foreign & in_member.reshape(painted.shape)).any():
            keep |= member
    return keep


def measure(native, painted, spacing_m, owned, roots=None, *, mesh_ml=None, refine=None):
    """The foreign voxels and the lumen account of one frame (numpy volumes of part ids).

    ``native``: the native raster before any scene layer; ``painted``: the scene's raster;
    ``owned``: ``heart_owned_table``; ``roots``: boolean volume of the native root lumens (``None``
    for a mesh without them); ``mesh_ml``: ``{chamber: closed cavity surface volume}``;
    ``refine(foreign, inside) -> foreign``: looks again at the candidate pockets (see
    ``refine_pockets``)."""
    native = np.asarray(native)
    painted = np.asarray(painted)
    voxel_ml = (spacing_m * 1e3) ** 3 / 1000.0
    outside_root = np.ones(native.shape, bool) if roots is None else ~np.asarray(roots)
    heart = mp.ids_in(native, HEART_NATIVE_IDS) & outside_root
    inside = envelope(heart)
    foreign = inside & ~owned[painted] & ~connected_sac_content(painted, inside)
    if refine is not None and foreign.any():
        foreign = refine(foreign, inside)
    classes, counts = np.unique(painted[foreign], return_counts=True)
    out = {
        "spacing_m": float(spacing_m),
        "envelope_voxels": int(inside.sum()),
        "foreign_voxels": int(foreign.sum()),
        "foreign_ml": float(foreign.sum() * voxel_ml),
        "foreign_by_class": {str(int(c)): int(n) for c, n in zip(classes, counts, strict=True)},
        "lumen": {},
    }
    for name, surface_id in CHAMBER_IDS.items():
        lumen = (native == surface_id) & outside_root
        kept = lumen & owned[painted]
        stray = (painted == surface_id) & ~lumen
        row = {
            "label_outside_cavity_voxels": int(stray.sum()),
            "label_outside_cavity_ml": float(stray.sum() * voxel_ml),
            "native_lumen_voxels": int(lumen.sum()),
            "painted_heart_owned_voxels": int(kept.sum()),
            "not_heart_voxels": int((lumen & ~owned[painted]).sum()),
            "native_lumen_ml": float(lumen.sum() * voxel_ml),
            "painted_heart_owned_ml": float(kept.sum() * voxel_ml),
        }
        if mesh_ml is not None and name in mesh_ml:
            row["mesh_ml"] = float(mesh_ml[name])
            row["painted_over_mesh"] = float(kept.sum() * voxel_ml / mesh_ml[name])
            row["native_over_mesh"] = float(lumen.sum() * voxel_ml / mesh_ml[name])
        out["lumen"][name] = row
    return out


def verdict(frames):
    """Pass or raise ``AssertionError`` for the ``measure`` records of every frame of a cine: the
    foreign voxels of each frame within ``FOREIGN_TOLERANCE_VOXELS`` and the painted lumen of each
    chamber within ``LUMEN_RELATIVE_TOLERANCE`` of the volume of the mesh's closed cavity surface
    at the frame. Returns the worst numbers."""
    if LUMEN_RELATIVE_TOLERANCE is None:
        raise ValueError("the lumen tolerance has not been measured")
    worst_foreign = max(f["foreign_voxels"] for f in frames)
    lost = max(r["not_heart_voxels"] for f in frames for r in f["lumen"].values())
    stray = max(r["label_outside_cavity_ml"] for f in frames for r in f["lumen"].values())
    left = max(f.get("root_beyond_collar_left_voxels") or 0 for f in frames)
    worst_lumen = max(
        (
            abs(row["painted_over_mesh"] - 1.0)
            for f in frames
            for row in f["lumen"].values()
            if "painted_over_mesh" in row
        ),
        default=0.0,
    )
    lines = []
    if worst_foreign > FOREIGN_TOLERANCE_VOXELS:
        by_frame = [f["foreign_voxels"] for f in frames]
        lines.append(
            f"{worst_foreign} foreign voxels inside the heart envelope in a frame (tolerance "
            f"{FOREIGN_TOLERANCE_VOXELS}); per frame {by_frame}"
        )
    if lost > 0:
        lines.append(
            f"{lost} voxels of a chamber's native lumen are painted in a class of no heart (the "
            f"painted lumen must equal the native raster's)"
        )
    if stray > LABEL_OUTSIDE_TOLERANCE_ML:
        lines.append(
            f"{stray:.2f} mL of a ventricle's label lie outside its cavity in a frame "
            f"(tolerance {LABEL_OUTSIDE_TOLERANCE_ML})"
        )
    if left > ROOT_LEFT_TOLERANCE_VOXELS:
        lines.append(f"{left} voxels of native root stand beyond the collar of the tube")
    if lines:
        raise AssertionError("; ".join(lines))
    flags = []
    if worst_lumen > LUMEN_RELATIVE_TOLERANCE:
        place = max(
            (
                (abs(row["painted_over_mesh"] - 1.0), k, chamber)
                for k, f in enumerate(frames)
                for chamber, row in f["lumen"].items()
                if "painted_over_mesh" in row
            )
        )
        flags.append(
            f"raster lumen differs from the mesh cavity by {worst_lumen:.4f} of the volume "
            f"({place[2]}, frame {place[1]}; flag level {LUMEN_RELATIVE_TOLERANCE}): "
            f"{LUMEN_FLAG_TEXT}"
        )
    return {
        "flags": flags,
        "worst_foreign_voxels": worst_foreign,
        "worst_lumen_relative_difference": worst_lumen,
        "worst_lumen_voxels_in_a_foreign_class": lost,
        "worst_label_outside_cavity_ml": stray,
        "worst_root_beyond_collar_left_voxels": left,
    }


def measure_frame(prepared, frame, spacing_m=0.0015, *, layer=None, cache=None, device=None):
    """``measure`` of one frame of a prepared scanner job (``cli.prepare_mr``'s ``prepared``): the
    native and painted rasters of the heart box at ``spacing_m``, the native root lumens and the
    mesh's cavity volumes at the frame."""
    from cardioforger.imaging.volume import VoxelGrid

    parts, scene = prepared.parts, prepared.scene
    device = device or prepared.device
    cache = cache or prepared.cache
    positions = np.asarray(frame.positions_m, np.float64)
    low, high = positions.min(0) - FRAME_MARGIN_M, positions.max(0) + FRAME_MARGIN_M
    grid = VoxelGrid.from_bounds((low, high), spacing_m)
    with torch.no_grad():
        cache.clear()
        native = cache.get(frame, parts, grid, None).part_id.cpu().numpy()
        cache.clear()
        painted = cache.get(frame, parts, grid, scene).part_id.cpu().numpy()
        cache.clear()
        layer = layer or next(item for item in scene.layers if hasattr(item, "_root_lumens"))
        roots = layer.native_root_lumen_volume(grid, frame)
        roots = None if roots is None else roots.cpu().numpy()
    owned = heart_owned_table(mp.part_ids())
    mesh_ml = {
        name: cavity_volume_ml(positions, parts.cavity_triangles[name].cpu().numpy())
        for name in CHAMBER_IDS
    }

    def paint_fine(origin, spacing, shape):
        with torch.no_grad():
            fine_grid = VoxelGrid(tuple(origin), spacing, tuple(shape))
            cache.clear()
            fine_native = cache.get(frame, parts, fine_grid, None).part_id.cpu().numpy()
            cache.clear()
            fine = cache.get(frame, parts, fine_grid, scene).part_id.cpu().numpy()
            cache.clear()
        return fine_native, fine

    def refine(foreign, inside):
        return refine_pockets(foreign, inside, spacing_m, grid.origin_m, paint_fine, owned)

    out = measure(native, painted, spacing_m, owned, roots, mesh_ml=mesh_ml, refine=refine)
    out["root_beyond_collar_left_voxels"] = _root_left_beyond_collar(
        layer, parts, native, grid, frame, roots
    )
    return out


def root_owner(points, lateral_positions):
    """Index (into ``lateral_positions``, one [N,3] array per root) of the root whose lateral
    surface nodes lie nearest to each of ``points`` [P,3]."""
    from scipy.spatial import cKDTree

    distance = np.stack([cKDTree(nodes).query(points)[0] for nodes in lateral_positions])
    return np.argmin(distance, axis=0)


def _root_left_beyond_collar(layer, parts, native, grid, frame, roots):
    """Native root lumen (blood the layer kept, in its vessel class) and native root wall that stand
    beyond the collar of the tube they belong to, by the layer's own rule (``_root_beyond``: the
    station along the root of the nearest lateral node of the root lumens, past the collar's
    station): the check and the layer cannot disagree about which part of a root a tube replaces.
    ``None`` where the model's tubes have no collar (nothing replaces the root)."""
    stations = layer._root_stations
    if not stations or roots is None:
        return None
    device = layer.device
    positions = np.asarray(frame.positions_m, np.float64)
    opened = layer.open_native_raster(torch.as_tensor(native, device=device), grid, frame)
    opened = opened.cpu().numpy()
    separating = layer.wall_beside_chamber_blood(
        torch.as_tensor(native, device=device), grid, frame
    ).reshape(native.shape)
    # a wall that separates two bloods stays on purpose (``wall_beside_chamber_blood``)
    kept = ((native == 40) & (opened == 40) & ~separating.cpu().numpy()) | (
        np.isin(native, (130, 131)) & roots & np.isin(opened, (130, 131, 2830, 2831))
    )
    if not kept.any():
        return 0
    index = np.argwhere(kept)
    points = grid.to_world((torch.as_tensor(index, dtype=torch.float64) + 0.5) * grid.spacing_m)
    beyond = layer._root_beyond(points.to(device), positions).cpu().numpy()
    # a root's blood voxel belongs to its own root; a wall voxel is the layer's to open wherever
    # the station rule says it is beyond a collar
    points = points.numpy()
    names = list(stations)
    owner = root_owner(points, [positions[stations[n][0].cpu().numpy()] for n in names])
    voxel_native = native[tuple(index.T)]
    left = np.zeros(len(points), bool)
    for k, name in enumerate(names):
        chamber = layer.ROOT_BLOOD_CLASS_BY_ROOT[name]
        belongs = (voxel_native == 40) | (voxel_native == chamber)
        left |= (owner == k) & belongs & beyond
    return int(left.sum())
