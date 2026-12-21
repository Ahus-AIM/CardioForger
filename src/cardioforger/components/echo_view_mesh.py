"""Exact mesh sections of the moving heart on echo-view planes (CPU), inside the merged scene.

The merged scene (``anatomy.merged``: the painted part-id raster of the heart in its chest) decides
what is where. For smooth edges the plane is still cut through the moving tetrahedral mesh (polygons
per label), the closed cavity surfaces of the four chambers (even-odd filled interiors) and the
valve shells (line segments drawn with their thickness), drawn at twice the display resolution and
averaged down, but only for the labels the merged scene assigns to the mesh at that point:

* a polygon of label L is drawn only within one voxel of the raster's own region of L, so the mesh
  never draws a label where the scene holds another tissue (no raw native root wall, label 40,
  beyond the aortic collar where the scene carves it and the tube is the wall: no double wall);
* a pixel well inside the raster's region of a mesh label that no polygon covers is painted with
  that label's class (no gap between the scene and the cut mesh);
* a fan pixel the raster does not cover (part 0) is a named error (``UncoveredVoxels``), never
  background.

The rest of the voxel scene (chest wall, lungs, liver, fat, pericardium, great-vessel tubes,
trabeculae, papillary muscles and chordae) is sampled on the plane with nearest voxels, smoothed
per class and used as the background; voxels of heart-mesh parts are replaced by their nearest
non-heart neighbor before smoothing, because the mesh draws them.
"""

import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage

from cardioforger.components import echo_view_planes as ev

FAT = 2001
"""Epicardial fat: the mesh's label 2001 and, in the scene, also the model's coronary bed (the only
fat the model adds to a heart whose mesh has fat). The mesh draws the first; the bed is drawn from
the scene's own voxels where no fat polygon lies."""
VESSEL_CLASSES = ("blood in vessels", "vessel wall")
"""Scene vessels (coronary lumen and wall, great-vessel tubes, venous stubs): where the scene holds
one, the picture shows it, never fat (``vessels_over_fat``)."""
MESH_LABELS = (*ev.MUSCLE_AND_VALVES, 40, FAT)
HEART_VOXEL_IDS = (*MESH_LABELS, *ev.THIN_IDS, *ev.CHAMBERS.values(), *ev.LEAFLETS.values())
SS = 2  # supersampling of the drawing
OWNER_REACH_VOXELS = 1
"""How far (voxels) a mesh polygon may extend beyond the raster's region of its label: the
raster's staircase edge is within half a voxel of the exact mesh surface."""


class UncoveredVoxels(ValueError):
    """Fan pixels that the merged scene's raster does not cover (part 0): the scene has no tissue
    there, so no class can be drawn; the view is refused instead of showing background."""


def _hex(c):
    return tuple(int(c[k : k + 2], 16) for k in (1, 3, 5))


class MeshHeart:
    """The beat record of a heart on the CPU: nodes per cine frame, tetrahedra, cavities, shells."""

    def __init__(self, query):
        """``query``: the ``echo_view_heart.SceneQuery`` of the merged scene (its frames are the
        saved states nearest to the cine times, its shells the valve shells of the same states)."""
        self.query = query
        parts = query.prepared.parts
        cells = parts.cells.cpu().numpy()
        labels = parts.labels.cpu().numpy()
        keep = np.isin(labels, MESH_LABELS)
        self.cells, self.labels = cells[keep], labels[keep]
        self.cavity = {k: parts.cavity_triangles[k].cpu().numpy() for k in ev.CHAMBERS}

    def frame(self, phase):
        """``(node positions, valve shell surfaces)`` of the saved state of cine frame ``phase``."""
        return np.asarray(self.query.frames[phase].positions_m, float), self.query.shell_surfaces[
            phase
        ]


# ------------------------------------------------------------------------------ plane sections
def triangle_segments(coords, triangles):
    """Segments (S, 2, 2) of (x, z) where the plane h=0 cuts ``triangles`` (T, 3) of ``coords``."""
    vertices = coords[triangles]
    h = vertices[..., 2]
    h = np.where(h == 0, 1e-12, h)
    xz = vertices[..., :2]
    cut = (h > 0).sum(1)
    mixed = (cut > 0) & (cut < 3)
    h, xz = h[mixed], xz[mixed]
    pts = []
    valid = []
    for i, j in ((0, 1), (1, 2), (2, 0)):
        c = (h[:, i] > 0) != (h[:, j] > 0)
        t = np.divide(h[:, i], h[:, i] - h[:, j], out=np.zeros_like(h[:, i]), where=c)
        pts.append(xz[:, i] + t[:, None] * (xz[:, j] - xz[:, i]))
        valid.append(c)
    pts, valid = np.stack(pts, 1), np.stack(valid, 1)  # (S, 3, 2), (S, 3)
    first = np.argmax(valid, 1)
    last = 2 - np.argmax(valid[:, ::-1], 1)
    rows = np.arange(len(pts))
    return np.stack([pts[rows, first], pts[rows, last]], 1)


def tet_polygons(coords, cells, labels, window):
    """Section polygons of tetrahedra cut by the plane: a list of (label, (k, 2) vertices)."""
    h = coords[cells][..., 2]
    xz = coords[cells][..., :2]
    pos = h > 0
    n = pos.sum(1)
    cut = (n > 0) & (n < 4)
    # drop tets whose section lies outside the drawn window (x0, x1, z0, z1)
    x0, x1, z0, z1 = window
    inside = (
        (xz[..., 0].max(1) >= x0)
        & (xz[..., 0].min(1) <= x1)
        & (xz[..., 1].max(1) >= z0)
        & (xz[..., 1].min(1) <= z1)
    )
    cut &= inside
    h, xz, labels = h[cut], xz[cut], labels[cut]
    edges = ((0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3))
    pts = np.full((len(h), 6, 2), np.nan)
    for k, (i, j) in enumerate(edges):
        c = (h[:, i] > 0) != (h[:, j] > 0)
        t = h[:, i] / np.where(c, h[:, i] - h[:, j], 1.0)
        p = xz[:, i] + t[:, None] * (xz[:, j] - xz[:, i])
        pts[:, k] = np.where(c[:, None], p, np.nan)
    centre = np.nanmean(pts, axis=1)
    ang = np.arctan2(pts[..., 1] - centre[:, None, 1], pts[..., 0] - centre[:, None, 0])
    order = np.argsort(np.where(np.isnan(ang), 9.0, ang), axis=1)
    pts = np.take_along_axis(pts, order[..., None], axis=1)
    count = (~np.isnan(pts[..., 0])).sum(1)
    return pts, count, labels


def fill_parity(segments, shape):
    """Even-odd filled mask of closed curves given as segments in pixel coordinates (x, y)."""
    H, W = shape
    x0, y0, x1, y1 = segments[:, 0, 0], segments[:, 0, 1], segments[:, 1, 0], segments[:, 1, 1]
    lo, hi = np.minimum(y0, y1), np.maximum(y0, y1)
    r0 = np.ceil(lo - 0.5).astype(int)
    r1 = np.ceil(hi - 0.5).astype(int)
    count = np.maximum(r1 - r0, 0)
    seg = np.repeat(np.arange(len(segments)), count)
    rows = np.repeat(r0, count) + (
        np.arange(count.sum()) - np.repeat(np.cumsum(count) - count, count)
    )
    with np.errstate(divide="ignore", invalid="ignore"):
        t = (rows + 0.5 - y0[seg]) / (y1 - y0)[seg]
    xc = x0[seg] + t * (x1 - x0)[seg]
    ix = np.clip(np.ceil(xc - 0.5).astype(int), 0, W)
    ok = (rows >= 0) & (rows < H)
    diff = np.zeros((H, W + 1), np.int32)
    np.add.at(diff, (rows[ok], ix[ok]), 1)
    return (np.cumsum(diff, axis=1)[:, :W] & 1).astype(bool)


# ------------------------------------------------------------------------------- the picture
def background(vol, probe, X, Z, phase, sigma_px):
    """``(class image, keep-on-top mask)`` of the voxel scene on the display pixels: heart-mesh
    voxels replaced by their nearest other voxel, then each class smoothed (the winning class of a
    Gaussian-weighted vote), so the voxel staircase does not show."""
    ids = vol.ids(phase, probe.point(X, Z))
    cls = vol.lut[ids].astype(np.int32)
    heart = np.isin(ids, HEART_VOXEL_IDS)
    keep = np.full(ids.shape, -1, np.int32)
    for k in ev.THIN_IDS:
        mask = (
            ndimage.gaussian_filter((ids == k).astype(np.float32), sigma_px, mode="nearest") > 0.3
        )
        keep[mask] = vol.lut[k]
    if heart.any() and (~heart).any():
        _, (iy, ix) = ndimage.distance_transform_edt(heart, return_indices=True)
        cls = cls[iy, ix]
    present = np.unique(cls)
    best = np.full(cls.shape, -1.0, np.float32)
    out = cls.copy()
    for c in present:
        score = ndimage.gaussian_filter((cls == c).astype(np.float32), sigma_px, mode="nearest")
        better = score > best
        out[better] = c
        best[better] = score[better]
    return out, keep


def require_covered(ids, fan, view="", phase=None):
    """Raise :class:`UncoveredVoxels` if any pixel of the ``fan`` mask is a part-0 voxel."""
    missing = int(((ids == 0) & fan).sum())
    if missing:
        raise UncoveredVoxels(
            f"{view or 'view'} phase {phase}: {missing} fan pixels lie in voxels the merged scene "
            "does not cover (part 0)"
        )


def soft_region(mask, sigma_px, level=0.5):
    """The smooth outline of a voxel region on the display pixels: Gaussian-weighted vote above
    ``level`` (the staircase of the voxels does not show)."""
    return ndimage.gaussian_filter(mask.astype(np.float32), sigma_px, mode="nearest") > level


def vessel_pixels(vol, owner, sigma_px):
    """``(mask, class index)`` of the scene's vessel voxels on the display pixels: every non-mesh
    voxel of a vessel class and its smoothed region (a thin coronary stays, ``0.3`` vote) and, per
    pixel, the vessel class (blood or wall) with the larger smoothed vote."""
    classes = [ev.CLASS_INDEX[n] for n in VESSEL_CLASSES]
    lumen_id = vol.lut[owner]
    scene_vessel = np.isin(lumen_id, classes) & ~np.isin(owner, MESH_LABELS)
    mask = scene_vessel | soft_region(scene_vessel, sigma_px, 0.3)
    votes = np.stack(
        [
            ndimage.gaussian_filter(
                (scene_vessel & (lumen_id == c)).astype(np.float32), sigma_px, mode="nearest"
            )
            for c in classes
        ]
    )
    return mask, np.asarray(classes)[votes.argmax(0)]


def owned_masks(owner, labels, spacing, pixel):
    """``{label: (core, reach)}`` boolean display-pixel masks of the raster's region of each mesh
    ``label`` (``owner``: the part ids on the display pixels): ``core`` the region eroded by the
    reach, ``reach`` the region dilated by it (``OWNER_REACH_VOXELS`` voxels in pixels)."""
    n = max(1, round(OWNER_REACH_VOXELS * spacing / pixel))
    out = {}
    for lab in labels:
        region = owner == lab
        out[int(lab)] = (
            ndimage.binary_erosion(region, iterations=n, border_value=1),
            ndimage.binary_dilation(region, iterations=n),
        )
    return out


def draw_frame(mesh, vol, probe, X, Z, pixel, phase, used, view=""):
    """RGB picture (H, W, 3) of the fan region at cine frame ``phase``; ``used`` gets the
    class names it holds."""
    H, W = X.shape
    require_covered(vol.ids(phase, probe.point(X, Z)), probe.fan_mask(X, Z), view, phase)
    cls, keep = background(vol, probe, X, Z, phase, sigma_px=0.7 * vol.spacing / pixel)
    colours = np.array([_hex(ev.CLASS_COLOURS[n]) for n in ev.CLASS_NAMES], np.uint8)
    picture = colours[cls]
    big = np.repeat(np.repeat(picture, SS, 0), SS, 1)
    keep_big = np.repeat(np.repeat(keep, SS, 0), SS, 1)
    names = {ev.CLASS_NAMES[c] for c in np.unique(cls)}
    pix = pixel / SS
    x_left, z_top = X[0, 0] - pixel / 2, Z[0, 0] - pixel / 2
    positions, surfaces = mesh.frame(phase)
    coords = probe.coordinates(positions)
    window = (x_left, x_left + W * pixel, z_top, z_top + H * pixel)

    def to_px(xz):
        return np.stack([(xz[..., 0] - x_left) / pix, (xz[..., 1] - z_top) / pix], -1)

    # tetrahedra (walls, rings, vessel wall): polygons per label, clipped to the scene's ownership
    pts, count, labels = tet_polygons(coords, mesh.cells, mesh.labels, window)
    class_of_label = {}
    for lab in np.unique(mesh.labels):
        row = vol.parts.get(str(int(lab)), {"name": str(int(lab)), "role": None})
        class_of_label[int(lab)] = ev.class_of(int(lab), row["name"], row["role"])
    ppx = to_px(pts)
    owner = vol.ids(phase, probe.point(X, Z))
    owned = owned_masks(owner, [int(v) for v in np.unique(mesh.labels)], vol.spacing, pixel)
    covered = np.zeros((H, W), bool)
    mesh_fat = np.zeros((H, W), bool)
    for lab in np.unique(labels):
        reach = owned[int(lab)][1]
        if not reach.any():
            continue  # the scene holds this label nowhere on the plane: the mesh draws none of it
        mask_image = Image.new("L", (W * SS, H * SS), 0)
        mask_draw = ImageDraw.Draw(mask_image)
        for k in np.flatnonzero(labels == lab):
            if count[k] >= 3:
                mask_draw.polygon([tuple(p) for p in ppx[k, : count[k]]], fill=255)
        allowed = np.repeat(np.repeat(reach, SS, 0), SS, 1)
        drawn = (np.asarray(mask_image) > 0) & allowed
        if drawn.any():
            name = class_of_label[int(lab)]
            big[drawn] = _hex(ev.CLASS_COLOURS[name])
            names.add(name)
            covered |= drawn.reshape(H, SS, W, SS).mean((1, 3)) > 0.5
            if int(lab) == FAT:
                mesh_fat = drawn.reshape(H, SS, W, SS).mean((1, 3)) > 0.5
    sigma_px = 0.7 * vol.spacing / pixel
    fat_soft = soft_region(owner == FAT, sigma_px)
    n = max(1, round(OWNER_REACH_VOXELS * vol.spacing / pixel))
    # no gap: the scene's own region of a mesh label, well inside, that no polygon covers (the fat
    # region by its smooth outline, like the bed below)
    for lab, (core, _) in owned.items():
        if lab == FAT:
            core = ndimage.binary_erosion(fat_soft, iterations=n, border_value=1)
        gap = core & ~covered
        if gap.any():
            name = class_of_label[lab]
            gap_big = np.repeat(np.repeat(gap, SS, 0), SS, 1)
            big[gap_big] = _hex(ev.CLASS_COLOURS[name])
            names.add(name)
    # the coronary bed (scene fat that the mesh does not hold): the scene's fat region, smooth
    # outline, farther than the staircase reach from any fat polygon
    bed = fat_soft & ~ndimage.binary_dilation(mesh_fat, iterations=n)
    if bed.any():
        bed_big = np.repeat(np.repeat(bed, SS, 0), SS, 1)
        row = vol.parts.get(str(FAT), {"name": str(FAT), "role": None})
        name = ev.class_of(FAT, row["name"], row["role"])
        big[bed_big] = _hex(ev.CLASS_COLOURS[name])
        names.add(name)
    # vessels win over fat: no fat polygon or bed pixel stays on a scene vessel voxel
    vessel, vessel_class = vessel_pixels(vol, owner, sigma_px)
    fat_colour = np.array(_hex(ev.CLASS_COLOURS[ev.class_of(FAT, "scene:epicardial_fat", "fat")]))
    up = lambda a: np.repeat(np.repeat(a, SS, 0), SS, 1)  # noqa: E731
    over = up(vessel) & np.all(big == fat_colour, -1)
    if over.any():
        big[over] = colours[up(vessel_class)[over]]
    # chamber cavities: even-odd interiors of the cut cavity surfaces
    for chamber in ev.CHAMBERS:
        seg = triangle_segments(coords, mesh.cavity[chamber])
        if not len(seg):
            continue
        mask = fill_parity(to_px(seg), big.shape[:2])
        if mask.any():
            name = f"{chamber} cavity"
            big[mask] = _hex(ev.CLASS_COLOURS[name])
            names.add(name)
    # scene parts inside the cavities
    on_top = keep_big >= 0
    big[on_top] = colours[keep_big[on_top]]
    for c in np.unique(keep[keep >= 0]):
        names.add(ev.CLASS_NAMES[c])
    # valve leaflets: cut shell triangles drawn as lines with their thickness
    image = Image.fromarray(big)
    draw = ImageDraw.Draw(image)
    leaf = _hex(ev.CLASS_COLOURS["valve leaflet"])
    drawn = False
    for surface in surfaces:
        sc = probe.coordinates(surface.vertices_m)
        seg = triangle_segments(sc, surface.triangles)
        if not len(seg):
            continue
        thick = np.asarray(surface.triangle_thickness_m)
        # thickness of the cut triangles: recompute the mask of cut triangles in the same order
        h = sc[surface.triangles][..., 2]
        mixed = np.flatnonzero(((h > 0).sum(1) > 0) & ((h > 0).sum(1) < 3))
        width = np.maximum(3, np.round(thick[mixed] / pix).astype(int))
        sp = to_px(seg)
        for k in range(len(sp)):
            draw.line([tuple(sp[k, 0]), tuple(sp[k, 1])], fill=leaf, width=int(width[k]))
        drawn = True
    if drawn:
        names.add("valve leaflet")
    big = np.asarray(image, np.float32)
    small = big.reshape(H, SS, W, SS, 3).mean((1, 3))
    used |= names
    return np.clip(small + 0.5, 0, 255).astype(np.uint8)
