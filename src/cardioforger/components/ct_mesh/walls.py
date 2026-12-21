"""Wall synthesis: canonical blood/myocardium label map -> tissue image on the working grid.

CT shows blood pools and the LV myocardium. Everything else that the solver mesh needs is
built here as smooth offsets of the blood pools on an isotropic working grid (millimetres):

* LV myocardium (label 31) = the CT myocardium plus a minimum shell around the LV blood;
  the septum is the CT myocardium between the LV and RV blood.
* RV free wall (30), atrial walls (32/33, pulmonary veins and appendage included),
  aortic/pulmonary wall (40): offsets of the corresponding blood pools.
* Valve orifices: located from the contact of the blood labels (LA-LV mitral, RA-RV
  tricuspid, LV-AO aortic, RV-PA pulmonary), a plane and an in-plane convex outline are
  fitted; the orifice channel is kept open blood (split by the plane into the two chambers)
  and surrounded by a fibrous ring (37, 36, 35, 34).
* Aorta, pulmonary artery and pulmonary veins are truncated by planar cuts at a set
  geodesic distance from the valve / left atrium.

Blood voxels carry a chamber id (``CH_*``); tissue voxels carry the solver cell label.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field

import numpy as np
import scipy.ndimage as ndi
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import dijkstra
from scipy.spatial import ConvexHull

from . import edt_cuda
from .labels import Canon, LabelVolume

# chamber ids of blood voxels
CH_LV, CH_RV, CH_LA, CH_RA, CH_AO, CH_PA = 1, 2, 3, 4, 5, 6
CHAMBER_NAMES = {CH_LV: "LV", CH_RV: "RV", CH_LA: "LA", CH_RA: "RA", CH_AO: "AO", CH_PA: "PA"}

# tissue (cell) labels of the solver mesh
LAB_RV, LAB_LV, LAB_RA, LAB_LA = 30, 31, 32, 33
LAB_RING_PULM, LAB_RING_AORTIC, LAB_RING_TRICUSPID, LAB_RING_MITRAL = 34, 35, 36, 37
LAB_ROOT = 40  # aortic and pulmonary root / ascending wall

# orifice -> (chamber upstream, chamber downstream, ring label)
ORIFICES = {
    "mitral": (CH_LA, CH_LV, LAB_RING_MITRAL),
    "tricuspid": (CH_RA, CH_RV, LAB_RING_TRICUSPID),
    "aortic": (CH_LV, CH_AO, LAB_RING_AORTIC),
    "pulmonary": (CH_RV, CH_PA, LAB_RING_PULM),
}


@dataclass
class WallParams:
    """Defaults are documented assumptions, not fitted values (millimetres)."""

    h_mm: float = 0.7  # isotropic working grid
    rv_wall: float = 4.0  # RV free wall (CT does not show it)
    atrial_wall: float = (
        3.5  # LA/RA wall, incl. appendage (thinnest allowed 3.0 = 1.5 x surface_mm)
    )
    vessel_wall: float = 3.5  # aorta and pulmonary artery wall
    pv_wall: float = 3.5  # pulmonary vein wall (atrial tissue, label 33)
    lv_min_wall: float = 3.5  # minimum LV shell where the CT myocardium is thin or absent
    ring_radial: float = 3.0  # fibrous ring width outside the orifice outline
    ring_axial: float = 4.0  # fibrous ring thickness along the orifice axis
    orifice_margin: float = 1.0  # open channel margin beyond the contact outline
    chamber_separation: float = 4.0  # minimum tissue gap between touching blood pools
    cut_aorta: float = 40.0  # geodesic length kept beyond the aortic valve plane
    cut_pulmonary: float = 30.0  # ... beyond the pulmonary valve plane
    cut_vein: float = (
        12.0  # ... beyond the left atrial blood for each pulmonary vein (before they branch)
    )
    cut_cava: float = (
        25.0  # ... beyond the right atrial blood for the venae cavae (or the scan border)
    )
    pinhole_mm: float = 1.4  # final wall: blood within this of the outside is covered again
    min_wall: float = 3.0  # every blood voxel keeps this much tissue around it (1.5 x surface_mm)
    stub_collar_mm: float = 3.0  # surface 160 stops this far onto the atrial body from a stub
    cut_overshoot_mm: float = (
        1.5  # shell kept beyond a cut plane; the surface is clipped on the plane
    )
    vein_branch_trunk_mm: float = 6.0  # own trunk each branch needs to be cut distal of a split
    vein_min_cut: float = 6.0  # a pulmonary vein is cut at least this far from the atrium
    vein_shell_mm: float = 1.5  # width of the geodesic shells walked along each vein
    vein_root_mm: float = 3.0  # distance from the atrial contact at which the trunks are taken
    vein_end_radius: float = 5.0  # a vein that ends before cut_vein must be this wide to be cut
    vein_branch_radius: float = 2.0  # shell components thinner than this are side branches
    border_margin_mm: float = 5.0  # vessels that reach the scan border are cut this far inside it
    cava_wall: float = 3.5  # vena cava wall (atrial tissue, label 32)
    min_vein_radius: float = 3.0  # branches narrower than this at the cut are dropped
    closing_mm: float = (
        1.4  # morphological closing of the tissue (voids thinner than the surface sampling)
    )
    # > 0: each pulmonary vein is cut this far beyond its tube-like mouth (see truncate_veins)
    vein_tube_mm: float = 0.0
    vein_tube_diameter_mm: float = 20.0  # a tube-like section is at most this wide ...
    vein_tube_stable: float = 0.15  # ... and its area varies at most this much over the next 4 mm
    # a trunk that splits before any tube-like section is one vein (common ostium) when it is
    # at most this wide and its area varies at most ``vein_common_stable`` over the next 4 mm
    vein_common_diameter_mm: float = 20.0
    vein_common_stable: float = 0.20
    stub_wall_extra_mm: float = 0.0  # extra wall thickness towards the open end of a long stub
    cut_ivc: float = 0.0  # >0: the inferior cava is cut at most this far from the atrium
    pv_tube: bool = False  # analytic tubes on the pulmonary vein ends too (needs a tube-like vein)
    stub_tube_mm: float = (
        0.0  # > 0: the last this-many mm of every cut vessel lumen is an analytic tube (stub_tubes)
    )

    def as_dict(self):
        return asdict(self)


@dataclass
class TissueModel:
    blood: np.ndarray  # uint8 chamber id per voxel (0 = not blood)
    tissue: np.ndarray  # uint8 solver cell label per voxel (0 = no tissue)
    spacing: np.ndarray
    origin: np.ndarray
    orifices: dict = field(default_factory=dict)
    cuts: list = field(default_factory=list)
    report: dict = field(default_factory=dict)
    warnings: list = field(default_factory=list)
    stub_zone: np.ndarray | None = None  # int16 per voxel: stub id (1..) within stub_reach_mm
    stubs: list = field(default_factory=list)  # per stub: name, kind, centre_mm (grid frame)

    @property
    def h(self) -> float:
        return float(self.spacing[0])


# --------------------------------------------------------------------------------------
# helpers
# --------------------------------------------------------------------------------------


def _edt(mask_true_is_target: np.ndarray, h: float, device="cpu") -> np.ndarray:
    """Distance (mm) from every voxel to the nearest True voxel (0 on True voxels)."""
    return edt_cuda.distance_transform_edt(~mask_true_is_target, h, device=device).astype(
        np.float32
    )


def contact_faces(a: np.ndarray, b: np.ndarray):
    """Midpoints (voxel index units) of the faces between voxels of ``a`` and ``b``."""
    pts = []
    for ax in range(3):
        sl_lo = [slice(None)] * 3
        sl_hi = [slice(None)] * 3
        sl_lo[ax] = slice(0, -1)
        sl_hi[ax] = slice(1, None)
        lo, hi = tuple(sl_lo), tuple(sl_hi)
        for m in ((a[lo] & b[hi]), (b[lo] & a[hi])):
            idx = np.argwhere(m).astype(float)
            idx[:, ax] += 0.5
            pts.append(idx)
    return np.concatenate(pts) if pts else np.zeros((0, 3))


def _largest_cluster(points: np.ndarray, link: float = 2.0) -> np.ndarray:
    """Largest group of points connected through gaps < ``link`` (index units)."""
    if len(points) < 2:
        return points
    voxel = np.floor(points / link).astype(int)
    shape = voxel.max(0) + 3
    grid = np.zeros(shape, bool)
    grid[tuple((voxel + 1).T)] = True
    lab, _n = ndi.label(grid, structure=np.ones((3, 3, 3)))
    ids = lab[tuple((voxel + 1).T)]
    counts = np.bincount(ids)
    return points[ids == counts.argmax()]


@dataclass
class Orifice:
    name: str
    upstream: int
    downstream: int
    ring_label: int
    centre: np.ndarray  # mm (grid frame: index * h)
    normal: np.ndarray  # from upstream into downstream chamber
    u: np.ndarray
    v: np.ndarray
    hull2d: np.ndarray  # (K,2) convex outline in (u, v) mm
    area_mm2: float
    contact_faces: int

    def local(self, p_mm: np.ndarray):
        d = p_mm - self.centre
        return d @ self.u, d @ self.v, d @ self.normal

    def summary(self):
        return {
            "name": self.name,
            "centre_mm_grid": self.centre.tolist(),
            "normal": self.normal.tolist(),
            "outline_area_mm2": self.area_mm2,
            "equivalent_radius_mm": float(np.sqrt(self.area_mm2 / np.pi)),
            "contact_faces": self.contact_faces,
        }


def fit_orifice(name, blood, h, hint_radius_mm=25.0) -> Orifice | None:
    up, down, ring = ORIFICES[name]
    pts = contact_faces(blood == up, blood == down)
    if len(pts) < 8:
        return None
    pts = _largest_cluster(pts, link=3.0)
    p = pts * h
    c = p.mean(0)
    _w, vec = np.linalg.eigh(np.cov((p - c).T))
    n = vec[:, 0]
    # orient from upstream into downstream blood, using nearby blood centroids
    near = np.linalg.norm(np.argwhere(blood == up)[::7] * h - c, axis=1) < 20.0
    cu = (np.argwhere(blood == up)[::7][near] * h).mean(0) if near.any() else c
    near = np.linalg.norm(np.argwhere(blood == down)[::7] * h - c, axis=1) < 20.0
    cd = (np.argwhere(blood == down)[::7][near] * h).mean(0) if near.any() else c
    if (cd - cu) @ n < 0:
        n = -n
    u = vec[:, 2]
    v = np.cross(n, u)
    if v @ vec[:, 1] < 0:
        v = -v
    # keep (u, v, n) right-handed
    if np.dot(np.cross(u, v), n) < 0:
        u = -u
    uv = np.stack([(p - c) @ u, (p - c) @ v], 1)
    hull = ConvexHull(uv)
    outline = uv[hull.vertices]
    return Orifice(name, up, down, ring, c, n, u, v, outline, float(hull.volume), len(pts))


def hull_signed_distance(uv: np.ndarray, outline: np.ndarray) -> np.ndarray:
    """Signed distance (mm, negative inside) of 2D points to a convex polygon (ccw)."""
    a = outline
    b = np.roll(outline, -1, axis=0)
    e = b - a
    el2 = (e**2).sum(1)
    best = np.full(len(uv), np.inf)
    for i in range(len(a)):
        t = np.clip(((uv - a[i]) @ e[i]) / el2[i], 0.0, 1.0)
        proj = a[i] + t[:, None] * e[i]
        best = np.minimum(best, np.linalg.norm(uv - proj, axis=1))
    # inside test through cross products (outline is counter-clockwise)
    cross = e[None, :, 0] * (uv[:, None, 1] - a[None, :, 1]) - e[None, :, 1] * (
        uv[:, None, 0] - a[None, :, 0]
    )
    inside = (cross >= 0).all(1)
    return np.where(inside, -best, best)


def _local_box(o: Orifice, extra_mm: float, h: float, shape):
    radius = float(np.sqrt((o.hull2d**2).sum(1)).max()) + extra_mm
    lo = np.maximum(np.floor((o.centre - radius) / h).astype(int), 0)
    hi = np.minimum(np.ceil((o.centre + radius) / h).astype(int) + 1, shape)
    return tuple(slice(int(a), int(b)) for a, b in zip(lo, hi, strict=True))


def orifice_masks(o: Orifice, h: float, shape, margin: float, ring_w: float, ring_t: float):
    """Channel (open, blood) and ring masks (full grid size, boolean) for one orifice."""
    box = _local_box(o, ring_w + margin + ring_t + 2.0, h, shape)
    ii, jj, kk = np.meshgrid(*[np.arange(s.start, s.stop) for s in box], indexing="ij")
    p = np.stack([ii, jj, kk], -1).reshape(-1, 3) * h
    pu, pv, pz = o.local(p)
    sd = hull_signed_distance(np.stack([pu, pv], 1), o.hull2d)
    half = ring_t / 2.0
    channel_local = (sd <= margin) & (np.abs(pz) <= max(half, 3.0))
    ring_local = (sd > margin) & (sd <= margin + ring_w) & (np.abs(pz) <= half)
    channel = np.zeros(shape, bool)
    ring = np.zeros(shape, bool)
    side = np.zeros(shape, np.int8)  # +1 downstream side, -1 upstream side of the plane
    shp = tuple(s.stop - s.start for s in box)
    channel[box] = channel_local.reshape(shp)
    ring[box] = ring_local.reshape(shp)
    side[box] = np.sign(pz).reshape(shp).astype(np.int8)
    return channel, ring, side


# --------------------------------------------------------------------------------------
# truncation of the great vessels and pulmonary veins
# --------------------------------------------------------------------------------------

_OFFS = [
    (i, j, k) for i in (-1, 0, 1) for j in (-1, 0, 1) for k in (-1, 0, 1) if (i, j, k) > (0, 0, 0)
]


def _geodesic_graph(mask: np.ndarray, h: float):
    """Voxel graph of ``mask`` (26-connected, Euclidean step lengths)."""
    idx = np.full(mask.shape, -1, np.int64)
    vox = np.argwhere(mask)
    idx[tuple(vox.T)] = np.arange(len(vox))
    rows, cols, w = [], [], []
    for off in _OFFS:
        nb = vox + np.array(off)
        ok = np.all((nb >= 0) & (nb < mask.shape), axis=1)
        j = np.full(len(vox), -1)
        j[ok] = idx[tuple(nb[ok].T)]
        good = j >= 0
        rows.append(np.flatnonzero(good))
        cols.append(j[good])
        w.append(np.full(good.sum(), np.linalg.norm(off) * h))
    graph = coo_matrix(
        (np.concatenate(w), (np.concatenate(rows), np.concatenate(cols))),
        shape=(len(vox), len(vox)),
    ).tocsr()
    return vox, idx, graph


def geodesic_distance(mask: np.ndarray, source: np.ndarray, h: float) -> np.ndarray:
    """Distance (mm) inside ``mask`` from ``source`` voxels, 26-connected Euclidean steps."""
    vox, idx, graph = _geodesic_graph(mask, h)
    src = idx[source & mask]
    src = src[src >= 0]
    out = np.full(mask.shape, np.inf, np.float32)
    if len(src) == 0:
        return out
    dist = dijkstra(graph, directed=False, indices=src, min_only=True)
    out[tuple(vox.T)] = dist
    return out


def geodesic_owner(mask: np.ndarray, seeds: np.ndarray, h: float) -> np.ndarray:
    """Label of the geodesically nearest seed (``seeds`` > 0) for every voxel of ``mask``."""
    vox, idx, graph = _geodesic_graph(mask, h)
    src = idx[(seeds > 0) & mask]
    src = src[src >= 0]
    out = np.zeros(mask.shape, np.int32)
    if len(src) == 0:
        return out
    _d, _pred, origin = dijkstra(
        graph, directed=False, indices=src, min_only=True, return_predecessors=True
    )
    ok = origin >= 0
    out[tuple(vox[ok].T)] = seeds[tuple(vox[origin[ok]].T)]
    return out


def straight_cut_length(
    mask, g, h, length_mm, window_mm, tol_mm=1.5, min_length_mm=20.0, trace=None
):
    """Largest geodesic cut length <= ``length_mm`` before which the vessel's center line stays
    within ``tol_mm`` of a straight line over ``window_mm`` (centroids of 1 mm geodesic shells).
    ``None`` when no length reaches ``min_length_mm`` (the caller keeps its length)."""
    pts = np.argwhere(mask & np.isfinite(g)) * h
    gv = g[mask & np.isfinite(g)]
    cent = {}
    for k in range(0, int(length_mm) + 1):
        sel = (gv > k - 0.5) & (gv <= k + 0.5)
        if sel.sum() >= 5:
            cent[k] = pts[sel].mean(0)
    for k in range(int(length_mm), int(min_length_mm) - 1, -1):
        ks = [j for j in range(k - int(window_mm), k + 1) if j in cent]
        if len(ks) < 0.8 * window_mm:
            continue
        c = np.array([cent[j] for j in ks])
        ctr = c.mean(0)
        _u, _s, vt = np.linalg.svd(c - ctr)
        dev = np.linalg.norm((c - ctr) - np.outer((c - ctr) @ vt[0], vt[0]), axis=1)
        if trace is not None:
            trace[k] = round(float(dev.max()), 2)
        if dev.max() <= tol_mm:
            return float(k)
    return None


def truncate_vessel(mask, source, length_mm, h, min_radius_mm, name, warnings):
    """Planar cut(s) of a vessel mask at ``length_mm`` of geodesic distance from ``source``.

    Returns (truncated mask, list of cuts). A cut is a dict with centre/normal (mm, grid
    frame), lumen radius and the radius to clear tissue in. Branches that are narrower than
    ``min_radius_mm`` at the cut are removed. Only voxels connected to the source remain.
    """
    g = geodesic_distance(mask, source, h)
    keep = mask & (g <= length_mm + 3.0)
    ring = mask & (g >= length_mm - 1.5) & (g <= length_mm)
    lab, n = ndi.label(ring, structure=np.ones((3, 3, 3)))
    cuts = []
    if n == 0:
        warnings.append(f"{name}: no voxel at geodesic distance {length_mm} mm (vessel shorter)")
        return keep, cuts
    vox = np.argwhere(keep)
    coords_all = vox * h
    gv = g[tuple(vox.T)]
    alive = np.ones(len(vox), bool)
    for k in range(1, n + 1):
        cl = np.argwhere(lab == k) * h
        c = cl.mean(0)
        radial = np.linalg.norm(cl - c, axis=1)
        rad_est = float(np.percentile(radial, 95))
        close = np.linalg.norm(coords_all - c, axis=1)
        sel = (gv >= length_mm - 10.0) & (gv <= length_mm - 6.0) & (close < 25.0)
        if sel.sum() < 5:
            sel = (gv >= length_mm - 12.0) & (close < 25.0)
        axis_vec = c - coords_all[sel].mean(0) if sel.any() else np.array([0.0, 0.0, 1.0])
        norm = np.linalg.norm(axis_vec)
        if norm < 1e-6:
            axis_vec, norm = np.array([0.0, 0.0, 1.0]), 1.0
        nrm = axis_vec / norm
        near = close < max(30.0, 4 * rad_est)
        if rad_est < min_radius_mm:
            alive &= ~(near & (gv >= length_mm - 12.0))
            warnings.append(f"{name}: branch of radius {rad_est:.1f} mm at the cut was dropped")
            continue
        s = (coords_all - c) @ nrm
        alive &= ~((gv >= length_mm - 6.0) & near & (s > 0.0))
        cuts.append(
            {
                "name": name,
                "centre_mm": c.tolist(),
                "normal": nrm.tolist(),
                "lumen_radius_mm": rad_est,
            }
        )
    keep[tuple(vox[~alive].T)] = False
    # keep what is still connected to the source
    lab, n = ndi.label(keep, structure=np.ones((3, 3, 3)))
    seeds = np.unique(lab[source & keep])
    keep = np.isin(lab, seeds[seeds > 0])
    return keep, cuts


def _stub_zone(stub_sets, blood, h, p: WallParams):
    """Voxels within ``stub_reach_mm`` of the blood of each venous/caval stub (stub id 1..).

    The reach is the wall thickness plus the collar (``stub_collar_mm``) that continues the
    stub's outer face onto the atrial body; every voxel takes the id of the nearest stub.
    """
    stubs: list[dict] = []
    label = np.zeros(blood.shape, np.int16)
    for kind, mask, cuts in stub_sets:
        mask = mask & (blood > 0)
        if not mask.any() or not cuts:
            continue
        idx = np.argwhere(mask)
        centres = np.array([c["centre_mm"] for c in cuts])
        near = np.argmin((((idx * h)[:, None, :] - centres[None]) ** 2).sum(-1), axis=1)
        for k, c in enumerate(cuts):
            sel = idx[near == k]
            if len(sel) == 0:
                continue
            stubs.append(
                {
                    "kind": kind,
                    "centre_mm": c["centre_mm"],
                    "blood_voxels": len(sel),
                }
            )
            label[tuple(sel.T)] = len(stubs)
    if not stubs:
        return None, stubs
    reach = max(p.pv_wall, p.cava_wall, p.vessel_wall) + p.stub_collar_mm
    pad = int(np.ceil((reach + 2.0) / h))
    occ = np.argwhere(label > 0)
    lo = np.maximum(occ.min(0) - pad, 0)
    hi = np.minimum(occ.max(0) + 1 + pad, blood.shape)
    sl = tuple(slice(int(a), int(b)) for a, b in zip(lo, hi, strict=True))
    sub = label[sl]
    dist, near = ndi.distance_transform_edt(sub == 0, sampling=h, return_indices=True)
    zone = np.zeros(blood.shape, np.int16)
    zone[sl] = np.where(dist <= reach, sub[tuple(near)], 0)
    return zone, stubs


def proximal_calibre_area(one, src, h, length, tube_mm, ratio=0.6, window=(6, 15)):
    """Calibre of a cava whose label tapers away from the atrium: ``(reference area, end area)``
    in mm^2, or ``None`` when it does not.

    The reference is the median area per geodesic millimetre over ``window`` mm from the atrial
    mouth, where the label is a vessel; the end area is the median over the ``tube_mm`` + 4 mm
    before the cut. A label that is narrower than ``ratio`` times the reference there has faded
    (the segmentation loses the vessel towards the scan edge): the end tube then takes the
    reference calibre."""
    g = geodesic_distance(one, src, h)
    fin = np.isfinite(g) & one

    def area(k):
        return float(((g > k - 0.5) & (g <= k + 0.5) & fin).sum() * h**3)

    near = [area(k) for k in range(window[0], window[1] + 1)]
    near = [a for a in near if a > 0]
    top = int(length)
    end = [area(k) for k in range(max(top - int(tube_mm) - 4, window[1] + 1), top + 1)]
    end = [a for a in end if a > 0]
    if len(near) < 5 or len(end) < 3:
        return None
    ref, e = float(np.median(near)), float(np.median(end))
    return (ref, e) if e < ratio * ref else None


def truncate_veins(mask, source, h, p: WallParams, name, warnings):
    """Cut each pulmonary vein at its ostial trunk, before the first bifurcation.

    The vein blood is sliced into geodesic shells (``vein_shell_mm`` wide, from
    ``vein_root_mm`` to ``cut_vein``) around the atrial contact. Shell components (thinner than
    ``vein_branch_radius`` they are side twigs and ignored) that touch a common component of
    the next shell form one group; the groups of successive shells form a tree. Components
    that neither reach the ``cut_vein`` length nor end as a vein at least ``vein_end_radius``
    wide beyond ``vein_min_cut`` are pockets of the atrial wall: they get no cut (the wall
    closes them). Each root group is followed outward while it stays a single group; the cut
    is the last shell before the first bifurcation, but never nearer than ``vein_min_cut``
    (a trunk that splits earlier gives one cut per branch) and never farther than ``cut_vein``.
    Returns the truncated mask and the cuts (one per ostium, with the equivalent radius and the
    reason the walk stopped).
    """
    g = geodesic_distance(mask, source, h)
    step = p.vein_shell_mm
    n_main = max(1, int(np.floor((p.cut_vein - p.vein_root_mm) / step + 1e-6)))
    n_own = max(1, int(np.ceil(p.vein_branch_trunk_mm / step - 1e-6)))
    n_levels = n_main + n_own
    last = n_main - 1
    keep = mask & (g <= p.cut_vein + p.vein_branch_trunk_mm + 3.0)
    comps: list[dict] = []
    level_of: list[list[int]] = []
    for j in range(n_levels):
        lo, hi = p.vein_root_mm + j * step, p.vein_root_mm + (j + 1) * step
        shell = mask & (g > lo) & (g <= hi)
        lab, n = ndi.label(shell, structure=np.ones((3, 3, 3)))
        ids = []
        for k in range(1, n + 1):
            vox = np.argwhere(lab == k)
            r_eq = float(np.sqrt(len(vox) * h**3 / step / np.pi))
            if r_eq < p.vein_branch_radius:
                continue
            comps.append({"level": j, "hi": hi, "vox": vox, "r_eq": r_eq, "kids": [], "up": []})
            ids.append(len(comps) - 1)
        level_of.append(ids)
    # adjacency of successive shells (a component may touch several in the next shell)
    for j in range(n_levels - 1):
        for ci in level_of[j]:
            vox = comps[ci]["vox"]
            lo_ = np.maximum(vox.min(0) - 2, 0)
            hi_ = vox.max(0) + 3
            sub = np.zeros(tuple(hi_ - lo_), bool)
            sub[tuple((vox - lo_).T)] = True
            sub = ndi.binary_dilation(sub, structure=np.ones((3, 3, 3)))
            for cj in level_of[j + 1]:
                v2 = comps[cj]["vox"] - lo_
                ok2 = np.all((v2 >= 0) & (v2 < sub.shape), axis=1)
                if sub[tuple(v2[ok2].T)].any():
                    comps[ci]["kids"].append(cj)
                    comps[cj]["up"].append(ci)
    j_min = max(0, int(np.ceil((p.vein_min_cut - p.vein_root_mm) / step - 1e-6)) - 1)
    # viable: reaches the cut length, or is a vein that ends (truncated segmentation) wide
    viable = [False] * len(comps)
    for ci in reversed(range(len(comps))):
        c_ = comps[ci]
        viable[ci] = (
            c_["level"] >= last
            or any(viable[k] for k in c_["kids"])
            or (c_["level"] >= j_min and c_["r_eq"] >= p.vein_end_radius)
        )
    # groups per level: viable components touching a common viable component of the next shell
    group_of: dict[int, int] = {}
    groups: list[dict] = []
    for j in range(n_levels):
        ids = [ci for ci in level_of[j] if viable[ci]]
        parent = {ci: ci for ci in ids}

        def find(x, parent=parent):
            while parent[x] != x:
                parent[x] = parent[parent[x]]
                x = parent[x]
            return x

        for ci in ids:
            vk = [k for k in comps[ci]["kids"] if viable[k]]
            for other in ids:
                if other != ci and set(vk) & set(k for k in comps[other]["kids"] if viable[k]):
                    parent[find(other)] = find(ci)
        roots: dict[int, int] = {}
        for ci in ids:
            r = find(ci)
            if r not in roots:
                groups.append({"level": j, "members": [], "kids": [], "parent": None})
                roots[r] = len(groups) - 1
            groups[roots[r]]["members"].append(ci)
            group_of[ci] = roots[r]
    for gi, grp in enumerate(groups):
        kid_groups = {group_of[k] for ci in grp["members"] for k in comps[ci]["kids"] if viable[k]}
        grp["kids"] = sorted(kid_groups)
        for k in kid_groups:
            groups[k]["parent"] = gi

    def own_length(gi):
        n = 1
        while len(groups[gi]["kids"]) == 1:
            gi = groups[gi]["kids"][0]
            n += 1
        return n

    def descend(gi, limit):
        grp = groups[gi]
        if grp["level"] >= limit:
            return [(gi, "cut_vein_length" if limit == last else "branch_trunk")]
        if not grp["kids"]:
            return [(gi, "vein_ends")]
        if len(grp["kids"]) >= 2 and grp["level"] >= j_min:
            # cut distal of the split only if every branch has its own trunk of
            # ``vein_branch_trunk_mm``; otherwise the common trunk is cut itself
            if grp["level"] + n_own <= n_levels - 1 and all(
                own_length(k) >= n_own for k in grp["kids"]
            ):
                out = []
                for k in grp["kids"]:
                    out += descend(k, grp["level"] + n_own)
                return out
            return [(gi, "bifurcation")]
        out = []
        for k in grp["kids"]:
            out += descend(k, limit)
        return out

    def group_area(gi):
        return sum(len(comps[ci]["vox"]) for ci in groups[gi]["members"]) * h**3 / step

    def tube_mouth(gi, max_diameter=None, stable=None):
        """First group along the single-kid chain from ``gi`` whose section is tube-like: at most
        ``vein_tube_diameter_mm`` across and an area within ``vein_tube_stable`` over the next
        four millimetres (three shells). ``None`` when the chain branches or ends first."""
        n_win = max(1, round(4.0 / step))
        cur = gi
        while True:
            a0 = group_area(cur)
            d0 = 2.0 * np.sqrt(a0 / np.pi)
            chain, nxt = [a0], cur
            while len(chain) <= n_win and len(groups[nxt]["kids"]) == 1:
                nxt = groups[nxt]["kids"][0]
                chain.append(group_area(nxt))
            if (
                len(chain) > n_win
                and d0 <= (max_diameter or p.vein_tube_diameter_mm)
                and max(abs(a / a0 - 1.0) for a in chain) <= (stable or p.vein_tube_stable)
            ):
                return cur
            if len(groups[cur]["kids"]) != 1:
                return None
            cur = groups[cur]["kids"][0]

    n_tube = max(1, round(p.vein_tube_mm / step))

    def choose(gi):
        gm = tube_mouth(gi)
        if gm is None and groups[gi]["kids"]:
            gm = tube_mouth(gi, p.vein_common_diameter_mm, p.vein_common_stable)
        if gm is not None:
            lim = min(groups[gm]["level"] + n_tube - 1, last)
            return descend(gm, lim)
        grp = groups[gi]
        if not grp["kids"]:
            return [(gi, "vein_ends")]
        out = []  # no tube-like section before the split: each branch is a vein of its own
        for k in grp["kids"]:
            out += choose(k)
        return out

    def vein_tube_spec(gi):
        """Round tube along the shell centroids of the trunk that ends in group ``gi``: the line
        of the centroids (single-branch ancestors only), the median shell area, the end plane at
        the outer face of the cut shell. ``None`` for a trunk shorter than five shells."""
        chain = [gi]
        par = groups[gi]["parent"]
        while par is not None and len(chain) <= n_tube and len(groups[par]["kids"]) == 1:
            chain.append(par)
            par = groups[par]["parent"]
        if len(chain) < 5:
            return None
        chain = chain[::-1]  # atrium -> cut
        cents = np.array(
            [
                np.concatenate([comps[ci]["vox"] for ci in groups[g_]["members"]]).mean(0) * h
                for g_ in chain
            ]
        )
        areas = np.array([group_area(g_) for g_ in chain])
        ctr = cents.mean(0)
        _u, _s, vt = np.linalg.svd(cents - ctr)
        ax = vt[0] if (cents[-1] - cents[0]) @ vt[0] > 0 else -vt[0]
        p_cut = ctr + ((cents[-1] - ctr) @ ax) * ax
        dev = float(np.linalg.norm((cents - ctr) - np.outer((cents - ctr) @ ax, ax), axis=1).max())
        radius = float(np.sqrt(np.median(areas) / np.pi))
        return {
            "p_end_mm": (p_cut + 0.5 * step * ax).tolist(),
            "direction": ax.tolist(),
            "radius_mm": radius,
            "length_mm": float(len(chain) * step),
            "centroid_deviation_mm": dev,
            "shells": len(chain),
        }

    chosen = []
    topology = []
    for gi, grp in enumerate(groups):
        if grp["level"] == 0:
            chosen += choose(gi) if p.vein_tube_mm > 0 else descend(gi, last)
            chain, shapes, cur = [], [], gi
            while True:  # label topology of the trunk: area per shell down to the first split
                chain.append(round(float(group_area(cur)), 0))
                gv = np.concatenate([comps[ci]["vox"] for ci in groups[cur]["members"]]) * h
                sd = np.sqrt(np.maximum(np.linalg.eigvalsh(np.cov((gv - gv.mean(0)).T)), 0))
                shapes.append([round(float(4 * sd[2]), 1), round(float(4 * sd[1]), 1)])
                if len(groups[cur]["kids"]) != 1:
                    break
                cur = groups[cur]["kids"][0]
            topology.append(
                {
                    "trunk_areas_mm2": chain,
                    "trunk_extents_mm": shapes,
                    "branches_at_end": len(groups[cur]["kids"]),
                    "level_of_split": groups[cur]["level"],
                }
            )
    if not chosen:
        warnings.append(f"{name}: no vein trunk found, the legacy cut at {p.cut_vein} mm is used")
        return truncate_vessel(mask, source, p.cut_vein, h, p.min_vein_radius, name, warnings)
    # Two proximal paths can reconverge through different members of one later group.
    # Walks reaching the *same* shell must seed it once. Otherwise the last seed overwrites
    # the first and the duplicate can displace a distinct outlet during width ranking.
    visits = {}
    for gi, reason in chosen:
        visits.setdefault(gi, []).append(reason)
    if len(visits) < len(chosen):
        warnings.append(
            f"{name}: {len(chosen)} paths reached {len(visits)} distinct cut groups, "
            "review reconverging branches"
        )
        chosen = [(gi, reasons[0]) for gi, reasons in visits.items()]
    ring_of = {}
    for gi, _why in chosen:
        ring_of[gi] = np.concatenate([comps[ci]["vox"] for ci in groups[gi]["members"]])
    seeds = np.zeros(mask.shape, np.int32)
    for n_, (gi, _why) in enumerate(chosen, start=1):
        seeds[tuple(ring_of[gi].T)] = n_
    owner = geodesic_owner(mask, seeds, h)
    vox_all = np.argwhere(keep)
    xyz = vox_all * h
    gv = g[tuple(vox_all.T)]
    ov = owner[tuple(vox_all.T)]
    alive = ov > 0
    cuts = []
    for n_, (gi, why) in enumerate(chosen, start=1):
        grp = groups[gi]
        ring = ring_of[gi] * h
        c = ring.mean(0)
        length = comps[grp["members"][0]]["hi"]
        rad_est = float(np.percentile(np.linalg.norm(ring - c, axis=1), 95))
        anc = []
        par = grp["parent"]
        while par is not None and len(anc) < 3:
            anc.append(np.concatenate([comps[ci]["vox"] for ci in groups[par]["members"]]) * h)
            par = groups[par]["parent"]
        if anc:
            base = np.concatenate(anc).mean(0)
        else:
            sel = (gv < p.vein_root_mm) & (np.linalg.norm(xyz - c, axis=1) < 20.0)
            base = xyz[sel].mean(0) if sel.any() else c - np.array([0.0, 0.0, 1.0])
        axis_vec = c - base
        norm = np.linalg.norm(axis_vec)
        if norm < 1e-6:
            axis_vec, norm = np.array([0.0, 0.0, 1.0]), 1.0
        nrm = axis_vec / norm
        mine = ov == n_
        s_ = (xyz - c) @ nrm
        near = np.linalg.norm(xyz - c, axis=1) < max(15.0, 3.0 * rad_est)
        alive &= ~(mine & (((s_ > 0.0) & near & (gv >= length - 6.0)) | (gv > length + 3.0)))
        cut_rec = {
            "name": name,
            "centre_mm": c.tolist(),
            "normal": nrm.tolist(),
            "lumen_radius_mm": rad_est,
            "equivalent_radius_mm": float(np.sqrt(len(ring_of[gi]) * h**3 / step / np.pi)),
            "cut_distance_mm": float(length),
            "stopped_by": why,
        }
        if len(visits[gi]) > 1:
            cut_rec["selection_paths"] = visits[gi]
        spec = vein_tube_spec(gi)
        if spec is not None:
            cut_rec["tube_spec"] = spec
        cuts.append(cut_rec)
    if len({tuple(c["centre_mm"]) for c in cuts}) != len(cuts):
        raise ValueError(f"{name}: distinct cut groups have coincident centres, review topology")
    out = np.zeros(mask.shape, bool)
    out[tuple(vox_all[alive].T)] = True
    lab, _n = ndi.label(out, structure=np.ones((3, 3, 3)))
    seeds_l = np.unique(lab[source & out])
    out = np.isin(lab, seeds_l[seeds_l > 0])
    for c_ in cuts:
        c_["trunk_topology"] = topology
    return out, cuts


# --------------------------------------------------------------------------------------
# main synthesis
# --------------------------------------------------------------------------------------


def _fill_nearest_tissue(tissue, missing):
    """Fill only selected holes with the nearest tissue label on this grid."""
    if missing.any():
        nearest = ndi.distance_transform_edt(
            tissue == 0, return_distances=False, return_indices=True
        )
        tissue[missing] = tissue[tuple(nearest[:, missing])]


def synthesize(
    vol: LabelVolume, params: WallParams | None = None, *, edt_device="cpu"
) -> TissueModel:
    """Blood chambers + synthesised walls on the working grid of ``vol``."""
    p = params or WallParams()
    h = float(vol.spacing[0])
    if not np.allclose(vol.spacing, h):
        raise ValueError("working grid must be isotropic")
    shape = vol.data.shape
    warnings: list[str] = []
    report: dict = {}
    d = vol.data

    def m(c):
        return d == int(c)

    blood = np.zeros(shape, np.uint8)
    blood[m(Canon.LV)] = CH_LV
    blood[m(Canon.RV)] = CH_RV
    blood[m(Canon.LA) | m(Canon.LAA) | m(Canon.PV)] = CH_LA
    blood[m(Canon.RA) | m(Canon.SVC) | m(Canon.IVC)] = CH_RA
    blood[m(Canon.AORTA)] = CH_AO
    blood[m(Canon.PA)] = CH_PA
    myo = m(Canon.LV_MYO)
    # one-voxel-wide slits inside a pool (between appendage/vein and the atrium body, trabecular
    # gaps) are blood: they would otherwise be filled with wall and form membranes in the lumen
    struct = ndi.generate_binary_structure(3, 1)
    for ch in (CH_LV, CH_RV, CH_LA, CH_RA, CH_AO, CH_PA):
        closed = ndi.binary_closing(blood == ch, structure=struct, iterations=2)
        blood[closed & (blood == 0) & ~myo] = ch
    # lumen necks narrower than three voxels cannot be represented by the surface sampling
    for ch in (CH_LV, CH_RV, CH_LA, CH_RA, CH_AO, CH_PA):
        opened = ndi.binary_opening(blood == ch, structure=struct, iterations=1)
        blood[(blood == ch) & ~opened] = 0

    # 1. valve orifices from the contact of the blood labels (before any truncation)
    orifices: dict[str, Orifice] = {}
    for name in ORIFICES:
        o = fit_orifice(name, blood, h)
        if o is None:
            warnings.append(f"orifice {name}: no contact between the blood pools")
            continue
        orifices[name] = o

    # 2. truncation of aorta, pulmonary artery and veins
    cuts: list[dict] = []
    stub_sets: list = []
    seeds = {}
    for name, (chamber, other, length) in {
        "aorta": (CH_AO, CH_LV, p.cut_aorta),
        "pulmonary_artery": (CH_PA, CH_RV, p.cut_pulmonary),
    }.items():
        mask = blood == chamber
        near_other = ndi.binary_dilation(blood == other, iterations=3)
        src = mask & near_other
        if name == "aorta" and "aortic" in orifices:
            o = orifices["aortic"]
            idx = np.argwhere(mask)
            far = np.linalg.norm(idx * h - o.centre, axis=1) > 12.0
            src = mask.copy()
            src[tuple(idx[far].T)] = False
        trunc, cs = truncate_vessel(mask, src, length, h, p.min_vein_radius, name, warnings)
        blood[mask & ~trunc] = 0
        cuts += cs
        seeds[name] = int(trunc.sum())
    vein = m(Canon.PV)
    if vein.any():
        la_body = m(Canon.LA) | m(Canon.LAA)
        src = vein & ndi.binary_dilation(la_body, iterations=2)
        trunc, cs = truncate_veins(vein, src, h, p, "pulmonary_vein", warnings)
        blood[vein & ~trunc] = 0
        pv_stub = trunc.copy()
        warnings.append(
            f"pulmonary vein ostia: {len(cs)} cuts at "
            f"{[round(c_.get('cut_distance_mm', 0.0), 1) for c_ in cs]} mm "
            f"({[c_.get('stopped_by') for c_ in cs]})"
        )
        report["pulmonary_vein_cuts_found"] = [
            {
                "centre_mm": c_["centre_mm"],
                "equivalent_radius_mm": c_.get("equivalent_radius_mm"),
                "cut_distance_mm": c_.get("cut_distance_mm"),
                "stopped_by": c_.get("stopped_by"),
                "trunk_topology": c_.get("trunk_topology"),
                **({"selection_paths": c_["selection_paths"]} if "selection_paths" in c_ else {}),
            }
            for c_ in cs
        ]
        if len(cs) > 4:
            # the flow geometry has exactly four left atrial ports: keep the four widest
            # mouths, the others end blind 3 mm beyond the atrial blood (plain wall)
            order = np.argsort(
                [-c_.get("equivalent_radius_mm", c_["lumen_radius_mm"]) for c_ in cs]
            )
            kept = [cs[i] for i in order[:4]]
            dropped = [cs[i] for i in order[4:]]
            geo = geodesic_distance(vein, src, h)
            idx = np.argwhere(trunc & (geo >= 3.0))
            centres = np.array([c_["centre_mm"] for c_ in cs])
            nearest = np.argmin((((idx * h)[:, None, :] - centres[None]) ** 2).sum(-1), axis=1)
            dead = np.isin(nearest, [i for i in order[4:]])
            blood[tuple(idx[dead].T)] = 0
            # the blind bumps of the closed branches belong to the atrial body
            idx_all = np.argwhere(trunc)
            near_all = np.argmin((((idx_all * h)[:, None, :] - centres[None]) ** 2).sum(-1), axis=1)
            closed = np.isin(near_all, [i for i in order[4:]])
            pv_stub[tuple(idx_all[closed].T)] = False
            warnings.append(
                f"pulmonary veins: {len(cs)} mouths found, the {len(dropped)} narrowest "
                f"(radius {[round(c_['lumen_radius_mm'], 1) for c_ in dropped]} mm) were closed"
            )
            cs = kept
        cuts += cs
        stub_sets.append(("pulmonary_vein", pv_stub, [c_ for c_ in cs]))
    cava = m(Canon.SVC) | m(Canon.IVC)
    ra_body = m(Canon.RA)
    tube_area_override: dict = {}
    for cname, canon in (("superior_vena_cava", Canon.SVC), ("inferior_vena_cava", Canon.IVC)):
        one = m(canon)
        if not one.any():
            continue
        src = one & ndi.binary_dilation(ra_body, iterations=2)
        length = p.cut_cava
        if cname == "inferior_vena_cava" and p.cut_ivc > 0:
            length = min(length, p.cut_ivc)
        if p.stub_tube_mm > 0:
            # a vessel that runs out of the scan before ``cut_cava``: cut it by an explicit plane at
            # the longest geodesic length whose section (lumen plus wall) stays inside the border
            # margin, instead of the border plane of the scan
            g_one = geodesic_distance(one, src, h)
            inner = np.zeros(shape, bool)
            mb = max(2, round((p.border_margin_mm + p.cava_wall + 1.0) / h))
            inner[mb : shape[0] - mb, mb : shape[1] - mb, mb : shape[2] - mb] = True
            reach = g_one[one & inner & np.isfinite(g_one)]
            if len(reach) and reach.max() - 1.0 < length:
                length = max(float(reach.max()) - 1.0, 0.0)
                report.setdefault("cava_explicit_cut", {})[cname] = round(length, 1)
        if p.stub_tube_mm > 0 and cname == "inferior_vena_cava":
            # the inferior cava is cut where its lumen is still tube-like: the area per
            # geodesic millimetre stays within +-25 % of its value 5 mm nearer over the 10 mm
            # before the cut (the label tapers where it runs towards the border of the scan)
            g_one = geodesic_distance(one, src, h)
            prof = {
                k: float(((g_one > k - 0.5) & (g_one <= k + 0.5) & one).sum() * h**3)
                for k in range(0, int(min(length, np.nanmax(g_one[np.isfinite(g_one)])) + 1))
            }
            for k in range(int(length), int(p.stub_tube_mm) + 4, -1):
                ref = prof.get(k - 5)
                window = [prof.get(j) for j in range(k - 10, k + 1)]
                if ref and all(a and abs(a / ref - 1.0) <= 0.25 for a in window):
                    if k < length:
                        report.setdefault("cava_explicit_cut", {})[cname] = float(k)
                    length = float(k)
                    break
        if p.stub_tube_mm > 0:
            # the cut also lies where the vessel is straight over the tube and some run before it
            # (a bend at the end leaves a stub whose plane cannot be perpendicular to the vessel
            # on both sides of the tube)
            g_s = geodesic_distance(one, src, h)
            trace: dict = {}
            k_s = straight_cut_length(one, g_s, h, length, p.stub_tube_mm + 6.0, trace=trace)
            report.setdefault("cava_straightness_mm", {})[cname] = trace
            if k_s is not None and k_s < length:
                report.setdefault("cava_straight_cut", {})[cname] = [float(length), float(k_s)]
                length = float(k_s)
        if p.stub_tube_mm > 0:
            ref_area = proximal_calibre_area(one, src, h, length, p.stub_tube_mm)
            if ref_area is not None:
                tube_area_override[cname] = ref_area
                report.setdefault("cava_calibre_from_proximal_label", {})[cname] = {
                    "area_mm2": round(ref_area[0], 1),
                    "end_area_mm2": round(ref_area[1], 1),
                    "cut_mm": round(float(length), 1),
                }
        trunc, cs = truncate_vessel(one, src, length, h, p.min_vein_radius, cname, warnings)
        blood[one & ~trunc] = 0
        cuts += cs
        stub_sets.append((cname, trunc.copy(), list(cs)))
    if p.stub_tube_mm > 0:
        from . import stub_tubes

        report["analytic_stub_tubes"] = stub_tubes.apply(
            blood,
            cuts,
            h,
            length_mm=p.stub_tube_mm,
            names=stub_tubes.TUBE_NAMES if p.pv_tube else stub_tubes.LONG_STUB_NAMES,
            area_override_mm2={k: v[0] for k, v in tube_area_override.items()},
        )
    # vessels that run into the border of the scan are cut by a plane ``border_margin_mm``
    # inside it (like the length cuts): the lumen then ends in a planar open end, not at the
    # array edge where no wall can be built
    border_cleared = np.zeros(shape, bool)
    mv = max(2, round(p.border_margin_mm / h))
    vessel_blood = (blood == CH_AO) | (blood == CH_PA) | vein | cava
    for axis in range(3):
        for side in (0, 1):
            slab = [slice(None)] * 3
            slab[axis] = slice(0, mv) if side == 0 else slice(shape[axis] - mv, None)
            slab = tuple(slab)
            in_slab = np.zeros(shape, bool)
            in_slab[slab] = vessel_blood[slab] & (blood[slab] > 0)
            if not in_slab.any():
                continue
            layer = np.zeros(shape, bool)
            sel = [slice(None)] * 3
            sel[axis] = (
                slice(mv, mv + 3) if side == 0 else slice(shape[axis] - mv - 3, shape[axis] - mv)
            )
            layer[tuple(sel)] = vessel_blood[tuple(sel)] & (blood[tuple(sel)] > 0)
            lab, n_layer = ndi.label(layer, structure=np.ones((3, 3, 3)))
            outward = np.zeros(3)
            outward[axis] = -1.0 if side == 0 else 1.0
            tag = f"border_{'xyz'[axis]}{'-' if side == 0 else '+'}"
            made = []
            for k in range(1, n_layer + 1):
                comp = np.argwhere(lab == k) * h
                if len(comp) < 20:
                    continue
                centre = comp.mean(0)
                rad = float(np.percentile(np.linalg.norm(comp - centre, axis=1), 95))
                made.append((centre, rad))
                cuts.append(
                    {
                        "name": tag,
                        "centre_mm": centre.tolist(),
                        "normal": outward.tolist(),
                        "lumen_radius_mm": rad,
                    }
                )
            warnings.append(
                f"vessel blood reaches the scan border ({tag}): cut {p.border_margin_mm:.0f} mm "
                "inside it"
            )
            blood[in_slab] = 0
            zone = np.zeros(shape, bool)
            a1, a2 = [i for i in range(3) if i != axis]
            c1 = np.arange(shape[a1]) * h
            c2 = np.arange(shape[a2]) * h
            for centre, rad in made:
                plane = (
                    np.hypot(c1[:, None] - centre[a1], c2[None, :] - centre[a2]) < 1.25 * rad + 8.0
                )
                zone |= np.broadcast_to(np.expand_dims(plane, axis), shape)
            region = np.zeros(shape, bool)
            region[slab] = True
            border_cleared |= region & zone
    # cuts leave stray pieces of the cut vessels; keep each chamber's dominant component
    for ch in CHAMBER_NAMES:
        lab, n = ndi.label(blood == ch)
        if n > 1:
            sizes = np.bincount(lab.ravel())[1:]
            drop = np.isin(lab, np.flatnonzero(sizes < sizes.max()) + 1)
            blood[drop] = 0

    # stubs of dropped branches and the cut planes leave strands thinner than three voxels
    for ch in (CH_LA, CH_RA, CH_AO, CH_PA):
        mask = blood == ch
        opened = ndi.binary_opening(mask, structure=struct, iterations=1)
        # the bridged vein necks and cut stubs leave two-voxel spikes: a light smoothing of the
        # pool removes them (the surface sampling is 2.9 voxels)
        smooth = ndi.gaussian_filter(opened.astype(np.float32), sigma=1.2) > 0.5
        blood[mask & ~smooth] = 0
        blood[smooth & (blood == 0) & ~myo & ~(mask)] = 0  # smoothing never grows a pool
    for ch in CHAMBER_NAMES:
        lab, n = ndi.label(blood == ch)
        if n > 1:
            sizes = np.bincount(lab.ravel())[1:]
            drop = np.isin(lab, np.flatnonzero(sizes < sizes.max()) + 1)
            blood[drop] = 0

    # 3. open channels and rings
    channels, rings, sides = {}, {}, {}
    open_channel = np.zeros(shape, bool)
    for name, o in orifices.items():
        ch, rg, sd = orifice_masks(o, h, shape, p.orifice_margin, p.ring_radial, p.ring_axial)
        channels[name], rings[name], sides[name] = ch, rg, sd
        open_channel |= ch
    for name, o in orifices.items():
        ch, sd = channels[name], sides[name]
        # in the channel: blood of the upstream/downstream chamber by side of the plane,
        # keeping foreign blood out (another orifice's channel is handled by its own loop)
        blood[ch & (sd < 0)] = o.upstream
        blood[ch & (sd >= 0)] = o.downstream

    # 4. separation of blood pools that touch outside the channels
    chambers = list(CHAMBER_NAMES)
    blood_before = {c: int((blood == c).sum()) for c in chambers}
    # Separation reads the nearest *other* distance only on the current
    # chamber. Accumulate it once for every voxel before carving any blood.
    others = np.full(shape, np.inf, np.float32)
    for c in chambers:
        mine = blood == c
        np.minimum(others, _edt(mine, h, edt_device), out=others, where=~mine)
    reach = int(np.ceil(p.chamber_separation / h))
    retreat = {}
    for c in chambers:
        mine = blood == c
        near = mine & (others < p.chamber_separation)
        if not near.any():
            continue
        # local gap g to the other pools: the smallest distance among nearby voxels of this
        # pool; each side retreats (sep - g) / 2 so that the remaining gap equals sep
        lo = np.maximum(np.argwhere(near).min(0) - reach, 0)
        hi = np.minimum(np.argwhere(near).max(0) + reach + 1, shape)
        box = tuple(slice(int(x), int(y)) for x, y in zip(lo, hi, strict=True))
        gap = ndi.minimum_filter(
            np.where(mine[box], others[box], np.inf).astype(np.float32), size=2 * reach + 1
        )
        threshold = 0.5 * (p.chamber_separation + gap)
        cut = np.zeros(shape, bool)
        cut[box] = mine[box] & (others[box] < threshold) & ~open_channel[box]
        retreat[c] = cut
    for cut in retreat.values():
        blood[cut] = 0

    # 5. rings carve the blood they overlap
    ring_all = np.zeros(shape, np.uint8)
    for name, o in orifices.items():
        ring_all[rings[name] & ~open_channel] = o.ring_label
    blood[ring_all > 0] = 0
    report["blood_carved_ml"] = {
        CHAMBER_NAMES[c]: float((blood_before[c] - (blood == c).sum()) * h**3 * 1e-3)
        for c in chambers
    }

    # 6. wall shells: the pool whose offset reaches deepest owns the voxel. Pulmonary veins
    # are their own source (thickness pv_wall); the others carry their chamber thickness.
    pv_mask = vein & (blood == CH_LA)
    cv_mask = cava & (blood == CH_RA)
    sources = {
        "LV": ((blood == CH_LV), p.lv_min_wall, LAB_LV),
        "RV": ((blood == CH_RV), p.rv_wall, LAB_RV),
        "LA": ((blood == CH_LA) & ~pv_mask, p.atrial_wall, LAB_LA),
        "PV": (pv_mask, p.pv_wall, LAB_LA),
        "RA": ((blood == CH_RA) & ~cv_mask, p.atrial_wall, LAB_RA),
        "CV": (cv_mask, p.cava_wall, LAB_RA),
        "AO": ((blood == CH_AO), p.vessel_wall, LAB_ROOT),
        "PA": ((blood == CH_PA), p.vessel_wall, LAB_ROOT),
    }
    best = np.full(shape, np.inf, np.float32)
    tissue = np.zeros(shape, np.uint8)
    owner = np.zeros(shape, np.int8)  # index into ``sources`` (1-based) of the winning shell
    names = list(sources)
    extra = np.zeros(shape, np.float32)
    if p.stub_wall_extra_mm > 0:
        # a little more wall towards the open end of each long stub: the surface smoothing and
        # the rim projection thin it there by about as much
        for c_ in cuts:
            if c_["name"] not in (
                "aorta",
                "pulmonary_artery",
                "superior_vena_cava",
                "inferior_vena_cava",
            ) and not (c_["name"] == "pulmonary_vein" and p.pv_tube):
                continue
            box_lo = np.maximum(
                np.floor(
                    (np.asarray(c_["centre_mm"]) - 1.3 * c_["lumen_radius_mm"] - 26) / h
                ).astype(int),
                0,
            )
            box_hi = np.minimum(
                np.ceil(
                    (np.asarray(c_["centre_mm"]) + 1.3 * c_["lumen_radius_mm"] + 26) / h
                ).astype(int)
                + 1,
                shape,
            )
            ax_ = [np.arange(a, b) for a, b in zip(box_lo, box_hi, strict=True)]
            gi_ = np.stack(np.meshgrid(*ax_, indexing="ij"), -1) * h - np.asarray(c_["centre_mm"])
            nn_ = np.asarray(c_["normal"], float)
            nn_ = nn_ / np.linalg.norm(nn_)
            pl_ = gi_ @ nn_
            lat_ = np.linalg.norm(gi_ - pl_[..., None] * nn_, axis=-1)
            ramp = np.clip((pl_ + 16.0) / 4.0, 0.0, 1.0) * (
                lat_ <= 1.3 * c_["lumen_radius_mm"] + 6.0
            )
            sl_ = tuple(slice(a, b) for a, b in zip(box_lo, box_hi, strict=True))
            extra[sl_] = np.maximum(extra[sl_], (p.stub_wall_extra_mm * ramp).astype(np.float32))
    for n_, (src, t, label) in enumerate(sources.values(), start=1):
        if not src.any():
            continue
        dist_k = _edt(src, h, edt_device)
        t_eff = t + (extra if n_ in (4, 6, 7, 8) else 0.0)  # PV, CV, AO, PA shells
        score = dist_k - t_eff
        take = (dist_k <= t_eff) & (score < best) & (blood == 0)
        tissue[take] = label
        owner[take] = n_
        best[take] = score[take]
    # CT myocardium keeps priority over shells (not over blood or rings)
    keep_myo = myo & (blood == 0)
    tissue[keep_myo] = LAB_LV
    owner[keep_myo] = 0
    tissue[ring_all > 0] = ring_all[ring_all > 0]
    owner[ring_all > 0] = 0
    tissue[blood > 0] = 0

    # 7. the shell of a truncated vessel overshoots its planar cut: clear that shell (and only
    # that shell) beyond the cut, so neighboring walls (e.g. the RA beside the aorta) stay
    cut_removed = np.zeros(shape, bool)
    for cut_names, source in (
        (("aorta",), "AO"),
        (("pulmonary_artery",), "PA"),
        (("pulmonary_vein",), "PV"),
        (("superior_vena_cava", "inferior_vena_cava"), "CV"),
    ):
        mine = [c_ for c_ in cuts if c_["name"] in cut_names]
        if not mine:
            continue
        idx = np.argwhere((owner == names.index(source) + 1) & (tissue > 0))
        if len(idx) == 0:
            continue
        pos = idx * h
        # beyond the plane of the nearest cut and within reach of its lumen: the shell of the
        # atrial body next to a vein mouth is never taken for the overshoot of a cut
        centres = np.array([c_["centre_mm"] for c_ in mine])
        normals = np.array([c_["normal"] for c_ in mine])
        reach = np.array([1.25 * c_["lumen_radius_mm"] + 8.0 for c_ in mine])
        nearest = np.argmin(((pos[:, None, :] - centres[None]) ** 2).sum(-1), axis=1)
        rel = pos - centres[nearest]
        s_ = (rel * normals[nearest]).sum(1)
        lateral = np.linalg.norm(rel - s_[:, None] * normals[nearest], axis=1)
        over = p.cut_overshoot_mm if (source in ("PV", "CV") or p.stub_tube_mm > 0) else 0.0
        remove = (s_ > over) & (lateral < reach[nearest])
        cut_removed[tuple(idx[remove].T)] = True
    vessel_owner = np.isin(owner, [names.index(k) + 1 for k in ("AO", "PA", "PV", "CV")])
    tissue[cut_removed | (border_cleared & vessel_owner)] = 0

    # 7b. minimum wall: every blood voxel keeps at least ``min_wall`` of tissue around it, except
    # beyond the planar cuts (where the vessel is open). Shell remnants, thin separation gaps
    # and the cut removal can leave one-voxel walls that the surface sampling cannot represent.
    cut_zone = np.zeros(shape, bool)
    d_blood, nearest_b = ndi.distance_transform_edt(blood == 0, sampling=h, return_indices=True)
    if cuts:
        # The two uses of cut_zone below are restricted to this distance
        # band. Keep the original void test, including for the pinhole pass.
        within = d_blood <= max(p.min_wall, p.pinhole_mm)
        grid_idx = np.argwhere(within & (blood == 0) & (tissue == 0))
        pos = grid_idx * h
        # a cut exempts the wall only of the vessel it opens: the blood of its stub (veins, cavae)
        # or of the artery; the atrial body next to a stub mouth keeps its wall in the zone
        stub_blood = {}
        for kind, mask_, _cs in stub_sets:
            stub_blood[kind] = stub_blood.get(kind, np.zeros(shape, bool)) | mask_
        stub_blood["aorta"] = blood == CH_AO
        stub_blood["pulmonary_artery"] = blood == CH_PA
        near_stub = {
            k: (v & (blood > 0))[
                tuple(nearest_b[:, grid_idx[:, 0], grid_idx[:, 1], grid_idx[:, 2]])
            ]
            for k, v in stub_blood.items()
        }
        # ... and never where a chamber body (or anything that is no opened vessel) is within the
        # minimum wall: the zone of a vein mouth reaches the neighboring atrium
        opened_blood = (blood == CH_AO) | (blood == CH_PA)
        for mask_ in stub_blood.values():
            opened_blood |= mask_ & (blood > 0)
        d_body = edt_cuda.distance_transform_edt(
            ~((blood > 0) & ~opened_blood), h, device=edt_device
        )
        guarded = d_body[tuple(grid_idx.T)] <= p.min_wall
        for c_ in cuts:
            rel = pos - np.asarray(c_["centre_mm"])
            nrm = np.asarray(c_["normal"])
            s_ = rel @ nrm
            lateral = np.linalg.norm(rel - s_[:, None] * nrm, axis=1)
            hit = (s_ > -2.0) & (lateral < c_["lumen_radius_mm"] + 3.5)
            if c_["name"] in near_stub:
                hit &= near_stub[c_["name"]] & ~guarded
            cut_zone[tuple(grid_idx[hit].T)] = True
    need = (blood == 0) & (tissue == 0) & (d_blood <= p.min_wall) & ~cut_zone
    border = np.zeros(shape, bool)
    border[0], border[-1] = True, True
    border[:, 0], border[:, -1] = True, True
    border[:, :, 0], border[:, :, -1] = True, True
    need &= ~border & ~border_cleared
    report["min_wall_filled_voxels"] = int(need.sum())
    _fill_nearest_tissue(tissue, need)

    # 8. closing + dominant component
    if p.closing_mm > 0:
        it = max(1, round(p.closing_mm / h))
        closed = ndi.binary_closing(
            tissue > 0, structure=ndi.generate_binary_structure(3, 1), iterations=it
        )
        closed &= blood == 0
        # newly added voxels take the label of the nearest tissue voxel
        new = closed & (tissue == 0)
        _fill_nearest_tissue(tissue, new)
    # knife edges and slivers thinner than three voxels (shell remnants at the planar cuts)
    opened = ndi.binary_opening(
        tissue > 0, structure=ndi.generate_binary_structure(3, 1), iterations=1
    )
    report["opening_removed_ml"] = float(((tissue > 0) & ~opened).sum() * h**3 * 1e-3)
    tissue[~opened] = 0
    # enclosed crevices without blood (unresolved gaps between walls) become tissue
    void_lab, n_void = ndi.label(np.pad(tissue == 0, 1, constant_values=True))
    outer_id = void_lab[0, 0, 0]
    void_lab = void_lab[1:-1, 1:-1, 1:-1]
    sizes_v = np.bincount(void_lab.ravel(), minlength=n_void + 1)
    with_blood = np.unique(void_lab[blood > 0])
    pockets = [
        k for k in range(1, n_void + 1) if k not in with_blood and k != outer_id and sizes_v[k] > 0
    ]
    if pockets:
        fill = np.isin(void_lab, pockets)
        _fill_nearest_tissue(tissue, fill)
        report["filled_crevice_voxels"] = int(fill.sum())
    # pinholes: the opening above can leave a blood voxel next to the outside; the wall closes
    # them again (not at the open ends of the cut vessels and the scan border)
    pin = (blood == 0) & (tissue == 0) & (d_blood <= p.pinhole_mm) & ~cut_zone
    pin &= ~border & ~border_cleared
    report["pinhole_voxels_filled"] = int(pin.sum())
    _fill_nearest_tissue(tissue, pin)
    lab, n = ndi.label(tissue > 0)
    if n > 1:
        sizes = np.bincount(lab.ravel())[1:]
        drop = lab > 0
        drop &= ~(lab == (sizes.argmax() + 1))
        report["tissue_fragments_dropped_ml"] = float(drop.sum() * h**3 * 1e-3)
        tissue[drop] = 0

    report["orifices"] = {k: o.summary() for k, o in orifices.items()}
    report["cuts"] = cuts
    report["tissue_ml_by_label"] = {
        int(v): float((tissue == v).sum() * h**3 * 1e-3) for v in np.unique(tissue) if v
    }
    report["blood_ml_by_chamber"] = {
        CHAMBER_NAMES[c]: float((blood == c).sum() * h**3 * 1e-3) for c in chambers
    }
    stub_zone, stubs = _stub_zone(stub_sets, blood, h, p)
    report["stubs"] = stubs
    return TissueModel(
        blood,
        tissue,
        vol.spacing.copy(),
        vol.origin.copy(),
        orifices,
        cuts,
        report,
        warnings,
        stub_zone,
        stubs,
    )
