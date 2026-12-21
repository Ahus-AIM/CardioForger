"""Rule-based fiber, sheet and normal frames for a labeled four-chamber tetrahedral mesh.

Input is geometry only: nodes, linear tetrahedra, per-cell labels and the triangle ids of
the mesh contract (cell labels 30/31 ventricular myocardium, 32/33 right/left atrial
myocardium, 34-37 valve rings, 40 root wall, 42 curtain, 60/61 pad; triangle ids 130/131/132/133
closed cavity surfaces RV/LV/RA/LA, 160 epicardium). The output is one orthonormal,
right-handed frame per element with columns (fiber, sheet, normal) plus the intermediate
scalar fields per node.

Ventricles (Laplace-Dirichlet rule-based method)
    Bayer et al. 2012 (LDRB) structure: P1 Laplace solves give transmural and apico-basal
    coordinates; the long axis is the gradient of the apico-basal field, the transmural axis
    the gradient of the transmural field, the circumferential axis their cross product; the
    fiber is the circumferential axis rotated about the transmural axis by the helix angle and
    the sheet frame is then rotated about the fiber by the sheet angle, both linear in depth.
    Departures from Bayer, chosen for a mesh whose outflow tracts and valve planes are cut
    by rings (in the spirit of Doste et al. 2019, whose full method is not implemented):
    * the base Dirichlet set is every ventricular node touching a ring, atrium, vein stub or
      arterial root (inflow and outflow tracts of both ventricles feed the long axis);
    * depth is taken from two coordinates instead of one epicardial one: LV-type depth (LV
      endocardium 0, epicardium and RV endocardium 1) in the LV wall and septum, RV-type depth
      (RV endocardium 0, epicardium and LV endocardium 1) in the RV free wall. The septum is
      then one wall from the LV (+60 degrees) to the RV septal endocardium (-60 degrees),
      which meets the RV frame there by mirror symmetry of the transmural axis;
    * the two frame fields are blended by quaternion interpolation (bislerp) with a smooth
      weight of the "LV-ness" field (LV endocardium 1, RV endocardium 0, epicardium no flux).
    The LV/RV assignment comes from the cavity-surface ids only, never from labels 30/31.
    A single ventricle (only one cavity surface) is supported.

Atria (provisional, see ``atrial_frames``; venous mouths = nodes of the vein cap surfaces
181-186 on the atrium, else vein-stub labels, else the explicit, reported 5 % farthest-node
fallback)
    One transmural Laplace field (cavity surface 0, epicardium 1) and one annulus-to-vein
    field (valve annulus 0, venous mouths 1) per atrium; the fiber is the in-plane direction
    that turns from longitudinal (annulus to vein) at the endocardium to circumferential
    around the annulus and veins at the epicardium. It represents no pectinate muscles,
    crista terminalis, Bachmann bundle, septum primum/fossa ovalis or appendage structure.

Fibrous rings, root wall, curtain, pad and vein stubs are isotropic in the model; they get a
well-defined frame (circumferential/axial/radial for rings and the root wall, the global
axes elsewhere).

Sheet convention: with ``FibreParameters.radial_sheet`` (default) the second column, the sheet
direction, is transmural where the sheet angle is zero and the third column, the sheet
normal, tangential: the convention of the upstream mesh, where the second column lies within
15-25 degrees of the transmural axis. Bayer's literal vectors (tangential s, transmural n) are
available with ``radial_sheet=False``. The sheet angle is applied about the fiber as in LDRB;
the default is 0 at every depth (the sheet is the transmural axis); the literature -65
endocardium, +25 epicardium are ``LITERATURE_SHEET_ANGLES``.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla
from scipy.sparse.csgraph import connected_components
from scipy.spatial.transform import Rotation

from .tetmesh import face_keys

# element region codes returned in ``FibreResult.region``
REGION_OTHER = 0
REGION_LV = 1
REGION_SEPTUM = 2
REGION_RV = 3
REGION_RA = 4
REGION_LA = 5
REGION_RING = 6
REGION_ROOT = 7
REGION_NAMES = {
    REGION_OTHER: "other",
    REGION_LV: "lv_free_wall",
    REGION_SEPTUM: "septum",
    REGION_RV: "rv_free_wall",
    REGION_RA: "right_atrium",
    REGION_LA: "left_atrium",
    REGION_RING: "ring",
    REGION_ROOT: "root_wall",
}


# Bayer et al. 2012 sheet angles (degrees), an explicit option:
# ``FibreParameters(**LITERATURE_SHEET_ANGLES)``
LITERATURE_SHEET_ANGLES = {
    "beta_endo_lv": -65.0,
    "beta_epi_lv": 25.0,
    "beta_endo_rv": -65.0,
    "beta_epi_rv": 25.0,
}


@dataclass(frozen=True)
class FibreParameters:
    """Labels, surface ids and angles of the rule-based frames (degrees)."""

    # mesh contract
    ventricular_labels: tuple[int, ...] = (30, 31)
    right_atrium_label: int = 32
    left_atrium_label: int = 33
    ring_labels: tuple[int, ...] = (34, 35, 36, 37)
    right_annulus_label: int = 36  # tricuspid ring, the RA inlet annulus
    left_annulus_label: int = 37  # mitral ring, the LA inlet annulus
    root_label: int = 40
    vein_labels: tuple[int, ...] = (38, 39)  # older blood-passage stubs at the venous mouths
    # cell-less caps of the open vein mouths; their nodes are the venous mouths of the atrium
    # whose cells they touch (181, 182 right atrium; 183-186 left atrium in the contract)
    vein_cap_surfaces: tuple[int, ...] = (181, 182, 183, 184, 185, 186)
    base_neighbour_labels: tuple[int, ...] = (32, 33, 34, 35, 36, 37, 38, 39, 40, 42)
    rv_cavity_surface: int = 130
    lv_cavity_surface: int = 131
    ra_cavity_surface: int = 132
    la_cavity_surface: int = 133
    epicardium_surface: int = 160
    # ventricular helix (alpha) and sheet (beta) angles, endocardium to epicardium; LV and RV may
    # be set separately. Helix: Bayer et al. 2012 (+60 to -60). Sheet: 0 at every depth, i.e. the
    # sheet direction is the transmural axis, the convention the material parameters were
    # calibrated on; the literature values (-65 to +25) are ``LITERATURE_SHEET_ANGLES``.
    alpha_endo_lv: float = 60.0
    alpha_epi_lv: float = -60.0
    beta_endo_lv: float = 0.0
    beta_epi_lv: float = 0.0
    alpha_endo_rv: float = 60.0
    alpha_epi_rv: float = -60.0
    beta_endo_rv: float = 0.0
    beta_epi_rv: float = 0.0
    # apex region: ventricular nodes within this fraction of the base-apex length of the apex node
    apex_radius_fraction: float = 0.05
    # LV-ness window of the septal bislerp: weight 0 below ``lo``, 1 above ``hi``
    septum_blend_lo: float = 0.3
    septum_blend_hi: float = 0.7
    # LV-ness limits that label a ventricular element septum for ``region`` (free walls outside)
    septum_region_lo: float = 0.2
    septum_region_hi: float = 0.8
    # True: columns (fiber, sheet, normal) with sheet transmural / normal tangential at beta = 0
    # (the upstream mesh's convention); False: Bayer's literal s (tangential), n (transmural)
    radial_sheet: bool = True
    # smoothing passes (element -> node -> element averaging) applied to the long-axis gradient
    long_axis_smoothing_passes: int = 2
    transmural_smoothing_passes: int = 0
    # atrial in-plane angle from the annulus-to-vein direction (0) toward the circumferential
    # direction (90), endocardium to epicardium; sheet angle about the fiber. Provisional.
    atrial_theta_endo: float = 0.0
    atrial_theta_epi: float = 90.0
    atrial_sheet: float = 0.0
    # fallback for atria without vein-stub neighbors: farthest fraction of nodes from the annulus
    atrial_fallback_fraction: float = 0.05


@dataclass
class FibreResult:
    """Per-element frames and per-node intermediate fields.

    ``basis`` is (M, 3, 3) with columns fiber, sheet, normal. Node fields are NaN outside the
    domain in which they are defined (the ventricular cells or the atrium's cells).
    """

    basis: np.ndarray
    region: np.ndarray
    fields: dict[str, np.ndarray] = field(default_factory=dict)
    element_fields: dict[str, np.ndarray] = field(default_factory=dict)
    diagnostics: dict = field(default_factory=dict)


# ----------------------------------------------------------------------------- geometry


def _tet_geometry(nodes: np.ndarray, cells: np.ndarray):
    """Barycentric gradients (M, 4, 3) and volumes (M,) of linear tetrahedra."""
    edges = (nodes[cells[:, 1:]] - nodes[cells[:, :1]]).transpose(0, 2, 1)
    det = np.linalg.det(edges)
    if np.any(np.abs(det) < 1e-300):
        raise ValueError("degenerate tetrahedron in mesh")
    inverse = np.linalg.inv(edges)
    gradient = np.concatenate((-inverse.sum(1)[:, None], inverse), axis=1)
    return gradient, np.abs(det) / 6.0


def _element_gradient(gradient: np.ndarray, cells: np.ndarray, values: np.ndarray) -> np.ndarray:
    """Gradient (M, 3) of a nodal P1 field on every element of ``cells``."""
    return np.einsum("mav,ma->mv", gradient, values[cells])


def _repaired_gradient(gradient, cells, volume, n_nodes, values):
    """Element gradients; elements whose nodes all sit at one Dirichlet value (zero gradient)
    take the volume-weighted nodal average of their neighbors, repeated until filled."""
    g = _element_gradient(gradient, cells, values)
    norm = np.linalg.norm(g, axis=1)
    weak = norm < 1e-3 * np.median(norm[norm > 0])
    original_weak = weak.copy()
    for _ in range(20):
        if not weak.any():
            break
        total = np.zeros((n_nodes, 3))
        mass = np.zeros(n_nodes)
        for a in range(4):
            np.add.at(total, cells[~weak, a], g[~weak] * volume[~weak, None])
            np.add.at(mass, cells[~weak, a], volume[~weak])
        nodal = total / np.maximum(mass, 1e-300)[:, None]
        filled = (mass[cells[weak]] > 0).any(axis=1)
        weights = (mass[cells[weak]] > 0).astype(float)
        value = (nodal[cells[weak]] * weights[..., None]).sum(1) / np.maximum(weights.sum(1), 1.0)[
            :, None
        ]
        idx = np.flatnonzero(weak)
        g[idx[filled]] = value[filled]
        weak[idx[filled]] = False
    return g, original_weak


def _recovered(vectors, cells, volume, n_nodes, passes):
    """Smooth element vectors by repeated volume-weighted averaging through the nodes."""
    for _ in range(passes):
        total = np.zeros((n_nodes, 3))
        mass = np.zeros(n_nodes)
        for a in range(4):
            np.add.at(total, cells[:, a], vectors * volume[:, None])
            np.add.at(mass, cells[:, a], volume)
        nodal = total / np.maximum(mass, 1e-300)[:, None]
        vectors = nodal[cells].mean(axis=1)
    return vectors


def _unit(vectors: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    norm = np.linalg.norm(vectors, axis=-1)
    safe = np.where(norm > 0, norm, 1.0)
    return vectors / safe[..., None], norm


def _perpendicular(vectors: np.ndarray) -> np.ndarray:
    """A deterministic unit vector perpendicular to each (unit) row."""
    axis = np.zeros_like(vectors)
    axis[np.arange(len(vectors)), np.argmin(np.abs(vectors), axis=1)] = 1.0
    return _unit(np.cross(vectors, axis))[0]


def _triangle_cells(cells: np.ndarray, triangles: np.ndarray, n_nodes: int) -> np.ndarray:
    """The (up to two) cells holding each triangle as a face, (T, 2), -1 where absent."""
    local = ((0, 1, 2), (0, 1, 3), (0, 2, 3), (1, 2, 3))
    keys = np.concatenate([face_keys(cells[:, list(f)], n_nodes) for f in local])
    owner = np.tile(np.arange(len(cells)), 4)
    order = np.argsort(keys, kind="stable")
    keys, owner = keys[order], owner[order]
    wanted = face_keys(triangles, n_nodes)
    first = np.searchsorted(keys, wanted, side="left")
    last = np.searchsorted(keys, wanted, side="right")
    out = np.full((len(triangles), 2), -1, dtype=np.int64)
    for slot in range(2):
        ok = (first + slot) < last
        out[ok, slot] = owner[first[ok] + slot]
    return out


# ----------------------------------------------------------------------------- Laplace


class _Laplace:
    """P1 Laplace operator on a cell subset; the free block is factorized once per Dirichlet set."""

    def __init__(self, n_nodes, cells, gradient, volume, dirichlet_nodes):
        self.n_nodes = n_nodes
        domain = np.unique(cells)
        local = np.full(n_nodes, -1, dtype=np.int64)
        local[domain] = np.arange(len(domain))
        lc = local[cells]
        stiffness = volume[:, None, None] * np.einsum("mav,mbv->mab", gradient, gradient)
        rows = np.repeat(lc, 4, axis=1).ravel()
        cols = np.tile(lc, (1, 4)).ravel()
        matrix = sp.coo_matrix((stiffness.ravel(), (rows, cols)), shape=(len(domain),) * 2).tocsr()
        dirichlet = np.unique(np.asarray(dirichlet_nodes, dtype=np.int64))
        if len(dirichlet) == 0 or np.any(local[dirichlet] < 0):
            raise ValueError("Dirichlet nodes must be non-empty and inside the domain")
        is_dirichlet = np.zeros(len(domain), dtype=bool)
        is_dirichlet[local[dirichlet]] = True
        self.domain, self.local, self.is_dirichlet = domain, local, is_dirichlet
        self.dirichlet_local = local[dirichlet]
        self.dirichlet = dirichlet
        free = np.flatnonzero(~is_dirichlet)
        self.free = free
        self.k_ff = matrix[free][:, free].tocsc()
        self.k_fd = matrix[free][:, self.dirichlet_local].tocsr()
        # every free component must see a Dirichlet node, or the system is singular
        count, labels = connected_components(self.k_ff, directed=False)
        touched = np.zeros(count, dtype=bool)
        touched[labels[np.asarray(abs(self.k_fd).sum(1)).ravel() > 0]] = True
        if not touched.all():
            raise ValueError(
                f"{int((~touched).sum())} free component(s) without a Dirichlet node in the domain"
            )
        self.lu = spla.splu(self.k_ff)

    def solve(self, node_values: dict[int, float] | np.ndarray) -> np.ndarray:
        """Nodal solution (n_nodes,), NaN outside the domain; Dirichlet values per node."""
        values = np.asarray(node_values, dtype=np.float64)
        result = np.full(self.n_nodes, np.nan)
        u = np.zeros(len(self.domain))
        u[self.dirichlet_local] = values
        rhs = -(self.k_fd @ u[self.dirichlet_local])
        u[self.free] = self.lu.solve(rhs)
        result[self.domain] = u
        return result


# ----------------------------------------------------------------------------- frames


def _axes(e_long: np.ndarray, e_trans: np.ndarray, default_long: np.ndarray):
    """Orthonormal (e_c, e_l, e_t): e_t exact, e_l projected into the plane perpendicular to it.

    Elements without a usable gradient fall back to ``default_long`` (long axis) or to a
    deterministic perpendicular (transmural axis); the count of such elements is returned.
    """
    e_l, n_l = _unit(e_long)
    no_long = n_l == 0
    e_l[no_long] = default_long
    e_t, n_t = _unit(e_trans)
    no_trans = n_t == 0
    e_t[no_trans] = _perpendicular(e_l[no_trans])
    e_l = e_l - (e_l * e_t).sum(1, keepdims=True) * e_t
    e_l, n_perp = _unit(e_l)
    parallel = n_perp < 1e-8
    if parallel.any():
        e_l[parallel] = _perpendicular(e_t[parallel])
    e_c = np.cross(e_l, e_t)
    return e_c, e_l, e_t, int((no_long | no_trans | parallel).sum())


def _compose(e_c, e_l, e_t, alpha, beta, radial_sheet=True) -> np.ndarray:
    """Bayer frame: fiber = cos(a) e_c + sin(a) e_l; sheet and normal rotated about it by beta.

    Bayer's vectors are s (tangential at beta = 0) and n (transmural at beta = 0). With
    ``radial_sheet`` the columns are (fiber, n, -s): the sheet direction is transmural at beta = 0
    and the sheet normal tangential, the convention of the upstream mesh (its second column lies
    within about 15-25 degrees of the transmural axis). Both choices are right-handed.
    """
    ca, sa = np.cos(alpha)[:, None], np.sin(alpha)[:, None]
    cb, sb = np.cos(beta)[:, None], np.sin(beta)[:, None]
    fibre = ca * e_c + sa * e_l
    s0 = -sa * e_c + ca * e_l
    sheet = cb * s0 + sb * e_t
    normal = -sb * s0 + cb * e_t
    if radial_sheet:
        return np.stack((fibre, normal, -sheet), axis=-1)
    return np.stack((fibre, sheet, normal), axis=-1)


_KLEIN = np.array(
    [np.diag(d) for d in ((1.0, 1.0, 1.0), (1.0, -1.0, -1.0), (-1.0, 1.0, -1.0), (-1.0, -1.0, 1.0))]
)


def bislerp(frames_a: np.ndarray, frames_b: np.ndarray, weight: np.ndarray) -> np.ndarray:
    """Quaternion interpolation of orthonormal frames (Bayer 2012), weight 0 -> a, 1 -> b.

    The sign ambiguity of orthotropic frames (the Klein four-group of 180 degree turns about the
    three axes) is resolved by interpolating toward the equivalent of ``b`` nearest to ``a``.
    """
    qa = Rotation.from_matrix(frames_a).as_quat()
    candidates = np.stack(
        [Rotation.from_matrix(frames_b @ k).as_quat() for k in _KLEIN], axis=1
    )  # (M, 4, 4)
    dots = np.einsum("mc,mkc->mk", qa, candidates)
    pick = np.argmax(np.abs(dots), axis=1)
    rows = np.arange(len(qa))
    qb = candidates[rows, pick]
    dot = dots[rows, pick]
    qb = qb * np.where(dot < 0, -1.0, 1.0)[:, None]
    dot = np.abs(dot).clip(0.0, 1.0)
    theta = np.arccos(dot)
    sin_t = np.sin(theta)
    small = sin_t < 1e-8
    w = np.asarray(weight, dtype=np.float64)
    wa = np.where(small, 1.0 - w, np.sin((1.0 - w) * theta) / np.where(small, 1.0, sin_t))
    wb = np.where(small, w, np.sin(w * theta) / np.where(small, 1.0, sin_t))
    q = wa[:, None] * qa + wb[:, None] * qb
    q /= np.linalg.norm(q, axis=1, keepdims=True)
    return Rotation.from_quat(q).as_matrix()


def _lerp_angle(endo: float, epi: float, depth: np.ndarray) -> np.ndarray:
    return np.deg2rad(endo * (1.0 - depth) + epi * depth)


def _smooth(x: np.ndarray, lo: float, hi: float) -> np.ndarray:
    t = np.clip((x - lo) / (hi - lo), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


# ----------------------------------------------------------------------------- ventricles


def _cell_label_nodes(cells, labels, wanted, n_nodes) -> np.ndarray:
    mask = np.zeros(n_nodes, dtype=bool)
    mask[cells[np.isin(labels, list(wanted))].ravel()] = True
    return mask


def _surface_nodes(triangles, surface_ids, tri_cells, cell_mask, surface, n_nodes) -> np.ndarray:
    """Nodes of triangles with id ``surface`` that are faces of a cell inside ``cell_mask``."""
    sel = surface_ids == surface
    adj = tri_cells[sel]
    inside = ((adj >= 0) & cell_mask[np.where(adj >= 0, adj, 0)]).any(axis=1)
    nodes = np.zeros(n_nodes, dtype=bool)
    nodes[triangles[sel][inside].ravel()] = True
    return nodes


def ventricular_frames(nodes, cells, labels, triangles, surface_ids, params, tri_cells=None):
    """LDRB-style ventricular frames. Returns (basis, region, node fields, element fields, info)."""
    n_nodes = len(nodes)
    if tri_cells is None:
        tri_cells = _triangle_cells(cells, triangles, n_nodes)
    vent = np.isin(labels, params.ventricular_labels)
    vcells = cells[vent]
    gradient, volume = _tet_geometry(nodes, vcells)
    endo_lv = _surface_nodes(
        triangles, surface_ids, tri_cells, vent, params.lv_cavity_surface, n_nodes
    )
    endo_rv = _surface_nodes(
        triangles, surface_ids, tri_cells, vent, params.rv_cavity_surface, n_nodes
    )
    epi = _surface_nodes(
        triangles, surface_ids, tri_cells, vent, params.epicardium_surface, n_nodes
    )
    have_lv, have_rv = bool(endo_lv.any()), bool(endo_rv.any())
    if not (have_lv or have_rv) or not epi.any():
        raise ValueError("ventricular endocardium or epicardium surface not found")
    overlap = int(((endo_lv | endo_rv) & epi).sum())
    # a node on an endocardium and the epicardium is treated as endocardial
    epi_only = epi & ~(endo_lv | endo_rv)
    in_vent = np.zeros(n_nodes, dtype=bool)
    in_vent[vcells.ravel()] = True
    base = _cell_label_nodes(cells, labels, params.base_neighbour_labels, n_nodes) & in_vent
    if not base.any():
        raise ValueError("ventricular base (interface to rings/atria/root) not found")

    # transmural family: one factorization, five right-hand sides
    fixed = np.flatnonzero(endo_lv | endo_rv | epi_only)
    lap = _Laplace(n_nodes, vcells, gradient, volume, fixed)
    is_lv = endo_lv[fixed].astype(float)
    is_rv = (endo_rv[fixed] & ~endo_lv[fixed]).astype(float)
    is_epi = epi_only[fixed].astype(float)
    nan = np.full(n_nodes, np.nan)
    phi_epi = lap.solve(is_epi)
    # LV-ness: LV endocardium 1, RV endocardium 0, epicardium natural (no flux): about 1 in the LV
    # free wall, 0 in the RV free wall and falling across the septum. One ventricle is all LV or RV.
    if have_lv and have_rv:
        both = np.flatnonzero(endo_lv | endo_rv)
        lv_nodal = _Laplace(n_nodes, vcells, gradient, volume, both).solve(
            (endo_lv[both] & ~endo_rv[both]).astype(float)
        )
    else:
        lv_nodal = nan
    d_lv = lap.solve(is_epi + is_rv) if have_lv else nan  # LV endo 0; RV endo and epi 1
    d_rv = lap.solve(is_epi + is_lv) if have_rv else nan  # RV endo 0; LV endo and epi 1

    # apico-basal: apex region 0, base 1. Apex = epicardial node farthest from the base centroid
    base_centre = nodes[base].mean(0)
    epi_ids = np.flatnonzero(epi)
    distance = np.linalg.norm(nodes[epi_ids] - base_centre, axis=1)
    apex_node = int(epi_ids[np.argmax(distance)])
    length = float(distance.max())
    near_apex = in_vent & (
        np.linalg.norm(nodes - nodes[apex_node], axis=1) <= params.apex_radius_fraction * length
    )
    near_apex &= ~base
    ab_fixed = np.flatnonzero(base | near_apex)
    lap_ab = _Laplace(n_nodes, vcells, gradient, volume, ab_fixed)
    psi_ab = lap_ab.solve(base[ab_fixed].astype(float))

    # per-element axes
    weak = {}

    def g(name, f):
        value, weak[name] = _repaired_gradient(gradient, vcells, volume, n_nodes, f)
        return value

    default_long = _unit(base_centre - nodes[apex_node])[0]
    e_long = _recovered(
        g("psi_ab", psi_ab), vcells, volume, n_nodes, params.long_axis_smoothing_passes
    )
    mean = lambda f: f[vcells].mean(axis=1)  # noqa: E731
    if have_lv and have_rv:
        lvness = np.clip(mean(lv_nodal), 0.0, 1.0)
    else:
        lvness = np.full(len(vcells), 1.0 if have_lv else 0.0)
    weight = _smooth(lvness, params.septum_blend_lo, params.septum_blend_hi)
    frames, depths, grads, bad = {}, {}, {}, 0
    for name, have, field_, angles in (
        (
            "lv",
            have_lv,
            d_lv,
            (params.alpha_endo_lv, params.alpha_epi_lv, params.beta_endo_lv, params.beta_epi_lv),
        ),
        (
            "rv",
            have_rv,
            d_rv,
            (params.alpha_endo_rv, params.alpha_epi_rv, params.beta_endo_rv, params.beta_epi_rv),
        ),
    ):
        if not have:
            continue
        grads[name] = _recovered(
            g("d_" + name, field_), vcells, volume, n_nodes, params.transmural_smoothing_passes
        )
        c, l_, t, n_bad = _axes(e_long, grads[name], default_long)
        depths[name] = np.clip(mean(field_), 0.0, 1.0)
        frames[name] = _compose(
            c,
            l_,
            t,
            _lerp_angle(angles[0], angles[1], depths[name]),
            _lerp_angle(angles[2], angles[3], depths[name]),
            params.radial_sheet,
        )
        # frame degeneracies only count where the frame is used
        used = weight > 0 if name == "lv" else weight < 1
        bad += n_bad
        weak[f"d_{name}"] = int(weak[f"d_{name}"][used].sum())
    if have_lv and have_rv:
        basis = bislerp(frames["rv"], frames["lv"], weight)
    else:
        basis = frames["lv" if have_lv else "rv"]

    region = np.full(len(vcells), REGION_SEPTUM, dtype=np.int8)
    region[lvness >= params.septum_region_hi] = REGION_LV
    region[lvness <= params.septum_region_lo] = REGION_RV
    node_fields = {
        "phi_epi": phi_epi,
        "d_lv": d_lv,
        "d_rv": d_rv,
        "psi_ab": psi_ab,
    }
    nodal_lv = np.full(n_nodes, np.nan)
    if have_lv and have_rv:
        nodal_lv[in_vent] = np.clip(lv_nodal[in_vent], 0.0, 1.0)
    else:
        nodal_lv[in_vent] = 1.0 if have_lv else 0.0
    node_fields["lv_fraction"] = nodal_lv
    element_fields = {
        "lv_fraction": lvness,
        "bislerp_weight_lv": weight,
        "depth_lv": depths.get("lv", np.full(len(vcells), np.nan)),
        "depth_rv": depths.get("rv", np.full(len(vcells), np.nan)),
        "depth_epi": np.clip(mean(phi_epi), 0.0, 1.0),
        "long_axis": _unit(e_long)[0],
        "transmural_axis_lv": _unit(grads["lv"])[0]
        if have_lv
        else np.full((len(vcells), 3), np.nan),
        "transmural_axis_rv": _unit(grads["rv"])[0]
        if have_rv
        else np.full((len(vcells), 3), np.nan),
    }
    info = {
        "n_endo_lv_nodes": int(endo_lv.sum()),
        "n_endo_rv_nodes": int(endo_rv.sum()),
        "n_epi_nodes": int(epi_only.sum()),
        "n_endo_epi_overlap_nodes": overlap,
        "n_base_nodes": int(base.sum()),
        "n_apex_nodes": int(near_apex.sum()),
        "apex_node": apex_node,
        "base_apex_length_m": length,
        "n_degenerate_axes": bad,
        "n_zero_gradient_elements_repaired_where_used": {
            k: (int(v.sum()) if isinstance(v, np.ndarray) else v) for k, v in weak.items()
        },
    }
    return basis, vent, region, node_fields, element_fields, info


# ----------------------------------------------------------------------------- atria


def atrial_frames(nodes, cells, labels, triangles, surface_ids, params, tri_cells=None):
    """Provisional atrial frames; see the module docstring for what they do and do not represent.

    For each atrium: transmural field t (cavity surface 0, epicardium 1) and annulus-to-vein field
    a (annulus nodes 0, venous-mouth nodes 1). With e_t = grad t and e_l = grad a projected
    perpendicular to e_t, the fiber is cos(theta) e_l + sin(theta) e_c with theta turning from
    ``atrial_theta_endo`` (0: along annulus-to-vein) to ``atrial_theta_epi`` (90: circumferential
    around the annulus and the veins); the sheet is rotated about the fiber by ``atrial_sheet``.
    """
    n_nodes = len(nodes)
    if tri_cells is None:
        tri_cells = _triangle_cells(cells, triangles, n_nodes)
    out_fields: dict[str, np.ndarray] = {}
    elem_basis = {}
    info: dict = {}
    specs = (
        ("ra", params.right_atrium_label, params.ra_cavity_surface, params.right_annulus_label),
        ("la", params.left_atrium_label, params.la_cavity_surface, params.left_annulus_label),
    )
    for name, label, cavity, annulus_label in specs:
        mask = labels == label
        if not mask.any():
            continue
        acells = cells[mask]
        gradient, volume = _tet_geometry(nodes, acells)
        in_atrium = np.zeros(n_nodes, dtype=bool)
        in_atrium[acells.ravel()] = True
        endo = _surface_nodes(triangles, surface_ids, tri_cells, mask, cavity, n_nodes)
        epi = _surface_nodes(
            triangles, surface_ids, tri_cells, mask, params.epicardium_surface, n_nodes
        )
        epi_only = epi & ~endo
        fixed = np.flatnonzero(endo | epi_only)
        transmural = _Laplace(n_nodes, acells, gradient, volume, fixed).solve(
            epi_only[fixed].astype(float)
        )
        # annulus: atrial nodes shared with the matching ring or with ventricular myocardium
        annulus = (
            _cell_label_nodes(cells, labels, (annulus_label, *params.ventricular_labels), n_nodes)
            & in_atrium
        )
        cap_nodes = np.zeros(n_nodes, dtype=bool)
        for surface in params.vein_cap_surfaces:
            cap_nodes[triangles[surface_ids == surface].ravel()] = True
        by_caps = cap_nodes & in_atrium & ~annulus
        by_labels = _cell_label_nodes(cells, labels, params.vein_labels, n_nodes) & in_atrium
        by_labels &= ~annulus
        # With passive tubes, the distal caps have no myocardial nodes. Place the
        # fiber boundary at the myocardial edge of the passive luminal surface.
        passive_lumen = _surface_nodes(
            triangles, surface_ids, tri_cells, labels == params.root_label, cavity, n_nodes
        )
        by_passive_wall = passive_lumen & in_atrium & ~annulus
        mouth_sets = {
            "vein_caps": by_caps,
            "passive_vein_attachments": by_passive_wall,
            "vein_labels": by_labels,
        }
        mouths = by_caps | by_passive_wall | by_labels
        source = next((key for key, seeds in mouth_sets.items() if seeds.any()), None)
        fallback = False
        if not mouths.any() and annulus.any():
            source = "geometric_fallback"
            ids = np.flatnonzero(in_atrium & ~annulus)
            dist = np.linalg.norm(nodes[ids] - nodes[annulus].mean(0), axis=1)
            keep = max(1, round(params.atrial_fallback_fraction * len(ids)))
            mouths[ids[np.argsort(-dist, kind="stable")[:keep]]] = True
            fallback = True
        if not annulus.any() or not mouths.any():
            raise ValueError(
                f"atrium {name}: no valve-annulus nodes (ring {annulus_label} or ventricle) "
                "or no venous-mouth nodes"
            )
        ab_fixed = np.flatnonzero(annulus | mouths)
        along = _Laplace(n_nodes, acells, gradient, volume, ab_fixed).solve(
            mouths[ab_fixed].astype(float)
        )
        g_along, w_along = _repaired_gradient(gradient, acells, volume, n_nodes, along)
        g_trans, w_trans = _repaired_gradient(gradient, acells, volume, n_nodes, transmural)
        default_long = _unit(nodes[mouths].mean(0) - nodes[annulus].mean(0))[0]
        c, l_, t, bad = _axes(g_along, g_trans, default_long)
        depth = np.clip(transmural[acells].mean(axis=1), 0.0, 1.0)
        theta = _lerp_angle(params.atrial_theta_endo, params.atrial_theta_epi, depth)
        # fiber = cos(theta) e_l + sin(theta) e_c: Bayer composition with alpha = 90 deg - theta
        elem_basis[name] = (
            mask,
            _compose(
                c,
                l_,
                t,
                np.pi / 2 - theta,
                np.full(len(depth), np.deg2rad(params.atrial_sheet)),
                params.radial_sheet,
            ),
            depth,
            l_,
            t,
        )
        out_fields[f"{name}_transmural"] = transmural
        out_fields[f"{name}_annulus_to_vein"] = along
        info[name] = {
            "n_endo_nodes": int(endo.sum()),
            "n_epi_nodes": int(epi_only.sum()),
            "n_annulus_nodes": int(annulus.sum()),
            "n_mouth_nodes": int(mouths.sum()),
            "mouths_from": source,
            "n_mouth_nodes_from_caps": int(by_caps.sum()),
            "mouths_from_geometric_fallback": fallback,
            "n_degenerate_axes": bad,
            "n_zero_gradient_elements_repaired": [int(w_along.sum()), int(w_trans.sum())],
        }
    return elem_basis, out_fields, info


# ----------------------------------------------------------------------------- isotropic parts


def _tube_frame(points: np.ndarray, centroids_of: np.ndarray, axis: np.ndarray) -> np.ndarray:
    """Circumferential, axial, radial (right-handed) frame about ``axis`` through a center."""
    rel = points - centroids_of
    rel = rel - (rel @ axis)[:, None] * axis
    radial, norm = _unit(rel)
    bad = norm < 1e-12
    if bad.any():
        radial[bad] = _perpendicular(np.broadcast_to(axis, (int(bad.sum()), 3)).copy())
    axial = np.broadcast_to(axis, radial.shape)
    circ = np.cross(axial, radial)
    # circ x axial = radial
    return np.stack((circ, axial.copy(), radial), axis=-1)


def _principal_axis(points: np.ndarray, smallest: bool) -> np.ndarray:
    centred = points - points.mean(0)
    _, vectors = np.linalg.eigh(centred.T @ centred)
    axis = vectors[:, 0] if smallest else vectors[:, -1]
    flip = axis[np.argmax(np.abs(axis))] < 0
    return -axis if flip else axis


def _tube_components(nodes, cells, mask, smallest):
    """Per node-connected component of the cells in ``mask``: element indices and tube axis."""
    ids = np.flatnonzero(mask)
    if len(ids) == 0:
        return []
    local_nodes, inverse = np.unique(cells[ids], return_inverse=True)
    inverse = inverse.reshape(-1, 4)
    incidence = sp.coo_matrix(
        (np.ones(inverse.size), (np.repeat(np.arange(len(ids)), 4), inverse.ravel())),
        shape=(len(ids), len(local_nodes)),
    ).tocsr()
    _, comp = connected_components(incidence @ incidence.T, directed=False)
    out = []
    for k in range(comp.max() + 1):
        members = ids[comp == k]
        centres = nodes[cells[members]].mean(axis=1)
        out.append((members, centres, _principal_axis(centres, smallest)))
    return out


def isotropic_frames(nodes, cells, labels, params):
    """Frames for rings (axis = thin direction of each ring), root wall (tube axis) and the rest."""
    basis = np.broadcast_to(np.eye(3), (len(cells), 3, 3)).copy()
    region = np.full(len(cells), REGION_OTHER, dtype=np.int8)
    info = {}
    for label in params.ring_labels:
        for members, centres, axis in _tube_components(nodes, cells, labels == label, True):
            basis[members] = _tube_frame(centres, centres.mean(0), axis)
        region[labels == label] = REGION_RING
    for k, (members, centres, axis) in enumerate(
        _tube_components(nodes, cells, labels == params.root_label, False)
    ):
        basis[members] = _tube_frame(centres, centres.mean(0), axis)
        region[members] = REGION_ROOT
        info[f"root_component_{k}_elements"] = len(members)
    return basis, region, info


# ----------------------------------------------------------------------------- driver


def basis_quality(basis: np.ndarray) -> dict:
    """Orthonormality error, handedness and finite checks of a (M, 3, 3) basis."""
    gram = np.einsum("mik,mil->mkl", basis, basis)
    return {
        "max_orthonormality_error": float(np.abs(gram - np.eye(3)).max()),
        "n_left_handed": int((np.linalg.det(basis) < 0).sum()),
        "n_nonfinite": int((~np.isfinite(basis)).sum()),
    }


def generate_fibres(
    nodes: np.ndarray,
    cells: np.ndarray,
    labels: np.ndarray,
    triangles: np.ndarray,
    surface_ids: np.ndarray,
    parameters: FibreParameters | None = None,
) -> FibreResult:
    """Per-element (fiber, sheet, normal) frames and the scalar fields they come from."""
    params = parameters or FibreParameters()
    nodes = np.asarray(nodes, dtype=np.float64)
    cells = np.asarray(cells, dtype=np.int64)
    labels = np.asarray(labels).astype(np.int64)
    triangles = np.asarray(triangles, dtype=np.int64)
    surface_ids = np.asarray(surface_ids).astype(np.int64)
    n_nodes = len(nodes)
    if n_nodes >= 2_000_000:
        raise ValueError("face keys overflow int64 above two million nodes")
    start = time.perf_counter()
    tri_cells = _triangle_cells(cells, triangles, n_nodes)

    basis, region, info = isotropic_frames(nodes, cells, labels, params)
    vent = np.isin(labels, params.ventricular_labels)
    fields: dict[str, np.ndarray] = {}
    full: dict[str, np.ndarray] = {}
    v_info: dict = {}
    if vent.any():
        v_basis, vent, v_region, fields, element_fields, v_info = ventricular_frames(
            nodes, cells, labels, triangles, surface_ids, params, tri_cells
        )
        basis[vent] = v_basis
        region[vent] = v_region
        for key, value in element_fields.items():
            full[key] = np.full((len(cells), *value.shape[1:]), np.nan)
            full[key][vent] = value

    a_basis, a_fields, a_info = atrial_frames(
        nodes, cells, labels, triangles, surface_ids, params, tri_cells
    )
    depth = np.full(len(cells), np.nan)
    a_long = np.full((len(cells), 3), np.nan)
    a_trans = np.full((len(cells), 3), np.nan)
    for name, (mask, frames, d, e_l, e_t) in a_basis.items():
        basis[mask] = frames
        region[mask] = REGION_RA if name == "ra" else REGION_LA
        depth[mask], a_long[mask], a_trans[mask] = d, e_l, e_t
    full["atrial_depth"] = depth
    full["atrial_long_axis"] = a_long
    full["atrial_transmural_axis"] = a_trans
    fields.update(a_fields)

    quality = basis_quality(basis)
    info.update(
        ventricles=v_info,
        atria=a_info,
        quality=quality,
        seconds=time.perf_counter() - start,
        region_counts={REGION_NAMES[k]: int((region == k).sum()) for k in sorted(REGION_NAMES)},
    )
    return FibreResult(basis, region, fields, full, info)
