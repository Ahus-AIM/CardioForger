"""Continuous anatomical variants of a prepared heart (``shape-variant-v1``).

A variant keeps the topology of its base data version: every node, cell, label, surface and
support of the mechanics mesh and every EP cell stays, so only positions and frames change. The
parameters (``ShapeSpec``) are continuous and 1.0 / 0.0 means "unchanged":

* ``lv_wall_factor``, ``rv_wall_factor``: wall thickness. The LV wall includes the septum.
* ``lv_volume_factor`` ... ``ra_volume_factor``: cavity volume, reached by offsetting the
  endocardium along smoothed normals with the wall carried along (dilation, atrial enlargement).
* ``global_scale``, ``long_axis_factor``, ``short_axis_factor``, ``twist_deg``, ``apex_shift_mm``
  and ``random_amplitude_mm``/``random_sigma_mm``/``random_seed``: general shape.

Geometry. Each operation integrates a smooth velocity field of the ambient space, so that tissue
is carried by a diffeomorphism and separate surfaces cannot cross in the continuum: chamber and
wall operations use a normalized Gaussian interpolation of surface velocities (bounded, no
overshoot) with the valve rings as zero-velocity anchors; the general modes use affine fields and
a Gaussian random field on a regular grid. The flow follows the geometry in small steps, normals
and thickness being measured again each step. A mesh then has finite resolution, so a
foldover-free optimization (Garanzha et al. 2021 energy with regularized Jacobian) restores cell
shapes between steps, pinning surfaces softly. The result must pass ``quality_gate``.

Mechanics. Upstream's states are the design ``inflated``, the near-identical ``original`` and the
stress-free ``unloaded``. The elastic deformation of a cell at the start is carried with its
rotation R (polar factor of the design-state map): ``F' = R F R^T``, its reference shape being
``inv(F') * inflated edges``. The unloaded positions are the least-squares nodes of those
reference shapes. Prestress is therefore carried, not re-equilibrated: a variant starts with an
unbalanced load and settles in its first steps, as any cold start does. Fibers follow as material
line elements (``f' ~ G f``, sheets by Gram-Schmidt on ``G s``), in the mechanics and in EP.

EP nodes follow their mechanical parents through the reverse mapping and every later product (EP
operators, feedback, mapping, conduction, AV node, ECG, coarse flow, valves, ring-fit shells) is
prepared again by the canonical code. The identity is a new data version, anatomy suffix
``+shape-variant-v1-<spec hash>``. A variant needs its own chest refit before imaging.
"""

import dataclasses
import json
import math
import re
import shutil
import tempfile
import time
from pathlib import Path
from uuid import uuid4

import numpy as np
import torch

from cardioforger.core.hashing import file_sha256
from cardioforger.core.shape_spec import ShapeSpec  # noqa: F401

VERSION = "shape-variant-v1"
REPORT = "shape-variant.json"
SPEC_FILE = "shape-spec.json"
RV_SURFACE, LV_SURFACE, RA_SURFACE, LA_SURFACE = 130, 131, 132, 133
EPICARDIUM_SURFACE = 160
CAVITIES = {"lv": LV_SURFACE, "rv": RV_SURFACE, "la": LA_SURFACE, "ra": RA_SURFACE}
VENTRICULAR = (30, 31)
RING_LABELS = (34, 35, 36, 37)
OWN_PREPARED = ("mechanics", "valves", "coarse-flow.npz")  # rebuilt here, not by ep_canonical
SAC_LABELS = (60, 61)
LA_CONDUCTION_MATERIALS = (33, 75)  # EP materials: LA wall, Bachmann's bundle
ORIFICE_DISKS = (171, 172, 173, 174)
MITRAL_DISK = 171
# Checks of quality_gate: the base mesh has minimum mean-ratio 0.074 and no inverted cell.
MIN_MEAN_RATIO = 0.03
EP_HOLD_WEIGHT = 10.0
EP_MIN_RATIO = 0.15  # the base mesh keeps EP cells above 0.1 of their volume
MAX_NEW_CROSSING_M = 5e-4  # a quarter of the short mesh edges, 2 mm; the base reaches 0.22 mm
_EDGES = ((0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3))
_CELL_FACES = ((1, 2, 3), (0, 2, 3), (0, 1, 3), (0, 1, 2))


# ------------------------------------------------------------------------------- mesh measures
def signed_volumes(x, cells):
    edges = x[cells[:, 1:]] - x[cells[:, :1]]
    return np.linalg.det(edges) / 6.0


def mean_ratio(x, cells):
    """``6 sqrt(2) V / l_rms^3``: 1 for a regular tetrahedron (``diagnostics.mesh_quality``)."""
    squared = sum(((x[cells[:, i]] - x[cells[:, j]]) ** 2).sum(1) for i, j in _EDGES) / 6.0
    return 6.0 * math.sqrt(2.0) * np.abs(signed_volumes(x, cells)) / squared**1.5


def cavity_volume_ml(x, triangles):
    a, b, c = x[triangles[:, 0]], x[triangles[:, 1]], x[triangles[:, 2]]
    return float((a * np.cross(b, c)).sum() / 6.0 * 1e6)


def vertex_normals(x, triangles):
    normal = np.cross(
        x[triangles[:, 1]] - x[triangles[:, 0]], x[triangles[:, 2]] - x[triangles[:, 0]]
    )
    result = np.zeros_like(x)
    for k in range(3):
        np.add.at(result, triangles[:, k], normal)
    length = np.linalg.norm(result, axis=1, keepdims=True)
    return result / np.where(length > 0, length, 1.0)


def _smooth_on_surface(values, triangles, iterations):
    """Uniform graph smoothing of a nodal field on a triangulated surface."""
    if iterations <= 0:
        return values
    edges = np.vstack((triangles[:, [0, 1]], triangles[:, [1, 2]], triangles[:, [2, 0]]))
    edges = np.vstack((edges, edges[:, ::-1]))
    nodes = np.unique(triangles)
    count = np.zeros(len(values))
    np.add.at(count, edges[:, 0], 1.0)
    result = values.copy()
    for _ in range(iterations):
        total = np.zeros_like(result)
        np.add.at(total, edges[:, 0], result[edges[:, 1]])
        shape = (-1,) + (1,) * (result.ndim - 1)
        mean = total[nodes] / count[nodes].reshape(shape)
        result[nodes] = 0.5 * result[nodes] + 0.5 * mean
    return result


def _nearest(points, targets):
    from scipy.spatial import cKDTree

    distance, index = cKDTree(targets).query(points)
    return distance, index


def _taper(distance, length):
    s = np.clip(distance / length, 0.0, 1.0)
    return s * s * (3.0 - 2.0 * s)


def _graph_distance(x, cells, sources, limit):
    """Shortest path along mesh edges from ``sources`` through ``cells`` (metres)."""
    from scipy import sparse
    from scipy.sparse.csgraph import dijkstra

    pairs = np.vstack([cells[:, [i, j]] for i, j in _EDGES])
    length = np.linalg.norm(x[pairs[:, 0]] - x[pairs[:, 1]], axis=1)
    graph = sparse.coo_matrix((length, (pairs[:, 0], pairs[:, 1])), shape=(len(x), len(x)))
    return dijkstra(graph.tocsr(), directed=False, indices=sources, min_only=True, limit=limit)


@dataclasses.dataclass
class Mesh:
    """Mechanics arrays of one data version (positions are the design state, metres)."""

    x: np.ndarray
    cells: np.ndarray
    labels: np.ndarray
    triangles: np.ndarray
    surface_ids: np.ndarray
    fixed: np.ndarray

    def surface(self, *ids):
        return self.triangles[np.isin(self.surface_ids, ids)]

    def surface_nodes(self, *ids):
        return np.unique(self.surface(*ids))

    def rings(self):
        ring = np.unique(self.cells[np.isin(self.labels, RING_LABELS)])
        return np.union1d(ring, self.surface_nodes(*ORIFICE_DISKS)).astype(np.int64)


# ------------------------------------------------------------------------------ velocity fields
class _Field:
    """Normalized Gaussian interpolation ``sum K v / (sum K + floor)`` of control velocities."""

    def __init__(self, controls, velocities, sigma, device, floor=0.02):
        self.c = torch.as_tensor(controls, dtype=torch.float64, device=device)
        self.v = torch.as_tensor(velocities, dtype=torch.float64, device=device)
        self.sigma, self.device = sigma, device
        density = self._kernel_sum(self.c, torch.ones(len(self.c), 1, device=device).double())
        self.floor = floor * float(density.median())

    def _kernel_sum(self, x, values, chunk=8192):
        factor = -0.5 / (self.sigma * self.sigma)
        out = []
        for start in range(0, len(x), chunk):
            kernel = torch.exp(torch.cdist(x[start : start + chunk], self.c) ** 2 * factor)
            out.append(kernel @ values)
        return torch.cat(out)

    def __call__(self, x):
        points = torch.as_tensor(x, dtype=torch.float64, device=self.device)
        weight = self._kernel_sum(points, torch.ones(len(self.c), 1, device=self.device).double())
        value = self._kernel_sum(points, self.v)
        return (value / (weight + self.floor)).cpu().numpy()


def _largest_stable_fraction(x, step, cells, floor=0.5):
    """Largest fraction of ``step`` (halving) that keeps every cell's volume above ``floor`` of
    its current volume: the flow may not collapse a cell faster than the repair can follow."""
    before = signed_volumes(x, cells)
    fraction = 1.0
    good = before > 0
    for _ in range(8):
        after = signed_volumes(x + fraction * step, cells)
        if (after[good] >= floor * before[good]).all():
            return fraction
        fraction *= 0.5
    return fraction


# -------------------------------------------------------------------------------------- repair
def hold_ep_cells(x, ep, reference, repair, *, log=print, rounds=6):
    """Repair only the EP cells at risk: holding all of them would out-weigh the surface pins and
    pull a requested wall change back. ``repair(x, rows)`` returns repaired positions."""
    active = np.zeros(len(ep.cells), bool)
    for _ in range(rounds):
        ratio = ep.volume_ratio(x, reference)
        risky = ratio < EP_MIN_RATIO
        if not (risky & ~active).any():
            break
        active |= risky
        x = repair(x, ep.rows(active))
    log({"ep_cells_held": int(active.sum()), "ep_ratio_min": float(ratio.min())})
    return x


@dataclasses.dataclass
class EpCells:
    """EP cells as images of their mechanical parents (``parents``, ``weights`` per EP node)."""

    cells: np.ndarray
    node_parents: np.ndarray
    node_weights: np.ndarray

    @classmethod
    def load(cls, data):
        data = Path(data)
        cells = np.load(data / "prepared/feedback/cells.npy")
        with np.load(data / "prepared/mapping/mapping.npz") as saved:
            return cls(cells, saved["reverse_points"], saved["reverse_weights"])

    def volume_ratio(self, x, reference):
        """Volume of each EP cell in mechanical node positions ``x`` against ``reference``."""
        return signed_volumes(self.nodes(x), self.cells) / signed_volumes(
            self.nodes(reference), self.cells
        )

    def nodes(self, x):
        return np.einsum("nk,nkj->nj", self.node_weights, x[self.node_parents])

    def rows(self, mask):
        """(parents, weights) of the selected cells: (cells, 4 vertices, 4 parents)."""
        chosen = self.cells[mask]
        return self.node_parents[chosen], self.node_weights[chosen]


def improve_mesh(
    x,
    reference,
    cells,
    frozen,
    *,
    pin=None,
    pin_factor=None,
    pin_weight=30.0,
    iterations=60,
    device="cpu",
    reference_edges=None,
    keep_size=True,
    ep_rows=None,
    ep_reference=None,
):
    """Foldover-free shape optimization: ``x`` moves to keep cells close to ``reference`` shapes.

    ``reference_edges`` replaces ``reference`` (per cell, columns); ``keep_size=False`` also asks
    for their size. ``ep_rows``: EP cells at risk (``EpCells.rows``), held valid against their
    shapes in ``ep_reference`` (node positions).

    Energy per cell, volume-weighted (Garanzha et al. 2021): ``tr(F^T F) / chi^(2/3) +
    0.1 (J^2 + 1) / chi`` with ``chi = (J + sqrt(J^2 + eps^2)) / 2``, ``eps`` shrinking with the
    worst Jacobian, plus ``pin_weight |x - x0|^2 / l^2`` on ``pin`` nodes. ``frozen`` nodes do not
    move. L-BFGS (torch) with backtracking. Sizes are per cell normalized, so only shape counts.
    """
    x0 = torch.as_tensor(x, dtype=torch.float64, device=device)
    cells_t = torch.as_tensor(cells, device=device)
    if reference_edges is None:
        edges = torch.as_tensor(reference[cells[:, 1:]] - reference[cells[:, :1]], device=device)
        edges = edges.transpose(1, 2)
    else:
        edges = torch.as_tensor(reference_edges, device=device)
    inverse = torch.linalg.inv(edges)
    volume = torch.abs(torch.linalg.det(edges)) / 6.0
    # uniform: a sliver matters as much as a large cell, whatever its volume
    weight = torch.full_like(volume, 1.0 / len(volume))
    # the current isotropic size of each cell is not penalized: growth is decided by the flow
    current = x0[cells_t[:, 1:]] - x0[cells_t[:, :1]]
    size = torch.abs(torch.linalg.det(current.transpose(1, 2) @ inverse)).clamp(min=1e-6) ** (
        1.0 / 3.0
    )
    size = size.clamp(0.25, 4.0) if keep_size else torch.ones_like(size)
    ep_inverse = None
    if ep_rows is not None:
        ep_parents = torch.as_tensor(ep_rows[0], device=device)
        ep_weights = torch.as_tensor(ep_rows[1], device=device)
        anchor = torch.as_tensor(ep_reference, dtype=torch.float64, device=device)

        def ep_edges(position):
            nodes = (position[ep_parents] * ep_weights[..., None]).sum(-2)
            return (nodes[:, 1:] - nodes[:, :1]).transpose(1, 2)

        ep_inverse = torch.linalg.inv(ep_edges(anchor))
        ep_weight = EP_HOLD_WEIGHT / len(volume)
    free = torch.ones(len(x), dtype=torch.bool, device=device)
    free[torch.as_tensor(np.asarray(frozen, dtype=np.int64), device=device)] = False
    index = torch.nonzero(free).ravel()
    pinned = pin_scale = None
    if pin is not None and len(pin):
        pinned = torch.as_tensor(np.asarray(pin, dtype=np.int64), device=device)
        pin_scale = torch.as_tensor(
            np.ones(len(pin)) if pin_factor is None else pin_factor, device=device
        )
    length_scale = float(volume.median() ** (1.0 / 3.0))
    pin_norm = pin_weight / (length_scale**2 * len(x))

    def jacobians(position):
        e = position[cells_t[:, 1:]] - position[cells_t[:, :1]]
        return e.transpose(1, 2) @ inverse / size[:, None, None]

    def energy(values, eps):
        position = x0.clone()
        position[index] = values
        f = jacobians(position)
        j = torch.linalg.det(f)
        chi = 0.5 * (j + torch.sqrt(j * j + eps * eps))
        shape = (f * f).sum((1, 2)) / chi ** (2.0 / 3.0)
        total = (weight * (shape + 0.1 * (j * j + 1.0) / chi)).sum()
        if ep_inverse is not None:
            f_ep = ep_edges(position) @ ep_inverse
            j_ep = torch.linalg.det(f_ep)
            scale = torch.abs(j_ep).detach().clamp(min=1e-6) ** (1.0 / 3.0)
            f_ep = f_ep / scale[:, None, None].clamp(0.25, 4.0)
            j_ep = torch.linalg.det(f_ep)
            chi_ep = 0.5 * (j_ep + torch.sqrt(j_ep * j_ep + eps * eps))
            ep_shape = (f_ep * f_ep).sum((1, 2)) / chi_ep ** (2.0 / 3.0)
            total = total + ep_weight * (ep_shape + 0.1 * (j_ep * j_ep + 1.0) / chi_ep).sum()
        if pinned is not None:
            total = (
                total + pin_norm * (pin_scale * ((position[pinned] - x0[pinned]) ** 2).sum(1)).sum()
            )
        return total

    values = x0[index].clone().requires_grad_(True)
    for _ in range(max(1, iterations // 20)):
        with torch.no_grad():
            position = x0.clone()
            position[index] = values
            worst = float(torch.linalg.det(jacobians(position)).min())
            if ep_inverse is not None:
                worst = min(worst, float(torch.linalg.det(ep_edges(position) @ ep_inverse).min()))
        eps = math.sqrt(1e-8 + 0.04 * min(worst, 0.0) ** 2) if worst < 1e-3 else 1e-4
        optimiser = torch.optim.LBFGS(
            [values],
            lr=1.0,
            max_iter=20,
            history_size=12,
            line_search_fn="strong_wolfe",
            tolerance_grad=1e-12,
            tolerance_change=1e-14,
        )

        def closure(eps=eps):
            optimiser.zero_grad()  # noqa: B023
            loss = energy(values, eps)
            loss.backward()
            return loss

        optimiser.step(closure)
    result = x0.clone()
    with torch.no_grad():
        result[index] = values
    return result.cpu().numpy()


# ------------------------------------------------------------------------------ the operations
def _repair(mesh, x, reference, frozen, device, iterations=60, ep_rows=None):
    """Cells follow; ``frozen`` stays. Surface nodes are only softly pinned."""
    surface = np.unique(mesh.triangles)
    # next to a frozen ring the surface must be free to slide, or its cells have no way out
    near = _nearest(x[surface], x[frozen])[0] if len(frozen) else np.full(len(surface), 1.0)
    return improve_mesh(
        x,
        reference,
        mesh.cells,
        frozen,
        pin=surface,
        pin_factor=0.02 + 0.98 * _taper(near, 0.012),
        iterations=iterations,
        ep_rows=ep_rows,
        ep_reference=mesh.x if ep_rows is not None else None,
        device=device,
    )


def _ventricular_wall(mesh, x, chamber):
    """Endocardial and outer nodes of the wall of ``chamber`` with their thickness (metres)."""
    myocardium = mesh.cells[np.isin(mesh.labels, VENTRICULAR)]
    endo = mesh.surface_nodes(CAVITIES[chamber])
    other = mesh.surface_nodes(CAVITIES["rv" if chamber == "lv" else "lv"])
    epi = np.intersect1d(mesh.surface_nodes(EPICARDIUM_SURFACE), np.unique(myocardium))
    endo = np.intersect1d(endo, np.unique(myocardium))
    other = np.intersect1d(other, np.unique(myocardium))
    limit = 0.05
    own = _graph_distance(x, myocardium, endo, limit)
    rival = _graph_distance(x, myocardium, other, limit)
    outer = epi[own[epi] <= rival[epi]]
    if chamber == "lv":  # the septum belongs to the LV: its outer side is the RV endocardium
        outer = np.union1d(outer, other[own[other] < 0.022])
    else:  # the RV wall stops at the septal insertions
        endo = endo[rival[endo] > 0.018]
    return endo, outer


def thickness_statistics(mesh, x, chamber, reference=None):
    """Thickness at nodes away from the rings; ``reference`` selects them in another state."""
    endo, outer = _ventricular_wall(mesh, x if reference is None else reference, chamber)
    away = _nearest(
        (x if reference is None else reference)[endo],
        (x if reference is None else reference)[mesh.rings()],
    )[0]
    endo = endo[away > 0.02]
    distance = _nearest(x[endo], x[outer])[0]
    return {
        "p10_mm": float(np.percentile(distance, 10) * 1e3),
        "median_mm": float(np.median(distance) * 1e3),
        "p90_mm": float(np.percentile(distance, 90) * 1e3),
    }


def _median_wall(mesh, x, chamber):
    endo, outer = _ventricular_wall(mesh, x, chamber)
    endo = endo[_nearest(x[endo], x[mesh.rings()])[0] > 0.02]
    return float(np.median(_nearest(x[endo], x[outer])[0]))


def change_wall(mesh, x, chamber, factor, spec, device, *, log=print):
    """Bring the median wall thickness of ``chamber`` to ``factor`` times its value."""
    rings = mesh.rings()
    reference = x.copy()
    start = _median_wall(mesh, x, chamber)
    target = start * factor
    # shorter than the wall, or the opposite motions of its two sides cancel in the interpolation
    sigma = float(np.clip(0.4 * min(start, target), 0.002, 0.005))
    max_steps = 300
    best = math.inf
    stalled = 0
    for step in range(max_steps):  # noqa: B007
        remaining = target / _median_wall(mesh, x, chamber)
        if abs(remaining - 1.0) < 3e-3:
            break
        stalled = 0 if abs(remaining - 1.0) < best - 1e-4 else stalled + 1
        best = min(best, abs(remaining - 1.0))
        if stalled >= 12:
            # the median is a nearest-node distance, discrete at the scale of the mesh edges
            if best > 0.03:
                raise RuntimeError(
                    f"{chamber} wall stalled {100 * best:.1f} % from its target: "
                    "this mesh cannot resolve that thickness"
                )
            log({"wall": chamber, "stalled_within": best})
            break
        rate = float(np.clip(remaining, 1.0 / 1.04, 1.04)) - 1.0
        endo, outer = _ventricular_wall(mesh, x, chamber)
        cavity = mesh.surface(CAVITIES[chamber])
        normal = _smooth_on_surface(vertex_normals(x, cavity), cavity, 3)
        inward = -normal[endo]
        inward /= np.maximum(np.linalg.norm(inward, axis=1, keepdims=True), 1e-9)
        distance = _nearest(x[endo], x[outer])[0]
        fade = _taper(_nearest(x[endo], x[rings])[0], 0.022)
        velocity_endo = inward * (spec.wall_endo_fraction * rate * distance * fade)[:, None]
        back, match = _nearest(x[outer], x[endo])
        outward = x[outer] - x[endo[match]]
        outward /= np.maximum(np.linalg.norm(outward, axis=1, keepdims=True), 1e-9)
        fade_outer = _taper(_nearest(x[outer], x[rings])[0], 0.022)
        velocity_outer = (
            outward * ((1.0 - spec.wall_endo_fraction) * rate * back * fade_outer)[:, None]
        )
        controls = np.vstack((x[endo], x[outer], x[rings]))
        targets = np.vstack((velocity_endo, velocity_outer, np.zeros((len(rings), 3))))
        move = _Field(controls, targets, sigma, device)(x)
        move[rings] = 0.0
        x = x + _largest_stable_fraction(x, move, mesh.cells) * move
        x = _repair(mesh, x, reference, rings, device, iterations=40)
    else:
        raise RuntimeError(f"{chamber} wall did not reach its target in {max_steps} steps")
    log({"wall": chamber, "factor": factor, "steps": step, "median_mm": target * 1e3})
    return x


def change_volume(mesh, x, chamber, factor, device, *, sigma=0.012, log=print):
    """Bring cavity ``chamber`` to ``factor`` times its volume by offsetting the endocardium."""
    triangles = mesh.surface(CAVITIES[chamber])
    endo = np.unique(triangles)
    rings = mesh.rings()
    target = cavity_volume_ml(x, triangles) * factor
    reference = x.copy()
    max_steps = 400
    for step in range(max_steps):  # noqa: B007
        now = cavity_volume_ml(x, triangles)
        if abs(now / target - 1.0) < 2e-3:
            break
        normal = _smooth_on_surface(vertex_normals(x, triangles), triangles, 12)
        normal[endo] /= np.maximum(np.linalg.norm(normal[endo], axis=1, keepdims=True), 1e-9)
        a, b, c = x[triangles[:, 0]], x[triangles[:, 1]], x[triangles[:, 2]]
        area = 0.5 * np.linalg.norm(np.cross(b - a, c - a), axis=1).sum()
        # dV = A dh: a step of at most 3 % volume and 0.8 mm, closing on the target
        wanted = (target - now) * 1e-6 / area
        cap = min(0.0008, 0.03 * now * 1e-6 / area)
        offset = float(np.clip(wanted, -cap, cap))
        fade = _taper(_nearest(x[endo], x[np.setdiff1d(rings, endo)])[0], 0.02)
        velocity = normal[endo] * (offset * fade)[:, None]
        # a mean offset of the moving part must give the requested change of volume
        scale = 1.0 / max(float(fade.mean()), 0.2)
        controls = np.vstack((x[endo], x[rings]))
        targets = np.vstack((velocity * scale, np.zeros((len(rings), 3))))
        move = _Field(controls, targets, sigma, device)(x)
        move[rings] = 0.0
        x = x + _largest_stable_fraction(x, move, mesh.cells) * move
        x = _repair(mesh, x, reference, rings, device, iterations=40)
    else:
        raise RuntimeError(f"{chamber} volume did not reach its target in {max_steps} steps")
    log({"volume": chamber, "factor": factor, "steps": step, "ml": cavity_volume_ml(x, triangles)})
    return x


def heart_frame(mesh, x):
    """Center of the ventricles and orthonormal axes: long (base to apex), septal, anterior."""
    lv = mesh.surface_nodes(LV_SURFACE)
    mitral = x[mesh.surface_nodes(MITRAL_DISK)].mean(0)
    apex = x[lv[np.argmax(np.linalg.norm(x[lv] - mitral, axis=1))]]
    long_axis = (apex - mitral) / np.linalg.norm(apex - mitral)
    septal = x[mesh.surface_nodes(RV_SURFACE)].mean(0) - x[lv].mean(0)
    septal -= (septal @ long_axis) * long_axis
    septal /= np.linalg.norm(septal)
    return {
        "centre": 0.5 * (mitral + apex),
        "apex": apex,
        "long": long_axis,
        "septal": septal,
        "anterior": np.cross(long_axis, septal),
    }


def general_velocity(x, frame, spec):
    """Velocity for unit time (the flow runs from 0 to 1) of the smooth general modes."""
    relative = x - frame["centre"]
    long_coordinate = relative @ frame["long"]
    half = max(float(np.abs((frame["apex"] - frame["centre"]) @ frame["long"])), 1e-3)
    s = long_coordinate / half
    out = np.zeros_like(x)
    a = np.log(spec.long_axis_factor) * np.outer(frame["long"], frame["long"])
    transverse = np.eye(3) - np.outer(frame["long"], frame["long"])
    a = a + np.log(spec.short_axis_factor) * transverse + np.log(spec.global_scale) * np.eye(3)
    out += relative @ a.T
    if spec.twist_deg:
        out += math.radians(spec.twist_deg) * 0.5 * s[:, None] * np.cross(frame["long"], relative)
    shift = (
        spec.apex_shift_mm[0] * 1e-3 * frame["septal"]
        + spec.apex_shift_mm[1] * 1e-3 * frame["anterior"]
    )
    # quadratic bend: nothing at the base plane, the requested shift at the apex
    bend = np.clip(0.5 * (s + 1.0), -0.5, 1.5) ** 2
    out += bend[:, None] * shift
    return out


def random_field(x, spec, device):
    """Gaussian random field of peak speed ``random_amplitude_mm``, fixed by ``random_seed``."""
    sigma = spec.random_sigma_mm * 1e-3
    low, high = x.min(0) - 2.0 * sigma, x.max(0) + 2.0 * sigma
    grids = [np.arange(a, b + sigma, sigma) for a, b in zip(low, high, strict=True)]
    controls = np.stack(np.meshgrid(*grids, indexing="ij"), axis=-1).reshape(-1, 3)
    momenta = np.random.default_rng(spec.random_seed).standard_normal(controls.shape)
    c = torch.as_tensor(controls, device=device)
    m = torch.as_tensor(momenta, device=device)

    def velocity(points):
        p = torch.as_tensor(points, device=device)
        out = []
        for start in range(0, len(p), 8192):
            kernel = torch.exp(
                -(torch.cdist(p[start : start + 8192], c) ** 2) / (2 * sigma * sigma)
            )
            out.append(kernel @ m)
        return torch.cat(out).cpu().numpy()

    peak = float(np.linalg.norm(velocity(x), axis=1).max())
    scale = spec.random_amplitude_mm * 1e-3 / max(peak, 1e-12)
    return lambda points: scale * velocity(points)


def change_general(mesh, x, spec, device, *, log=print):
    """The general modes as one flow (all points, the fixed supports too)."""
    frame = heart_frame(mesh, x)
    use_random = spec.random_amplitude_mm > 0
    field = random_field(x, spec, device) if use_random else None
    velocity = lambda p: general_velocity(p, frame, spec) + (field(p) if use_random else 0.0)  # noqa: E731
    gradient = (
        abs(math.log(spec.global_scale))
        + abs(math.log(spec.long_axis_factor))
        + abs(math.log(spec.short_axis_factor))
        + abs(math.radians(spec.twist_deg))
        + np.linalg.norm(spec.apex_shift_mm) * 1e-3 / 0.05
        + (spec.random_amplitude_mm / spec.random_sigma_mm if use_random else 0.0)
    )
    steps = max(4, math.ceil(gradient / 0.02))
    for _ in range(steps):  # second order: stays accurate where the field turns
        k1 = velocity(x)
        k2 = velocity(x + k1 / steps)
        x = x + 0.5 * (k1 + k2) / steps
    log({"general_flow_steps": steps})
    return x


def deform(mesh, spec, *, device="cpu", log=print, ep=None):
    """Design-state positions of ``spec``; each operation starts from the previous one's result."""
    x = mesh.x.copy()
    if spec.is_identity():
        return x
    for chamber, factor in (("lv", spec.lv_wall_factor), ("rv", spec.rv_wall_factor)):
        if factor != 1.0:
            x = change_wall(mesh, x, chamber, factor, spec, device, log=log)
    for chamber in ("la", "ra", "lv", "rv"):
        factor = getattr(spec, f"{chamber}_volume_factor")
        if factor != 1.0:
            x = change_volume(mesh, x, chamber, factor, device, log=log)
    moved = (
        spec.global_scale != 1.0
        or spec.long_axis_factor != 1.0
        or spec.short_axis_factor != 1.0
        or spec.twist_deg != 0.0
        or any(spec.apex_shift_mm)
        or spec.random_amplitude_mm > 0
    )
    if moved:
        x = change_general(mesh, x, spec, device, log=log)
    # final clean-up against the base cell shapes; the rings keep their mapped positions
    x = _repair(mesh, x, mesh.x, mesh.rings(), device, iterations=200)
    if ep is not None:
        x = hold_ep_cells(
            x,
            ep,
            mesh.x,
            lambda y, rows: _repair(mesh, y, mesh.x, mesh.rings(), device, 60, rows),
            log=log,
        )
    return x


def tissue_crossings(mesh, x, *, k=32, margin=1e-6):
    """``{node: depth in m}`` of tissue boundary nodes strictly inside another tissue's cell.

    The contact sac (labels 60, 61) is left out: it slides on the heart under penalty contact,
    so its overlap with the heart is a contact state and not a crossing of tissues.
    """
    from scipy.spatial import cKDTree

    cells = mesh.cells[~np.isin(mesh.labels, SAC_LABELS)]
    nodes = np.intersect1d(np.unique(mesh.triangles), np.unique(cells))
    v = x[cells]
    inverse = np.linalg.inv((v[:, 1:] - v[:, :1]).transpose(0, 2, 1))
    gradient = np.concatenate((-inverse.sum(1, keepdims=True), inverse), axis=1)
    height = 1.0 / np.linalg.norm(gradient, axis=2)
    k = min(k, len(cells))  # a smaller mesh has no missing neighbors to index
    near = cKDTree(v.mean(1)).query(x[nodes], k=k)[1].reshape(len(nodes), k)
    crossing = {}
    for column in range(near.shape[1]):
        c = near[:, column]
        lam = np.einsum("nij,nj->ni", inverse[c], x[nodes] - v[c, 0])
        all_lam = np.concatenate((1.0 - lam.sum(1, keepdims=True), lam), axis=1)
        inside = (all_lam > margin).all(1) & (cells[c] != nodes[:, None]).all(1)
        depth = (all_lam * height[c]).min(1)
        for i in np.flatnonzero(inside):
            crossing[int(nodes[i])] = max(crossing.get(int(nodes[i]), 0.0), float(depth[i]))
    return crossing


def boundary_crossings(mesh, x):
    """Number of boundary triangle pairs of the tissue cells that properly cross (an edge of one
    through the interior of the other, no shared vertex), by ``diagnostics.mesh_quality``.

    The boundary is the faces held by one cell of the tissue (the contact sac, labels 60 and 61,
    left out as in ``tissue_crossings``). This sees two walls that pass through each other with
    no node of either inside a cell of the other, which ``tissue_crossings`` cannot see: the
    measure of ``joint_remesh.boundary_self_intersections`` in the fit, without PyMeshLab.
    """
    from cardioforger.diagnostics.mesh_quality import surface_self_intersections

    cells = mesh.cells[~np.isin(mesh.labels, SAC_LABELS)]
    faces = cells[:, _CELL_FACES].reshape(-1, 3)
    _, inverse, count = np.unique(
        np.sort(faces, axis=1), axis=0, return_inverse=True, return_counts=True
    )
    boundary = faces[count[inverse.reshape(-1)] == 1]
    return int(surface_self_intersections(x, boundary)[1]["crossing_pairs"])


def quality_gate(
    mesh,
    x,
    *,
    base_crossings=None,
    base_boundary_crossings=None,
    min_mean_ratio=MIN_MEAN_RATIO,
):
    """Numbers of a deformed mesh and the list of failed requirements (empty: accepted)."""
    reference = signed_volumes(mesh.x, mesh.cells)
    volume = signed_volumes(x, mesh.cells)
    ratio = mean_ratio(x, mesh.cells)
    crossings = tissue_crossings(mesh, x)
    base_crossings = tissue_crossings(mesh, mesh.x) if base_crossings is None else base_crossings
    new_depth = [d for node, d in crossings.items() if d > base_crossings.get(node, 0.0) + 1e-6]
    boundary_pairs = boundary_crossings(mesh, x)
    base_boundary_pairs = (
        boundary_crossings(mesh, mesh.x)
        if base_boundary_crossings is None
        else base_boundary_crossings
    )
    report = {
        "boundary_crossing_pairs": boundary_pairs,
        "boundary_crossing_pairs_base": base_boundary_pairs,
        "cells": len(mesh.cells),
        "inverted_cells": int((np.sign(volume) != np.sign(reference)).sum()),
        "volume_ratio_min": float((volume / reference).min()),
        "volume_ratio_max": float((volume / reference).max()),
        "mean_ratio_min": float(ratio.min()),
        "mean_ratio_base_min": float(mean_ratio(mesh.x, mesh.cells).min()),
        "tissue_crossing_nodes": len(crossings),
        "tissue_crossing_nodes_base": len(base_crossings),
        "tissue_crossing_max_new_depth_mm": max(new_depth, default=0.0) * 1e3,
        "cavity_ml": {k: cavity_volume_ml(x, mesh.surface(v)) for k, v in CAVITIES.items()},
        "cavity_ml_base": {
            k: cavity_volume_ml(mesh.x, mesh.surface(v)) for k, v in CAVITIES.items()
        },
    }
    for chamber in ("lv", "rv"):
        report[f"{chamber}_wall"] = thickness_statistics(mesh, x, chamber, reference=mesh.x)
        report[f"{chamber}_wall_base"] = thickness_statistics(mesh, mesh.x, chamber)
    failed = []
    if report["inverted_cells"]:
        failed.append(f"{report['inverted_cells']} inverted cells")
    if report["mean_ratio_min"] < min_mean_ratio:
        failed.append(f"minimum mean ratio {report['mean_ratio_min']:.4f} < {min_mean_ratio}")
    if max(new_depth, default=0.0) > MAX_NEW_CROSSING_M:
        failed.append(f"new tissue crossing {max(new_depth) * 1e3:.2f} mm deep")
    if boundary_pairs > base_boundary_pairs:
        failed.append(
            f"{boundary_pairs - base_boundary_pairs} new boundary triangle crossings "
            f"({boundary_pairs} against {base_boundary_pairs} of the base)"
        )
    return report, failed


# -------------------------------------------------------------------------- material transport
def cell_maps(before, after, cells):
    """Per cell ``G`` with ``after edges = G before edges``."""
    a = (before[cells[:, 1:]] - before[cells[:, :1]]).transpose(0, 2, 1)
    b = (after[cells[:, 1:]] - after[cells[:, :1]]).transpose(0, 2, 1)
    return b @ np.linalg.inv(a)


def polar_rotation(g):
    u, _, vt = np.linalg.svd(g)
    r = u @ vt
    flip = np.linalg.det(r) < 0
    if flip.any():
        u[flip, :, 2] *= -1.0
        r[flip] = u[flip] @ vt[flip]
    return r


def push_frames(frames, g):
    """Orthonormal frames (columns f, s, n) carried by ``g``; handedness is kept."""
    f = np.einsum("eij,ej->ei", g, frames[:, :, 0])
    f /= np.linalg.norm(f, axis=1, keepdims=True)
    s = np.einsum("eij,ej->ei", g, frames[:, :, 1])
    s -= (s * f).sum(1, keepdims=True) * f
    s /= np.linalg.norm(s, axis=1, keepdims=True)
    hand = np.sign(np.linalg.det(frames))
    hand = np.where(hand == 0.0, 1.0, hand)
    n = np.cross(f, s) * hand[:, None]
    return np.stack((f, s, n), axis=2)


def carried_references(source_case, x):
    """Reference shapes and frames of a case whose design state moved to ``x``.

    Returns ``(reference edges, G from the source design state)``: each cell starts at
    ``F' = R F R^T``, ``F`` being its source initial deformation.
    """
    cells = source_case["cells"]
    initial = source_case["initial_position"]
    deformation = np.einsum("eia,eib->eab", initial[cells], source_case["gradient"])
    g = cell_maps(initial, x, cells)
    rotation = polar_rotation(g)
    carried = rotation @ deformation @ rotation.transpose(0, 2, 1)
    edges = (x[cells[:, 1:]] - x[cells[:, :1]]).transpose(0, 2, 1)
    return np.linalg.solve(carried, edges), g


def nodes_of_references(reference, cells, volume, anchors, anchor_positions):
    """Least-squares node positions of cell edges ``reference``; ``anchors`` are prescribed."""
    from scipy import sparse
    from scipy.sparse.linalg import spsolve

    count = len(cells)
    weight = np.cbrt(volume) ** -1.0
    rows = np.repeat(np.arange(count * 3), 2)
    columns = np.empty(count * 6, np.int64)
    columns[0::2] = np.repeat(cells[:, 0], 3)
    columns[1::2] = cells[:, 1:].ravel()
    values = np.empty(count * 6)
    values[0::2] = -np.repeat(weight, 3)
    values[1::2] = np.repeat(weight, 3)
    n = int(cells.max()) + 1
    matrix = sparse.csr_matrix((values, (rows, columns)), shape=(count * 3, n))
    rhs = reference.transpose(0, 2, 1).reshape(-1, 3) * np.repeat(weight, 3)[:, None]
    known = np.zeros(n, bool)
    known[anchors] = True
    free = np.flatnonzero(~known)
    a = matrix[:, free]
    normal = (a.T @ a).tocsc()
    result = np.zeros((n, 3))
    result[anchors] = anchor_positions
    load = rhs - matrix[:, np.flatnonzero(known)] @ anchor_positions
    for k in range(3):
        result[free, k] = spsolve(normal, a.T @ load[:, k])
    return result


# ------------------------------------------------------------------------------ the data version
def load_mesh(data):
    with np.load(Path(data) / "prepared/mechanics/case.npz") as case:
        return Mesh(
            x=case["initial_position"].copy(),
            cells=case["cells"].copy(),
            labels=case["parameters"][:, 10].astype(np.int64),
            triangles=case["triangles"].copy(),
            surface_ids=case["surface_ids"].copy(),
            fixed=case["fixed"].any(1),
        )


def _ep_points(points_mm, mapping, original):
    """EP nodes at their mechanical parents' positions; unmapped nodes are refused."""
    if not mapping["reverse_mapped"].all():
        raise ValueError("Every EP node needs a mechanical parent")
    if len(points_mm) != len(mapping["reverse_points"]):
        raise ValueError("EP points and reverse mapping differ")
    return (original[mapping["reverse_points"]] * mapping["reverse_weights"][..., None]).sum(
        1
    ) * 1e3


def settle_corner_nodes(points_mm, cells, parents, weights, positions, states=(), *, margin=0.1):
    """EP nodes of a single cell moved over that cell's opposite face, at the same height.

    A corner beyond its face gives its row a positive coupling, which drives the node away from
    an arriving wavefront: one such node reached NaN in a stretched mesh. Moving it changes one
    cell and keeps the volume. The node stays an affine combination of the same parents, now
    possibly outside them, so the move is halved wherever it would leave the cell thinner than
    ``EP_MIN_RATIO`` in one of the other mechanical ``states``, and dropped if that does not help.
    Returns new ``points_mm``, ``weights`` for ``positions`` (metres) and a report.
    """
    points = np.array(points_mm, np.float64)
    weights = np.array(weights, np.float64)
    corner = np.bincount(cells.ravel(), minlength=len(points))[cells] == 1
    cell, local = np.nonzero(corner)
    cell, first = np.unique(cell, return_index=True)  # one corner per cell: the rest stays put
    local = local[first]
    apex = cells[cell, local]
    face = cells[cell[:, None], (local[:, None] + np.array([1, 2, 3])) % 4]
    a, u, v = points[face[:, 0]], points[face[:, 1]], points[face[:, 2]]
    u, v = u - a, v - a
    normal = np.cross(u, v)
    normal /= np.linalg.norm(normal, axis=1, keepdims=True)
    height = np.einsum("ij,ij->i", points[apex] - a, normal)
    foot = points[apex] - height[:, None] * normal - a
    uu, uv, vv = (u * u).sum(1), (u * v).sum(1), (v * v).sum(1)
    fu, fv = (foot * u).sum(1), (foot * v).sum(1)
    det = uu * vv - uv**2
    second, third = (vv * fu - uv * fv) / det, (uu * fv - uv * fu) / det
    bary = np.column_stack((1 - second - third, second, third))
    outside = (bary < 0).any(1)
    report = {"corner_nodes": len(apex), "outside": int(outside.sum()), "moved": 0, "kept": 0}
    report["max_move_mm"] = 0.0
    if not outside.any():
        return points, weights, report
    inside = np.maximum(bary[outside], margin)
    inside /= inside.sum(1, keepdims=True)
    chosen, chosen_cells = apex[outside], cells[cell[outside]]
    start = points[chosen]
    target = (
        a[outside]
        + inside[:, 1:2] * u[outside]
        + inside[:, 2:3] * v[outside]
        + height[outside, None] * normal[outside]
    )
    frame = positions[parents[chosen]] * 1e3
    edges = (frame[:, 1:] - frame[:, :1]).transpose(0, 2, 1)

    def image(nodes, position):
        return (position[parents[nodes]] * weights[nodes][..., None]).sum(-2)

    def volumes(position):
        corners = image(chosen_cells, position)
        return np.linalg.det(corners[:, 1:] - corners[:, :1])

    before = weights[chosen].copy()
    fraction = np.ones(len(chosen))
    for _ in range(6):
        moved = start + fraction[:, None] * (target - start)
        rest = np.linalg.solve(edges, (moved - frame[:, 0])[..., None])[..., 0]
        weights[chosen] = np.column_stack((1 - rest.sum(1), rest))
        held = weights[chosen]
        held[fraction == 0] = before[fraction == 0]
        weights[chosen] = held
        original = volumes(positions)
        bad = np.zeros(len(chosen), bool)
        for state in states:
            bad |= volumes(state) / original < EP_MIN_RATIO
        bad &= fraction > 0
        if not bad.any():
            break
        fraction[bad] = np.where(fraction[bad] > 0.1, fraction[bad] / 2, 0.0)
    else:
        fraction[bad] = 0.0
        weights[chosen[bad]] = before[bad]
    moved = start + fraction[:, None] * (target - start)
    points[chosen] = moved
    report["moved"] = int((fraction > 0).sum())
    report["kept"] = int((fraction == 0).sum())
    report["max_move_mm"] = float(np.linalg.norm(moved - start, axis=1).max())
    return points, weights, report


def _ep_frames(points, new_points, cells, frames, chunk=1_000_000):
    out = np.empty_like(frames)
    for start in range(0, len(cells), chunk):
        part = cells[start : start + chunk]
        g = cell_maps(
            np.asarray(points, np.float64),
            np.asarray(new_points, np.float64),
            part,
        )
        out[start : start + chunk] = push_frames(frames[start : start + chunk], g)
    return out


def _ep_reference_gate(ep_vtu, mapping, states):
    """EP cell volumes when their nodes follow the mechanics to each state (a beat needs > 0)."""
    import meshio

    mesh = meshio.read(ep_vtu)
    cells = mesh.get_cells_type("tetra")
    points = np.asarray(mesh.points, np.float64) * 1e-3
    with np.load(Path(mapping) / "mapping.npz") as saved:
        parents, weights = saved["reverse_points"], saved["reverse_weights"]
    start = signed_volumes(points, cells)
    report = {}
    for name, x in states.items():
        ratio = signed_volumes(np.einsum("nk,nkj->nj", weights, x[parents]), cells) / start
        report[f"{name}_inverted"] = int((ratio <= 0).sum())
        report[f"{name}_ratio_min"] = float(ratio.min())
    return report


def scale_conductivity(material_file, materials, factor):
    """Multiply the zero-frequency Kappa of ``materials`` in a material file, anisotropy kept."""
    path = Path(material_file)
    lines = path.read_text().splitlines()
    kappa, inherited, current, out = {}, {}, None, []
    for line in lines:
        text = line.strip()
        match = re.match(r"\[.*?\s+(\d+)\s+\d+\]", text)
        if match:
            current = int(match[1])
        elif current is not None and re.fullmatch(r"#\d+", text):
            kappa[current] = kappa[int(text[1:])]
            inherited[current] = True
        elif current is not None and text.split()[:1] == ["Kappa"]:
            kappa[current] = float(text.split()[2])
            inherited[current] = False
            if current in materials:
                line = f"Kappa 0 {kappa[current] * factor:.8g}"
        out.append(line)
        if inherited.get(current) and re.fullmatch(r"#\d+", text) and current in materials:
            out.append(f"Kappa 0 {kappa[current] * factor:.8g}")
    if set(materials) - set(kappa):
        raise ValueError(f"Materials missing from {path}: {sorted(set(materials) - set(kappa))}")
    path.unlink(missing_ok=True)  # the copy may be a link to the base's file
    path.write_text("\n".join(out) + "\n")


def _right_orifice_gate(data):
    """The right shell hydraulics need each orifice below its native area, which a variant keeps:
    refuse here, before a seed is spent on a heart that cannot start."""
    data = Path(data)
    settings = (data / "source/JPhys/settings/ultrasound_IV.xml").read_text()
    for valve, tag in (("tricuspid", "RavValveAreaRef"), ("pulmonary", "PulArtValveAreaRef")):
        native = float(re.search(rf"<{tag}>\s*([0-9.eE+-]+)\s*</{tag}>", settings).group(1))
        with np.load(data / f"prepared/ring-valves/{valve}.npz") as saved:
            area = float(saved["disk_area_m2"]) * 1e4
        if area >= native:
            raise ValueError(
                f"The {valve} orifice ({area:.2f} cm2) reaches its native area ({native:.1f} cm2)"
            )


def prepare_shape_variant(base, output, spec, *, workers=8, device="cpu", log=print):
    """Write ``output``: data version ``base`` with the geometry of ``spec`` (see the module)."""
    import meshio

    from cardioforger.core import ep_canonical as ec
    from cardioforger.core import fibre_code
    from cardioforger.core import hand_mesh as hm
    from cardioforger.core import root_continuity as rc
    from cardioforger.core.case import prepare_case
    from cardioforger.core.data_identity import version_identity
    from cardioforger.core.main_preparation import (
        MANIFEST,
        _files_sha256,
        _preparation_hashes,
        portable_path,
        read_main_manifest,
    )
    from cardioforger.flow.coarse_flow_geometry import (
        prepare_left_heart_boundaries_orifice_disks,
        save_coarse_flow_geometry,
    )

    start = time.perf_counter()
    base, output = Path(base).resolve(), Path(output).resolve()
    if output.exists():
        raise FileExistsError(f"Use a fresh output directory: {output}")
    record = read_main_manifest(base)
    if record.get("shape_variant"):
        raise ValueError("Build a variant from its unvaried base (the parameters compose there)")
    mesh = load_mesh(base)
    with np.load(base / "prepared/mechanics/case.npz") as saved:
        source_case = dict(saved)
    source = rc.read_tetgen(base)
    log(f"Deforming: {json.dumps(spec.to_dict())}")
    ep = EpCells.load(base)
    x = deform(mesh, spec, device=device, log=log, ep=ep)
    quality, failed = quality_gate(mesh, x)
    log(quality)
    if failed:
        raise RuntimeError(f"Variant rejected by the geometry gate: {failed}")

    stage = output.with_name(f".{output.name}.preparing-{uuid4().hex}")
    skip = {f"prepared/{name}" for name in (*ec.REGENERATED_PREPARED, *OWN_PREPARED)}
    skip.add("scenarios")

    def ignore(folder, names):
        relative = Path(folder).relative_to(base)
        return [
            name
            for name in names
            if (relative / name).as_posix() in skip
            or ((Path(folder) / name).is_symlink() and relative == Path("."))
        ]

    log("Copying the base")
    shutil.copytree(base, stage, ignore=ignore, symlinks=True)
    target, prepared = stage / "source/JPhys", stage / "prepared"
    if spec.la_conductivity_factor != 1.0:
        scale_conductivity(
            target / "materialFiles/materialIntra.def",
            LA_CONDUCTION_MATERIALS,
            spec.la_conductivity_factor,
        )

    log("Node states, frames and reference shapes")
    reference, _ = carried_references(source_case, x)
    volume = np.abs(np.linalg.det(reference)) / 6.0
    if (np.linalg.det(reference) <= 0).any():
        raise RuntimeError("A carried reference shape is not positively oriented")
    fixed = np.flatnonzero(mesh.fixed)
    unloaded = nodes_of_references(
        reference, mesh.cells, volume, fixed, source_case["nodes"][fixed] + (x - mesh.x)[fixed]
    )
    # the same cells must stay valid in the unloaded state, whose shapes are the reference edges
    unloaded = hold_ep_cells(
        improve_mesh(
            unloaded,
            None,
            mesh.cells,
            fixed,
            iterations=200,
            device=device,
            reference_edges=reference,
            keep_size=False,
        ),
        ep,
        source_case["nodes"],
        lambda y, rows: improve_mesh(
            y,
            None,
            mesh.cells,
            fixed,
            iterations=60,
            device=device,
            reference_edges=reference,
            keep_size=False,
            ep_rows=rows,
            ep_reference=source_case["nodes"],
        ),
        log=log,
    )
    # ``original`` keeps its small offset from the design state, carried by the local map
    offset = source["states"]["original"] - source["states"]["inflated"]
    # the offset is the base's, so it can fold an EP cell that the design state holds open
    frozen = np.union1d(fixed, mesh.rings())
    original = hold_ep_cells(
        x + offset,
        ep,
        source["states"]["original"],
        lambda y, rows: improve_mesh(
            y,
            source["states"]["original"],
            mesh.cells,
            frozen,
            pin=np.unique(mesh.triangles),
            iterations=60,
            device=device,
            ep_rows=rows,
            ep_reference=source["states"]["original"],
        ),
        log=log,
    )
    states = {"original": original, "unloaded": unloaded, "inflated": x}
    g_original = cell_maps(source["states"]["original"], states["original"], source["cells"])
    bases = push_frames(source["bases"].transpose(0, 2, 1), g_original).transpose(0, 2, 1)
    rc.write_tetgen(
        target / "tetgen",
        {**source, "states": states, "bases": bases},
        base / "source/JPhys/tetgen",
    )

    log("Mechanics case")
    prepare_case(target / "settings/ultrasound_IV.xml", prepared / "mechanics")
    case_path = prepared / "mechanics/case.npz"
    with np.load(case_path) as saved:
        case = dict(saved)
    if not np.array_equal(case["cells"], source_case["cells"]):
        raise RuntimeError("The variant changed the cells")
    inverse = np.linalg.inv(reference)
    case["gradient"] = np.concatenate((-inverse.sum(1)[:, None], inverse), axis=1)
    case["volume"] = volume
    g_reference = cell_maps_from_reference(source_case, reference)
    case["basis"] = push_frames(source_case["basis"], g_reference)
    np.savez(case_path, **case)

    log("EP nodes follow their parents, frames follow the tissue")
    fine = meshio.read(base / "source/JPhys/geoFiles/EP.vtu")
    ep_cells = fine.get_cells_type("tetra").astype(np.int64)
    material = np.asarray(fine.cell_data["Material"][0])
    points = np.asarray(fine.points, np.float64)
    del fine
    with np.load(base / "prepared/mapping/mapping.npz") as saved:
        mapping = {k: saved[k] for k in ("reverse_points", "reverse_weights", "reverse_mapped")}
    # exactly the parents' image: the hand-edited base leaves nodes up to 1.9 mm from theirs, and
    # carrying that offset unchanged folds thin cells once the parents compress
    new_points = _ep_points(points, mapping, states["original"])
    codes = np.load(base / "prepared/feedback" / fibre_code.CODE_FILE)
    frames = fibre_code.decode(codes)
    # against the parents' image of the base: the base's own nodes are up to 1.9 mm from it
    base_image = _ep_points(points, mapping, source["states"]["original"])
    frames = _ep_frames(base_image, new_points, ep_cells, frames)
    ep_inverted = int((signed_volumes(new_points, ep_cells) <= 0).sum()) - int(
        (signed_volumes(base_image, ep_cells) <= 0).sum()
    )
    if ep_inverted > 0:
        raise RuntimeError(f"{ep_inverted} EP cells inverted by the variant")
    # after the frames: the local map of a settled corner is not a motion of the tissue
    new_points, mapping["reverse_weights"], corners = settle_corner_nodes(
        new_points,
        ep_cells,
        mapping["reverse_points"],
        mapping["reverse_weights"],
        states["original"],
        (states["unloaded"], states["inflated"]),
    )
    log(corners)
    carried = tempfile.TemporaryDirectory(dir=output.parent, prefix=f".{output.name}.mapping-")
    shutil.copytree(base / "prepared/mapping", carried.name, dirs_exist_ok=True)
    with np.load(base / "prepared/mapping/mapping.npz") as saved:
        np.savez(
            Path(carried.name) / "mapping.npz",
            **{**saved, "reverse_weights": mapping["reverse_weights"]},
        )
    rotations = frames.copy()
    left = np.linalg.det(rotations) < 0
    rotations[left, :, 2] *= -1.0
    new_codes = fibre_code.encode(rotations)
    new_points = new_points.astype(np.float32)
    del frames, rotations, codes

    log("EP and its dependants")
    tolerance = record["root_continuity"]["ep_reverse_mapping_tolerance"]["value"]
    regenerated = ec.regenerate_ep(
        stage,
        new_points,
        ep_cells,
        material,
        new_codes,
        tolerance,
        fill=True,
        workers=workers,
        log=log,
        mapping=carried.name,
    )
    log("EP collapse rules")
    ep_gate = _ep_reference_gate(target / "geoFiles/EP.vtu", carried.name, states)
    carried.cleanup()
    log(ep_gate)
    if ep_gate["unloaded_inverted"] or ep_gate["inflated_inverted"] or ep_gate["original_inverted"]:
        raise RuntimeError(f"EP cells invert in a mechanical reference state: {ep_gate}")
    log("Coarse flow and valve records")
    flow = prepare_left_heart_boundaries_orifice_disks(prepared / "mechanics")
    save_coarse_flow_geometry(prepared / "coarse-flow.npz", flow)
    valves_report = hm._reindex_valves(base / "prepared", prepared, np.arange(len(mesh.x)))

    suffix = f"+{VERSION}-{spec.sha256()[:12]}"
    report = {
        "version": VERSION,
        "spec": spec.to_dict(),
        "spec_sha256": spec.sha256(),
        "geometry": quality,
        "ep": regenerated,
        "ep_gate": ep_gate,
        "ep_corners": corners,
        "valves": valves_report,
        "coarse_flow_fingerprint": flow.fingerprint(),
        "source": str(base),
        "source_manifest_sha256": file_sha256(base / MANIFEST),
    }
    (stage / REPORT).write_text(json.dumps(report, indent=1, default=float) + "\n")
    (stage / SPEC_FILE).write_text(json.dumps(spec.to_dict(), indent=1) + "\n")
    shutil.copy2(base / MANIFEST, stage / f"source-{MANIFEST}")
    files = _files_sha256(stage)
    manifest = dict(record)
    valves = json.loads((prepared / "valves/valves.json").read_text())["valves"]
    manifest.update(
        model=record["model"] + suffix,
        anatomy=record["anatomy"] + suffix,
        source_data=portable_path(base),
        source_model=record["model"],
        source_manifest_sha256=report["source_manifest_sha256"],
        preparation_staging_directory=portable_path(stage),
        workers=workers,
        preparation_sha256=_preparation_hashes(),
        files_sha256=files,
        root_continuity={
            **record["root_continuity"],
            "case_sha256": files["prepared/mechanics/case.npz"],
            "aortic_definition_fingerprint": next(
                v["fingerprint"] for v in valves if v["name"] == "aortic"
            ),
        },
        shape_variant={
            "version": VERSION,
            "status": "unqualified",
            "label": spec.label(),
            "base_data_identity": version_identity(base)["identity"],
            "report": REPORT,
            "spec_sha256": spec.sha256(),
        },
    )
    (stage / MANIFEST).write_text(json.dumps(manifest, indent=2) + "\n")
    stage.rename(output)
    log("Ring-fit shell valves")
    try:
        # A general mode moves the aortic ring, and with it the roll the mesher accepts.
        with np.load(output / "prepared/mechanics/case.npz", allow_pickle=True) as case:
            offset = hm.working_aortic_roll_offset(case)
        report["aortic_roll_offset_deg"] = offset
        report["ring_valves"] = hm.prepare_ring_valves(output, aortic_roll_offset_deg=offset)
        _right_orifice_gate(output)
    except Exception:
        # Kept for diagnosis, under a name nothing would load as a prepared version.
        output.rename(output.with_name(f".{output.name}.failed-{uuid4().hex}"))
        raise
    report["wall_s"] = round(time.perf_counter() - start, 1)
    (output / REPORT).write_text(json.dumps(report, indent=1, default=float) + "\n")
    log({"shape_variant_wall_s": report["wall_s"]})
    return report


def cell_maps_from_reference(source_case, reference):
    """``G`` from the source reference shape to the new one: the fibers' map."""
    gradient = source_case["gradient"][:, 1:, :]  # d N_k / d X of nodes 1-3 = inv(edges) rows
    return np.einsum("eij,ejk->eik", reference, gradient)
