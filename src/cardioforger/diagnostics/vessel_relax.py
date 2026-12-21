"""Bend-averse relaxation of vessel centerlines that follow a moving wall.

A vessel drawn on a beating heart is first carried: every centerline point is given a target
(the point's seated height above the epicardium, say) by whatever binding the caller uses. The
targets inherit every wrinkle of the wall, so a thick trunk crumples where the wall folds. Real
vessels are tethered to the wall but are beams: they resist bending in proportion to the fourth
power of their calibre and slide a little over the myocardium. :class:`Skeleton` finds, for the
targets of one frame, the centerline that minimizes

* an anchor to the target, firm along the wall normal (the vessel keeps its height over the
  surface) and soft along the surface (it may slide), clamped where the caller says a node
  follows a fixed pose (a vein end in a bore, an arterial stem on the aortic root);
* a bending penalty on the change of the discrete curvature vector from the vessel's own
  reference course carried by the wall's deformation gradient (natural course and branchings are
  kept, new kinks are resisted), with stiffness ``r^4`` so that the bend length, the distance
  over which the line refuses to follow a wiggle of the wall, is ``bend_length_radii`` radii
  whatever the calibre. At a junction the parent and its most aligned continuation bend as one
  line;
* a weak penalty on the change of each segment's vector from the target's (stretch and angle at
  junctions); length change is reported, not forbidden.

The problem is a linear least-squares one with a constant part (bending, stretch) and a per-frame
part (the anchors, which depend on the wall normal): a sparse solve of ``3 n`` unknowns, with no
dependence on any other frame, and exact for any affine motion (zero energy at the carried
targets). Nothing here knows about the viewer or the heart mesh.
"""

from collections import defaultdict
from dataclasses import asdict, dataclass

import numpy as np
import scipy.sparse as sparse
import scipy.sparse.linalg as sparse_linalg
from scipy.interpolate import CubicSpline


@dataclass(frozen=True)
class RelaxConfig:
    """The parameters of the relaxation; the defaults are what the viewer uses."""

    bend_length_radii: float = 4.0  # distance over which a wiggle of the wall is refused, in radii
    normal_ratio: float = 25.0  # anchor along the wall normal over anchor along the surface
    stretch_length_radii: float = 2.0  # smoothing length of the target-relative edge spring
    clamp: float = 1000.0  # anchor of a fully clamped node, over the soft anchor
    floor_fraction: float = 0.9  # a node stays above this of min(seated height, radius)
    rest_max_kr: float = 0.5  # the smoothed rest course turns by at most this many radii^-1
    rest_length_radii: float = 2.0  # first smoothing length of the rest course, in radii
    rest_iterations: int = 10  # stiffening rounds until the bound holds
    separate_trees: bool = False  # artery-vein separation (separate); not adopted, see EVIDENCE

    def identity(self):
        """The values that decide the geometry, for cache keys."""
        return asdict(self)


@dataclass
class Relaxed:
    """The relaxed centerline of one frame and what it took to get there."""

    position: np.ndarray  # (n, 3) relaxed nodes
    slide: np.ndarray  # (n,) distance of the relaxed node from its target
    projected: np.ndarray  # (n,) bool: pushed back out of the wall after the solve


def unit(v, eps=1e-12):
    n = np.linalg.norm(v, axis=-1, keepdims=True)
    return v / np.maximum(n, eps)


def through_pair(points, radius, node, neighbours):
    """The two branches the trunk runs through at a junction: the largest calibres that do not
    fold back on each other (so the trunk keeps its radius across it), else the most opposed
    pair. Returns two members of ``neighbours``."""
    neighbours = list(neighbours)
    directions = unit(np.asarray(points)[neighbours] - np.asarray(points)[node])
    gram = directions @ directions.T
    radii = np.asarray(radius)[neighbours]
    best = None
    for i in range(len(neighbours)):
        for j in range(i + 1, len(neighbours)):
            if gram[i, j] < -0.3:
                score = (round(float(min(radii[i], radii[j])), 6), -float(gram[i, j]))
                if best is None or score > best[0]:
                    best = (score, i, j)
    if best is None:
        i, j = np.unravel_index(np.argmin(gram), gram.shape)
        return neighbours[i], neighbours[j]
    return neighbours[best[1]], neighbours[best[2]]


class Skeleton:
    """Reference course of one tree's relaxed line and the constant part of its energy.

    ``points`` (n, 3) mm, ``radius`` (n,) mm and ``edges`` (e, 2) rows describe the line as drawn
    (a decimated graph: ends, junctions and nodes about a radius apart).
    """

    def __init__(self, points, radius, edges, config=None):
        self.config = config or RelaxConfig()
        self.points = np.asarray(points, float)
        self.radius = np.asarray(radius, float)
        self.edges = np.asarray(edges, int).reshape(-1, 2)
        n = len(self.points)
        self.n = n
        adjacent = defaultdict(list)
        for a, b in self.edges.tolist():
            adjacent[a].append(b)
            adjacent[b].append(a)
        self.adjacent = adjacent
        self.degree = np.array([len(adjacent[i]) for i in range(n)])
        length = np.linalg.norm(
            self.points[self.edges[:, 0]] - self.points[self.edges[:, 1]], axis=1
        )
        mean_radius = 0.5 * (self.radius[self.edges[:, 0]] + self.radius[self.edges[:, 1]])
        # a very short segment (junction beside an end) must not make the operators stiff
        self.length = np.maximum(length, 0.25 * mean_radius)
        tributary = np.zeros(n)
        np.add.at(tributary, self.edges[:, 0], 0.5 * self.length)
        np.add.at(tributary, self.edges[:, 1], 0.5 * self.length)
        self.tributary = np.maximum(tributary, 0.1 * self.radius)
        self._build_bending()
        self._build_stretch(mean_radius)
        self.constant = (
            sparse.kron(self.bending + self.stretch, sparse.identity(3), format="csr")
        ).tocsr()

    # ------------------------------------------------------------------------ constant part

    def _build_bending(self):
        """Second-difference operator over each (previous, node, next) of a line."""
        rows, previous, middle, following = [], [], [], []
        for i in range(self.n):
            neighbours = self.adjacent[i]
            if len(neighbours) < 2:
                continue
            if len(neighbours) == 2:
                a, b = neighbours
            else:  # the way through a junction is the trunk
                a, b = through_pair(self.points, self.radius, i, neighbours)
            previous.append(a)
            middle.append(i)
            following.append(b)
            rows.append(len(rows))
        self.triplet = np.array([previous, middle, following], dtype=int).reshape(3, -1)
        a, i, b = self.triplet
        la = np.maximum(
            np.linalg.norm(self.points[i] - self.points[a], axis=1), 0.25 * self.radius[i]
        )
        lb = np.maximum(
            np.linalg.norm(self.points[b] - self.points[i], axis=1), 0.25 * self.radius[i]
        )
        ca, cb = 2.0 / (la * (la + lb)), 2.0 / (lb * (la + lb))
        t = len(i)
        rows = np.repeat(np.arange(t), 3)
        columns = np.stack((a, i, b), axis=1).ravel()
        values = np.stack((ca, -(ca + cb), cb), axis=1).ravel()
        self.curvature_operator = sparse.coo_matrix((values, (rows, columns)), (t, self.n)).tocsr()
        # beam on an elastic foundation: bend length^4 = stiffness / anchor, stiffness ~ r^4
        stiffness = (self.config.bend_length_radii * self.radius[i]) ** 4
        self.bend_weight = self.tributary[i] * stiffness
        self.curvature0 = self.curvature_operator @ self.points
        self.bending = (
            self.curvature_operator.T @ sparse.diags(self.bend_weight) @ self.curvature_operator
        ).tocsr()

    def _build_stretch(self, mean_radius):
        """Spring on each segment's vector relative to the target's (a Laplacian of the slide)."""
        e = len(self.edges)
        rows = np.repeat(np.arange(e), 2)
        incidence = sparse.coo_matrix(
            (np.tile([-1.0, 1.0], e), (rows, self.edges.ravel())), (e, self.n)
        ).tocsr()
        weight = (self.config.stretch_length_radii * mean_radius) ** 2 / self.length
        self.incidence = incidence
        self.stretch = (incidence.T @ sparse.diags(weight) @ incidence).tocsr()

    # --------------------------------------------------------------------- per-frame solve

    def anchors(self, normals, clamp):
        """The (n, 3, 3) anchor blocks: firm along the normal, soft along the surface."""
        c = self.config
        normals = np.asarray(normals, float)
        has_normal = np.linalg.norm(normals, axis=1) > 0.5
        outer = normals[:, :, None] * normals[:, None, :]
        eye = np.eye(3)[None]
        free = np.where(
            has_normal[:, None, None],
            (eye - outer) + c.normal_ratio * outer,
            c.normal_ratio * eye,
        )
        w = np.asarray(clamp, float)[:, None, None]
        return self.tributary[:, None, None] * ((1.0 - w) * free + w * c.clamp * eye)

    def reweight(self, scale):
        """Multiply the bending stiffness of each (previous, node, next) by ``scale`` (t,)."""
        self.bend_weight = self.bend_weight * np.asarray(scale, float)
        self.bending = (
            self.curvature_operator.T @ sparse.diags(self.bend_weight) @ self.curvature_operator
        ).tocsr()
        self.constant = (
            sparse.kron(self.bending + self.stretch, sparse.identity(3), format="csr")
        ).tocsr()

    def solve(self, targets, normals, gradients, clamp, rest=True):
        """Minimizer of the energy for one frame: (n, 3) nodes.

        ``targets`` (n, 3) carried positions, ``normals`` (n, 3) wall normals (zero where there is
        no wall to follow), ``gradients`` (n, 3, 3) the wall's deformation gradient at each node,
        ``clamp`` (n,) 0..1 weight with which a node is held at its target.
        """
        targets = np.asarray(targets, float)
        blocks = self.anchors(normals, clamp)
        n = self.n
        base = 3 * np.arange(n)[:, None, None]
        rows = np.broadcast_to(base + np.arange(3)[None, :, None], (n, 3, 3)).ravel()
        columns = np.broadcast_to(base + np.arange(3)[None, None, :], (n, 3, 3)).ravel()
        matrix = (
            self.constant + sparse.coo_matrix((blocks.ravel(), (rows, columns)), (3 * n,) * 2)
        ).tocsc()
        wanted = np.einsum("tij,tj->ti", gradients[self.triplet[1]], self.curvature0)
        if not rest:  # smoothing: the curvature itself is penalized, not its change
            wanted = np.zeros_like(wanted)
        rhs = (
            np.einsum("nij,nj->ni", blocks, targets)
            + self.curvature_operator.T @ (self.bend_weight[:, None] * wanted)
            + self.stretch @ targets
        )
        return sparse_linalg.splu(matrix).solve(rhs.reshape(-1)).reshape(n, 3)

    def relax(self, targets, normals, gradients, clamp, foot=None, seated_height=None):
        """:meth:`solve`, then push nodes that sank below the wall back out along its normal.

        ``foot`` (n, 3) is the point of the wall below each target and ``seated_height`` (n,) the
        height the vessel had over it at seating; both optional (no projection without them).
        """
        x = self.solve(targets, normals, gradients, clamp)
        projected = np.zeros(self.n, bool)
        if foot is not None and seated_height is not None:
            # only a node that sat above the wall is held above it: a node inside a bore (seated
            # below the surface, clamped) belongs where the clamp put it
            held = (np.linalg.norm(normals, axis=1) > 0.5) & (seated_height > 0) & (clamp < 0.5)
            floor = self.config.floor_fraction * np.minimum(seated_height, self.radius)
            height = np.einsum("ni,ni->n", x - foot, normals)
            projected = held & (height < floor)
            x[projected] += (floor - height)[projected, None] * normals[projected]
        return Relaxed(x, np.linalg.norm(x - targets, axis=1), projected)


# ---------------------------------------------------------------------------------- rest course


def smooth_rest(points, radius, edges, normals, clamp, config=None):
    """Smooth a generated centerline so that no node turns by more than ``rest_max_kr`` / radius.

    The generated courses of a skeleton follow the facets of the mesh they were fitted on, with
    kinks of several curvature-radii; the thickest vessels are the least willing to turn. The
    line is
    the minimizer of the relaxation's energy with the curvature itself penalized (stiffness
    ``r^4``, first smoothing length ``rest_length_radii`` radii), tied to the generated points
    softly along the wall and firmly along its normal, with ``clamp`` (n,) holding junctions,
    ends and fixed poses; where the bound still fails the stiffness of that node and its
    neighbors is raised and the line solved again. Returns ``(points, report)``; the report
    has the curvature-radius before and after and the largest displacement.
    """
    config = config or RelaxConfig()
    start = np.asarray(points, float)
    skeleton = Skeleton(
        start, radius, edges, RelaxConfig(bend_length_radii=config.rest_length_radii)
    )
    eye = np.tile(np.eye(3), (skeleton.n, 1, 1))
    before = curvature_radius(start, skeleton)
    x = start
    rounds = 0
    for _ in range(config.rest_iterations + 1):
        x = skeleton.solve(start, normals, eye, clamp, rest=False)
        kr = curvature_radius(x, skeleton)
        bad = kr > config.rest_max_kr
        if not bad.any():
            break
        rounds += 1
        a, i, b = skeleton.triplet
        hit = bad[i]
        raise_ = np.ones(len(i))
        raise_[hit] = 6.0
        near = np.zeros(skeleton.n, bool)
        near[a[hit]] = near[b[hit]] = True
        raise_[near[i] & ~hit] = 2.0
        skeleton.reweight(raise_)
    x = respace(x, start, skeleton.edges, clamp)
    after = curvature_radius(x, skeleton)
    report = {
        "kr_before_max": float(before.max()),
        "kr_after_max": float(after.max()),
        "rounds": rounds,
        "nodes_over": int((after > config.rest_max_kr + 1e-9).sum()),
        "displacement_mm": np.linalg.norm(x - start, axis=1),
    }
    return x, report


def respace(points, original, edges, clamp):
    """``points`` (a smoothed line) with its free nodes slid along it back to the spacing they had
    in ``original``.

    Smoothing shortens a bent line and so bunches its nodes toward a held end: rings a fraction
    of their radius apart overlap on the inside of the bend and pinch the tube. Along every run
    of free nodes between two held ones (a junction, an end or a clamped node) the nodes are put
    back at the arc-length fractions of the original run, on the cubic through the smoothed
    nodes.
    """
    points, original = np.asarray(points, float), np.asarray(original, float)
    n = len(points)
    adjacent = defaultdict(list)
    for a, b in np.asarray(edges, int).reshape(-1, 2).tolist():
        adjacent[a].append(b)
        adjacent[b].append(a)
    held = np.array([len(adjacent[i]) != 2 for i in range(n)]) | (np.asarray(clamp) > 0.5)
    out = points.copy()
    done = set()
    for start in np.flatnonzero(held):
        for first in adjacent[int(start)]:
            if held[first] or (int(start), first) in done:
                continue
            run, previous, current = [int(start)], int(start), first
            while not held[current]:
                run.append(current)
                previous, current = current, next(v for v in adjacent[current] if v != previous)
            run.append(current)
            done.add((current, run[-2]))
            if len(run) < 4:
                continue
            fraction = np.concatenate(
                ([0.0], np.cumsum(np.linalg.norm(np.diff(original[run], axis=0), axis=1)))
            )
            if fraction[-1] < 1e-9:
                continue
            fraction = fraction / fraction[-1]
            smooth = np.cumsum(np.linalg.norm(np.diff(points[run], axis=0), axis=1))
            arc = np.concatenate(([0.0], smooth))
            curve = CubicSpline(arc, points[run], bc_type="natural")
            out[run[1:-1]] = curve(fraction[1:-1] * arc[-1])
    return out


# ---------------------------------------------------------------------------------- measures


def line_samples(points, radius, edges, step=None):
    """Points on a centerline graph: its nodes, and points along every edge at most ``step`` mm
    apart (the edge midpoint when ``step`` is None). Returns (points, radius, node a, node b);
    a node sample has both its nodes equal."""
    points, radius = np.asarray(points, float), np.asarray(radius, float)
    edges = np.asarray(edges, int).reshape(-1, 2)
    out = [points], [radius], [np.arange(len(points))], [np.arange(len(points))]
    for a, b in edges:
        length = float(np.linalg.norm(points[b] - points[a]))
        count = 1 if step is None else max(int(np.ceil(length / step)) - 1, 0)
        for k in range(1, count + 1):
            w = k / (count + 1) if step is not None else 0.5
            out[0].append((1 - w) * points[a] + w * points[b])
            out[1].append(np.array([(1 - w) * radius[a] + w * radius[b]]))
            out[2].append(np.array([a]))
            out[3].append(np.array([b]))
    return (
        np.vstack([np.atleast_2d(x) for x in out[0]]),
        np.concatenate(out[1]),
        np.concatenate(out[2]),
        np.concatenate(out[3]),
    )


def wall_overlaps(points_a, radius_a, edges_a, points_b, radius_b, edges_b, step=0.25):
    """(count, deepest mm) of the samples of line A whose wall (radius) reaches into line B's
    (the sum of both radii exceeds the distance between their centerlines). Dense sampling."""
    from scipy.spatial import cKDTree

    pa, ra, _, _ = line_samples(points_a, radius_a, edges_a, step)
    pb, rb, _, _ = line_samples(points_b, radius_b, edges_b, step)
    distance, nearest = cKDTree(pb).query(pa)
    depth = ra + rb[nearest] - distance
    inside = depth > 0
    return int(inside.sum()), float(depth.max()) if inside.any() else 0.0


SPREAD_PASSES = 6
SPREAD_DECAY = 0.8


def separate(
    points, radius, edges, normals, fixed, other_points, other_radius, other_edges, yield_ties
):
    """Move a line off another line it overlaps: where the sum of the two radii exceeds the
    distance between the centerlines, the thinner line (this one when ``yield_ties`` and the
    radii are equal) is displaced just far enough, outward along the wall normal, or, when the
    other line lies outward of it, sideways away from that line; the displacement is spread
    to the neighboring nodes at half size so the line does not kink. Nodes with ``fixed`` above
    0.5 (clamped at a bore or stem) stay. Returns the new points (the same array when nothing
    overlaps)."""
    from scipy.spatial import cKDTree

    n = len(points)
    pa, ra, ia, ib = line_samples(points, radius, edges, 1.0)
    pb, rb, _, _ = line_samples(other_points, other_radius, other_edges, 1.0)
    pairs = cKDTree(pa).sparse_distance_matrix(
        cKDTree(pb), float(ra.max() + rb.max()), output_type="ndarray"
    )
    k, j = pairs["i"], pairs["j"]
    w = pa[k] - pb[j]
    gap = np.linalg.norm(w, axis=1)
    total = ra[k] + rb[j]
    yields = (ra[k] < rb[j]) | (yield_ties & (ra[k] == rb[j]))
    hit = yields & (gap < total) & (gap > 0)
    if not hit.any():
        return points
    k, j, w, gap, total = k[hit], j[hit], w[hit], gap[hit], total[hit]
    nrm = unit(normals[ia[k]] + normals[ib[k]])
    has_normal = np.linalg.norm(nrm, axis=1) > 0.5
    along = (w * nrm).sum(1)
    outward = has_normal & (along >= 0.0)
    side = unit(w - along[:, None] * nrm)
    side = np.where(has_normal[:, None], side, unit(w))
    direction = np.where(outward[:, None], nrm, side)
    along_d = (w * direction).sum(1)
    t = -along_d + np.sqrt(np.maximum(along_d**2 + total**2 - gap**2, 0.0))
    step = np.minimum(t, 2.0 * total)[:, None] * direction
    disp = np.zeros((n, 3))
    length = np.linalg.norm(step, axis=1)
    order = np.argsort(length)  # the largest push of a node is assigned last, so it stays
    for node_of in (ia, ib):
        disp[node_of[k[order]]] = step[order]
    free = np.asarray(fixed) <= 0.5
    disp[~free] = 0.0
    edge = np.asarray(edges, int).reshape(-1, 2)
    src = np.r_[edge[:, 0], edge[:, 1]]
    dst = np.r_[edge[:, 1], edge[:, 0]]
    for _ in range(SPREAD_PASSES):
        # the push tapers along the line: a neighbor takes SPREAD_DECAY of the largest push next
        # to it (its direction too), so the line bends gently instead of kinking at the node
        size = np.linalg.norm(disp, axis=1)
        order = np.argsort(size[src])
        best = np.full(n, -1)
        best[dst[order]] = src[order]  # the largest neighbor is assigned last
        has = best >= 0
        pushed = np.zeros_like(disp)
        pushed[has] = SPREAD_DECAY * disp[best[has]]
        take = free & (np.linalg.norm(pushed, axis=1) > size)
        disp = np.where(take[:, None], pushed, disp)
    return points + disp


def turning_angles(points, skeleton):
    """Turn (rad) between the two segments at each node of a line (0 at ends, junction sides)."""
    a, i, b = skeleton.triplet
    u = unit(points[i] - points[a])
    v = unit(points[b] - points[i])
    turn = np.zeros(skeleton.n)
    turn[i] = np.arccos(np.clip((u * v).sum(1), -1.0, 1.0))
    return turn


def curvature_radius(points, skeleton):
    """Curvature times radius at each node (1 means adjacent rings touch): turn / arc * radius."""
    a, i, b = skeleton.triplet
    arc = 0.5 * (
        np.linalg.norm(points[i] - points[a], axis=1)
        + np.linalg.norm(points[b] - points[i], axis=1)
    )
    out = np.zeros(skeleton.n)
    out[i] = turning_angles(points, skeleton)[i] / np.maximum(arc, 1e-9) * skeleton.radius[i]
    return out


def minimal_rotation(source, target, vectors):
    """Rotate ``vectors`` by the smallest rotation taking unit ``source`` onto unit ``target``."""
    axis = np.cross(source, target)
    sine = np.linalg.norm(axis, axis=1, keepdims=True)
    cosine = np.einsum("ij,ij->i", source, target)[:, None]
    k = axis / np.maximum(sine, 1e-12)
    rotated = (
        vectors * cosine
        + np.cross(k, vectors) * sine
        + k * np.einsum("ij,ij->i", k, vectors)[:, None] * (1.0 - cosine)
    )
    return np.where(sine > 1e-9, rotated, vectors)
