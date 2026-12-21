"""Evaluate the stock mesh-guard finite differences on affected tetrahedra.

The star evaluation is a speed-up of ``morph_clean.guard_quality`` that keeps SciPy's optimizer and
objective formula, and each cell's measure is computed by the same functions. It is NOT
bit-identical to the full-array evaluation: the objective values of single-coordinate samples are
assembled from the incident tetrahedra and the lumps of stars, and the last bits differ from the
reductions over the full arrays. On the case 250 fat stage this moved 11 of 69,451 nodes by at most
2.5e-8 mm (the cells are the same) and with them the hashes of the fat, the assembled mesh and the
pad. A recipe that must reproduce results made by the full evaluation names it
(``guard_finite_differences: "full"``, ``morph_clean.GUARD_FINITE_DIFFERENCES``); the default is
the star evaluation.

``batched`` (``GuardStar.perturbed_values``, ``minimise_batched``) is the ``full`` evaluation
computed in batches: the perturbed stars of all coordinates of one gradient are evaluated in a few
vectorized calls and L-BFGS-B gets the gradient as its ``jac``. Every penalty array of a perturbed
star is the base array with the entries of the star replaced, summed again like the full evaluation
sums it, so the gradient equals the one of ``full`` bit for bit (checked on every patch of two real
repairs); ``stars`` is the approximate evaluation, the last bits of rare coordinates differ."""

import numpy as np
import scipy

from cardioforger.diagnostics.mesh_quality import repair_measures, signed_tet_volumes

LBFGSB_MAXFUN = 15000
"""SciPy's default ``maxfun`` of L-BFGS-B. It counts every finite-difference evaluation, so a
patch of more than a few hundred coordinates stops after a handful of iterations."""

CHUNK_ELEMENTS = 6_000_000
"""Elements of one (requests x cells) summation matrix of a batch (48 MB of float64)."""

CHUNK_TETS = 60_000
"""Perturbed tetrahedra evaluated in one ``repair_measures`` call of a batch."""


def supports_workers():
    """SciPy 1.16 added the finite-difference map to L-BFGS-B."""
    try:
        return np.lib.NumpyVersion(scipy.__version__) >= "1.16.0"
    except ValueError:
        return False


def cell_penalties(ratio, dihedral, volume, ratio_floor, dihedral_floor):
    return (
        np.maximum(ratio_floor - ratio, 0.0) ** 2,
        np.maximum(dihedral_floor - dihedral, 0.0) ** 2,
        np.maximum(1e-3 - volume, 0.0) ** 2,
    )


def objective(ratio, dihedral, volume, lump_deficit, displacement):
    # Preserve the original full-array reductions and their arithmetic order.
    loss = ratio.sum() * 1e3
    loss += dihedral.sum() * 0.1
    loss += volume.sum() * 1e6
    loss += 1e3 * lump_deficit
    loss += 0.02 * displacement.sum()
    return loss


def forward_steps(x0, lo, hi, eps):
    """SciPy's absolute steps of ``approx_derivative(method="2-point", abs_step=eps,
    bounds=(lo, hi))`` at ``x0`` (a step that would leave the bounds is turned around or cut)."""
    sign = (x0 >= 0).astype(x0.dtype) * 2 - 1
    h = np.full(x0.shape, float(eps))
    dx = (x0 + h) - x0
    h = np.where(dx == 0, np.finfo(x0.dtype).eps ** 0.5 * sign * np.maximum(1.0, np.abs(x0)), h)
    h = h.astype(x0.dtype)
    lower_distance = x0 - lo
    upper_distance = hi - x0
    violated = (x0 + h < lo) | (x0 + h > hi)
    fitting = np.abs(h) <= np.maximum(lower_distance, upper_distance)
    adjusted = h.copy()
    adjusted[violated & fitting] *= -1
    forward = (upper_distance >= lower_distance) & ~fitting
    adjusted[forward] = upper_distance[forward]
    backward = (upper_distance < lower_distance) & ~fitting
    adjusted[backward] = -lower_distance[backward]
    return adjusted


class StarBatch:
    """The stars of the free nodes of a patch (``self.stars``: per free node, the rows of its
    incident cells in corner-major order and its corner in each) and the bookkeeping that every
    batched evaluation of a gradient shares: flat star arrays, blocks of free nodes that bound the
    memory, and the lumped volume of the free nodes reached by a perturbed star."""

    def _build_stars(self, cells, free):
        # Per vertex, one complete star with its original corner-major order.
        corners = cells.T.ravel()
        order = np.argsort(corners, kind="stable")
        ids = corners[order]
        start = np.searchsorted(ids, free)
        stop = np.searchsorted(ids, free, side="right")
        rows = order % len(cells)
        local_corners = order // len(cells)
        self.stars = tuple(
            (rows[a:b], local_corners[a:b]) for a, b in zip(start, stop, strict=True)
        )

    def _flat(self):
        """The stars as flat arrays: pointer per free node, cell rows, corners, node of entry."""
        if getattr(self, "_flat_arrays", None) is None:
            degree = np.array([len(rows) for rows, _ in self.stars], np.int64)
            pointer = np.concatenate([[0], np.cumsum(degree)])
            rows = np.concatenate([r for r, _ in self.stars]) if len(degree) else np.zeros(0, int)
            corners = np.concatenate([c for _, c in self.stars]) if len(degree) else rows
            node = np.repeat(np.arange(len(degree)), degree)
            self._flat_arrays = (degree, pointer, rows, corners, node)
        return self._flat_arrays

    def _perturbed_points(self, first, last, x1):
        """Three axis-major copies of the affected cells, perturbed in place."""
        _, pointer, rows, corners, node = self._flat()
        a, b = pointer[first], pointer[last]
        rows_c, corners_c = rows[a:b], corners[a:b]
        points = np.empty((3, b - a, 4, 3))
        points[:] = self.positions[self.cells[rows_c]]
        index = np.arange(b - a)
        for axis in range(3):
            points[axis, index, corners_c, axis] = x1[3 * node[a:b] + axis]
        return rows_c, node[a:b] - first, points.reshape(-1, 4, 3)

    def _perturbed_cells(self, first, last, x1):
        rows, local, points = self._perturbed_points(first, last, x1)
        return rows, local, repair_measures(points)

    def _chunks(self, width):
        """Blocks of free nodes whose summation matrices and perturbed cells stay bounded."""
        if getattr(self, "_chunk_list", None) is None:
            degree, pointer, _rows, _corners, _node = self._flat()
            count = len(degree)
            width = max(width, 3 * count, 1)
            most = max(1, CHUNK_ELEMENTS // (3 * width))
            chunks, first = [], 0
            while first < count:
                last = min(first + most, count)
                while last - first > 1 and 3 * (pointer[last] - pointer[first]) > CHUNK_TETS:
                    last = first + max(1, (last - first) // 2)
                chunks.append((first, last))
                first = last
            self._chunk_list = chunks
        return self._chunk_list

    def _deficit_structure(self, first, last):
        """Per chunk, the (node, touched free node) pairs and, per pair, the incident cells of the
        touched node in original order (padded with a cell of weight zero) and the position of each
        in the perturbed star of the node (-1: not in it). Independent of the coordinates."""
        cache = self.__dict__.setdefault("_structures", {})
        if (first, last) in cache:
            return cache[first, last]
        degree, pointer, rows, _corners, node = self._flat()
        a, b = pointer[first], pointer[last]
        rows_c, local = rows[a:b], node[a:b] - first
        count, cells = len(self.free), len(self.cells)
        corner_nodes = self.cells[rows_c]
        at = np.searchsorted(self.free, corner_nodes)
        present = self.free[np.minimum(at, count - 1)] == corner_nodes
        pairs = np.unique((local[:, None] * count + at)[present])
        pair_node, pair_touched = pairs // count, pairs % count
        reach = int(degree[pair_touched].max()) if len(pairs) else 0
        take = pointer[pair_touched][:, None] + np.arange(reach)[None, :]
        valid = np.arange(reach)[None, :] < degree[pair_touched][:, None]
        incident = np.where(valid, rows[np.minimum(take, max(len(rows) - 1, 0))], cells)
        keys = local * (cells + 1) + rows_c
        order = np.argsort(keys, kind="stable")
        query = pair_node[:, None] * (cells + 1) + incident
        found_at = np.minimum(np.searchsorted(keys[order], query), max(len(keys) - 1, 0))
        position = np.where(keys[order][found_at] == query, order[found_at], -1)
        result = (pair_node, pair_touched, np.ascontiguousarray(incident.T), position.T.copy())
        cache[first, last] = result
        return result

    def _lumps(self, first, last, weights, quarter):
        """Per (node, touched free node) pair of a block, the lumped volume of the touched node
        for each of the three perturbed coordinates of the node: the sum over its incident cells
        in original order from zero, with the cells of the perturbed star at their new
        ``weights`` (volume / 4, axis-major) and the others at ``quarter``."""
        pair_node, pair_touched, incident, position = self._deficit_structure(first, last)
        entries = len(weights) // 3
        lump = np.zeros((3, len(pair_node)))
        if len(incident):
            seen = position >= 0
            values = np.where(
                seen[None],
                weights.reshape(3, entries)[:, np.maximum(position, 0)],
                np.concatenate([quarter, [0.0]])[incident][None],
            )
            for k in range(len(incident)):
                lump += values[:, k, :]
        return pair_node, pair_touched, lump


class GuardStar(StarBatch):
    """Map SciPy's own absolute finite differences without changing its optimizer logic."""

    def __init__(
        self, positions, cells, free, reference, ratio_floor, dihedral_floor, median, lump_floor
    ):
        self.positions = positions
        self.cells = cells
        self.free = free
        self.reference = reference.ravel()
        self.floors = ratio_floor, dihedral_floor
        self.median = median
        self.lump_floor = lump_floor
        self.base = None

        self._build_stars(cells, free)

    def cache(self, flat, penalties, lumping, displacement, value, ratio, dihedral):
        self.ratio, self.dihedral = ratio, dihedral
        self.base = flat.copy()
        self.penalties = penalties
        self.deficit = lumping.lump.copy()
        self.quarter = lumping.quarter.copy()
        self.displacement = displacement.ravel()
        self.value = value
        self.nonnegative_volumes = bool((self.quarter >= 0).all())

    def _deficits(self, weights, rows):
        if self.lump_floor == 0.0 and self.nonnegative_volumes and (weights >= 0).all():
            return slice(0, 0), self.deficit[:0]
        involved = np.intersect1d(self.free, self.cells[rows])
        touched = np.searchsorted(self.free, involved)

        # Each sum starts at zero and includes every original incident tetrahedron,
        # in the same order as the full corner-by-corner lump reduction.
        lump = np.zeros(len(touched))
        if len(touched):
            incidences = [self.stars[free_row][0] for free_row in touched]
            targets = np.repeat(np.arange(len(touched)), [len(rows) for rows in incidences])
            np.add.at(lump, targets, self.quarter[np.concatenate(incidences)])
        return touched, np.maximum(self.lump_floor - lump / self.median, 0.0) ** 2

    def _evaluate_one(self, index, value, rows, penalties, weights):
        old_penalties = tuple(term[rows] for term in self.penalties)
        old_weights = self.quarter[rows]
        old_displacement = self.displacement[index]
        for term, changed in zip(self.penalties, penalties, strict=True):
            term[rows] = changed
        self.quarter[rows] = weights
        touched, deficit = self._deficits(weights, rows)
        old_deficit = self.deficit[touched]
        self.deficit[touched] = deficit
        self.displacement[index] = (value - self.reference[index]) ** 2
        out = objective(*self.penalties, self.deficit.sum(), self.displacement)
        for term, saved in zip(self.penalties, old_penalties, strict=True):
            term[rows] = saved
        self.quarter[rows] = old_weights
        self.deficit[touched] = old_deficit
        self.displacement[index] = old_displacement
        return out

    def _evaluate_batch(self, requests):
        positions = []
        for index, value, rows, corners in requests:
            axis = index % 3
            points = self.positions[self.cells[rows]]
            points[np.arange(len(rows)), corners, axis] = value
            positions.append(points)
        points = np.concatenate(positions)
        volumes, ratio, dihedral = repair_measures(points)
        terms = cell_penalties(ratio, dihedral, volumes, *self.floors)
        weights = volumes / 4.0
        initial = 0
        for index, value, rows, _ in requests:
            end = initial + len(rows)
            yield self._evaluate_one(
                index, value, rows, tuple(term[initial:end] for term in terms), weights[initial:end]
            )
            initial = end

    def evaluate(self, reference_function, samples, *, restore):
        """Use local work for single-coordinate samples and defer other samples to SciPy."""
        if self.base is None:
            return list(map(reference_function, samples))

        results = []
        delayed = []
        affected_count = 0
        for sample in samples:
            indices = np.flatnonzero(sample != self.base)
            if len(indices) == 1:
                index = indices.item()
                rows, corners = self.stars[index // 3]
                if delayed and (len(delayed) == 192 or affected_count + len(rows) > 8192):
                    results.extend(self._evaluate_batch(delayed))
                    delayed.clear()
                    affected_count = 0
                delayed.append((index, sample[index], rows, corners))
                affected_count += len(rows)
                continue
            if delayed:
                results.extend(self._evaluate_batch(delayed))
                delayed.clear()
                affected_count = 0
            if len(indices) == 0:
                results.append(self.value)
            else:
                base = self.base
                try:
                    results.append(reference_function(sample))
                finally:
                    restore(base)
        if delayed:
            results.extend(self._evaluate_batch(delayed))
        return results

    def perturbed_values(self, x1):
        """The objective with coordinate ``i`` of the cached point replaced by ``x1[i]``, for every
        ``i``: the values ``evaluate`` gives one at a time, here for all stars of a chunk at once
        with the same arithmetic in the same order (bit for bit)."""
        out = np.empty(len(x1))
        for first, last in self._chunks(len(self.cells)):
            out[3 * first : 3 * last] = self._chunk_values(first, last, x1).T.ravel()
        return out

    def _active_cells(self, step):
        """Cells whose angle or ratio penalty can be nonzero in a one-coordinate trial.

        Write D = 6V, L = longest edge and r = RMS edge. Since L² <= 3r²,
        h = D/(3r²) = cbrt(V * ratio² / 9) bounds D/L² from below.
        A move of length s changes D by at most s L² and each face cross
        product by at most s L. Each cross product has length at least D/L.
        For u = s/h < 1, each face normal thus turns by at most asin(u).
        The angle can decrease by at most 180u degrees. The ratio keeps
        at least (1-u)/(1+u)³ >= 1-4u of its value because h <= r.
        Only strictly positive, well-separated cells can skip the two tests.
        """
        height = np.cbrt(self.quarter * (4.0 / 9.0) * self.ratio**2)
        # Enlarge the trial distance for roundoff and evaluate degenerate cells in full.
        u = (step + 1e-9) / np.maximum(height, 1e-10)
        safe = (
            (u < 1)
            & (self.quarter > 0)
            & (self.ratio > 0)
            & (self.ratio * (1 - 4 * u) > self.floors[0])
            & (self.dihedral - 180 * u > self.floors[1])
        )
        return ~safe

    def _chunk_values(self, first, last, x1):
        rows_c, local, points = self._perturbed_points(first, last, x1)
        nodes, cells = last - first, len(self.cells)
        active = self._active_cells(np.max(np.abs(x1 - self.base)))
        selected = np.flatnonzero(np.tile(active[rows_c], 3))
        # All volume terms (including nodal lumps) still need the original triple product.
        volumes = signed_tet_volumes(points, slice(None))
        # Filling inactive entries at their floors gives exact zero penalties.
        q = np.full_like(volumes, self.floors[0])
        d = np.full_like(volumes, self.floors[1])
        if len(selected):
            _, q[selected], d[selected] = repair_measures(points[selected])
        terms = cell_penalties(q, d, volumes, *self.floors)
        weights = volumes / 4.0
        request = (np.arange(3)[:, None] * nodes + local[None, :]).ravel()
        cell_rows = np.tile(rows_c, 3)
        sums = []
        for old, new in zip(self.penalties, terms, strict=True):
            if not old.any() and not new.any():
                sums.append(np.zeros(3 * nodes))
                continue
            matrix = np.broadcast_to(old, (3 * nodes, cells)).copy()
            matrix[request, cell_rows] = new
            sums.append(matrix.sum(axis=1))
            del matrix
        deficit = self._chunk_deficits(first, last, weights, request, nodes)
        coordinate = 3 * (first + np.arange(nodes))[None, :] + np.arange(3)[:, None]
        matrix = np.broadcast_to(self.displacement, (3 * nodes, len(self.displacement))).copy()
        moved = x1[coordinate.ravel()]
        matrix[np.arange(3 * nodes), coordinate.ravel()] = (
            moved - self.reference[coordinate.ravel()]
        ) ** 2
        displacement = matrix.sum(axis=1)
        del matrix
        # the arithmetic of ``objective``
        loss = sums[0] * 1e3
        loss += sums[1] * 0.1
        loss += sums[2] * 1e6
        loss += 1e3 * deficit
        loss += 0.02 * displacement
        return loss.reshape(3, nodes)

    def _chunk_deficits(self, first, last, weights, request, nodes):
        """Sum of the lumped-volume deficits of the free nodes, per perturbed star of a chunk."""
        base_sum = self.deficit.sum()
        # the shortcut of ``_deficits``: no lump can fall below a zero floor
        unchanged = np.full(3 * nodes, self.lump_floor == 0.0 and self.nonnegative_volumes)
        unchanged &= ~np.bincount(request, weights=(weights < 0), minlength=3 * nodes).astype(bool)
        if unchanged.all():
            return np.full(3 * nodes, base_sum)
        pair_node, pair_touched, lump = self._lumps(first, last, weights, self.quarter)
        deficit = np.maximum(self.lump_floor - lump / self.median, 0.0) ** 2
        matrix = np.broadcast_to(self.deficit, (3 * nodes, len(self.deficit))).copy()
        for axis in range(3):
            matrix[axis * nodes + pair_node, pair_touched] = deficit[axis]
        return np.where(unchanged, base_sum, matrix.sum(axis=1))


def _clearance_sums(clearance, flat, x1):
    """Per coordinate ``i``, the clearance penalty sum of ``fun_clear`` at ``flat`` with
    coordinate ``i`` set to ``x1[i]``, and the sum at ``flat``; the arithmetic of
    ``(np.maximum(limit - gap, 0.0) ** 2).sum()`` with one entry of the array replaced."""
    rows, point, normal, limit = clearance
    at = flat.reshape(-1, 3)[rows]

    def terms(at_rows):
        gap = np.einsum("ij,ij->i", at_rows - point, normal)
        return np.maximum(limit - gap, 0.0) ** 2

    base_terms = terms(at)
    base = base_terms.sum()
    sums = np.full(len(flat), base)
    count = len(rows)
    if not count:
        return sums, base
    unique = np.unique(rows)
    for axis in range(3):
        if len(unique) == count:
            moved = at.copy()
            moved[:, axis] = x1[3 * rows + axis]
            replaced = np.broadcast_to(base_terms, (count, count)).copy()
            replaced[np.arange(count), np.arange(count)] = terms(moved)
            sums[3 * rows + axis] = replaced.sum(axis=1)
            continue
        for node in unique:  # a node listed more than once changes all its entries together
            entries = np.flatnonzero(rows == node)
            moved = at.copy()
            moved[entries, axis] = x1[3 * node + axis]
            replaced = base_terms.copy()
            replaced[entries] = terms(moved)[entries]
            sums[3 * node + axis] = replaced.sum()
    return sums, base


def minimise_batched(objective, start, lo, hi, stars, *, eps, maxiter, clearance=None):
    """L-BFGS-B on ``objective`` (the guard's ``fun`` or ``fun`` plus the clearance penalty) with
    the forward differences of ``stars.perturbed_values`` as ``jac``.

    The step rule is SciPy's (``forward_steps``). SciPy counts every finite-difference evaluation
    in the ``maxfun`` stop of L-BFGS-B, a callable ``jac`` hides them, so the same count is kept
    here and stops the minimization at the same iteration. ``clearance`` (rows, point, normal,
    limit) is the wall term ``objective`` adds to the guard's ``fun``; ``stars`` must hold the
    cache of the last evaluation of ``objective``'s guard part."""
    from scipy.optimize import minimize

    n = len(start)
    calls = {"fun": 0, "jac": 0}

    def counted(flat):
        calls["fun"] += 1
        return objective(flat)

    def jacobian(flat):
        calls["jac"] += 1
        flat = np.asarray(flat, float)
        if stars.base is None or not np.array_equal(flat, stars.base):
            objective(flat)
        h = forward_steps(flat, lo, hi, eps)
        x1 = flat + h
        step = x1 - flat
        values = stars.perturbed_values(x1)
        value = stars.value
        if clearance is not None:
            sums, base = _clearance_sums(clearance, flat, x1)
            values = values + 1e3 * sums
            value = value + 1e3 * base
        values = np.where(x1 == flat, value, values)
        return (values - value) / step

    def halt(intermediate_result):
        if calls["fun"] + n * calls["jac"] > LBFGSB_MAXFUN:
            raise StopIteration

    result = minimize(
        counted,
        start,
        method="L-BFGS-B",
        jac=jacobian,
        bounds=list(zip(lo, hi, strict=True)),
        callback=halt,
        options={"maxiter": maxiter},
    )
    result.nfev_scipy = result.nfev + n * result.njev  # what SciPy's own differences count
    return result
