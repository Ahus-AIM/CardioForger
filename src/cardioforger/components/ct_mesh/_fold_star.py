"""Batched forward differences of the fold repair's patch objective (``morph_folds.repair_folds``).

The objective of a patch of free nodes is a sum of penalties over the patch's cells (dihedral,
mean ratio, volume), over its folded pairs (cosine), over the free nodes (lumped volume,
displacement). A coordinate of one node changes the cells of its star, the pairs with a triangle
at the node and the lumps of the nodes of that star; ``FoldStars.perturbed_values`` evaluates all
of them for all coordinates at once (``_guard_star.StarBatch``), replacing the changed entries of
each penalty array and summing the array again, so that every reduction runs over the same
array in the same order as in ``repair_folds``' own objective: the values are bit for bit those
of the full evaluation."""

import numpy as np

from . import morph_clean as MC
from ._guard_star import StarBatch


class FoldStars(StarBatch):
    def __init__(
        self,
        positions,
        cells,
        free,
        tris,
        pairs,
        *,
        cos_target,
        q_floor,
        d_floor,
        lump_floor_nodes,
        median,
        reference,
        move_penalty,
    ):
        self.positions, self.cells, self.free = positions, cells, free
        self.tris, self.pairs = tris, pairs
        self.cos_target, self.q_floor, self.d_floor = cos_target, q_floor, d_floor
        self.lump_floor_nodes, self.median = lump_floor_nodes, median
        self.reference, self.move_penalty = reference.ravel(), move_penalty
        self.base = None
        self._build_stars(cells, free)
        # the folded pairs with a triangle at each free node, in order of node and pair
        count, total = len(free), len(pairs)
        corners = np.concatenate([tris[pairs[:, 0]], tris[pairs[:, 1]]], axis=1)
        at = np.searchsorted(free, corners)
        present = free[np.minimum(at, count - 1)] == corners
        owner = np.broadcast_to(np.arange(total)[:, None], corners.shape)
        keys = np.unique(at[present] * max(total, 1) + owner[present])
        self._pair_node, self._pair_row = keys // max(total, 1), keys % max(total, 1)
        self._pair_start = np.searchsorted(self._pair_node, np.arange(count + 1))

    def cache(self, flat, terms, quarter, deficit, displacement, value):
        """The penalty arrays of ``repair_folds``' objective at ``flat``, in its own order:
        cosine, dihedral, ratio, volume (per pair / cell), lumped volume (per free node)."""
        self.base = flat.copy()
        self.terms, self.quarter, self.deficit = terms, quarter.copy(), deficit
        self.displacement = displacement.ravel()
        self.value = value

    def perturbed_values(self, x1):
        out = np.empty(len(x1))
        for first, last in self._chunks(max(len(self.cells), len(self.pairs))):
            out[3 * first : 3 * last] = self._chunk_values(first, last, x1).T.ravel()
        return out

    def _replaced(self, base, request, rows, new, count):
        matrix = np.broadcast_to(base, (count, len(base))).copy()
        matrix[request, rows] = new
        return matrix.sum(axis=1)

    def _chunk_values(self, first, last, x1):
        rows_c, local, (volume, ratio, dihedral) = self._perturbed_cells(first, last, x1)
        nodes = last - first
        rows3 = np.tile(rows_c, 3)
        request = (np.arange(3)[:, None] * nodes + local[None, :]).ravel()
        count = 3 * nodes
        t_cos, t_dih, t_ratio, t_vol = self.terms
        # cosines of the pairs with a triangle at the node
        p0, p1 = self._pair_start[first], self._pair_start[last]
        pair_free = self._pair_node[p0:p1]
        pair_row = self._pair_row[p0:p1]
        pair_local = pair_free - first
        n_pairs = len(pair_row)
        tri = [self.tris[self.pairs[pair_row, side]] for side in (0, 1)]
        old = [self.positions[t] for t in tri]
        at_node = [t == self.free[pair_free][:, None] for t in tri]
        cosine = []
        for axis in range(3):
            moved = x1[3 * pair_free + axis]
            normals = []
            for side in (0, 1):
                p = old[side].copy()
                p[..., axis] = np.where(at_node[side], moved[:, None], p[..., axis])
                normals.append(
                    MC._tri_normals(p.reshape(-1, 3), np.arange(3 * n_pairs).reshape(-1, 3))
                )
            cosine.append((normals[0] * normals[1]).sum(1))
        cosine = np.concatenate(cosine)
        pair_request = (np.arange(3)[:, None] * nodes + pair_local[None, :]).ravel()
        s_cos = self._replaced(
            t_cos,
            pair_request,
            np.tile(pair_row, 3),
            np.maximum(self.cos_target - cosine, 0.0) ** 2,
            count,
        )
        s_dih = self._replaced(
            t_dih,
            request,
            rows3,
            np.maximum(np.tile(self.d_floor[rows_c], 3) + 1.0 - dihedral, 0.0) ** 2,
            count,
        )
        s_ratio = self._replaced(
            t_ratio,
            request,
            rows3,
            np.maximum(np.tile(self.q_floor[rows_c], 3) + 0.01 - ratio, 0.0) ** 2,
            count,
        )
        s_vol = self._replaced(t_vol, request, rows3, np.maximum(1e-3 - volume, 0.0) ** 2, count)
        pair_node, pair_touched, lump = self._lumps(first, last, volume / 4.0, self.quarter)
        value = (
            np.maximum(self.lump_floor_nodes[pair_touched][None, :] - lump, 0.0) / self.median
        ) ** 2
        matrix = np.broadcast_to(self.deficit, (count, len(self.deficit))).copy()
        for axis in range(3):
            matrix[axis * nodes + pair_node, pair_touched] = value[axis]
        s_lump = matrix.sum(axis=1)
        del matrix
        coordinate = (3 * (first + np.arange(nodes))[None, :] + np.arange(3)[:, None]).ravel()
        matrix = np.broadcast_to(self.displacement, (count, len(self.displacement))).copy()
        matrix[np.arange(count), coordinate] = (x1[coordinate] - self.reference[coordinate]) ** 2
        s_move = matrix.sum(axis=1)
        del matrix
        # the arithmetic of the objective of ``repair_folds``
        pen = 100.0 * s_cos
        pen += 0.1 * s_dih
        pen += 1e3 * s_ratio
        pen += 1e6 * s_vol
        pen += 1e3 * s_lump
        pen += self.move_penalty * s_move
        return pen.reshape(3, nodes)
