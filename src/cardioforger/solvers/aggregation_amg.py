"""Optional unsmoothed-aggregation AMG preconditioner for the mechanical tangent.

Only an approximate inverse: the physical operator, the Krylov method, its stopping
rule and the final true-residual checks are unchanged. Topology (aggregates and the
rigid-body tentative prolongators of the reference geometry) is prepared once on the
CPU. Numerical setup (Galerkin coarse operators, block-Jacobi smoother inverses,
smoother weights and the coarsest dense inverse) runs in FP64 on the GPU outside the
Krylov graph, without host reads. The V-cycle has fixed pointers and is captured into
the conditional BiCGSTAB graph.

The V-cycle runs in FP32: its level matrices, smoother inverses and weights, prolongators
and coarsest inverse are the FP64 setup values rounded once per setup. ``apply`` reads an
FP64 Krylov vector and writes an FP64 result (FP64 Krylov solve); ``apply_float`` serves
the FP32 Krylov solve of inexact Newton (``mechanics/mechanical_krylov_fp32.py``). The true
residual that decides convergence stays FP64 in both. Level matrices are stored as
dense node blocks (3x3 fine, 6x6 Galerkin) addressed by one neighbor index per block;
sweeps fuse the residual with block-Jacobi smoothing and alternate two buffers.

The hierarchy is built from the assembled element tangent (mass, damping and
stiffness). Boundary pressure/contact tangents and the low-rank fluid inertia are
omitted from the preconditioner but remain in the operator.

References: Vanek, Mandel & Brezina, Computing 56 (1996) 179-196 (aggregation with
rigid-body near-null spaces); Notay, ETNA 37 (2010) (unsmoothed aggregation).
"""

from pathlib import Path

import numpy as np
import torch

from cardioforger.mechanics.assembled_operator import node_block_columns
from cardioforger.solvers.linear_options import AMG_CYCLE_PRECISION

THREADS = 256
# Levels whose rows average fewer entries use 8 lanes per row in the residual kernel.
NARROW_ROW_ENTRIES = 48
# Lanes per node row of the FP32 sweep kernels, by block size (fixed in the .cu).
GROUP_LANES = {3: 16, 6: 32}


def greedy_aggregates(indptr, indices, count):
    """Standard two-pass aggregation of a symmetric node graph (topology only)."""
    aggregate = -np.ones(count, dtype=np.int64)
    next_id = 0
    # Nodes coupled to nothing but themselves (fixed nodes of a cell-less surface) share one
    # aggregate; as singletons they would survive every coarsening level and swell the
    # coarsest dense matrix. A mesh whose nodes all lie in elements has none.
    alone = (np.diff(indptr) == 1) & (indices[indptr[:-1]] == np.arange(count))
    if alone.any():
        aggregate[alone] = next_id
        next_id += 1
    for node in range(count):
        if aggregate[node] >= 0:
            continue
        neighbours = indices[indptr[node] : indptr[node + 1]]
        if (aggregate[neighbours] < 0).all():
            aggregate[neighbours] = next_id
            aggregate[node] = next_id
            next_id += 1
    for node in range(count):
        if aggregate[node] < 0:
            neighbours = indices[indptr[node] : indptr[node + 1]]
            assigned = neighbours[aggregate[neighbours] >= 0]
            if len(assigned):
                aggregate[node] = aggregate[assigned[0]]
            else:
                aggregate[node] = next_id
                next_id += 1
    return aggregate, next_id


def rigid_body_modes(coordinates):
    count = len(coordinates)
    modes = np.zeros((count, 3, 6))
    modes[:, 0, 0] = modes[:, 1, 1] = modes[:, 2, 2] = 1
    centre = coordinates - coordinates.mean(0)
    scale = np.abs(centre).max() or 1.0
    x, y, z = (centre / scale).T
    modes[:, 0, 3], modes[:, 1, 3] = -y, x
    modes[:, 1, 4], modes[:, 2, 4] = -z, y
    modes[:, 0, 5], modes[:, 2, 5] = z, -x
    return modes


def tentative(aggregate, count, near_null):
    """Per-node orthonormal blocks q[node, bs, 6] and coarse near-null blocks [count, 6, 6]."""
    nodes, bs, _ = near_null.shape
    q = np.zeros((nodes, bs, 6))
    coarse = np.zeros((count, 6, 6))
    valid = np.zeros((count, 6), dtype=bool)
    order = np.argsort(aggregate, kind="stable")
    starts = np.r_[0, np.cumsum(np.bincount(aggregate, minlength=count))]
    for index in range(count):
        members = order[starts[index] : starts[index + 1]]
        local = near_null[members].reshape(-1, 6)
        u, s, vt = np.linalg.svd(local, full_matrices=False)
        keep = s > 1e-10 * max(s[0] if len(s) else 0.0, 1e-300)
        k = int(keep.sum())
        block = np.zeros((len(local), 6))
        block[:, :k] = u[:, :k]
        # Constrained (all-zero) rows stay exactly zero, not SVD round-off.
        block[~local.any(1)] = 0
        q[members] = block.reshape(len(members), bs, 6)
        coarse[index, :k] = s[:k, None] * vt[:k]
        valid[index, :k] = True
    return q, coarse, valid


def _block_graph(offsets, columns, bs):
    import scipy.sparse as sparse

    rows = np.repeat(np.arange(len(offsets) - 1), np.diff(offsets)) // bs
    # every node row counts, also trailing nodes of no element (fixed nodes of a cell-less surface)
    nodes = (len(offsets) - 1) // bs
    graph = sparse.csr_matrix((np.ones(len(columns)), (rows, columns // bs)), shape=(nodes,) * 2)
    graph.sum_duplicates()
    return graph.indptr, graph.indices


class _Level:
    pass


class AggregationAMG:
    def __init__(
        self,
        fine_offsets,
        fine_columns,
        coordinates,
        free,
        *,
        coarse_size=600,
        max_levels=6,
        pre_sweeps=2,
        post_sweeps=2,
        power_iterations=10,
    ):
        import cupy as cp

        self.cp = cp
        self.device = free.device
        self.pre_sweeps, self.post_sweeps = pre_sweeps, post_sweeps
        self.power_iterations = power_iterations
        self.free = free.reshape(-1).contiguous()
        self.free_key = (free.data_ptr(), free._version)
        with torch.cuda.device(self.device), cp.cuda.Device(self.device.index):
            module = cp.RawModule(
                code=Path(__file__).with_suffix(".cu").read_text(),
                options=("--std=c++17", "--fmad=false"),
            )
            names = [
                "diagonal_blocks",
                "galerkin",
                "residual",
                "residual_narrow",
                "jacobi",
                "jacobi_zero_from_double",
                "restrict_jacobi",
                "prolong_add_f32",
                "dense_apply_f32",
            ]
            names += [
                f"{name}_{bs}" for bs in (3, 6) for name in ("sweep", "sweep_double", "residual")
            ]
            self.kernels = {name: module.get_function(name) for name in names}
            for kernel in self.kernels.values():
                kernel.compile()
        free_cpu = self.free.detach().cpu().numpy().reshape(-1, 3)
        offsets = fine_offsets.detach().cpu().numpy().astype(np.int64)
        columns = fine_columns.detach().cpu().numpy().astype(np.int64)
        near_null = rigid_body_modes(np.asarray(coordinates, dtype=np.float64))
        near_null = near_null * free_cpu[:, :, None]
        self.levels = []
        bs = 3
        nodes = len(offsets) // 3
        while True:
            level = _Level()
            level.bs, level.nodes, level.rows = bs, nodes, nodes * bs
            level.offsets_cpu, level.columns_cpu = offsets, columns
            self.levels.append(level)
            if level.rows <= coarse_size or len(self.levels) == max_levels:
                level.coarsest = True
                break
            level.coarsest = False
            indptr, indices = _block_graph(offsets, columns, bs)
            aggregate, count = greedy_aggregates(indptr, indices, nodes)
            q, coarse_null, valid = tentative(aggregate, count, near_null)
            level.aggregate, level.count, level.q_cpu = aggregate, count, q
            order = np.argsort(aggregate, kind="stable")
            level.member_offsets_cpu = np.r_[0, np.cumsum(np.bincount(aggregate, minlength=count))]
            level.members_cpu = order
            # Coarse block pattern and the fine entries contributing to each block.
            entry_rows = np.repeat(np.arange(len(offsets) - 1), np.diff(offsets))
            block_i = aggregate[entry_rows // bs]
            block_j = aggregate[columns // bs]
            pair = block_i * count + block_j
            unique, inverse = np.unique(pair, return_inverse=True)
            coarse_i, coarse_j = unique // count, unique % count
            per_row = np.bincount(coarse_i, minlength=count)
            row_start = np.r_[0, np.cumsum(per_row)]
            k_index = np.arange(len(unique)) - row_start[coarse_i]
            level.block_offset_cpu = 36 * row_start[coarse_i] + 6 * k_index
            level.row_stride_cpu = 6 * per_row[coarse_i]
            level.block_row_cpu = coarse_i
            entry_order = np.argsort(inverse, kind="stable")
            level.entry_offsets_cpu = np.r_[
                0, np.cumsum(np.bincount(inverse, minlength=len(unique)))
            ]
            level.entry_rows_cpu = entry_rows[entry_order]
            level.entry_columns_cpu = columns[entry_order]
            level.entry_values_cpu = entry_order
            level.coarse_blocks = len(unique)
            # Coarse scalar CSR: dense 6x6 blocks, columns sorted.
            coarse_offsets = np.zeros(6 * count + 1, dtype=np.int64)
            row_lengths = np.repeat(6 * per_row, 6)
            coarse_offsets[1:] = np.cumsum(row_lengths)
            coarse_columns = np.empty(coarse_offsets[-1], dtype=np.int64)
            for index in range(count):
                block_columns = coarse_j[row_start[index] : row_start[index + 1]]
                cols = (6 * block_columns[:, None] + np.arange(6)).reshape(-1)
                for m in range(6):
                    begin = coarse_offsets[6 * index + m]
                    coarse_columns[begin : begin + len(cols)] = cols
            level.invalid_modes_cpu = ~valid.reshape(-1)
            offsets, columns = coarse_offsets, coarse_columns
            near_null = coarse_null
            bs, nodes = 6, count
        self._upload()
        self.prepared = False

    # ------------------------------------------------------------------ device data
    def _upload(self):
        def tensor(value, dtype):
            return torch.as_tensor(np.ascontiguousarray(value), dtype=dtype, device=self.device)

        cycle = torch.float32
        for index, level in enumerate(self.levels):
            level.offsets = tensor(level.offsets_cpu, torch.int32)
            level.columns = tensor(level.columns_cpu, torch.int32)
            # FP64 setup values: Galerkin matrices (the fine level reads the assembled
            # operator), smoother block inverses and weights, coarsest dense inverse.
            level.values = (
                None
                if index == 0
                else torch.zeros(len(level.columns_cpu), dtype=torch.float64, device=self.device)
            )
            level.inverse = torch.zeros(
                (level.nodes, level.bs, level.bs), dtype=torch.float64, device=self.device
            )
            level.weight = torch.ones((), dtype=torch.float64, device=self.device)
            level.free = self.free if index == 0 else None
            # FP32 V-cycle workspace, refreshed from the FP64 values by setup().
            level.x = torch.zeros(level.rows, dtype=cycle, device=self.device)
            level.b = torch.zeros_like(level.x)
            if level.coarsest:
                level.dense_inverse = torch.zeros(
                    (level.rows, level.rows), dtype=torch.float64, device=self.device
                )
                level.cycle_dense_inverse = torch.zeros_like(level.dense_inverse, dtype=cycle)
                continue
            # The fine cycle matrix is pre-masked by free[row]*free[col], so the cycle
            # skips per-entry free checks.
            level.cycle_values = torch.zeros(
                len(level.columns_cpu), dtype=cycle, device=self.device
            )
            level.cycle_inverse = torch.zeros_like(level.inverse, dtype=cycle)
            level.cycle_weight = torch.ones((), dtype=cycle, device=self.device)
            level.x_other = torch.zeros_like(level.x)
            level.r = torch.zeros_like(level.x)
            node_offsets, neighbours = node_block_columns(
                level.offsets_cpu, level.columns_cpu, level.bs
            )
            level.node_offsets = tensor(node_offsets, torch.int32)
            level.neighbours = tensor(neighbours, torch.int32)
            level.q = tensor(level.q_cpu, torch.float64)
            level.cycle_q = level.q.to(cycle)
            level.aggregate_device = tensor(level.aggregate, torch.int32)
            level.member_offsets = tensor(level.member_offsets_cpu, torch.int32)
            level.members = tensor(level.members_cpu, torch.int32)
            level.block_row = tensor(level.block_row_cpu, torch.int32)
            level.block_offset = tensor(level.block_offset_cpu, torch.int32)
            level.row_stride = tensor(level.row_stride_cpu, torch.int32)
            level.entry_offsets = tensor(level.entry_offsets_cpu, torch.int32)
            level.entry_rows = tensor(level.entry_rows_cpu, torch.int32)
            level.entry_columns = tensor(level.entry_columns_cpu, torch.int32)
            level.entry_values = tensor(level.entry_values_cpu, torch.int32)
            level.invalid_modes = tensor(level.invalid_modes_cpu, torch.bool)
        first = self.levels[0]
        rows = np.repeat(np.arange(first.rows), np.diff(first.offsets_cpu))
        free_cpu = self.free.detach().cpu().numpy()
        self.fine_mask = tensor(free_cpu[rows] & free_cpu[first.columns_cpu], torch.float64)
        self.one = torch.ones((), dtype=torch.float64, device=self.device)
        self.zero_rhs = [
            torch.zeros(level.rows, dtype=torch.float64, device=self.device)
            for level in self.levels
        ]

    def describe(self):
        return {
            "levels": [level.rows for level in self.levels],
            "nnz": [len(level.columns_cpu) for level in self.levels],
            "pre_sweeps": self.pre_sweeps,
            "post_sweeps": self.post_sweeps,
            "cycle_precision": AMG_CYCLE_PRECISION,
        }

    def _launch(self, name, threads, *args):
        cp = self.cp
        # DLPack exchange must happen on the launch stream (CUDA-graph safe).
        with cp.cuda.ExternalStream(torch.cuda.current_stream(self.device).cuda_stream):
            values = tuple(
                np.uint64(0)
                if a is None
                else cp.from_dlpack(a)
                if isinstance(a, torch.Tensor)
                else np.int32(a)
                if isinstance(a, int)
                else a
                for a in args
            )
            self.kernels[name](((threads + THREADS - 1) // THREADS,), (THREADS,), values)

    def _residual(self, index, values, x, b, out):
        """out = b - A x in FP64 (setup only)."""
        level = self.levels[index]
        narrow = len(level.columns_cpu) < NARROW_ROW_ENTRIES * level.rows
        groups = 4 if narrow else 1  # rows per warp
        warps = (level.rows + groups - 1) // groups
        name = "residual_narrow" if narrow else "residual"
        self._launch(
            name,
            32 * warps,
            level.rows,
            level.offsets,
            level.columns,
            values,
            level.free,
            x,
            b,
            out,
        )

    def _values(self, index, fine_values):
        return fine_values if index == 0 else self.levels[index].values

    # ------------------------------------------------------------------ numerical setup
    def setup(self, fine_values):
        """Refresh all numerical values from the current fine CSR values (no host reads)."""
        if fine_values.numel() != len(self.levels[0].columns_cpu):
            raise ValueError("Fine CSR values differ from the prepared AMG pattern")
        self.fine_values = fine_values
        for index, level in enumerate(self.levels):
            values = self._values(index, fine_values)
            if level.coarsest:
                dense = torch.zeros_like(level.dense_inverse)
                rows = torch.repeat_interleave(
                    torch.arange(level.rows, device=self.device),
                    level.offsets[1:].long() - level.offsets[:-1].long(),
                )
                dense[rows, level.columns.long()] = values
                if index:
                    invalid = self.levels[index - 1].invalid_modes
                    dense.diagonal().add_(invalid.to(dense.dtype))
                level.dense_inverse.copy_(torch.linalg.inv_ex(dense, check_errors=False).inverse)
                level.cycle_dense_inverse.copy_(level.dense_inverse)
                break
            if index:
                # Decouple empty coarse modes (constrained or rank-deficient aggregates).
                self._identity_on_invalid(index)
            self._launch(
                "diagonal_blocks",
                level.rows,
                level.nodes,
                level.bs,
                level.offsets,
                level.columns,
                values,
                level.free,
                level.inverse,
            )
            level.inverse.copy_(torch.linalg.inv_ex(level.inverse, check_errors=False).inverse)
            self._smoother_weight(index, values)
            following = self.levels[index + 1]
            self._launch(
                "galerkin",
                32 * level.coarse_blocks,
                level.coarse_blocks,
                level.bs,
                level.block_row,
                level.block_offset,
                level.row_stride,
                level.entry_offsets,
                level.entry_rows,
                level.entry_columns,
                level.entry_values,
                values,
                level.q,
                level.free,
                following.values,
            )
        # One rounding of every V-cycle input to FP32.
        for index, level in enumerate(self.levels):
            if level.coarsest:
                break
            if index == 0:
                level.cycle_values.copy_(fine_values * self.fine_mask)
            else:
                level.cycle_values.copy_(level.values)
            level.cycle_inverse.copy_(level.inverse)
            level.cycle_weight.copy_(level.weight)
        self.prepared = True

    def _identity_on_invalid(self, index):
        level = self.levels[index]
        invalid = self.levels[index - 1].invalid_modes
        if not hasattr(level, "diagonal_slots"):
            rows = np.repeat(np.arange(level.rows), np.diff(level.offsets_cpu))
            slots = np.flatnonzero(rows == level.columns_cpu)
            level.diagonal_slots = torch.as_tensor(slots, device=self.device)
        level.values[level.diagonal_slots] += invalid.to(level.values.dtype)

    def _smoother_weight(self, index, values):
        """weight = 4 / (3 rho(D^-1 A)), rho from a fixed-start power iteration."""
        level = self.levels[index]
        vector = torch.linspace(1.0, 2.0, level.rows, device=self.device, dtype=torch.float64)
        vector = vector.sin().add_(1.5)
        if level.free is not None:
            vector = vector * level.free
        temporary = torch.empty_like(vector)
        estimate = vector.new_ones(())
        for _ in range(self.power_iterations):
            vector = vector / vector.norm().clamp_min(1e-300)
            # temporary = 0 - A v ; vector = D^-1 (A v)
            self._residual(index, values, vector, self.zero_rhs[index], temporary)
            temporary.neg_()
            next_vector = torch.empty_like(vector)
            self._launch(
                "jacobi",
                level.rows,
                level.nodes,
                level.bs,
                level.inverse,
                temporary,
                self.one,
                0,
                next_vector,
            )
            estimate = next_vector.norm()
            vector = next_vector
        level.weight.copy_(4.0 / (3.0 * estimate.clamp_min(1e-30)))

    # ------------------------------------------------------------------ V-cycle
    def apply(self, source, target):
        """target = V-cycle(source) for FP64 vectors; graph-capturable, FP32 cycle.

        Writes only owned buffers and ``target`` (``source`` may be ``target``).
        """
        source, target = source.reshape(-1), target.reshape(-1)
        if source.dtype != torch.float64 or target.dtype != torch.float64:
            raise ValueError("The AMG V-cycle expects FP64 Krylov vectors")
        first = self.levels[0]
        if first.coarsest:
            first.b.copy_(source)
            self._launch(
                "dense_apply_f32",
                32 * first.rows,
                first.rows,
                first.cycle_dense_inverse,
                first.b,
                first.x,
            )
            target.copy_(first.x)
            return
        self._launch(
            "jacobi_zero_from_double",
            first.rows,
            first.nodes,
            first.cycle_inverse,
            source,
            first.cycle_weight,
            first.b,
            first.x,
        )
        self._cycle(0, target)

    def apply_float(self, source, target):
        """target = V-cycle(source) for FP32 vectors, inside the FP32 Krylov iteration.

        The caller has already written the fine level's zero-guess sweep
        ``weight D^-1 source`` to ``levels[0].x`` (the FP32 Krylov update kernels fuse it,
        with the arithmetic of ``jacobi_zero_from_double``); ``source`` serves as the fine
        right-hand side directly. Same kernels and order as ``apply`` otherwise.
        """
        first = self.levels[0]
        if first.coarsest:
            self._launch(
                "dense_apply_f32",
                32 * first.rows,
                first.rows,
                first.cycle_dense_inverse,
                source,
                target,
            )
            return
        self._cycle(0, target, rhs=source)

    def _cycle(self, index, target=None, rhs=None):
        """Smooth/recurse from level ``index`` whose zero-guess sweep is already in ``x``.

        Returns the level's correction; on the fine level the last post-sweep writes it
        to ``target`` instead (FP64 or FP32). ``rhs`` replaces the level's ``b``.
        """
        level = self.levels[index]
        if level.coarsest:
            self._launch(
                "dense_apply_f32",
                32 * level.rows,
                level.rows,
                level.cycle_dense_inverse,
                level.b,
                level.x,
            )
            return level.x
        current, other = level.x, level.x_other
        bs = level.bs
        threads = 32 * ((GROUP_LANES[bs] * level.nodes + 31) // 32)
        b = level.b if rhs is None else rhs

        def sweep(source, output, final=False):
            self._launch(
                f"sweep_double_{bs}" if final and output.dtype == torch.float64 else f"sweep_{bs}",
                threads,
                level.nodes,
                level.node_offsets,
                level.neighbours,
                level.cycle_values,
                level.cycle_inverse,
                level.cycle_weight,
                source,
                b,
                output,
            )

        for _ in range(self.pre_sweeps - 1):
            sweep(current, other)
            current, other = other, current
        self._launch(
            f"residual_{bs}",
            threads,
            level.nodes,
            level.node_offsets,
            level.neighbours,
            level.cycle_values,
            current,
            b,
            level.r,
        )
        following = self.levels[index + 1]
        smoothed = not following.coarsest
        self._launch(
            "restrict_jacobi",
            32 * level.count,
            level.count,
            bs,
            level.member_offsets,
            level.members,
            level.cycle_q,
            level.r,
            following.b,
            following.cycle_inverse if smoothed else None,
            following.cycle_weight if smoothed else None,
            following.x if smoothed else None,
        )
        coarse = self._cycle(index + 1)
        self._launch(
            "prolong_add_f32",
            level.rows,
            level.nodes,
            bs,
            level.aggregate_device,
            level.cycle_q,
            coarse,
            current,
        )
        for sweep_index in range(self.post_sweeps):
            if target is not None and sweep_index == self.post_sweeps - 1:
                sweep(current, target, final=True)
                return target
            sweep(current, other)
            current, other = other, current
        return current
