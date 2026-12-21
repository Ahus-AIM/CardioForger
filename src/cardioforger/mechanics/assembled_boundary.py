"""Exact FP64 sparse compression of local pressure/contact tangent matrices.

Topology sorting runs on the GPU only when index topology changes, outside
Newton/Krylov graph capture. Numerical values refresh on every linearization.
CuPy's variable-size unique operation may synchronize during topology setup;
no index or coefficient array is copied to the CPU, and no convergence scalar
is polled inside an iteration.

Every node pair of a local tangent contributes a dense 3x3 block, so the topology is
built from node pairs (32-bit sort keys where they fit) and entries are assembled
through node-block indices. The scalar CSR lists, per row, the columns of its node's
neighbor blocks in ascending order; ``node_columns`` keeps one neighbor index per
block for node-block operator kernels.
"""

from dataclasses import dataclass

import numpy as np
import torch

from cardioforger.mechanics.boundary_tangent import BoundaryTangent, SumBoundaryTangent
from cardioforger.mechanics.low_rank_boundary import LowRankBoundaryTangent

_KERNEL = r"""
// The scalar slot of a COO entry follows from its node block k: node row i owns scalar
// rows 3i+a starting at 9 noff[i] + a 3 deg(i); block k adds 3 (k - noff[i]) + b.
extern "C" __global__ void assemble_boundary_nodes(
    const int count, const int width, const long long* indices, const int* blocks,
    const int* node_offsets, const double* matrix, const bool* fixed, double* values) {
  const int i=blockDim.x*blockIdx.x+threadIdx.x;
  if(i>=count) return;
  const int local=i%(width*width), term=i/(width*width), nodes=width/3;
  const int r=local/width,c=local%width;
  const long long row_node=indices[term*nodes+r/3];
  const long long row=3*row_node+r%3;
  const long long col=3*indices[term*nodes+c/3]+c%3;
  if(fixed && (fixed[row] || fixed[col])) return;
  const int k=blocks[term*nodes*nodes+(r/3)*nodes+c/3];
  const int start=node_offsets[row_node], degree=node_offsets[row_node+1]-start;
  atomicAdd(values+9LL*start+(r%3)*3*degree+3*(k-start)+c%3,matrix[i]);
}
extern "C" __global__ void boundary_columns(
    const int count, const long long* block_rows, const long long* block_columns,
    const int* node_offsets, int* columns, int* node_columns) {
  const int k=blockDim.x*blockIdx.x+threadIdx.x;
  if(k>=count) return;
  const long long i=block_rows[k], j=block_columns[k];
  const int start=node_offsets[i], degree=node_offsets[i+1]-start;
  for(int a=0;a<3;a++)for(int b=0;b<3;b++)
    columns[9LL*start+a*3*degree+3*(k-start)+b]=(int)(3*j+b);
  node_columns[k]=(int)j;
}
extern "C" __global__ void boundary_csr_apply(
    const int rows,const int* offsets,const int* columns,
    const double* values,const double* vector,double* result) {
  const int lane=threadIdx.x%8;
  const int row=(blockDim.x*blockIdx.x+threadIdx.x)/8;
  if(row>=rows) return;
  double sum=0.;
  for(int i=offsets[row]+lane;i<offsets[row+1];i+=8)
    sum+=values[i]*vector[columns[i]];
  for(int delta=4;delta>0;delta/=2)
    sum+=__shfl_down_sync(0xffffffff,sum,delta,8);
  if(lane==0) result[row]=sum;
}
"""


def _split_terms(operator):
    if operator is None:
        return (), ()
    if isinstance(operator, BoundaryTangent):
        return (operator,), ()
    if isinstance(operator, LowRankBoundaryTangent):
        return (), (operator,)
    if isinstance(operator, SumBoundaryTangent):
        local, low_rank = [], []
        for child in operator.terms:
            local_child, low_rank_child = _split_terms(child)
            local.extend(local_child)
            low_rank.extend(low_rank_child)
        return tuple(local), tuple(low_rank)
    raise TypeError("Full assembly requires explicit local or low-rank boundary tangents")


@dataclass
class AssembledBoundaryTangent:
    """Graph-copyable sparse boundary operator, its node-block columns and nodal blocks."""

    offsets: torch.Tensor
    columns: torch.Tensor
    values: torch.Tensor
    blocks: torch.Tensor
    kernel: object
    cp: object
    node_columns: torch.Tensor

    def tensors(self):
        return (self.offsets, self.columns, self.values, self.blocks, self.node_columns)

    def clone(self):
        return AssembledBoundaryTangent(
            self.offsets.clone(),
            self.columns.clone(),
            self.values.clone(),
            self.blocks.clone(),
            self.kernel,
            self.cp,
            self.node_columns.clone(),
        )

    def __call__(self, vector):
        if (
            vector.shape != (len(self.blocks), 3)
            or vector.device != self.values.device
            or vector.dtype != torch.float64
        ):
            raise ValueError("Boundary CSR requires float64 nodal vectors on its GPU")
        flat = vector.contiguous().reshape(-1)
        output = torch.empty_like(flat)
        rows = flat.numel()
        cp = self.cp
        with (
            torch.cuda.device(vector.device),
            cp.cuda.Device(vector.device.index),
            cp.cuda.ExternalStream(torch.cuda.current_stream(vector.device).cuda_stream),
        ):
            self.kernel(
                ((rows + 31) // 32,),
                (256,),
                (
                    np.int32(rows),
                    *(cp.from_dlpack(value) for value in (self.offsets, self.columns, self.values)),
                    cp.from_dlpack(flat),
                    cp.from_dlpack(output),
                ),
            )
        return output.reshape_as(vector)

    apply = __call__


class AssembledBoundaryOperator:
    """Cached GPU topology; coefficients never survive a numerical prepare call."""

    def __init__(self, vertex_count, *, device):
        import cupy as cp

        self.device = torch.device(device)
        if self.device.type != "cuda":
            raise ValueError("Boundary assembly requires CUDA")
        self.device = torch.device(
            "cuda", torch.cuda.current_device() if self.device.index is None else self.device.index
        )
        self.vertex_count = int(vertex_count)
        if not 0 < 3 * self.vertex_count < np.iinfo(np.int32).max:
            raise ValueError("Boundary CSR requires a positive int32-sized vertex count")
        self.cp = cp
        self.topology_key = None
        self._topology_sources = ()
        self.topology_rebuilds = self.numerical_prepares = 0
        self.operator = None
        self.slots = ()
        with torch.cuda.device(self.device), cp.cuda.Device(self.device.index):
            module = cp.RawModule(code=_KERNEL, options=("--std=c++17", "--fmad=false"))
            self.assemble_kernel = module.get_function("assemble_boundary_nodes")
            self.columns_kernel = module.get_function("boundary_columns")
            self.apply_kernel = module.get_function("boundary_csr_apply")
            for kernel in (self.assemble_kernel, self.columns_kernel, self.apply_kernel):
                kernel.compile()
        # Nodal diagonal blocks serve nodal/boundary-aware preconditioners only. The
        # owner switches them off when no preconditioner reads them (AMG).
        self.nodal_blocks = True

    def _key(self, terms):
        def version(value):
            try:
                return value._version
            except RuntimeError as error:
                raise ValueError(
                    "Full boundary assembly does not support inference tensors"
                ) from error

        def dependencies(term):
            if term.topology_sources is not None and term.indices is term.topology_indices:
                return term.topology_key, term.topology_sources
            return None, (term.indices,)

        return tuple(
            (
                term.indices.shape,
                dependencies(term)[0],
                tuple((value.data_ptr(), version(value)) for value in dependencies(term)[1]),
                version(term.indices),
            )
            for term in terms
        )

    def _prepare_topology(self, terms, key):
        """CSR of dense 3x3 node blocks (rows and columns ascending) from node pairs."""
        cp = self.cp
        vertices = self.vertex_count
        keys = []
        for term in terms:
            nodes = cp.from_dlpack(term.indices)
            keys.append((nodes[:, :, None] * np.int64(vertices) + nodes[:, None, :]).reshape(-1))
        all_keys = cp.concatenate(keys) if keys else cp.empty(0, dtype=cp.int64)
        if vertices * vertices < np.iinfo(np.int32).max:
            all_keys = all_keys.astype(cp.int32)
        unique, inverse = cp.unique(all_keys, return_inverse=True)
        unique = unique.astype(cp.int64)
        block_rows, block_columns = unique // vertices, unique % vertices
        blocks = int(unique.size)
        if 9 * blocks >= np.iinfo(np.int32).max:
            raise ValueError("Boundary CSR exceeds supported int32 indices")
        degree = (
            cp.bincount(block_rows, minlength=vertices) if blocks else cp.zeros(vertices, cp.int64)
        )
        node_offsets = cp.concatenate((cp.zeros(1, cp.int64), cp.cumsum(degree)))
        offsets = (
            9 * node_offsets[:-1, None] + 3 * degree[:, None] * cp.arange(3, dtype=cp.int64)
        ).reshape(-1)
        offsets = cp.concatenate((offsets, cp.full(1, 9 * blocks, cp.int64))).astype(cp.int32)
        node_offsets = node_offsets.astype(cp.int32)
        capacity = 0 if self.operator is None else self.operator.values.numel()
        if 9 * blocks > capacity:
            capacity = ((int(9 * blocks * 1.25) + 65535) // 65536) * 65536
        columns = cp.zeros(capacity, dtype=cp.int32)
        node_columns = cp.zeros((capacity + 8) // 9, dtype=cp.int32)
        if blocks:
            self.columns_kernel(
                ((blocks + 255) // 256,),
                (256,),
                (np.int32(blocks), block_rows, block_columns, node_offsets, columns, node_columns),
            )
        slots, begin = [], 0
        for key_array in keys:
            slots.append(
                torch.from_dlpack(inverse[begin : begin + key_array.size].astype(cp.int32))
            )
            begin += key_array.size
        self.slots = tuple(slots)
        self.node_offsets = torch.from_dlpack(node_offsets)
        self.operator = AssembledBoundaryTangent(
            torch.from_dlpack(offsets),
            torch.from_dlpack(columns),
            torch.zeros(capacity, dtype=torch.float64, device=self.device),
            torch.zeros((self.vertex_count, 3, 3), dtype=torch.float64, device=self.device),
            self.apply_kernel,
            cp,
            torch.from_dlpack(node_columns),
        )
        self.topology_key = key
        self._topology_sources = tuple(
            value for term in terms for value in (term.indices, *(term.topology_sources or ()))
        )
        self.topology_rebuilds += 1

    def prepare(self, operator):
        from cardioforger.solvers.preconditioning import _boundary_blocks

        terms, low_rank = _split_terms(operator)
        for term in low_rank:
            if term.factor.shape[:2] != (self.vertex_count, 3) or term.factor.device != self.device:
                raise ValueError("Low-rank boundary must match the assembled operator nodes/GPU")
        if len(low_rank) > 1:
            # Sums of positive semidefinite F Fᵀ terms are one term with the modes side by side.
            low_rank = (
                LowRankBoundaryTangent(
                    torch.cat([term.factor for term in low_rank], dim=2).contiguous()
                ),
            )
        if low_rank and not terms:
            return low_rank[0] if len(low_rank) == 1 else SumBoundaryTangent(low_rank)
        for term in terms:
            count, nodes = term.indices.shape
            if (
                term.indices.dtype != torch.int64
                or term.indices.device != self.device
                or not term.indices.is_contiguous()
                or term.matrix.shape != (count, 3 * nodes, 3 * nodes)
                or term.matrix.dtype != torch.float64
                or term.matrix.device != self.device
                or not term.matrix.is_contiguous()
                or (
                    term.fixed is not None
                    and (
                        term.fixed.shape != (self.vertex_count, 3)
                        or term.fixed.device != self.device
                        or term.fixed.dtype != torch.bool
                        or not term.fixed.is_contiguous()
                    )
                )
            ):
                raise ValueError("Expected contiguous FP64 boundary tangents on the operator GPU")
        cp = self.cp
        with (
            torch.cuda.device(self.device),
            cp.cuda.Device(self.device.index),
            cp.cuda.ExternalStream(torch.cuda.current_stream(self.device).cuda_stream),
        ):
            key = self._key(terms)
            if key != self.topology_key:
                self._prepare_topology(terms, key)
            target = self.operator
            target.values.zero_()
            for term, blocks in zip(terms, self.slots, strict=True):
                count = term.matrix.numel()
                if not count:
                    continue
                self.assemble_kernel(
                    ((count + 255) // 256,),
                    (256,),
                    (
                        np.int32(count),
                        np.int32(term.matrix.shape[-1]),
                        cp.from_dlpack(term.indices),
                        cp.from_dlpack(blocks),
                        cp.from_dlpack(self.node_offsets),
                        cp.from_dlpack(term.matrix),
                        np.uint64(0) if term.fixed is None else cp.from_dlpack(term.fixed),
                        cp.from_dlpack(target.values),
                    ),
                )
            # Preserve boundary-aware/reused preconditioner semantics, including
            # repeated local node IDs. It is refreshed once, outside captured Krylov.
            local_operator = SumBoundaryTangent(terms) if low_rank else operator
            if self.nodal_blocks:
                target.blocks.copy_(_boundary_blocks(local_operator, target.blocks[:, :, 0]))
            self.numerical_prepares += 1
            return SumBoundaryTangent((target, *low_rank)) if low_rank else target
