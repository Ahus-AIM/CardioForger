"""Optional eight-node spatial block Jacobi for the complete nonsymmetric CSR.

Static connected partitions are built only at configuration time. Numerical
principal blocks refresh from current bulk and boundary values for every solve.
The physical operator and its true-residual checks are never approximated.
"""

from collections import deque

import numpy as np
import torch
from scipy.sparse import csr_matrix

from cardioforger.solvers.linear_termination import ConditionalLinearSolve

_KERNEL = r"""
extern "C" __global__ void init_patch(const int count,const int width,
 const int* dofs,const bool* free,double* matrix) {
 int i=blockIdx.x*blockDim.x+threadIdx.x;
 if(i>=count*width*width)return;
 int p=i/(width*width),r=(i/width)%width,c=i%width;
 int g=dofs[p*width+r];
 matrix[i]=(r==c && (g<0 || !free[g]))?1.:0.;
}
extern "C" __global__ void gather_patch(const int rows,const int width,
 const int* offsets,const int* columns,const double* values,
 const int* patch,const int* local,const bool* free,double* matrix) {
 int row=blockIdx.x*blockDim.x+threadIdx.x;
 if(row>=rows || !free[row])return;
 int p=patch[row],r=local[row];
 for(int i=offsets[row];i<offsets[row+1];++i) {
  int col=columns[i];
  if(patch[col]==p && free[col])
    matrix[(p*width+r)*width+local[col]]+=values[i];
 }
}
extern "C" __global__ void fallback(const int count,const int width,
 const int* info,const int* dofs,const double* nodal,double* inverse,
 int* bad,int* count_bad) {
 int p=blockIdx.x;
 __shared__ int invalid;
 if(threadIdx.x==0)invalid=(info[p]!=0);
 __syncthreads();
 for(int i=threadIdx.x;i<width*width;i+=blockDim.x)
  if(!isfinite(inverse[p*width*width+i]))atomicExch(&invalid,1);
 __syncthreads();
 if(threadIdx.x==0){bad[p]=invalid;if(invalid)atomicAdd(count_bad,1);}
 if(!invalid)return;
 for(int i=threadIdx.x;i<width*width;i+=blockDim.x) {
  int r=i/width,c=i%width,g=dofs[p*width+r];
  double value=0.;
  if(g<0)value=(r==c)?1.:0.;
  else if(r/3==c/3){
    bool finite=true;
    for(int k=0;k<9;k++)finite=finite && isfinite(nodal[(g/3)*9+k]);
    value=finite?nodal[(g/3)*9+(r%3)*3+c%3]:((r==c)?1.:0.);
  }
  inverse[p*width*width+i]=value;
 }
}
extern "C" __global__ void patch_apply(const int rows,const int width,
 const int* patch,const int* local,const int* dofs,
 const double* inverse,const double* vector,const bool* free,double* output) {
 int lane=threadIdx.x%32;
 int row=(blockIdx.x*blockDim.x+threadIdx.x)/32;
 if(row>=rows)return;
 int p=patch[row],r=local[row];
 double sum=0.;
 if(lane<width){int g=dofs[p*width+lane];
  if(g>=0 && free[g])sum=inverse[(p*width+r)*width+lane]*vector[g];}
 for(int d=16;d>0;d/=2)sum+=__shfl_down_sync(0xffffffff,sum,d);
 if(lane==0)output[row]=free[row]?sum:0.;
}
"""


def connected_patches(cells, nodes, maximum=8):
    """Deterministic connected, disjoint node groups; CPU configuration only."""
    cells, nodes = np.asarray(cells), np.asarray(nodes)
    if not isinstance(maximum, int) or isinstance(maximum, bool) or not 1 <= maximum <= 8:
        raise ValueError("Spatial patches require between one and eight nodes")
    if nodes.ndim != 2 or nodes.shape[1] != 3 or not len(nodes) or not np.isfinite(nodes).all():
        raise ValueError("Spatial partition requires finite node coordinates")
    if (
        cells.ndim != 2
        or cells.shape[1] != 4
        or not np.issubdtype(cells.dtype, np.integer)
        or (cells.size and (cells.min() < 0 or cells.max() >= len(nodes)))
        or 3 * len(nodes) >= np.iinfo(np.int32).max
    ):
        raise ValueError("Spatial partition requires valid int32-sized tetrahedral connectivity")
    n = len(nodes)
    keys = np.unique((cells[:, :, None] * np.int64(n) + cells[:, None, :]).ravel())
    row, col = keys // n, keys % n
    adj = csr_matrix((np.ones(len(row), np.int8), (row, col)), shape=(n, n))
    labels = np.full(n, -1, np.int32)
    groups = []
    for seed in np.lexsort((np.arange(n), np.diff(adj.indptr))):
        if labels[seed] >= 0:
            continue
        number = len(groups)
        members = []
        queue = deque([int(seed)])
        queued = {int(seed)}
        while queue and len(members) < maximum:
            vertex = queue.popleft()
            if labels[vertex] >= 0:
                continue
            labels[vertex] = number
            members.append(vertex)
            neighbors = adj.indices[adj.indptr[vertex] : adj.indptr[vertex + 1]]
            available = neighbors[labels[neighbors] < 0]
            available = available[
                np.argsort(np.linalg.norm(nodes[available] - nodes[vertex], axis=1), kind="stable")
            ]
            for other in available:
                if int(other) not in queued:
                    queue.append(int(other))
                    queued.add(int(other))
        groups.append(members)
    return groups


class SpatialPatchInverse:
    """Current full-CSR principal inverses with finite device fallback.

    Eight nodes give at most 24 DOFs per disjoint patch. Singular/nonfinite
    inverses fall back to existing nodal inverses; nonfinite nodal inverses use
    identity. Fixed and padded DOFs never contribute to the applied vector.
    """

    def __init__(self, groups, free):
        import cupy as cp

        if (
            free.device.type != "cuda"
            or free.dtype != torch.bool
            or free.ndim != 2
            or free.shape[1] != 3
            or not free.is_contiguous()
        ):
            raise ValueError("Spatial preconditioning requires contiguous CUDA Boolean (nodes, 3)")
        if not groups or any(not 1 <= len(group) <= 8 for group in groups):
            raise ValueError("Spatial groups must each contain one to eight nodes")
        members = np.concatenate(groups)
        if not np.issubdtype(members.dtype, np.integer) or not np.array_equal(
            np.sort(members), np.arange(len(free))
        ):
            raise ValueError("Spatial groups must partition every node exactly once")
        self.cp = cp
        self.device = free.device
        self.free = free.reshape(-1)
        self.width = 3 * max(map(len, groups))
        self.count = len(groups)
        n = free.numel()
        dofs = np.full((self.count, self.width), -1, np.int32)
        patch = np.empty(n, np.int32)
        local = np.empty(n, np.int32)
        for p, group in enumerate(groups):
            ids = (3 * np.asarray(group)[:, None] + np.arange(3)).ravel()
            dofs[p, : len(ids)] = ids
            patch[ids] = p
            local[ids] = np.arange(len(ids))
        self.dofs = torch.as_tensor(dofs, device=self.device)
        self.patch = torch.as_tensor(patch, device=self.device)
        self.local = torch.as_tensor(local, device=self.device)
        self.matrix = torch.empty(
            (self.count, self.width, self.width), device=self.device, dtype=torch.float64
        )
        self.inverse = torch.empty_like(self.matrix)
        self.invalid = torch.zeros(self.count, device=self.device, dtype=torch.int32)
        self.invalid_count = torch.zeros((), device=self.device, dtype=torch.int32)
        self.prepared = False
        with torch.cuda.device(self.device), cp.cuda.Device(self.device.index):
            module = cp.RawModule(code=_KERNEL, options=("--std=c++17", "--fmad=false"))
            self.kernels = {
                name: module.get_function(name)
                for name in ("init_patch", "gather_patch", "fallback", "patch_apply")
            }
            for kernel in self.kernels.values():
                kernel.compile()

    @property
    def signature(self):
        return (
            self.width,
            self.count,
            *(x.data_ptr() for x in (self.dofs, self.patch, self.local, self.inverse, self.free)),
        )

    def clear(self):
        """Invalidate numerical preparation while keeping captured buffers alive."""
        self.prepared = False

    def launch(self, name, grid, block, args):
        cp = self.cp
        with (
            torch.cuda.device(self.device),
            cp.cuda.Device(self.device.index),
            cp.cuda.ExternalStream(torch.cuda.current_stream(self.device).cuda_stream),
        ):
            converted = tuple(cp.from_dlpack(x) if isinstance(x, torch.Tensor) else x for x in args)
            self.kernels[name](grid, block, converted)

    def prepare(self, bulk, boundary, nodal_inverse):
        count, width = self.count, self.width
        n = self.free.numel()
        if bulk is None:
            raise ValueError("Spatial preconditioning needs the current complete bulk CSR")
        if (
            nodal_inverse.shape != (n // 3, 3, 3)
            or nodal_inverse.dtype != torch.float64
            or nodal_inverse.device != self.device
        ):
            raise ValueError("Spatial fallback requires same-device FP64 nodal inverses")
        # inv_ex commonly returns column-major blocks. The raw fallback kernel
        # reads row-major entries; materialize on CUDA rather than transposing
        # a nonsymmetric nodal inverse by interpreting its storage incorrectly.
        nodal_inverse = nodal_inverse.contiguous()
        for operator in (bulk, boundary):
            if operator is not None and (
                operator.offsets.shape != (n + 1,)
                or operator.offsets.dtype != torch.int32
                or operator.columns.dtype != torch.int32
                or operator.values.dtype != torch.float64
                or any(
                    x.device != self.device or not x.is_contiguous()
                    for x in (operator.offsets, operator.columns, operator.values)
                )
            ):
                raise ValueError("Spatial preparation requires current same-device int32/FP64 CSR")
        self.launch(
            "init_patch",
            ((count * width * width + 255) // 256,),
            (256,),
            (np.int32(count), np.int32(width), self.dofs, self.free, self.matrix),
        )
        for operator in (bulk, boundary):
            if operator is not None:
                self.launch(
                    "gather_patch",
                    ((n + 127) // 128,),
                    (128,),
                    (
                        np.int32(n),
                        np.int32(width),
                        operator.offsets,
                        operator.columns,
                        operator.values,
                        self.patch,
                        self.local,
                        self.free,
                        self.matrix,
                    ),
                )
        result = torch.linalg.inv_ex(self.matrix, check_errors=False)
        self.inverse.copy_(result.inverse)
        self.invalid_count.zero_()
        self.launch(
            "fallback",
            (count,),
            (128,),
            (
                np.int32(count),
                np.int32(width),
                result.info,
                self.dofs,
                nodal_inverse,
                self.inverse,
                self.invalid,
                self.invalid_count,
            ),
        )
        self.prepared = True
        return self

    def apply(self, vector):
        if not self.prepared:
            raise RuntimeError("Refresh spatial principal blocks before applying the inverse")
        if (
            vector.shape != (self.free.numel() // 3, 3)
            or vector.dtype != torch.float64
            or vector.device != self.device
            or not vector.is_contiguous()
        ):
            raise ValueError("Spatial application requires contiguous same-device FP64 (nodes, 3)")
        out = torch.empty_like(vector)
        n = vector.numel()
        self.launch(
            "patch_apply",
            ((n + 7) // 8,),
            (256,),
            (
                np.int32(n),
                np.int32(self.width),
                self.patch,
                self.local,
                self.dofs,
                self.inverse,
                vector,
                self.free,
                out,
            ),
        )
        return out


class SpatialConditionalSolve(ConditionalLinearSolve):
    """Unchanged BiCGSTAB recurrence with the refreshed spatial right inverse."""

    @staticmethod
    def signature(solver, matrix, rhs, operator):
        pc = solver._spatial_preconditioner
        if pc is None:
            raise RuntimeError("Configure spatial8 before entering a mechanical solve")
        return (*ConditionalLinearSolve.signature(solver, matrix, rhs, operator), pc.signature)

    def __init__(self, solver, matrix, rhs, operator):
        # Retain captured device buffers even if a later configuration replaces PC.
        self.spatial = solver._spatial_preconditioner
        super().__init__(solver, matrix, rhs, operator)

    def _initialize_preconditioner(self):
        # Mechanics refreshes current full-CSR blocks before graph replay. Numeric
        # preparation is included in solve time; no stale block is reused.
        pass

    def _precondition(self, vector):
        return self.spatial.apply(vector)
