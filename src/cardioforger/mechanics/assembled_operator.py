"""Optional assembled FE operator, with unchanged double-precision coefficients.

Topology is prepared once on the CPU. Every numerical reassembly and matrix
application stays on the GPU. Shared element contributions are summed once per
linear system instead of separately at every Krylov matrix-vector product.
Boundary operators and constrained-DOF masking remain the caller's responsibility.
"""

import numpy as np
import torch


def csr_topology(cells, vertex_count):
    """Return CSR graph and the slot of every element's 12-by-12 coefficient."""
    cells = np.asarray(cells)
    if cells.ndim != 2 or cells.shape[1] != 4 or not np.issubdtype(cells.dtype, np.integer):
        raise ValueError("Expected integer tetrahedra with four vertex IDs")
    if vertex_count <= 0 or cells.size == 0 or cells.min() < 0 or cells.max() >= vertex_count:
        raise ValueError("Invalid mesh vertex count or connectivity")
    dof = (3 * cells[:, :, None] + np.arange(3)).reshape(-1, 12)
    size = vertex_count * 3
    keys = (dof[:, :, None] * np.int64(size) + dof[:, None, :]).reshape(-1)
    # Every node owns its dense diagonal 3x3 block, also nodes of no element (fixed nodes of a
    # cell-less surface); for a mesh whose nodes are all in elements this adds nothing.
    own = (3 * np.arange(vertex_count)[:, None] + np.arange(3)).reshape(-1, 3).astype(np.int64)
    diagonal = (own[:, :, None] * size + own[:, None, :]).reshape(-1)
    unique, inverse = np.unique(np.concatenate([keys, diagonal]), return_inverse=True)
    slots = inverse[: len(keys)]
    if (
        unique.size > np.iinfo(np.int32).max
        or slots.size > np.iinfo(np.int32).max
        or size >= np.iinfo(np.int32).max
    ):
        raise ValueError("CSR topology exceeds supported int32 indices")
    rows, columns = unique // size, unique % size
    offsets = np.r_[0, np.cumsum(np.bincount(rows, minlength=size))]
    return offsets.astype(np.int32), columns.astype(np.int32), slots.astype(np.int32)


def node_block_columns(offsets, columns, bs):
    """Node-row offsets and one neighbor index per dense ``bs`` x ``bs`` block.

    Requires the row-major dense-block layout of the assembled FE and Galerkin
    matrices (each node row lists ``bs`` columns per neighbor node, ascending).
    """
    offsets = np.asarray(offsets, dtype=np.int64)
    columns = np.asarray(columns, dtype=np.int64)
    rows = len(offsets) - 1
    if rows % bs:
        raise ValueError("Row count is not a multiple of the block size")
    starts = offsets[0:rows:bs]
    lengths = offsets[1 : rows + 1 : bs] - starts
    if (lengths % bs).any() or (starts % (bs * bs)).any():
        raise ValueError("CSR rows are not dense node blocks")
    for a in range(bs):
        if not np.array_equal(offsets[a:rows:bs] - starts, a * lengths):
            raise ValueError("CSR rows of one node differ in length")
    node_offsets = np.r_[starts, offsets[-1]] // (bs * bs)
    degree = np.diff(node_offsets)
    first = np.repeat(starts, degree) + bs * (
        np.arange(node_offsets[-1]) - np.repeat(node_offsets[:-1], degree)
    )
    neighbours = columns[first] // bs
    expected = (bs * neighbours[:, None] + np.arange(bs)).reshape(-1)
    for a in range(bs):
        index = (np.repeat(starts + a * lengths, degree * bs)) + (
            np.arange(len(expected)) - np.repeat(bs * node_offsets[:-1], degree * bs)
        )
        if not np.array_equal(columns[index], expected):
            raise ValueError("CSR columns are not dense node blocks")
    return node_offsets.astype(np.int32), neighbours.astype(np.int32)


_ASSEMBLE = r"""
extern "C" __global__ void assemble(
    const int n, const int* slots, const double* elements, double* values) {
  const int i=blockDim.x*blockIdx.x+threadIdx.x;
  if(i<n) atomicAdd(values+slots[i],elements[i]);
}
extern "C" __global__ void csr_apply(
    const int rows, const int* offsets, const int* columns,
    const double* values, const double* x, double* out) {
  const int lane=threadIdx.x%32;
  const int row=(blockDim.x*blockIdx.x+threadIdx.x)/32;
  if(row>=rows) return;
  double sum=0.;
  for(int i=offsets[row]+lane;i<offsets[row+1];i+=32)
    sum+=values[i]*x[columns[i]];
  for(int delta=16;delta>0;delta/=2)
    sum+=__shfl_down_sync(0xffffffff,sum,delta);
  if(lane==0) out[row]=sum;
}
// Newmark inertial terms: out = free (M (free a) + C (free v)) for two assembled
// matrices of this pattern (dense 3x3 node blocks, one neighbour index per block, 8 lanes
// per node row, FP64 fused multiply-adds).
extern "C" __global__ void __launch_bounds__(256) inertial_apply(
    const int nodes, const int* noff, const int* nbr, const double* mass,
    const double* damping, const bool* free, const double* accel, const double* velocity,
    double* out) {
  const int lane=threadIdx.x%32, sub=lane%8;
  const int node=(blockIdx.x*blockDim.x+threadIdx.x)/8;
  if(node-lane/8>=nodes) return;
  const bool valid=node<nodes;
  double acc[3]={0.,0.,0.};
  if(valid){
    const int k0=noff[node], degree=noff[node+1]-k0, rowlen=3*degree;
    for(int j=sub;j<degree;j+=8){
      const int column=3*nbr[k0+j];
      double a[3],v[3];
      for(int c=0;c<3;c++){
        a[c]=free[column+c]?accel[column+c]:0.;
        v[c]=free[column+c]?velocity[column+c]:0.;
      }
      for(int r=0;r<3;r++){
        const long long base=9LL*k0+r*rowlen+3*j;
        acc[r]=fma(mass[base+2],a[2],fma(mass[base+1],a[1],fma(mass[base],a[0],acc[r])));
        acc[r]=fma(damping[base+2],v[2],fma(damping[base+1],v[1],fma(damping[base],v[0],acc[r])));
      }
    }
  }
  for(int r=0;r<3;r++)for(int d=4;d>0;d/=2)acc[r]+=__shfl_xor_sync(0xffffffff,acc[r],d);
  if(!valid||sub>=3) return;
  const int row=3*node+sub;
  out[row]=free[row]?(sub==0?acc[0]:sub==1?acc[1]:acc[2]):0.;
}
"""


class AssembledElementOperator:
    """A fixed sparse graph with GPU-refreshed values and no state approximation."""

    def __init__(self, cells, vertex_count, *, device):
        import cupy as cp

        self.device = torch.device(device)
        if self.device.type != "cuda":
            raise ValueError("AssembledElementOperator requires a CUDA device")
        self.device = torch.device(
            "cuda",
            torch.cuda.current_device() if self.device.index is None else self.device.index,
        )
        self.element_count = len(cells)
        self.vertex_count = vertex_count
        offsets, columns, slots = csr_topology(cells, vertex_count)
        self.cp = cp
        with (
            torch.cuda.device(self.device),
            cp.cuda.Device(self.device.index),
            cp.cuda.ExternalStream(torch.cuda.current_stream(self.device).cuda_stream),
        ):
            self.slots = torch.as_tensor(slots, device=self.device)
            self.offsets = torch.as_tensor(offsets, device=self.device)
            self.columns = torch.as_tensor(columns, device=self.device)
            self.values = torch.zeros(len(columns), dtype=torch.float64, device=self.device)
            module = cp.RawModule(code=_ASSEMBLE, options=("--std=c++17", "--fmad=false"))
            self.kernel = module.get_function("assemble")
            self.apply_kernel = module.get_function("csr_apply")
            self.inertial_kernel = module.get_function("inertial_apply")
        self._node_columns = None
        self.prepared = False

    def assemble_into(self, elements, values):
        """Assemble per-element matrices of this pattern into separate ``values``."""
        if elements.shape != (self.element_count, 12, 12) or not elements.is_contiguous():
            raise ValueError("Provide contiguous element matrices of the prepared mesh")
        cp = self.cp
        with (
            torch.cuda.device(self.device),
            cp.cuda.Device(self.device.index),
            cp.cuda.ExternalStream(torch.cuda.current_stream(self.device).cuda_stream),
        ):
            values.zero_()
            count = elements.numel()
            self.kernel(
                ((count + 255) // 256,),
                (256,),
                (
                    np.int32(count),
                    cp.from_dlpack(self.slots),
                    cp.from_dlpack(elements),
                    cp.from_dlpack(values),
                ),
            )
        return values

    def node_columns(self):
        """Node-row offsets and one neighbor index per dense 3x3 block (cached)."""
        if self._node_columns is None:
            node_offsets, neighbours = node_block_columns(
                self.offsets.cpu().numpy(), self.columns.cpu().numpy(), 3
            )
            self._node_columns = (
                torch.as_tensor(node_offsets, device=self.device),
                torch.as_tensor(neighbours, device=self.device),
            )
        return self._node_columns

    def inertial(self, mass_values, damping_values, free, accel, velocity):
        """free * (M (free a) + C (free v)) for assembled M and C values of this pattern."""
        node_offsets, neighbours = self.node_columns()
        out = torch.empty_like(accel)
        cp = self.cp
        with (
            torch.cuda.device(self.device),
            cp.cuda.Device(self.device.index),
            cp.cuda.ExternalStream(torch.cuda.current_stream(self.device).cuda_stream),
        ):
            self.inertial_kernel(
                ((8 * self.vertex_count + 255) // 256,),
                (256,),
                (
                    np.int32(self.vertex_count),
                    *(
                        cp.from_dlpack(value.contiguous())
                        for value in (
                            node_offsets,
                            neighbours,
                            mass_values,
                            damping_values,
                            free,
                            accel,
                            velocity,
                        )
                    ),
                    cp.from_dlpack(out),
                ),
            )
        return out

    def prepare(self, elements):
        if (
            elements.shape != (self.element_count, 12, 12)
            or elements.dtype != torch.float64
            or elements.device != self.device
            or not elements.is_contiguous()
        ):
            raise ValueError("Provide contiguous float64 element matrices on the operator GPU")
        cp = self.cp
        with (
            torch.cuda.device(self.device),
            cp.cuda.Device(self.device.index),
            cp.cuda.ExternalStream(torch.cuda.current_stream(self.device).cuda_stream),
        ):
            self.values.zero_()
            count = elements.numel()
            self.kernel(
                ((count + 255) // 256,),
                (256,),
                (
                    np.int32(count),
                    cp.from_dlpack(self.slots),
                    cp.from_dlpack(elements),
                    cp.from_dlpack(self.values),
                ),
            )
        self.prepared = True

    def __call__(self, vector):
        if not self.prepared:
            raise RuntimeError("Assemble the current linear system before applying it")
        if (
            vector.shape != (self.vertex_count, 3)
            or vector.dtype != torch.float64
            or vector.device != self.device
        ):
            raise ValueError("Provide a float64 vertex vector on the operator GPU")
        cp = self.cp
        with (
            torch.cuda.device(self.device),
            cp.cuda.Device(self.device.index),
            cp.cuda.ExternalStream(torch.cuda.current_stream(self.device).cuda_stream),
        ):
            flat = vector.contiguous().reshape(-1)
            value = torch.empty_like(flat)
            rows = 3 * self.vertex_count
            self.apply_kernel(
                ((rows + 7) // 8,),
                (256,),
                (
                    np.int32(rows),
                    cp.from_dlpack(self.offsets),
                    cp.from_dlpack(self.columns),
                    cp.from_dlpack(self.values),
                    cp.from_dlpack(flat),
                    cp.from_dlpack(value),
                ),
            )
            return value.reshape(self.vertex_count, 3)
