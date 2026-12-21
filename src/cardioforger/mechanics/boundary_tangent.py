"""Local GPU boundary Jacobians and fixed-shape matrix-vector products."""

from dataclasses import dataclass
from functools import cache
from pathlib import Path

import numpy as np
import torch


class _BoundaryKernels:
    def __init__(self):
        import cupy

        self.cp = cupy
        self.module = cupy.RawModule(
            code=Path(__file__).with_name("boundary_tangent.cu").read_text(),
            options=("--std=c++17", "--fmad=false"),
        )
        self.functions = {}

    def call(self, name, count, device, *args):
        if not count:
            return
        cp = self.cp
        with (
            torch.cuda.device(device),
            cp.cuda.Device(device.index),
            cp.cuda.ExternalStream(torch.cuda.current_stream(device).cuda_stream),
        ):
            if name not in self.functions:
                self.functions[name] = self.module.get_function(name)
            values = tuple(cp.from_dlpack(a) if isinstance(a, torch.Tensor) else a for a in args)
            blocks = (count + 3) // 4 if name == "apply_boundary" else (count + 63) // 64
            threads = 128 if name == "apply_boundary" else 64
            self.functions[name]((blocks,), (threads,), (np.int32(count), *values))


@cache
def _device_kernels(device):
    return _BoundaryKernels()


@dataclass
class BoundaryTangent:
    """Nonsymmetric follower Jacobian; application stays on its input device."""

    indices: torch.Tensor
    matrix: torch.Tensor
    fixed: torch.Tensor | None
    kernels: _BoundaryKernels | None = None
    topology_key: object = None
    topology_sources: tuple[torch.Tensor, ...] | None = None
    topology_indices: torch.Tensor | None = None

    def apply(self, direction):
        if self.fixed is not None:
            direction = direction.masked_fill(self.fixed, 0)
        direction = direction.contiguous()
        out = torch.zeros_like(direction)
        count, width = self.indices.shape
        if self.kernels is not None:
            self.kernels.call(
                "apply_boundary",
                count,
                direction.device,
                np.int32(width),
                self.indices,
                self.matrix,
                direction,
                out,
            )
        else:
            local = direction[self.indices].reshape(count, width * 3)
            values = torch.bmm(self.matrix, local[..., None]).reshape(-1, 3)
            out.index_add_(0, self.indices.reshape(-1), values)
        return out if self.fixed is None else out.masked_fill(self.fixed, 0)

    __call__ = apply


@dataclass
class SumBoundaryTangent:
    terms: tuple[BoundaryTangent, ...]

    def apply(self, direction):
        result = torch.zeros_like(direction)
        for term in self.terms:
            result = result + term.apply(direction)
        return result

    __call__ = apply


def contact_linearize(boundary, nodes):
    """Differentiate every active contact pair once, including both moving surfaces."""
    indices = boundary.pair_indices
    matrix = nodes.new_empty((len(indices), 18, 18))
    if nodes.is_cuda:
        kernels = getattr(boundary, "_tangent_kernels", None)
        if kernels is None:
            kernels = boundary._tangent_kernels = _device_kernels(nodes.device)
        kernels.call(
            "contact_tangent",
            len(indices),
            nodes.device,
            nodes.contiguous(),
            indices,
            boundary.pair_shape.contiguous(),
            boundary.pair_active,
            np.float64(boundary.alpha),
            np.float64(boundary.transition_distance),
            np.float64(boundary.scaling),
            np.int32(boundary.force_mode == "balanced"),
            matrix,
        )
    else:
        # CPU fallback is an independent autograd oracle; avoid corpus-size Jacobians.
        kernels = None
        for q in range(len(indices)):
            local_nodes = nodes[indices[q]].detach().requires_grad_(True)
            shape = boundary.pair_shape[q]
            active = boundary.pair_active[q]
            from cardioforger.mechanics.boundary import _contact_pair_force

            matrix[q] = torch.func.jacfwd(
                lambda x, shape=shape, active=active: _contact_pair_force(
                    x[None],
                    shape[None],
                    active[None],
                    boundary.alpha,
                    boundary.transition_distance,
                    boundary.scaling,
                    boundary.force_mode,
                )[0]
            )(local_nodes).reshape(18, 18)
    return BoundaryTangent(indices, matrix, boundary.fixed, kernels)


def pressure_linearize(nodes, surfaces, pressures, fixed=None):
    """Follower-pressure Jacobian for the provided pressure values, including dp-free geometry."""
    if nodes.is_cuda and nodes.dtype != torch.float64:
        raise ValueError("CUDA pressure tangents require float64 nodal coordinates")
    if not pressures:
        return BoundaryTangent(
            torch.empty((0, 3), dtype=torch.int64, device=nodes.device),
            nodes.new_empty((0, 9, 9)),
            fixed,
        )
    indices = torch.cat(tuple(surfaces[label] for label in pressures)).to(torch.int64).contiguous()
    values = torch.cat(
        tuple(
            nodes.new_full((len(surfaces[label]),), 1.0) * pressure
            for label, pressure in pressures.items()
        )
    ).contiguous()
    matrix = nodes.new_empty((len(indices), 9, 9))
    if nodes.is_cuda:
        kernels = _device_kernels(nodes.device)
        kernels.call(
            "pressure_tangent",
            len(indices),
            nodes.device,
            nodes.contiguous(),
            indices,
            values,
            matrix,
        )
    else:
        kernels = None
        from cardioforger.mechanics.boundary import pressure_force

        for q, pressure in enumerate(values):
            tri = torch.arange(3, device=nodes.device)[None]
            matrix[q] = torch.func.jacfwd(
                lambda x, p=pressure, tri=tri: pressure_force(x, {0: tri}, {0: p})
            )(nodes[indices[q]]).reshape(9, 9)
    return BoundaryTangent(
        indices,
        matrix,
        fixed,
        kernels,
        ("pressure", tuple(pressures)),
        tuple(surfaces[label] for label in pressures),
        indices,
    )
