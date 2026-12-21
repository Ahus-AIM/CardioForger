"""Exact scalar wall AD assembly and same-microstep closest-pair reuse."""

from pathlib import Path

import numpy as np
import torch


class StaticWallPairStep:
    """Internal first-order explicit-shell helper; no persistent physical state."""

    def __init__(self, shell):
        import cupy

        wall = shell.native_wall
        if (
            wall is None
            or wall.execution_backend != "static_closest_cached"
            or shell.dtype != torch.float32
            or shell.moving_supports
        ):
            raise ValueError("Wall pair reuse requires immutable static FP32 wall execution")
        expected = (
            (shell.nodal_area, torch.float32),
            (shell.vertex_thickness, torch.float32),
            (wall.half_thickness, torch.float32),
            (wall.start_distance, torch.float64),
            (wall.path_bound, torch.float64),
            (wall.velocities, torch.float64),
            (wall.triangles, torch.int64),
            (shell.fixed, torch.bool),
            (wall.start_inside, torch.bool),
        )
        if any(value.dtype != dtype or value.device != shell.device for value, dtype in expected):
            raise ValueError("Unsupported wall scalar assembly dtype/device")
        self.shell, self.wall = shell, wall
        with cupy.cuda.Device(shell.device.index):
            self.module = cupy.RawModule(
                code=Path(__file__).with_suffix(".cu").read_text(),
                options=("--std=c++17", "--fmad=false"),
            )
            self.kernel = self.module.get_function("wall_gradient")
            self._root_kernels = {
                name: self.module.get_function(name)
                for name in ("root_corner_products", "root_dot_terms", "root_finish")
            }

    def pairs(self, x):
        if self.wall.device.type == "cuda" and torch.cuda.is_current_stream_capturing():
            # Same capture-time execution lock as NativeShellWall._pairs. The
            # helper bypasses its autograd wrapper, not its lifecycle contract.
            self.wall._execution_captured = True
        return self.wall._execution.raw_pairs(x.detach().to(self.shell.dtype))

    def gradient(self, pairs):
        """Original scalar AD operation order, including the inclusive clamp tie."""
        return self.gradient_and_active(pairs)[0]

    def gradient_and_active(self, pairs):
        """Force gradient and the original strict root-damping activation mask."""
        import cupy

        signed, _, _, _, distance_gradient = pairs
        batch, nodes = signed.shape
        output = torch.empty_like(distance_gradient)
        active = torch.empty_like(signed, dtype=torch.bool)
        args = (
            np.int32(batch * nodes),
            np.int32(nodes),
            np.float32(0.5 * self.shell.options.wall_stiffness_pa_per_m),
            signed,
            distance_gradient,
            self.shell.nodal_area,
            self.shell.vertex_thickness,
            self.shell.fixed,
            self.wall.start_inside,
            self.wall.start_distance,
            self.wall.half_thickness,
            self.wall.path_bound,
            output,
            active,
        )
        stream = torch.cuda.current_stream(signed.device)
        with cupy.cuda.Device(signed.device.index), cupy.cuda.ExternalStream(stream.cuda_stream):
            self.kernel(
                ((batch * nodes + 127) // 128,),
                (128,),
                tuple(cupy.from_dlpack(a) if isinstance(a, torch.Tensor) else a for a in args),
            )
        return output, active

    def _root_launch(self, name, count, args):
        import cupy

        stream = torch.cuda.current_stream(self.shell.device)
        with (
            cupy.cuda.Device(self.shell.device.index),
            cupy.cuda.ExternalStream(stream.cuda_stream),
        ):
            self._root_kernels[name](
                ((count + 127) // 128,),
                (128,),
                tuple(cupy.from_dlpack(a) if isinstance(a, torch.Tensor) else a for a in args),
            )

    def damp(self, pairs, velocity, rate, dt, *, active=None):
        """Original normal damping arithmetic applied to the identical pair values."""
        signed, normal, ids, weights, _ = pairs
        if (
            velocity.dtype != torch.float64
            or signed.dtype != torch.float32
            or normal.dtype != torch.float32
            or weights.dtype != torch.float32
            or ids.dtype != torch.int64
        ):
            raise ValueError("Unsupported root normal damping dtype")
        velocity = velocity.contiguous()
        if active is None:
            active = (
                (signed < 0.5 * self.shell.vertex_thickness[None])
                & ~self.shell.fixed[None]
                & ~self.wall._inactive()
            )
        batch, nodes = signed.shape
        count = batch * nodes
        # Preserve both original Torch reductions, their contiguous shapes and
        # strides. Reassociation into a three-term scalar sum is not bitwise.
        products = torch.empty((batch, nodes, 3, 3), device=velocity.device, dtype=velocity.dtype)
        self._root_launch(
            "root_corner_products",
            count * 9,
            (np.int32(count), ids, weights, self.wall.triangles, self.wall.velocities, products),
        )
        wall_velocity = products.sum(-2)
        terms = torch.empty_like(velocity)
        self._root_launch(
            "root_dot_terms",
            count * 3,
            (np.int32(count), velocity, wall_velocity, normal, terms),
        )
        dot = terms.sum(-1, keepdim=True)
        output = torch.empty_like(velocity)
        theta = 1 - np.exp(-rate * dt)
        self._root_launch(
            "root_finish",
            count * 3,
            (np.int32(count), np.float64(theta), velocity, active, normal, dot, output),
        )
        return output
