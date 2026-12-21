"""Opt-in execution of the unchanged signed closest-feature wall distance.

Only prescribed stationary walls are supported. Geometry is refreshed outside
captured microsteps, at the original candidate refresh. CUDA computes the same
face/edge nearest point and tie order in one kernel. The distance VJP retains
the selected closest-feature projection Jacobian,
including tangential floating-point roundoff; wall coordinates are prescribed.
Only first-order distance derivatives are provided, as used by explicit shell
forces; higher-order differentiation fails closed. Reference execution remains
available in ``NativeShellWall``.
"""

import contextlib
from pathlib import Path

import numpy as np
import torch
from torch.autograd.function import once_differentiable

_KERNELS = {}


def _kernel(dtype, name="wall_pairs"):
    scalar = "float" if dtype == torch.float32 else "double"
    key = scalar, name
    if key not in _KERNELS:
        import cupy

        source = Path(__file__).with_suffix(".cu").read_text().replace("SCALAR_TYPE", scalar)
        kernel = cupy.RawKernel(
            source,
            name,
            options=("--std=c++17", "--fmad=false"),
        )
        kernel.compile()
        _KERNELS[key] = kernel
    return _KERNELS[key]


class _Distance(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, execution, dense):
        signed, normal, ids, weights, gradient = execution.raw_pairs(x, dense=dense)
        ctx.save_for_backward(gradient)
        ctx.mark_non_differentiable(normal, ids, weights)
        return signed, normal, ids, weights

    @staticmethod
    @once_differentiable
    def backward(ctx, signed_grad, normal_grad, ids_grad, weights_grad):
        (gradient,) = ctx.saved_tensors
        return signed_grad[..., None] * gradient, None, None


class StaticWallExecution:
    """Immutable-topology wall cache; moving poses explicitly fail closed.

    ``cache_geometry`` is a separate opt-in from the C003 implementation. It
    freezes all geometry outputs only while exact candidate-boundary scans prove
    that coordinates, topology and zero velocity retain their original values.
    The original candidate refresh cadence and coverage checks are unchanged.
    """

    def __init__(self, wall, *, fused=True, cache_geometry=False):
        self.wall = wall
        self.cache_geometry = cache_geometry
        self.geometry = None
        self._immutable = None
        self._search_triangle = None
        self.refresh()
        if fused and wall.device.type == "cuda":
            import cupy

            with cupy.cuda.Device(wall.device.index):
                self.kernel = _kernel(wall.dtype)
                self.distance_kernel = _kernel(torch.float64, "wall_distances")
                self.kernel.compile()
                self.distance_kernel.compile()

    def _remember_immutable(self):
        self._immutable = {}
        for name in ("positions", "velocities", "triangles", "edge_faces"):
            value = getattr(self.wall, name)
            self._immutable[name] = {
                "tensor": value,
                "pointer": value.data_ptr(),
                "shape": value.shape,
                "stride": value.stride(),
                "offset": value.storage_offset(),
                "dtype": value.dtype,
                "device": value.device,
                "version": value._version,
                "baseline": value.detach().clone(),
            }
        self._search_triangle = self.wall.positions[self.wall.triangles].contiguous()
        self.zero_advance_is_noop = self._zero_add_is_bitwise_noop(
            self.wall.positions, self.wall.velocities
        )

    @staticmethod
    def _zero_add_is_bitwise_noop(positions, velocities):
        return torch.equal(positions.view(torch.int64), (positions + velocities).view(torch.int64))

    def _validate_immutable(self):
        """Exact boundary scans also detect raw aliases that bypass Tensor._version.

        Accumulate all device predicates before the single host read. Four
        independent ``torch.equal`` calls would serialize the overlapping EP
        stream at every wall refresh even though the guard data are independent.
        """
        if not bool(self.immutable_predicate()):
            raise ValueError("Cached wall geometry or zero velocity changed")

    @contextlib.contextmanager
    def deferred_guard(self):
        """Refreshes inside skip the per-refresh immutable scan (device-resident interval
        execution: the caller evaluates ``immutable_predicate`` once per interval, before
        the interval's first refresh, and reads it with the interval's coverage)."""
        if not self.cache_geometry or self.geometry is None:
            raise ValueError("Deferred guard requires initialized immutable cached geometry")
        previous, self._guard_deferred = getattr(self, "_guard_deferred", False), True
        try:
            yield
        finally:
            self._guard_deferred = previous

    def immutable_predicate(self):
        """Host metadata checks (raise) and the device predicate of the exact scans."""
        predicates = []
        for name, old in self._immutable.items():
            value = getattr(self.wall, name)
            if (
                value is not old["tensor"]
                or value.data_ptr() != old["pointer"]
                or value.shape != old["shape"]
                or value.stride() != old["stride"]
                or value.storage_offset() != old["offset"]
                or value.dtype != old["dtype"]
                or value.device != old["device"]
                or value._version < old["version"]
            ):
                raise ValueError("Cached wall geometry storage or version changed")
            if name == "velocities" or (name == "positions" and self.zero_advance_is_noop):
                value, baseline = value.view(torch.int64), old["baseline"].view(torch.int64)
            else:
                baseline = old["baseline"]
            predicates.append((value == baseline).all())
        # Original zero-velocity advances and same-pose checkpoint restores
        # increment versions without changing coordinates. Those are valid.
        for name, old in self._immutable.items():
            old["version"] = getattr(self.wall, name)._version
        return torch.stack(predicates).all()

    def validate_restore(self, staged):
        if self.cache_geometry and not torch.equal(
            staged["velocities"].view(torch.int64),
            self._immutable["velocities"]["baseline"].view(torch.int64),
        ):
            raise ValueError("Cached wall restore changes zero-velocity baseline bits")
        if self.cache_geometry and not torch.equal(
            staged["positions"], self._immutable["positions"]["baseline"]
        ):
            raise ValueError("Cached wall execution rejects a changed prescribed pose")
        if (
            self.cache_geometry
            and self.zero_advance_is_noop
            and not torch.equal(
                staged["positions"].view(torch.int64),
                self._immutable["positions"]["baseline"].view(torch.int64),
            )
        ):
            raise ValueError("Cached wall restore changes signed-zero geometry bits")
        if (
            self.cache_geometry
            and self.zero_advance_is_noop
            and not self._zero_add_is_bitwise_noop(staged["positions"], staged["velocities"])
        ):
            raise ValueError("Cached wall restore changes signed-zero advance semantics")

    def refresh(self):
        if self.cache_geometry and self.geometry is not None:
            if not getattr(self, "_guard_deferred", False):
                self._validate_immutable()
            return
        if bool((self.wall.velocities != 0).any()):
            raise ValueError("Static wall execution requires zero prescribed wall velocity")
        # A cached geometry is a one-time setup sum (fixed summation order).
        geometry = self.wall._reference_geometry(setup=self.cache_geometry)
        values = tuple(value.detach().contiguous() for value in geometry)
        if self.geometry is None:
            self.geometry = values
            if self.cache_geometry:
                self._remember_immutable()
        else:
            for target, value in zip(self.geometry, values, strict=True):
                target.copy_(value)

    def candidate_distances(self, x, *, query_ids=None):
        if x.device.type != "cuda":
            return None
        import cupy

        wall = self.wall
        # Search always retains the exact FP64 wall coordinates and query, as
        # in the original dense oracle. Only temporary broadcast arrays vanish.
        triangle = (
            self._search_triangle
            if self.cache_geometry
            else wall.positions[wall.triangles].contiguous()
        )
        query = x.detach().to(torch.float64).contiguous()
        if query_ids is not None:
            query = query.reshape(-1, 3).index_select(0, query_ids)[None].contiguous()
        b, n, _ = query.shape
        faces = len(triangle)
        result = torch.empty((b, n, faces), device=x.device, dtype=torch.float64)
        stream = torch.cuda.current_stream(x.device)
        with cupy.cuda.Device(x.device.index), cupy.cuda.ExternalStream(stream.cuda_stream):
            self.distance_kernel(
                ((b * n * faces + 255) // 256,),
                (256,),
                (
                    cupy.asarray(query),
                    cupy.asarray(triangle),
                    cupy.asarray(result),
                    np.int32(b * n),
                    np.int32(faces),
                ),
            )
        return result

    def retained_candidate_distances(self, x, face_ids):
        """Opt-in discovery hook; unchanged FP64 primitive over retained k faces."""
        if not self.cache_geometry:
            raise ValueError("Retained discovery requires immutable cached geometry")
        from cardioforger.components.shell_wall_refresh import retained_distances

        return retained_distances(self, x, face_ids)

    def pairs(self, x, *, dense=False):
        return _Distance.apply(x, self, dense)

    def reference_pairs(self, x, *, dense=False):
        with torch.enable_grad():
            y = x.detach().requires_grad_(True)
            values = self.wall._reference_pairs(y, dense=dense)
            gradient = torch.autograd.grad(values[0].sum(), y)[0]
        return (*[value.detach() for value in values], gradient.detach())

    def raw_pairs(self, x, *, dense=False):
        if x.device.type != "cuda" or x.dtype != self.wall.dtype:
            return self.reference_pairs(x, dense=dense)
        import cupy

        wall = self.wall
        triangle, normal, edge_normal, vertex_normal = self.geometry
        b, n, _ = x.shape
        ids = (
            torch.arange(len(triangle), device=x.device, dtype=torch.int64)[None, None]
            .expand(b, n, -1)
            .contiguous()
            if dense
            else wall.candidates
        )
        k = ids.shape[-1]
        if k > 1024:
            # The dense oracle is retained without a bounded-k kernel restriction.
            return self.reference_pairs(x, dense=dense)
        signed = torch.empty((b, n), device=x.device, dtype=x.dtype)
        direction = torch.empty_like(x)
        faces = torch.empty((b, n), device=x.device, dtype=torch.int64)
        weights = torch.empty_like(x)
        gradient = torch.empty_like(x)
        arrays = (
            x.contiguous(),
            triangle,
            normal,
            edge_normal,
            vertex_normal,
            wall.triangles,
            ids,
            signed,
            direction,
            faces,
            weights,
            gradient,
        )
        stream = torch.cuda.current_stream(x.device)
        with cupy.cuda.Device(x.device.index), cupy.cuda.ExternalStream(stream.cuda_stream):
            self.kernel(
                (b * n,),
                (128,),
                (*[cupy.asarray(value.detach()) for value in arrays], np.int32(b * n), np.int32(k)),
            )
        return signed, direction, faces, weights, gradient
