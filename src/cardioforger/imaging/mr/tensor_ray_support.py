"""Conservative ray/simplex support for live MR slice geometry.

The prepared objects contain topology and a bounded fitting domain only. Every
ray, simplex and radius is supplied fresh. A line segment is a convex combination
of its two endpoints, so bounding each endpoint's motion bounds every point's
motion. The same convex-hull argument applies to simplex vertex motion. Inflated
reference AABBs therefore retain every possible intersection in that domain.

Support checks, intersection evaluation and interval packing belong inside the
iteration timer. This module does not choose material ownership or replace any
physical intersection model. Padding intervals are invalid, never extra tissue.
"""

import math

import torch

from cardioforger.imaging.mr.tensor_geometry import (
    _geometry_ready_event,
    _GeometryInputGuard,
    _wait_geometry_ready,
)


def _values(value, like, count, name):
    value = torch.as_tensor(value, dtype=like.dtype, device=like.device)
    if value.ndim > 1 or (value.ndim and value.shape != (count,)):
        raise ValueError(f"{name} must be scalar or have {count} entries")
    return value.expand(count)


class PreparedRaySupport:
    """Candidate ray/simplex pairs certified for finite live slice segments.

    Rays are ``origin + t * direction``; directions need not be normalized.
    The caller supplies lower/upper t bounds explicitly. Radii bound rounded
    simplex extent (half the physical thickness for leaflets, zero for tets).
    All motion bounds are Euclidean metres, independently of ray parameterization.
    ``pack`` returns rows for ``active_rows`` only. Other rays have no intersection
    with this source anywhere inside the certified fitting domain.
    """

    def __init__(
        self,
        reference_origins,
        reference_directions,
        reference_vertices,
        topology,
        lower,
        upper,
        *,
        maximum_radius_m,
        max_endpoint_motion_m,
        max_vertex_motion_m,
        source_identity,
        pair_budget=1048576,
    ):
        if not source_identity or pair_budget < 1:
            raise ValueError("Explicit source identity and positive pair budget required")
        if any(not math.isfinite(x) or x < 0 for x in (max_endpoint_motion_m, max_vertex_motion_m)):
            raise ValueError("Finite nonnegative motion bounds required")
        if (
            reference_origins.ndim != 2
            or reference_origins.shape[-1] != 3
            or reference_directions.shape != reference_origins.shape
            or reference_vertices.ndim != 2
            or reference_vertices.shape[-1] != 3
            or topology.ndim != 2
            or topology.shape[-1] not in (2, 3, 4)
            or topology.dtype != torch.long
        ):
            raise ValueError("Expected ray/vertex three-vectors and integer simplex topology")
        tensors = (reference_origins, reference_directions, reference_vertices)
        if (
            not all(
                x.is_floating_point()
                and x.dtype == reference_origins.dtype
                and x.device == reference_origins.device
                for x in tensors
            )
            or topology.device != reference_origins.device
        ):
            raise ValueError("Reference geometry must share floating precision and device")
        self._topology = topology.detach().clone()
        self._vertices = reference_vertices.detach().clone()
        self._origins_shape = reference_origins.shape
        lo = _values(lower, reference_origins, len(reference_origins), "lower")
        hi = _values(upper, reference_origins, len(reference_origins), "upper")
        radius = _values(maximum_radius_m, reference_vertices, len(topology), "radius")
        if not bool(
            torch.isfinite(reference_origins).all()
            & torch.isfinite(reference_directions).all()
            & torch.isfinite(reference_vertices).all()
            & torch.isfinite(lo).all()
            & torch.isfinite(hi).all()
            & torch.isfinite(radius).all()
            & (radius >= 0).all()
            & (hi > lo).all()
            & (reference_directions.norm(dim=-1) > 0).all()
        ):
            raise ValueError("Finite geometry, positive slice intervals and nonzero axes required")
        if len(topology) and (
            int(topology.min()) < 0 or int(topology.max()) >= len(reference_vertices)
        ):
            raise ValueError("Topology vertex index out of range")
        self._endpoint_low = (reference_origins + lo[:, None] * reference_directions).detach()
        self._endpoint_high = (reference_origins + hi[:, None] * reference_directions).detach()
        self._radius = radius.detach().clone()
        self.max_endpoint_motion_m = max_endpoint_motion_m
        self.max_vertex_motion_m = max_vertex_motion_m
        self.source_identity = source_identity
        # Conservative arithmetic padding only; this does not enlarge evaluated tissue.
        scale = max(1.0, float(reference_vertices.abs().max()) if reference_vertices.numel() else 0)
        self.roundoff_padding_m = 8 * torch.finfo(reference_origins.dtype).eps * scale
        reach = radius + max_vertex_motion_m + max_endpoint_motion_m + self.roundoff_padding_m
        simplices = self._vertices[self._topology]
        box_low, box_high = simplices.amin(1), simplices.amax(1)
        ray_low = torch.minimum(self._endpoint_low, self._endpoint_high)
        ray_high = torch.maximum(self._endpoint_low, self._endpoint_high)
        rows, elements = [], []
        chunk = max(1, pair_budget // max(1, len(topology)))
        for first in range(0, len(ray_low), chunk):
            # If topology alone exceeds the budget, chunk it too. Then chunk=1,
            # preserving ray-major/face-major order across the appended blocks.
            for face_first in range(0, max(1, len(topology)), pair_budget):
                faces = slice(face_first, face_first + pair_budget)
                near = (
                    box_low[None, faces] - reach[None, faces, None]
                    <= ray_high[first : first + chunk, None]
                ).all(-1)
                near &= (
                    box_high[None, faces] + reach[None, faces, None]
                    >= ray_low[first : first + chunk, None]
                ).all(-1)
                pair = torch.nonzero(near)
                rows.append(pair[:, 0] + first)
                elements.append(pair[:, 1] + face_first)
        self._rows = torch.cat(rows) if rows else topology.new_empty(0)
        self._elements = torch.cat(elements) if elements else topology.new_empty(0)
        self._active, counts = torch.unique_consecutive(self._rows, return_counts=True)
        self._max_pairs = int(counts.max()) if len(counts) else 0
        self._packed_rows = torch.repeat_interleave(
            torch.arange(len(counts), device=topology.device), counts
        )
        starts = torch.cumsum(counts, 0) - counts
        self._slots = torch.arange(
            len(self._rows), device=topology.device
        ) - torch.repeat_interleave(starts, counts)
        self._static_names = (
            "_topology",
            "_vertices",
            "_endpoint_low",
            "_endpoint_high",
            "_radius",
            "_rows",
            "_elements",
            "_active",
            "_packed_rows",
            "_slots",
        )
        self._static = tuple(getattr(self, name) for name in self._static_names)
        self._versions = tuple(x._version for x in self._static)
        self._policy = (
            self.max_endpoint_motion_m,
            self.max_vertex_motion_m,
            self.source_identity,
            self._max_pairs,
            self._origins_shape,
        )
        self._ready = _geometry_ready_event(reference_origins.device)

    @property
    def active_rows(self):
        self._check_static()
        return self._active

    @property
    def pair_count(self):
        return len(self._rows)

    @property
    def element_ids(self):
        self._check_static()
        return self._elements

    def _check_static(self):
        if self._policy != (
            self.max_endpoint_motion_m,
            self.max_vertex_motion_m,
            self.source_identity,
            self._max_pairs,
            self._origins_shape,
        ):
            raise RuntimeError("Prepared ray support policy changed; rebuild it")
        if any(
            getattr(self, name) is not x
            for name, x in zip(self._static_names, self._static, strict=True)
        ) or self._versions != tuple(x._version for x in self._static):
            raise RuntimeError("Prepared ray support mutated or replaced; rebuild it")
        _wait_geometry_ready(self._ready, self._static)

    def select(
        self, origins, directions, vertices, lower, upper, radius_m, *, source_identity=None
    ):
        """Validate the live fitting domain and return matched geometry pairs.

        Returns origins(P,3), directions(P,3), simplices(P,K,3), radii(P).
        One explicit synchronization validates all bounds. There is no unsafe
        unchecked mode; rebuilding after a bound violation is the caller's choice.
        """
        self._check_static()
        if source_identity is not None and source_identity != self.source_identity:
            raise ValueError("Geometry source changed; rebuild ray support")
        if (
            origins.shape != self._origins_shape
            or directions.shape != origins.shape
            or vertices.shape != self._vertices.shape
        ):
            raise ValueError("Live topology differs from prepared ray support")
        if any(
            x.device != self._vertices.device or x.dtype != self._vertices.dtype
            for x in (origins, directions, vertices)
        ):
            raise ValueError("Live geometry must share prepared precision and device")
        lo = _values(lower, origins, len(origins), "lower")
        hi = _values(upper, origins, len(origins), "upper")
        radius = _values(radius_m, vertices, len(self._topology), "radius")
        endpoint_low, endpoint_high = (
            origins + lo[:, None] * directions,
            origins + hi[:, None] * directions,
        )
        valid = (
            torch.isfinite(origins).all()
            & torch.isfinite(directions).all()
            & torch.isfinite(vertices).all()
            & torch.isfinite(lo).all()
            & torch.isfinite(hi).all()
            & torch.isfinite(radius).all()
            & (hi > lo).all()
            & (directions.norm(dim=-1) > 0).all()
            & (radius >= 0).all()
            & (radius <= self._radius).all()
            & ((vertices - self._vertices).norm(dim=-1) <= self.max_vertex_motion_m).all()
            & ((endpoint_low - self._endpoint_low).norm(dim=-1) <= self.max_endpoint_motion_m).all()
            & (
                (endpoint_high - self._endpoint_high).norm(dim=-1) <= self.max_endpoint_motion_m
            ).all()
        )
        if not bool(valid):
            raise ValueError("Live geometry exceeds ray support bounds; rebuild support")
        origins, directions, vertices, radius = (
            _GeometryInputGuard.apply(x) for x in (origins, directions, vertices, radius)
        )
        return (
            origins[self._rows],
            directions[self._rows],
            vertices[self._topology[self._elements]],
            radius[self._elements],
        )

    def pack(self, intervals):
        """Pad matched-pair interval tensors onto active ray rows, preserving VJPs."""
        self._check_static()
        enter, exit, valid = intervals
        if enter.ndim == 1:
            enter, exit, valid = enter[:, None], exit[:, None], valid[:, None]
        if (
            enter.ndim != 2
            or enter.shape != exit.shape
            or enter.shape != valid.shape
            or len(enter) != self.pair_count
            or valid.dtype != torch.bool
        ):
            raise ValueError("Matched intervals must have identical (pairs,primitives) shapes")
        if (
            enter.device != self._vertices.device
            or exit.device != enter.device
            or valid.device != enter.device
            or enter.dtype != self._vertices.dtype
            or exit.dtype != enter.dtype
        ):
            raise ValueError("Intervals must share support precision and device")
        count = enter.shape[1]
        width = self._max_pairs * count
        index = (
            (self._packed_rows * self._max_pairs + self._slots)[:, None] * count
            + torch.arange(count, device=enter.device)
        ).reshape(-1)
        size = len(self._active) * width
        return tuple(
            x.new_zeros(size).index_copy(0, index, x.reshape(-1)).reshape(len(self._active), width)
            for x in (enter, exit, valid)
        )
