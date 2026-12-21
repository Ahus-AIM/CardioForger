"""Physical leaflet signal integration on exact ordered ray intervals.

Leaflet occupancy is never sampled on the voxel centers or eight slab planes.
The exact rounded triangle intervals supply every material discontinuity; Gauss
quadrature only approximates spatial variation of the signal *inside* a material.
The background remains an explicitly supplied live trilinear raster interpolant.
Its knots can be included so order two integrates that interpolant exactly along
any affine ray. This does not make categorical background anatomy differentiable.
"""

from dataclasses import dataclass, field

import numpy as np
import torch

from cardioforger.imaging.mr.tensor_acquisition import grid_coordinates, sample_points
from cardioforger.imaging.mr.tensor_acquisition_effects import chemical_shift_hz
from cardioforger.imaging.mr.tensor_geometry import (
    _geometry_ready_event,
    _GeometryInputGuard,
    _wait_geometry_ready,
)
from cardioforger.imaging.mr.tensor_signal import bssfp_response
from cardioforger.imaging.mr.tensor_slab_partition import IntervalPaint, partition_slab


class _QuadratureGuard(torch.autograd.Function):
    @staticmethod
    def forward(ctx, value, owner):
        ctx.owner = owner
        ctx.save_for_backward(*owner._static)
        return value.view_as(value)

    @staticmethod
    def backward(ctx, gradient):
        _ = ctx.saved_tensors
        ctx.owner._check()
        return gradient, None


class SlabGaussQuadrature:
    """Owned Gauss rule; live endpoints/points/signal are rebuilt on every call.

    ``sampler(points_m, owner_part_ids)`` receives points(N,B,Q,3) and integer
    owners(N,B,Q), and returns real/complex values(N,B,Q,...). Trailing channels
    can carry static signal, encoded signal, remaining blood signal and fraction
    together, ensuring they use precisely the same physical ownership.
    """

    def __init__(self, order=4, *, device="cpu", dtype=torch.float64, sample_budget=262144):
        if (
            type(order) is not int
            or order < 1
            or type(sample_budget) is not int
            or sample_budget < 1
        ):
            raise ValueError("Positive integer quadrature order and sample budget required")
        if dtype not in (torch.float32, torch.float64):
            raise ValueError("Quadrature requires float32 or float64 coordinates")
        nodes, weights = np.polynomial.legendre.leggauss(order)
        self.order, self.sample_budget = order, sample_budget
        self.nodes = torch.tensor((nodes + 1) / 2, dtype=dtype, device=device)
        self.weights = torch.tensor(weights / 2, dtype=dtype, device=device)
        self._static = (self.nodes, self.weights)
        self._versions = tuple(x._version for x in self._static)
        self._policy = (order, sample_budget)
        self._ready = _geometry_ready_event(self.nodes.device)

    def _check(self):
        if (
            self._policy != (self.order, self.sample_budget)
            or self.nodes is not self._static[0]
            or self.weights is not self._static[1]
            or self._versions != tuple(x._version for x in self._static)
        ):
            raise RuntimeError("Prepared slab quadrature mutated or replaced; rebuild it")
        _wait_geometry_ready(self._ready, self._static)

    def integrate(self, partition, origins, directions, sampler, *, average=True):
        """Integrate final ownership, with independent rule-order refinement control."""
        self._check()
        n, b = partition.segment_lengths.shape
        if origins.shape != (n, 3) or directions.shape != origins.shape:
            raise ValueError("One three-vector origin/direction per partition ray required")
        if any(
            x.dtype != self.nodes.dtype or x.device != self.nodes.device
            for x in (origins, directions, partition.boundaries)
        ):
            raise ValueError("Partition, rays and quadrature must share dtype and device")
        origins, directions = (_GeometryInputGuard.apply(x) for x in (origins, directions))
        nodes = _QuadratureGuard.apply(self.nodes, self)
        weights = _QuadratureGuard.apply(self.weights, self)
        chunks = []
        chunk_size = max(1, self.sample_budget // max(1, b * self.order))
        for first in range(0, max(n, 1), chunk_size):
            end = first + chunk_size
            lengths = partition.segment_lengths[first:end]
            t = partition.boundaries[first:end, :-1, None] + lengths[..., None] * nodes
            points = (
                origins[first:end, None, None] + t[..., None] * directions[first:end, None, None]
            )
            owners = partition.owner_part_ids[first:end, :, None].expand_as(t)
            values = sampler(points, owners)
            if values.shape[:3] != t.shape:
                raise ValueError("Signal sampler must return the common(ray,segment,Gauss) shape")
            width = partition.boundaries[first:end, -1] - partition.boundaries[first:end, 0]
            factor = lengths / torch.where(width > 0, width, 1)[:, None] if average else lengths
            factor = factor[..., None] * weights
            factor = factor.reshape(*factor.shape, *((1,) * (values.ndim - 3)))
            chunks.append((values * factor).sum((1, 2)))
        return _QuadratureGuard.apply(torch.cat(chunks, 0), self)


def trilinear_knot_paint(
    origins,
    directions,
    low,
    high,
    *,
    grid_origin_m,
    spacing_m,
    shape,
    rotation=None,
    maximum_planes_per_axis=64,
    base_part_id=0,
    name="trilinear_knots",
):
    """Insert all background interpolation knots without changing material ownership.

    The fresh floor-derived plane IDs are discrete branch choices. Crossing times
    stay live in the graph. ``maximum_planes_per_axis`` is a declared work bound;
    every call checks it and raises recoverably rather than dropping a crossing.
    This includes exterior zero nodes, preserving grid_sample's zero padding.
    """
    if type(maximum_planes_per_axis) is not int or maximum_planes_per_axis < 1:
        raise ValueError("Positive integer interpolation-plane work bound required")
    if origins.ndim != 2 or origins.shape[1] != 3 or directions.shape != origins.shape:
        raise ValueError("Matching(N,3) rays required")
    if len(shape) != 3 or any(type(x) is not int or x < 1 for x in shape):
        raise ValueError("Three positive grid dimensions required")
    o, d = (_GeometryInputGuard.apply(x) for x in (origins, directions))
    spacing = torch.as_tensor(spacing_m, dtype=o.dtype, device=o.device)
    origin = torch.as_tensor(grid_origin_m, dtype=o.dtype, device=o.device)
    lo, hi = (
        torch.as_tensor(x, dtype=o.dtype, device=o.device).expand(len(o)) for x in (low, high)
    )
    rotation = (
        torch.eye(3, dtype=o.dtype, device=o.device)
        if rotation is None
        else torch.as_tensor(rotation, dtype=o.dtype, device=o.device)
    )
    coordinate = ((o - origin) @ rotation) / spacing - 0.5
    slope = (d @ rotation) / spacing
    start = coordinate + lo[:, None] * slope
    stop = coordinate + hi[:, None] * slope
    lower, upper = torch.minimum(start, stop), torch.maximum(start, stop)
    count = torch.ceil(upper) - torch.floor(lower) + 1
    finite = (
        torch.isfinite(start).all()
        & torch.isfinite(stop).all()
        & torch.isfinite(spacing).all()
        & (spacing > 0).all()
        & (hi > lo).all()
    )
    if not bool(finite):
        raise ValueError("Finite rays and positive grid/slab spacing required")
    if bool((count > maximum_planes_per_axis).any()):
        raise ValueError("Ray exceeds interpolation-plane work bound; rebuild with a larger bound")
    planes = torch.floor(lower)[..., None] + torch.arange(
        maximum_planes_per_axis, device=o.device, dtype=o.dtype
    )
    moving = slope != 0
    parameters = (planes - coordinate[..., None]) / torch.where(moving, slope, 1)[..., None]
    valid = moving[..., None] & (planes >= -1) & (planes <= o.new_tensor(shape)[None, :, None])
    valid = valid & (parameters > lo[:, None, None]) & (parameters < hi[:, None, None])
    parameters = torch.where(valid, parameters, lo[:, None, None]).flatten(1)
    valid = valid.flatten(1)
    # Remove columns containing no crossing on any ray. Selection is a fresh
    # discrete branch; every retained crossing time remains differentiable.
    keep = valid.any(0)
    parameters, valid = parameters[:, keep], valid[:, keep]
    return IntervalPaint(
        name, base_part_id, (), (lo[:, None].expand_as(parameters), parameters, valid)
    )


def sample_volume_points(volume, points, *, origin_m, spacing_m, rotation=None):
    """Live trilinear real/complex volume samples with the canonical grid convention."""
    coordinates = grid_coordinates(points, origin_m, spacing_m, volume.shape[-3:], rotation)
    return sample_points(volume, coordinates)


def leaflet_bssfp_samples(
    points,
    owners,
    background,
    *,
    leaflet_part_ids,
    leaflet_role_indices,
    material_table,
    tr_ms,
    te_ms,
    flip_deg,
    field_t=1.5,
    frequency_hz=None,
    excitation=None,
    chemical_shift=False,
    dtype=torch.float64,
):
    """Replace only final leaflet owners with local complex bSSFP material response.

    ``material_table`` columns are PD,T1ms,T2ms,chemical_shift_ppm (extra columns
    allowed). ``frequency_hz`` is a fresh callable, including any *live* corrected
    susceptibility field. ``excitation`` is a fresh local flip callable. No field
    cache or geometry-independent susceptibility assumption is introduced here.
    """
    if len(leaflet_part_ids) != len(leaflet_role_indices) or not leaflet_part_ids:
        raise ValueError("Explicit matching leaflet part/role identities required")
    if material_table.ndim != 2 or material_table.shape[1] < 4:
        raise ValueError("Material table requires PD,T1,T2 and chemical-shift columns")
    if points.shape[:-1] != owners.shape or background.shape != owners.shape:
        raise ValueError("Points, ownership and background sample shapes must agree")
    role = torch.full_like(owners, leaflet_role_indices[0], dtype=torch.long)
    leaflet = torch.zeros_like(owners, dtype=torch.bool)
    for part, index in zip(leaflet_part_ids, leaflet_role_indices, strict=True):
        present = owners == part
        leaflet = leaflet | present
        role = torch.where(present, index, role)
    # Evaluate costly local fields/Bloch response only on actual final leaflet
    # owners; the exact union still precedes this discrete work selection.
    selected = torch.nonzero(leaflet.reshape(-1)).flatten()
    positions = points.reshape(-1, 3)[selected]
    properties = _GeometryInputGuard.apply(material_table)[role.reshape(-1)[selected]]
    frequency = positions[..., 0] * 0 if frequency_hz is None else frequency_hz(positions)
    if chemical_shift:
        frequency = frequency + chemical_shift_hz(properties[..., 3], field_t)
    flip = flip_deg if excitation is None else excitation(positions)
    response = bssfp_response(
        properties[..., 0],
        properties[..., 1],
        properties[..., 2],
        tr_ms,
        te_ms,
        flip,
        frequency,
        dtype=dtype,
    )
    result = background.to(response.dtype).reshape(-1).index_copy(0, selected, response)
    return result.reshape_as(background)


def interval_voxel_fractions(low, high, *, bins, part_ids, paints=(), base_part_id=0):
    """Exact longitudinal voxel fractions from physical intervals, without clamping.

    ``low/high`` describe one column; uniform longitudinal voxel boundaries are
    inserted before union/paint composition. Returns(N,bins,parts). A caller may
    average independently refined transverse Gauss rays to form a 3-D finite-
    volume susceptibility source. That transverse area quadrature is explicit,
    never an exact full-voxel intersection claim.
    """
    if type(bins) is not int or bins < 1:
        raise ValueError("Positive integer voxel bin count required")
    widths = high - low
    if not bool(torch.isfinite(low).all() & torch.isfinite(high).all() & (widths > 0).all()):
        raise ValueError("Finite positive voxel-column bounds required")
    fractions = torch.arange(1, bins, dtype=low.dtype, device=low.device) / bins
    edges = low[..., None] + widths[..., None] * fractions
    if edges.ndim == 1:
        n = paints[0].intervals[0].shape[0] if paints else 1
        edges = edges.expand(n, -1)
    starts = low.expand(edges.shape[0])[:, None].expand_as(edges)
    knots = IntervalPaint(
        "voxel_boundaries",
        base_part_id,
        (),
        (starts, edges, torch.ones_like(edges, dtype=torch.bool)),
    )
    partition = partition_slab(
        low, high, base_part_id=base_part_id, part_ids=part_ids, paints=(*paints, knots)
    )
    index = (
        torch.floor((partition.midpoints - low[..., None]) / widths[..., None] * bins)
        .long()
        .clamp(0, bins - 1)
    )
    columns = torch.zeros_like(index)
    for i, part in enumerate(part_ids):
        columns = torch.where(partition.owner_part_ids == part, i, columns)
    destination = index * len(part_ids) + columns
    values = partition.segment_fractions * bins
    result = values.new_zeros((len(values), bins * len(part_ids))).scatter_add(
        1, destination, values
    )
    return result.reshape(len(values), bins, len(part_ids))


@dataclass(frozen=True)
class LeafletSlabSample:
    image: torch.Tensor
    encoded_image: torch.Tensor | None
    blood_fraction: torch.Tensor | None
    blood_signal: torch.Tensor | None
    blood_signal_encoded: torch.Tensor | None
    metadata: dict
    leaflet_fractions: dict = field(default_factory=dict)
