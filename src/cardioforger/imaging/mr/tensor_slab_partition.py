"""Exact ordered ownership of ray intervals within a live slice slab.

Intervals use ``x = origin + t * direction`` without normalizing direction.
Lengths below are in t units (metres for unit directions); fractions are
invariant to positive reparameterization. This integrates piecewise constant
material ownership exactly, not a spatially varying material signal. The live
subinterval midpoints/weights also support subsequent texture quadrature.

Sorting, interval validity, eligibility and ownership are discrete branches.
Derivatives are valid while their ordering/active branches remain unchanged.
At touching/duplicate boundaries, tangencies, zero width and branch crossings
the integral need not be differentiable; autograd returns the stable-sort
branch derivative. No endpoints or numerical geometry are detached or cached.
"""

from collections.abc import Sequence
from dataclasses import dataclass

import torch

from cardioforger.imaging.mr.tensor_geometry import _GeometryInputGuard


class _DiscreteInputGuard(torch.autograd.Function):
    """Preserve version checks for caller-owned non-differentiable branches."""

    @staticmethod
    def forward(ctx, value, *branches):
        ctx.save_for_backward(*branches)
        return value.view_as(value)

    @staticmethod
    def backward(ctx, gradient):
        branches = ctx.saved_tensors  # Access performs PyTorch's version checks.
        return (gradient, *((None,) * len(branches)))


@dataclass(frozen=True)
class IntervalPaint:
    """Union one interval set, then repaint eligible *current* part IDs.

    ``intervals`` contains enter, exit and bool valid tensors of shape (N,K).
    A self-target paint still owns its final region, matching sequential paint
    semantics. An empty eligibility tuple never paints; it is not a wildcard.
    """

    name: str
    target_part_id: int
    eligible_part_ids: tuple[int, ...]
    intervals: tuple[torch.Tensor, torch.Tensor, torch.Tensor]


@dataclass(frozen=True)
class SlabPartition:
    """Common sorted segments and exact final material/region integrals.

    Material columns follow ``part_ids``; region columns follow ``region_names``
    (base first, then paints). Zero-length segments are retained, making the
    output shape independent of changed endpoint values. ``segment_fractions``
    sums to one on nonempty finite slabs and zero otherwise. Region integrals
    describe final effective ownership, not each paint's raw occupancy.
    """

    part_ids: tuple[int, ...]
    region_names: tuple[str, ...]
    boundaries: torch.Tensor
    segment_lengths: torch.Tensor
    segment_fractions: torch.Tensor
    owner_part_ids: torch.Tensor
    owner_region_indices: torch.Tensor
    material_lengths: torch.Tensor
    material_fractions: torch.Tensor
    region_lengths: torch.Tensor
    region_fractions: torch.Tensor

    @property
    def midpoints(self) -> torch.Tensor:
        return self.boundaries[:, :-1] + self.segment_lengths * 0.5

    def sample_points(self, origins: torch.Tensor, directions: torch.Tensor) -> torch.Tensor:
        """Live world sample points; directions are used exactly as supplied."""
        expected = (self.boundaries.shape[0], 3)
        if origins.shape != expected or directions.shape != expected:
            raise ValueError(f"origins and directions must both have shape {expected}")
        return origins[:, None, :] + self.midpoints[..., None] * directions[:, None, :]

    def integrate_samples(self, values: torch.Tensor, *, average: bool = True) -> torch.Tensor:
        """Integrate one real/complex value per common segment, with optional channels.

        Midpoint sampling of a varying field is quadrature, not an exact field
        integral. Constant material values and affine ray fields are exact.
        """
        if values.ndim < 2 or values.shape[:2] != self.segment_lengths.shape:
            raise ValueError("values must start with the common (ray, segment) dimensions")
        weights = self.segment_fractions if average else self.segment_lengths
        return (values * weights.reshape(*weights.shape, *((1,) * (values.ndim - 2)))).sum(1)


def partition_slab(
    low: torch.Tensor,
    high: torch.Tensor,
    *,
    base_part_id: int | torch.Tensor,
    part_ids: Sequence[int],
    paints: Sequence[IntervalPaint] = (),
) -> SlabPartition:
    """Partition live slabs using sorted enter/+1, exit/-1 event sweeps.

    ``low``/``high`` are scalar or (N,) tensors. All endpoint tensors share
    their floating dtype/device. ``base_part_id`` is an explicit integer or
    discrete (N,) integer tensor. The caller supplies every possible part ID.
    Invalid/nonfinite/reversed primitive intervals contribute no events.
    Nonfinite, zero or reversed slabs return finite zero lengths and fractions.
    Eligibility is applied after union within each paint, in supplied order.

    Work is O(B log B + P*B) per ray for B boundaries and P paints; there is
    no interval-by-subinterval membership table. All tensors are per-call.
    Caller-owned endpoints, slab bounds, validity masks and base IDs must not
    be mutated between forward and backward; their version checks are retained.
    """
    ids = tuple(part_ids)
    paints = tuple(paints)
    if not ids or len(set(ids)) != len(ids) or any(type(x) is not int for x in ids):
        raise ValueError("part_ids must be distinct explicit integers")
    names = ("base", *(paint.name for paint in paints))
    if len(set(names)) != len(names) or any(not isinstance(x, str) or not x for x in names):
        raise ValueError("paint names must be nonempty, unique, and different from base")
    if low.dtype not in (torch.float32, torch.float64) or high.dtype != low.dtype:
        raise ValueError("slab bounds must have one shared float32/float64 dtype")
    if low.device != high.device or low.ndim > 1 or high.ndim > 1:
        raise ValueError("slab bounds must be scalar or (N,) on one device")
    sizes = [x.numel() for x in (low, high) if x.ndim == 1]
    for paint in paints:
        if paint.target_part_id not in ids or any(x not in ids for x in paint.eligible_part_ids):
            raise ValueError("paint target and eligible IDs must occur in part_ids")
        enter, exit, valid = paint.intervals
        if enter.ndim != 2 or exit.shape != enter.shape or valid.shape != enter.shape:
            raise ValueError("interval enter/exit/valid must share shape (N,K)")
        if enter.dtype != low.dtype or exit.dtype != low.dtype or valid.dtype != torch.bool:
            raise ValueError("interval endpoints must match bounds dtype and valid must be bool")
        if any(x.device != low.device for x in (enter, exit, valid)):
            raise ValueError("all intervals and slab bounds must share a device")
        sizes.append(enter.shape[0])
    if isinstance(base_part_id, torch.Tensor):
        if base_part_id.ndim != 1 or base_part_id.dtype not in (torch.int32, torch.int64):
            raise ValueError("base_part_id tensor must be discrete integer (N,)")
        if base_part_id.device != low.device:
            raise ValueError("base_part_id must share the bounds device")
        sizes.append(base_part_id.numel())
    elif type(base_part_id) is not int or base_part_id not in ids:
        raise ValueError("base_part_id must occur in part_ids")
    n = sizes[0] if sizes else 1
    if any(size != n for size in sizes):
        raise ValueError("all ray dimensions must match")
    input_bounds = (low, high)
    low = _GeometryInputGuard.apply(low).expand(n)
    high = _GeometryInputGuard.apply(high).expand(n)
    slab_valid = torch.isfinite(low) & torch.isfinite(high) & (high > low)
    low = torch.where(torch.isfinite(low), low, 0.0)
    high = torch.where(slab_valid, high, low)
    width = high - low
    denominator = torch.where(slab_valid, width, 1.0)

    boundaries = [low[:, None], high[:, None]]
    events = []
    offset = 2
    for paint in paints:
        enter, exit, valid = paint.intervals
        enter = _GeometryInputGuard.apply(enter)
        exit = _GeometryInputGuard.apply(exit)
        valid = valid & torch.isfinite(enter) & torch.isfinite(exit) & (exit > enter)
        enter = torch.where(valid, enter, low[:, None])
        exit = torch.where(valid, exit, low[:, None])
        enter = torch.minimum(torch.maximum(enter, low[:, None]), high[:, None])
        exit = torch.minimum(torch.maximum(exit, low[:, None]), high[:, None])
        active = valid & slab_valid[:, None] & (exit > enter)
        boundaries.extend((enter, exit))
        events.append((offset, enter.shape[1], active))
        offset += 2 * enter.shape[1]
    boundaries, order = torch.cat(boundaries, dim=1).sort(dim=1, stable=True)
    branches = [*input_bounds, *(value for paint in paints for value in paint.intervals)]
    if isinstance(base_part_id, torch.Tensor):
        branches.append(base_part_id)
    boundaries = _DiscreteInputGuard.apply(boundaries, *branches)
    ranks = torch.empty_like(order).scatter(
        1, order, torch.arange(offset, device=low.device).expand(n, -1)
    )
    lengths = boundaries[:, 1:] - boundaries[:, :-1]
    fractions = lengths / denominator[:, None]
    if isinstance(base_part_id, torch.Tensor):
        matches = torch.stack([base_part_id == x for x in ids], dim=1)
        # User input rejection must remain recoverable on CUDA. The explicit
        # synchronization belongs to this call, never an asynchronous assert
        # which can poison the caller's CUDA context.
        if not bool(matches.any(1).all()):
            raise ValueError("base_part_id must occur in part_ids")
        owner = matches.to(torch.long).argmax(1)[:, None].expand_as(lengths)
    else:
        owner = torch.full_like(lengths, ids.index(base_part_id), dtype=torch.long)
    region = torch.zeros_like(owner)
    for index, (paint, (start, count, active)) in enumerate(zip(paints, events, strict=True), 1):
        depth = torch.zeros_like(order).scatter_add(
            1, ranks[:, start : start + count], active.long()
        )
        depth = depth.scatter_add(
            1, ranks[:, start + count : start + 2 * count], -active.long()
        ).cumsum(1)[:, :-1]
        eligible = torch.zeros_like(owner, dtype=torch.bool)
        for part_id in paint.eligible_part_ids:
            eligible = eligible | (owner == ids.index(part_id))
        replace = (depth > 0) & eligible
        owner = torch.where(replace, ids.index(paint.target_part_id), owner)
        region = torch.where(replace, index, region)

    def totals(weights, columns, count):
        return weights.new_zeros((n, count)).scatter_add(1, columns, weights)

    id_tensor = torch.tensor(ids, dtype=torch.long, device=low.device)
    return SlabPartition(
        ids,
        names,
        boundaries,
        lengths,
        fractions,
        id_tensor[owner],
        region,
        totals(lengths, owner, len(ids)),
        totals(fractions, owner, len(ids)),
        totals(lengths, region, len(names)),
        totals(fractions, region, len(names)),
    )
