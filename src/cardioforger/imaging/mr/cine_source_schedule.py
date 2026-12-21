"""Prepared temporal brackets for every RF, transport event and echo query.

Only discrete bracket identities are copied to the host. Interpolation weights
and source fields remain live device tensors, including their autograd graphs.
The object and bounded inference scratch belong to one acquisition call.
Differentiation and mutated sources retain fresh interpolation expressions.
"""

from dataclasses import dataclass, field
from itertools import pairwise

import torch

from .cine_spin_history import SpinSource


def _can_cache_differences(values):
    """Bound inference-only scratch; memory pressure retains ordinary interpolation."""
    if torch.is_grad_enabled() or torch.is_inference_mode_enabled() or not values:
        return False
    device = values[0].device
    if any(
        v.device != device or not v.is_cuda or v.dtype != torch.float32 or v.is_inference()
        for v in values
    ):
        return False
    required = sum(v[1:].numel() * v.element_size() for v in values)
    allocated = torch.cuda.memory_allocated(device)
    free, total = torch.cuda.mem_get_info(device)
    available = free + max(torch.cuda.memory_reserved(device) - allocated, 0)
    # The current acquisition still needs transport/readout workspace. Neither
    # retained differences nor their arithmetic are required for correctness.
    return 0 < required <= min(4 * 2**30, 0.75 * total - allocated, available / 2)


@dataclass(frozen=True)
class _TransportFields:
    t1_ms: torch.Tensor
    t2_ms: torch.Tensor
    frequency_hz: torch.Tensor
    velocity_m_s: torch.Tensor


@dataclass(frozen=True)
class PreparedSourceSchedule:
    """Columns are RF, event midpoints, then echo; rows are RF pulse identities."""

    sources: SpinSource
    indices: torch.Tensor
    weights: dict[torch.dtype, torch.Tensor]
    event_count: int
    _host_indices: tuple[tuple[int, ...], ...]

    _knots: tuple = field(init=False, repr=False)
    _delta_knots: tuple | None = field(init=False, repr=False)
    _delta_versions: tuple = field(init=False, repr=False)

    def __post_init__(self):
        # Reuse one unbind graph per field. Repeated tensor indexing would make
        # every query's backward allocate a full (T,X,Y,Z) zero gradient before
        # scattering one knot into it. Knot views accumulate locally instead,
        # and one UnbindBackward assembles the bank gradient at the end.
        object.__setattr__(
            self, "_knots", tuple(tuple(v.unbind(0)) for v in vars(self.sources).values())
        )
        values = tuple(vars(self.sources).values())
        # One acquisition owns fixed inference banks. Repeated queries use the
        # same rounded subtraction instead of recomputing it at every event.
        deltas = None
        if _can_cache_differences(values):
            deltas = tuple(tuple((v[1:] - v[:-1]).unbind(0)) for v in values)
        object.__setattr__(self, "_delta_knots", deltas)
        object.__setattr__(
            self, "_delta_versions", () if deltas is None else tuple(v._version for v in values)
        )

    @classmethod
    def from_bank(cls, bank, rf_times_s, event_edges_s, te_s, time_map=None):
        if rf_times_s.ndim != 1 or rf_times_s.device != bank.times_s.device:
            raise ValueError("RF times must be one-dimensional and on the source device")
        edges = tuple(float(v) for v in event_edges_s)
        if len(edges) < 2 or any(b <= a for a, b in pairwise(edges)):
            raise ValueError("source schedule needs increasing event boundaries")
        offsets = (0.0, *((a + b) * 0.5 for a, b in pairwise(edges)), float(te_s))
        scanner_times = rf_times_s[:, None] + rf_times_s.new_tensor(offsets)[None]
        if time_map is None:
            query = torch.remainder(scanner_times, bank.period_s) + bank.source_start_s
        else:
            # Declared rhythm: per-beat re-timing of the one source beat (host float64 map).
            query = scanner_times.new_tensor(time_map(scanner_times.detach().cpu().numpy()))
        indices = (torch.searchsorted(bank.times_s, query, right=True) - 1).clamp(
            0, len(bank.times_s) - 2
        )
        # Tensor indexing below is vectorized. There is one bracket transfer for
        # the complete call instead of scalar extraction for every source field.
        lower, upper = bank.times_s[indices], bank.times_s[indices + 1]
        weight = (query - lower) / (upper - lower)
        source_fields = tuple(vars(bank.sources).values())
        weights = {dtype: weight.to(dtype) for dtype in {field.dtype for field in source_fields}}
        host_indices = tuple(tuple(row) for row in indices.detach().cpu().tolist())
        prepared = cls(bank.sources, indices, weights, len(edges) - 1, host_indices)
        object.__setattr__(prepared, "velocity_gradient_support", bank.velocity_gradient_support)
        return prepared

    def _values(self, pulse, slot, fields):
        if tuple(fields) == (1, 2, 3, 4):
            from .cine_source_interpolation_cuda import transport

            fused = transport(self, pulse, slot)
            if fused is not None:
                return fused
        index = self._host_indices[pulse][slot]
        weights = {dtype: value[pulse, slot] for dtype, value in self.weights.items()}
        source_fields = tuple(vars(self.sources).values())

        def interpolate(number):
            field, knots = source_fields[number], self._knots[number]
            weight = weights[field.dtype]
            if (
                self._delta_knots is not None
                and not torch.is_grad_enabled()
                and field._version == self._delta_versions[number]
            ):
                difference = self._delta_knots[number][index]
            else:
                # Preserve live queries and every derivative if the caller
                # changes a source or requests autograd after preparation.
                difference = knots[index + 1] - knots[index]
            return knots[index] + weight * difference

        return tuple(interpolate(number) for number in fields)

    def _at(self, pulse, slot):
        return SpinSource(*self._values(pulse, slot, range(6)))

    def excitation_at_rf(self, pulse):
        """RF rotation consumes excitation only; all full queries remain available."""
        return self._values(pulse, 0, (5,))[0]

    def transport_at_event(self, pulse, event):
        """Transport consumes relaxation, frequency and velocity, without PD."""
        return _TransportFields(*self._values(pulse, event + 1, (1, 2, 3, 4)))

    def at_rf(self, pulse):
        return self._at(pulse, 0)

    def at_event(self, pulse, event):
        return self._at(pulse, event + 1)

    def at_echo(self, pulse):
        return self._at(pulse, self.event_count + 1)
