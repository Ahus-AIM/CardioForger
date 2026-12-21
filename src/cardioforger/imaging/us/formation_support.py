"""Ordered acoustic support packing before bounded CUDA formation chunks.

This only moves the existing hard support decisions ahead of chunk boundaries.
The complete per-kind source order and every tensor/basis follow the same index.
No support or autograd state survives a formation call.
"""

from dataclasses import dataclass

import torch


@dataclass
class FormationSources:
    values: tuple
    bases: tuple
    indices: torch.Tensor
    input_rows: int
    exact_skipped: int
    lens_skipped: int


def select_sources(operator, q, amplitude, mask, vectors, gaussian_tx, tensor_constants, specs):
    """Apply the formation support policy to one whole kind (or oracle chunk)."""
    engine = operator.engine
    q = q.float().contiguous()
    amplitude = amplitude.float().contiguous()
    mask = mask.contiguous()
    vectors = vectors.float().contiguous()
    pressure = bool(specs[0])
    source_specs = specs[1]
    if gaussian_tx is None:
        lens = (engine.elevation.response(q[:, 1], q[:, 2]) ** 2).float()
        path = q.new_zeros(len(q))
        gain = q.new_zeros(len(q))
        incident = torch.zeros_like(q)
    else:
        path, gain, lens = engine.transmit_path_and_gain(gaussian_tx, q)
        incident = (
            engine.scheme.incident_direction(gaussian_tx, q) if pressure else torch.zeros_like(q)
        )
    values = (q, amplitude, mask, vectors, lens, path, gain, incident)
    differentiable = torch.is_grad_enabled() and (
        bool(source_specs)
        or any(t.requires_grad for t in (*values, engine.element_x, tensor_constants))
    )
    coefficient = vectors if pressure else amplitude
    nonzero = (coefficient != 0).any(1) if pressure else coefficient != 0
    active = q[:, 2] > 0
    if differentiable:
        forward = (
            operator.gradient_support == "forward"
            and getattr(engine.elevation, "name", None) == "gaussian_lens"
        )
        if not lens.requires_grad or forward:
            active = active & (lens != 0)
        # Compact material descriptors request the coefficient tangent even
        # when its forward tensor is detached and exactly zero.
        if not coefficient.requires_grad and not source_specs:
            active = active & nonzero
    else:
        active = active & (lens != 0) & nonzero
    if source_specs:
        potential = nonzero
        for _, _, basis in source_specs:
            potential = potential | ((basis != 0).any(1) if pressure else basis != 0)
        active = active & potential
    exact_count = int(active.sum())
    if gaussian_tx is None and operator.elevation_power_floor:
        active = active & lens.ge(operator.elevation_power_floor)
    indices = active.nonzero().flatten()
    count = len(indices)
    return FormationSources(
        tuple(t.index_select(0, indices).contiguous() for t in values),
        tuple(
            (i, control, basis.index_select(0, indices).contiguous())
            for i, control, basis in source_specs
        ),
        indices,
        len(q),
        len(q) - exact_count,
        exact_count - count,
    )


def formation_chunks(operator, q, amplitude, mask, vectors, gaussian_tx, tensor_constants, specs):
    """Yield packed source chunks and their original per-kind indices.

    ``chunk_reference`` retains the original chunk boundaries and support work.
    ``global`` packs once so sparse chunks share row launches. Physical source
    kinds are passed independently; scalar and directed pressure never mix.
    """
    global_support = operator.support_execution == "global"
    outer_chunk = max(1, len(q)) if global_support else operator.chunk
    for first in range(0, len(q), outer_chunk):
        last = min(first + outer_chunk, len(q))
        local_specs = tuple((i, c, b[first:last]) for i, c, b in specs[1])
        selected = select_sources(
            operator,
            q[first:last],
            amplitude[first:last],
            mask[first:last],
            vectors[first:last],
            gaussian_tx,
            tensor_constants,
            (specs[0], local_specs),
        )
        # Return counts even for empty support. No row kernel is launched.
        for start in range(0, max(1, len(selected.indices)), operator.chunk):
            end = start + operator.chunk
            yield (
                tuple(t[start:end] for t in selected.values),
                tuple((i, c, b[start:end]) for i, c, b in selected.bases),
                selected.indices[start:end] + first,
                selected.exact_skipped if start == 0 else 0,
                selected.lens_skipped if start == 0 else 0,
            )
