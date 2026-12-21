"""Bound directed pressure FMC storage without applying scalar reciprocity."""

import torch


def should_stream_pressure(engine, elements):
    """Avoid tile overhead for small banks; bound large default banks at 1 GiB."""
    policy = getattr(engine, "stream_pressure_rows", "auto")
    if isinstance(policy, bool):
        return policy
    if policy != "auto":
        raise ValueError("stream_pressure_rows must be auto, True or False")
    limit = getattr(engine, "pressure_bank_limit_bytes", 1 << 30)
    if type(limit) is not int or limit < 1:
        raise ValueError("pressure_bank_limit_bytes must be a positive integer")
    bank_bytes = 2 * engine.classes * elements * elements * (2 * engine.samples) * 4
    return bank_bytes > limit


def streamed_pressure_rows(bound, elements):
    """Form physical TX row tiles with all RX elements and each tile's adjoint.

    ``engine.stream_pressure_rows=False`` selects the original whole bank.
    Arbitrary Torch spectral controls and source/geometry VJPs continue through
    the existing per-tile implementations. Source chunks retain their order.
    Only the compact complex FMC result spans the entire aperture.
    """
    tile = getattr(bound.engine, "pressure_row_tile", 8)
    if type(tile) is not int or tile < 1:
        raise ValueError("pressure_row_tile must be a positive integer")
    from .pressure_source_cache import pressure_source_scope

    pieces, infos = [], []
    with pressure_source_scope(bound) as source_cache:
        for first in range(0, elements, tile):
            output, info = bound._form_cuda(
                None, kind="pressure", _row_range=(first, min(first + tile, elements))
            )
            pieces.append(output)
            infos.append(info)
    result = torch.cat(pieces, dim=0)
    info = dict(infos[0])
    info.update(
        pressure_row_execution="streamed directed TX tiles; full RX aperture",
        pressure_row_tile=min(tile, elements),
        pressure_row_tiles=len(pieces),
        impulse_bytes=max(item["impulse_bytes"] for item in infos),
        impulse_bytes_whole_bank=sum(item["impulse_bytes"] for item in infos),
        FFT_streams=sum(item["FFT_streams"] for item in infos),
    )
    if source_cache is not None:
        info["pressure_source_reuse"] = dict(source_cache.metadata)
    return result, info
