"""Covered single-line-per-TR acquisition; older timing is explicitly retained."""

import numpy as np

from cardioforger.imaging.mr import kspace


def validate_history(protocol, frames):
    """Reject unsupported RF preparation/readout history in explicit acquisition mode."""
    if protocol.acquisition is None:
        return None
    times = kspace.line_times(protocol)
    half = protocol.acquisition.readout_duration_ms * 0.5e-3
    preparation = 0 if protocol.lagrangian is None else protocol.lagrangian.catalysation
    low = protocol.start_time_s - preparation * protocol.tr_ms * 1e-3
    high = float(times.max()) + half
    for kind, source in (
        (
            "geometry",
            frames.source_times_s
            if hasattr(frames, "source_times_s")
            else [f.time_s for f in frames],
        ),
        *(
            ([("flow", [f.flow.time_s for f in frames])])
            if protocol.blood_model == "lagrangian"
            else []
        ),
    ):
        source = np.asarray(source)
        if not np.isfinite(source).all() or np.any(np.diff(source) <= 0):
            raise ValueError(f"acquisition {kind} times must be finite and increasing")
        if low < source.min() - 1e-9 or high > source.max() + 1e-9:
            raise ValueError(
                f"acquisition {kind} history does not cover "
                f"RF preparation/readout [{low}, {high}] s"
            )
    return {
        "mode": "one_phase_line_per_TR",
        "readout_duration_ms": protocol.acquisition.readout_duration_ms,
        "history_required_s": [low, high],
        "preparation_pulses": preparation,
        "readout_motion_resolved": False,
        "limitation": (
            "finite readout support checked; signal evaluated at echo centre; "
            "gradients and motion during readout unresolved"
        ),
    }
