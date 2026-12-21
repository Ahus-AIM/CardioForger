"""Exact continuous-cine source selection before decoding saved field arrays."""

from dataclasses import dataclass

import numpy as np

from . import kspace


@dataclass(frozen=True)
class HistoryFrameMapping:
    used: np.ndarray
    position: np.ndarray
    frame_index: np.ndarray
    max_gap_s: float


def history_frame_mapping(protocol, frame_times_s, max_gap_s=None):
    """The original full-input line coverage and nearest source-knot mapping."""
    times = np.asarray(frame_times_s, dtype=float)
    # Retain the dense-input line-coverage guard and its original gap, even
    # though the continuous history only consumes a subset of source frames.
    _, max_gap = kspace.map_lines_to_frames(protocol, times, max_gap_s)
    end = protocol.start_time_s + protocol.phases * protocol.phase_duration_s
    desired = np.linspace(
        protocol.start_time_s,
        end,
        int(np.ceil((end - protocol.start_time_s) / protocol.cine_history.source_step_s)) + 1,
    )
    used = np.unique(np.abs(times[:, None] - desired[None]).argmin(0))
    if not np.allclose(times[used[[0, -1]]], [protocol.start_time_s, end], rtol=0, atol=1e-7):
        raise ValueError("cine history requires saved source frames at both beat endpoints")
    position = np.abs(times[used, None, None] - kspace.line_times(protocol)[None]).argmin(0)
    return HistoryFrameMapping(used, position, used[position], max_gap)


class CineInputFrames(list):
    """Decoded sources plus the unchanged original input timeline/index identities.

    ``source_indices`` maps decoded frames to the original supplied interval;
    ``record_indices`` identifies their rows in the complete saved beat record.
    """

    def __init__(self, frames, source_times_s, source_indices, record_indices):
        super().__init__(frames)
        self.source_times_s = np.array(source_times_s, dtype=float, copy=True)
        self.source_indices = np.array(source_indices, dtype=np.int64, copy=True)
        self.record_indices = np.array(record_indices, dtype=np.int64, copy=True)
        if (
            self.source_times_s.ndim != 1
            or not np.isfinite(self.source_times_s).all()
            or np.any(np.diff(self.source_times_s) <= 0)
            or self.source_indices.shape != (len(self),)
            or self.record_indices.shape != (len(self),)
            or np.any(self.record_indices < 0)
            or np.any(np.diff(self.record_indices) <= 0)
            or np.any(self.source_indices < 0)
            or np.any(self.source_indices >= len(self.source_times_s))
            or np.any(np.diff(self.source_indices) <= 0)
            or not np.array_equal(
                [frame.time_s for frame in self], self.source_times_s[self.source_indices]
            )
        ):
            raise ValueError(
                "selective cine input rows must retain their original clock/index mapping"
            )
        for values in (self.source_times_s, self.source_indices, self.record_indices):
            values.setflags(write=False)


def load_cine_frames(record, vertex_count, mesh_identity, protocol, *, flow_directory, **selection):
    """Decode only the exact history knots and the original plane/shell anchor.

    Flow timestamp coverage is checked over *all* originally supplied rows before
    loading any selected arrays. Unused geometry/flow arrays are intentionally not
    decoded or numerically validated; decoded sources retain their ordinary guards.
    """
    from cardioforger.imaging import frames as imaging_frames

    rows = imaging_frames.select_index(imaging_frames.record_index(record), **selection)
    times = np.array([time for time, _ in rows])
    mapping = history_frame_mapping(protocol, times)
    selected = np.unique(np.r_[0, mapping.used])  # frames[0] owns derived plane/shell binding
    flow_paths = imaging_frames.matching_flow_paths(rows, flow_directory)
    chosen = [rows[index] for index in selected]
    decoded = imaging_frames.load_frame_rows(
        record,
        vertex_count,
        mesh_identity,
        chosen,
        flow_paths=[flow_paths[index] for index in selected],
    )
    return CineInputFrames(decoded, times, selected, [index for _, index in chosen])
