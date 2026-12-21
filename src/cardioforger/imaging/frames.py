"""Saved-frame adapter: frozen, validated, never interpolated or repeated cyclically."""

import dataclasses
import hashlib
import weakref
from dataclasses import dataclass, field
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from cardioforger.core.beat_record import FRAME_FIELDS, BeatFrame, BeatRecord
from cardioforger.flow.replay_fields import flow_time_s
from cardioforger.imaging import flow_groups

SCHEMA_VERSION = 1
PRESSURE_ORDER = ("LV", "RA", "RV", "LA")  # pressure_mmhg_lv_ra_rv_la
VALVE_ORDER = ("aortic", "tricuspid", "pulmonary", "mitral")
CIRCULATION_STATES = 17
OPENING_SLICE = slice(12, 16)
FLOW_SLICE = slice(8, 12)
FLOW_TIME_TOLERANCE_S = 1e-9
MAC_LAYOUT = "mac-lower-faces"
IMAGING_FRAME_ARRAYS = (
    "position",
    "velocity",
    "pressure_mmhg_lv_ra_rv_la",
    "circulation",
    *(
        name
        for name in FRAME_FIELDS
        if name.startswith("shell_")
        and (name.endswith("_position_m") or name.endswith("_chord_anchor_m"))
    ),
)


@dataclass(frozen=True)
class ImagingFrame:
    time_s: float
    positions_m: np.ndarray
    vertex_ids: np.ndarray
    mesh_identity: str
    source_identity: str
    pressures_mmhg: dict | None = None
    valve_openings: dict | None = None
    valve_flows: dict | None = None
    schema_version: int = SCHEMA_VERSION
    source_path: str = field(default="", compare=False)
    flow: "FlowField | None" = field(default=None, compare=False)
    # Saved nodal velocity (N, 3) m/s when the frame has one (solver ``velocity``); used only
    # to interpolate geometry between saved frames (ultrasound Doppler ensembles).
    velocities_m_s: np.ndarray | None = field(default=None, compare=False)

    def __post_init__(self):
        if self.schema_version != SCHEMA_VERSION:
            raise ValueError("Unsupported imaging frame schema")
        positions = np.asarray(self.positions_m)
        if positions.ndim != 2 or positions.shape[1] != 3 or not np.isfinite(positions).all():
            raise ValueError("Finite (N, 3) positions in metres required")
        if self.vertex_ids.shape != (len(positions),) or not np.array_equal(
            self.vertex_ids, np.arange(len(positions))
        ):
            raise ValueError("Vertex ids must be the source vertex order")
        if not np.isfinite(self.time_s):
            raise ValueError("Frame time must be finite")
        if len(self.source_identity) != 64 or not self.mesh_identity:
            raise ValueError("Frame needs a sha256 source identity and a mesh identity")
        positions.setflags(write=False)
        self.vertex_ids.setflags(write=False)


@dataclass(frozen=True)
class FlowField:
    """Cell-centered blood velocity of one saved solver step on a regular grid (SI units).

    ``velocity_m_s`` (3, nx, ny, nz) float32 is the average of the two faces of each cell
    in each direction (zero outside ``fluid_mask``); cell (i, j, k) has its center at
    ``origin_m + (i, j, k) * spacing_m`` (the solver's cell-center origin of the saved crop).
    """

    time_s: float
    velocity_m_s: np.ndarray
    fluid_mask: np.ndarray
    origin_m: tuple
    spacing_m: float
    sha256: str
    source_path: str = field(default="", compare=False)
    group: str = field(default="LH", compare=False)

    @property
    def chambers(self):
        return flow_groups.group_chambers(self.group)

    def __post_init__(self):
        velocity = np.asarray(self.velocity_m_s)
        if velocity.ndim != 4 or velocity.shape[0] != 3:
            raise ValueError("Flow velocity must have shape (3, nx, ny, nz)")
        if self.fluid_mask.shape != velocity.shape[1:] or self.fluid_mask.dtype != bool:
            raise ValueError("Flow fluid_mask must be a boolean (nx, ny, nz) array")
        if not np.isfinite(velocity).all():
            raise ValueError("Flow velocity must be finite")
        if not np.isfinite(self.time_s) or not (np.isfinite(self.spacing_m) and self.spacing_m > 0):
            raise ValueError("Flow time and spacing must be finite, spacing positive")
        if len(self.origin_m) != 3 or not np.isfinite(self.origin_m).all():
            raise ValueError("Flow origin_m must be three finite metres")
        velocity.setflags(write=False)
        self.fluid_mask.setflags(write=False)


def open_record(run):
    """The beat record of ``run`` (a ``BeatRecord`` passes through unchanged)."""
    if isinstance(run, BeatRecord):
        return run
    return BeatRecord.open(run)


def beat_frame_to_imaging(record, index, vertex_count, mesh_identity, *, velocities=True):
    """Step ``index`` of ``record`` -> ``ImagingFrame`` (host boundary).

    Identity and origin come from ``record.step_source``: an older step keeps the sha256 of
    its frame file (what flow provenance binds); a unified step hashes clock and positions.
    ``velocities=False`` leaves saved tissue velocity unread for geometry-only scanners.
    """
    from cardioforger.imaging.session import current_session

    session = current_session()
    if session is not None:
        key = (
            "frame",
            str(getattr(record, "run", id(record))),
            index,
            vertex_count,
            mesh_identity,
            velocities,
        )
        return session.cached(
            key,
            lambda: _beat_frame_to_imaging(record, index, vertex_count, mesh_identity, velocities),
        )
    return _beat_frame_to_imaging(record, index, vertex_count, mesh_identity, velocities)


def _beat_frame_to_imaging(record, index, vertex_count, mesh_identity, velocities=True):
    if isinstance(record, BeatRecord):
        # Scanner consumers need kinematics/circulation and accepted shell poses,
        # not mechanics stress/strain or electrical/ECG sidecars. The public
        # selective reader retains the same row and WORLD source validation.
        names = IMAGING_FRAME_ARRAYS
        if not velocities:
            names = tuple(name for name in names if name != "velocity")
        arrays = next(record.iter_arrays(names, start=index, stop=index + 1))
        if not velocities:
            arrays["velocity"] = None
        frame = BeatFrame(**arrays)
    else:
        frame = record.frame(index)
    origin, sha = record.step_source(index)
    position = np.array(frame.position, dtype=np.float64)
    if position.shape != (vertex_count, 3):
        raise ValueError(
            f"step {frame.index} has positions {position.shape}; mesh has {vertex_count} vertices"
        )
    pressures = openings = flows = saved_velocity = None
    if velocities and frame.velocity is not None and np.shape(frame.velocity) == (vertex_count, 3):
        saved_velocity = np.array(frame.velocity, dtype=np.float64)
        if not np.isfinite(saved_velocity).all():
            saved_velocity = None
    if frame.pressure_mmhg_lv_ra_rv_la is not None:
        values = np.asarray(frame.pressure_mmhg_lv_ra_rv_la, dtype=float)
        if values.shape != (4,):
            raise ValueError(f"step {frame.index}: four chamber pressures expected")
        pressures = dict(zip(PRESSURE_ORDER, values.tolist(), strict=True))
    if frame.circulation is not None:
        circulation = np.asarray(frame.circulation, dtype=float)
        if circulation.shape != (CIRCULATION_STATES,):
            raise ValueError(
                f"step {frame.index}: {CIRCULATION_STATES} circulation states expected"
            )
        openings = dict(zip(VALVE_ORDER, circulation[OPENING_SLICE].tolist(), strict=True))
        flows = dict(zip(VALVE_ORDER, circulation[FLOW_SLICE].tolist(), strict=True))
    time_s = float(frame.time_s)
    if sha is None:
        digest = hashlib.sha256(repr(time_s).encode())
        digest.update(position.tobytes())
        sha = digest.hexdigest()
    image = ImagingFrame(
        time_s=time_s,
        positions_m=position,
        vertex_ids=np.arange(vertex_count),
        mesh_identity=mesh_identity,
        source_identity=sha,
        pressures_mmhg=pressures,
        valve_openings=openings,
        valve_flows=flows,
        source_path=origin,
        velocities_m_s=saved_velocity,
    )
    shells = {
        name: np.array(value, copy=True) if isinstance(value, np.ndarray) else value
        for name, value in vars(frame).items()
        if name.startswith("shell_")
        and (name.endswith("_position_m") or name.endswith("_chord_anchor_m"))
    }
    if not any(isinstance(value, np.ndarray) for value in shells.values()):
        return image
    accepted_position = np.array(frame.position, copy=True)
    for value in (accepted_position, *shells.values()):
        if isinstance(value, np.ndarray):
            value.setflags(write=False)
    # Private cache: excluded from dataclass serialization/schema and copied frames.
    try:
        owner = weakref.ref(record)
    except TypeError:
        return image
    object.__setattr__(
        image,
        "_source_frame",
        (
            owner,
            SimpleNamespace(
                index=frame.index,
                time_s=frame.time_s,
                position=accepted_position,
                **shells,
            ),
        ),
    )
    return image


def load_flow_field(path):
    """Read one ``flow-<LH|RH|FH>-*.npz`` (explicit host boundary); MAC faces -> cell centers.

    Component i of the saved MAC field lives on the lower face of each cell in direction i,
    so the cell-center value is the mean of the cell's own sample and the next one along i.
    The last cell of the crop has no upper sample; the saved crop keeps cells beyond the
    fluid, so that sample is taken as zero (the mask excludes those cells). The fluid mask
    gates the result (zero outside); nothing else is resampled.
    """
    from cardioforger.imaging.flow_input import read_flow

    path = Path(path)
    data = read_flow(path)
    if data.layout != MAC_LAYOUT:
        raise ValueError(f"{path.name}: velocity_layout {MAC_LAYOUT!r} required")
    return FlowField(
        time_s=data.time_s,
        velocity_m_s=mac_to_cell_centres(data.faces, data.mask),
        fluid_mask=data.mask.copy(),
        origin_m=data.origin_m,
        spacing_m=data.spacing_m,
        sha256=data.sha256,
        source_path=str(path),
        group=flow_groups.group_of(path) or "LH",
    )


def mac_to_cell_centres(faces, mask):
    """(3, nx, ny, nz) lower-face MAC samples -> cell-centered velocity, zero outside ``mask``."""
    centred = np.empty(faces.shape, dtype=np.float32)
    for axis in range(3):
        component = faces[axis]
        upper = np.zeros_like(component)
        index = [slice(None)] * 3
        index[axis] = slice(1, None)
        lower = [slice(None)] * 3
        lower[axis] = slice(None, -1)
        upper[tuple(lower)] = component[tuple(index)]
        centred[axis] = 0.5 * (component + upper)
    # Broadcast the mask without materializing advanced integer indices for
    # every background voxel. Copying zero also preserves the original rule
    # for nonfinite face samples outside the fluid.
    np.copyto(centred, np.float32(0.0), where=~mask[None])
    return centred


def flow_index(directory):
    """Sorted ``[(time_s, path)]`` of the ``flow-<group>-*.npz`` of one group (``time_s`` only)."""
    _, paths = flow_groups.discover(directory)
    return sorted(((flow_time_s(path), path) for path in paths), key=lambda row: row[0])


def record_index(run):
    """Sorted ``[(time_s, step_index)]`` of the beat record; clocks are distinct by construction."""
    record = open_record(run)
    rows = [(float(t), i) for i, t in enumerate(record.times)]
    if not rows:
        raise ValueError(f"No saved beat steps in {run}")
    return rows


def select_index(rows, start=None, end=None, stride=1, limit=None):
    if stride < 1:
        raise ValueError("stride must be a positive integer")

    # Accepted step clocks accumulate FP64 additions, while acquisition bounds
    # use direct arithmetic. Include the same closed boundary despite that
    # roundoff; this is sub-picosecond at the native 0.8 s clock scale. Actual
    # times and the nearest-frame coverage limit remain unchanged.
    def boundary_roundoff(value):
        return 1024 * np.finfo(np.float64).eps * max(1.0, abs(value))

    chosen = [
        row
        for row in rows
        if (start is None or row[0] >= start - boundary_roundoff(start))
        and (end is None or row[0] <= end + boundary_roundoff(end))
    ][::stride]
    return chosen if limit is None else chosen[:limit]


def frame_sequence(
    run,
    vertex_count,
    mesh_identity,
    start=None,
    end=None,
    stride=1,
    limit=None,
    flow_directory=None,
    velocities=True,
):
    """Time-ordered frames inside ``[start, end]``; exactly the saved frames, nothing else.

    ``run`` is a run directory or an opened ``BeatRecord``. With ``flow_directory`` every
    frame carries the flow field saved at the same time (within 1e-9 s); a frame without
    one is an error and no field is interpolated or reused.
    """
    record = open_record(run)
    rows = select_index(record_index(record), start, end, stride, limit)
    frames = load_frame_rows(record, vertex_count, mesh_identity, rows, velocities=velocities)
    if flow_directory is None:
        return frames
    paths = matching_flow_paths(
        [(frame.time_s, i) for i, frame in enumerate(frames)], flow_directory
    )
    return [
        _with_flow(frame, load_flow_field(path)) for frame, path in zip(frames, paths, strict=True)
    ]


def matching_flow_paths(rows, flow_directory):
    """Require the original exact flow-time coverage without decoding velocity arrays."""
    if not rows:
        return []
    flows = flow_index(flow_directory)
    times = np.array([t for t, _ in flows])
    if not len(times):
        raise ValueError(f"No flow fields in {flow_directory}")
    matched = []
    for time_s, _ in rows:
        nearest = int(np.argmin(np.abs(times - time_s)))
        if abs(times[nearest] - time_s) > FLOW_TIME_TOLERANCE_S:
            raise ValueError(
                f"No flow field at t={time_s} s in {flow_directory} "
                f"(nearest {times[nearest]} s); flow is never interpolated"
            )
        matched.append(flows[nearest][1])
    return matched


def _with_flow(frame, flow):
    """Attach saved flow while retaining the owned accepted-shell snapshot."""
    result = dataclasses.replace(frame, flow=flow)
    saved = getattr(frame, "_source_frame", None)
    if saved is not None:
        object.__setattr__(result, "_source_frame", saved)
    return result


def load_frame_rows(record, vertex_count, mesh_identity, rows, *, flow_paths=None, velocities=True):
    """Decode explicit original record rows with the ordinary frame/flow validators."""
    frames = [
        beat_frame_to_imaging(record, i, vertex_count, mesh_identity, velocities=velocities)
        for _, i in rows
    ]
    if flow_paths is None:
        return frames
    return [
        _with_flow(frame, load_flow_field(path))
        for frame, path in zip(frames, flow_paths, strict=True)
    ]
