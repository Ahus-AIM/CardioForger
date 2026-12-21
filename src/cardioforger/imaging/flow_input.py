"""One bounded raw saved-flow reader; modality-specific centering stays explicit."""

import hashlib
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from cardioforger.core.hashing import file_sha256
from cardioforger.flow.replay_fields import open_flow_file
from cardioforger.imaging.session import current_session


@dataclass(frozen=True)
class SavedFlow:
    time_s: float
    faces: np.ndarray
    mask: np.ndarray
    origin_m: tuple
    spacing_m: float
    layout: str
    sha256: str


def read_flow(path):
    """Share decoded faces/masks, never evaluated velocity fields or autograd graphs."""
    path = Path(path).resolve()
    stat = path.stat() if path.exists() else None  # None: a field of a layout-3 Zarr replay
    session = current_session()
    if session is None:
        return _read(path)
    return session.cached(
        ("raw-flow", str(path), *((stat.st_size, stat.st_mtime_ns) if stat else ())),
        lambda: _read(path),
    )


def _read(path):
    with open_flow_file(path) as data:
        faces = np.asarray(data["velocity_m_s"], dtype=np.float32)
        mask = np.asarray(data["fluid_mask"], dtype=bool)
        if faces.ndim != 4 or faces.shape[0] != 3 or mask.shape != faces.shape[1:]:
            raise ValueError(
                f"{path.name}: velocity (3, nx, ny, nz) and matching fluid_mask required"
            )
        # Missing layout remains explicit: the shared MR loader rejects it while
        # the earlier US policy can retain its declared MAC default.
        return SavedFlow(
            float(data["time_s"]),
            faces,
            mask,
            tuple(float(v) for v in data["origin_m"]),
            float(data["spacing_m"]),
            str(data["velocity_layout"]) if "velocity_layout" in data else "",
            _digest(path, data),
        )


def _digest(path, data):
    if path.exists():
        return file_sha256(path)
    digest = hashlib.sha256()  # served from a layout-3 replay store: digest the arrays
    for key in sorted(data.files):
        digest.update(key.encode())
        digest.update(np.ascontiguousarray(data[key]).tobytes())
    return digest.hexdigest()
