"""Explicit material-space normal-penalty profiles for the existing contact law.

These profiles strengthen compression without changing clearance-side springs.
They describe a numerical contact correction, not measured pericardial tissue.
Preparation and persistence use the CPU; runtime evaluation remains on CUDA.
"""

import hashlib
import json
import math
from pathlib import Path

import numpy as np
import torch


def array_hash(value):
    array = np.ascontiguousarray(value)
    return hashlib.sha256(array.tobytes()).hexdigest()


def prepare_apical_penalty(
    case,
    output,
    reference_position,
    apex_m,
    base_m,
    *,
    start_time_s,
    factor=32.0,
    ramp_s=0.04,
):
    """Save fixed LV epicardial quadrature weights; never edit source geometry."""
    if not math.isfinite(factor) or not 1 <= factor <= 32:
        raise ValueError("Compression factor must be between one and the tested bound32")
    if not math.isfinite(start_time_s) or not math.isfinite(ramp_s) or ramp_s < 0:
        raise ValueError("A finite start time and nonnegative ramp are required")
    output = Path(output)
    if output.exists():
        raise ValueError("A new contact-penalty output directory is required")
    reference = np.asarray(reference_position, dtype=np.float64)
    source = case.nodes.detach().cpu().numpy()
    if reference.shape != source.shape or not np.isfinite(reference).all():
        raise ValueError("Reference positions must preserve finite source node identity")
    apex, base = np.asarray(apex_m, float), np.asarray(base_m, float)
    length = np.linalg.norm(base - apex)
    if apex.shape != (3,) or base.shape != (3,) or not 0.01 < length < 0.3:
        raise ValueError("Explicit metre-based apical/base landmarks are required")
    from cardioforger.mechanics.boundary import contact_master_surface

    master = contact_master_surface(case).detach().cpu().numpy()
    fixed = case.fixed.detach().cpu().numpy()
    master = master[~fixed[master].any(axis=(1, 2))]
    cells = case.cells.detach().cpu().numpy()
    tags = case.parameters[:, 10].detach().cpu().numpy().astype(int)
    lv = cells[tags == 31]
    faces = lv[:, [[0, 1, 2], [0, 1, 3], [0, 2, 3], [1, 2, 3]]].reshape(-1, 3)
    n = len(source)

    def keys(triangles):
        ids = np.sort(triangles, axis=1)
        return (ids[:, 0] * n + ids[:, 1]) * n + ids[:, 2]

    lv_mask = np.isin(keys(master), keys(faces))
    shape = np.full((3, 3), 1 / 6)
    np.fill_diagonal(shape, 2 / 3)
    points = np.einsum("qi,mic->mqc", shape, reference[master]).reshape(-1, 3)
    height = ((points - apex) @ ((base - apex) / length)) / length
    t = np.clip((height - 0.15) / 0.30, 0, 1)
    taper = 1 - t * t * (3 - 2 * t)
    weights = np.ascontiguousarray(1 + (factor - 1) * taper * np.repeat(lv_mask, 3))
    metadata = {
        "format": "material-normal-penalty-v1",
        "source_case": case.metadata,
        "master_sha256": array_hash(master),
        "reference_position_sha256": array_hash(reference),
        "weights_sha256": array_hash(weights),
        "factor": factor,
        "start_time_s": start_time_s,
        "ramp_s": ramp_s,
        "apex_m": apex.tolist(),
        "base_m": base.tolist(),
        "profile": (
            "LV epicardium only; full below 15% apex-to-base height, smoothstep to baseline at 45%"
        ),
        "law": "multiply only positive signed slave-normal gaps; unchanged clearance-side law",
        "limitations": "Phenomenological surround; finite penalty permits residual overlap. "
        "Pressure/volume changes and time cost require separate validation.",
    }
    output.mkdir(parents=True)
    np.savez_compressed(output / "weights.npz", weights=weights)
    (output / "profile.json").write_text(json.dumps(metadata, indent=2) + "\n")
    return metadata


class ContactPenaltyProfile:
    """Immutable material weights with a device scalar for the physical-time ramp."""

    def __init__(self, path, boundary, case):
        if boundary.force_mode != "balanced":
            raise ValueError("Compression weighting requires the corrected balanced contact law")
        path = Path(path)
        self.metadata = json.loads((path / "profile.json").read_text())
        if self.metadata.get("format") != "material-normal-penalty-v1":
            raise ValueError("Unknown material contact penalty profile")
        if self.metadata["source_case"] != case.metadata:
            raise ValueError("Contact penalty profile belongs to a different source case")
        master = boundary.master.detach().cpu().numpy()
        if array_hash(master) != self.metadata["master_sha256"]:
            raise ValueError("Contact quadrature ordering differs from profile")
        with np.load(path / "weights.npz", allow_pickle=False) as data:
            weights = data["weights"].copy()
        if weights.dtype != np.float64 or weights.shape != (len(master) * 3,):
            raise ValueError("Contact penalty weights must preserve float64 quadrature layout")
        if not np.isfinite(weights).all() or weights.min() < 1 or weights.max() > 32:
            raise ValueError("Contact penalty weights exceed the tested finite range")
        if array_hash(weights) != self.metadata["weights_sha256"]:
            raise ValueError("Contact penalty weights are stale or corrupted")
        self.start_time_s = float(self.metadata["start_time_s"])
        self.ramp_s = float(self.metadata["ramp_s"])
        if (
            not math.isfinite(self.start_time_s)
            or not math.isfinite(self.ramp_s)
            or self.ramp_s < 0
        ):
            raise ValueError("Invalid contact penalty ramp")
        self.weights = torch.tensor(weights, device=boundary.master.device, dtype=torch.float64)
        self.gain = self.weights.new_zeros(())

    def set_time(self, time_s):
        fraction = (
            min(1.0, max(0.0, (time_s - self.start_time_s) / self.ramp_s))
            if self.ramp_s
            else float(time_s >= self.start_time_s)
        )
        self.gain.fill_(fraction * fraction * (3 - 2 * fraction))

    def multipliers(self, coordinates, pair_shape):
        slave = coordinates[:, 3:]
        normal = torch.linalg.cross(slave[:, 1] - slave[:, 0], slave[:, 2] - slave[:, 0])
        normal = normal / normal.norm(dim=1, keepdim=True).clamp_min(1e-30)
        point = (coordinates[:, :3] * pair_shape[..., None]).sum(1)
        gap = ((point - coordinates[:, 3]) * normal).sum(1)
        return torch.where(gap > 0, 1 + self.gain * (self.weights - 1), 1.0)
