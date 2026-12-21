"""EP fiber frames as one 32-bit code per tetrahedron (``fibre-q32-v1``), and the data version that
adopts them.

``basis.npy`` of a coded data version is ``decode(fibre-q32.npy)``: the code is the stored
form, the float64 basis its deterministic expansion (elementwise IEEE operations only).
"""

import json
import shutil
from pathlib import Path
from uuid import uuid4

import numpy as np

from cardioforger.core.hashing import file_sha256

VERSION = "fibre-q32-v1"
SUFFIX = "+" + VERSION
CODE_FILE = "fibre-q32.npy"
REPORT = "fibre-code.json"
BITS = 10
LEVELS = (1 << BITS) - 1
LIMIT = 1.0 / np.sqrt(2.0)


def _quaternion(rotation):
    """Unit quaternions (w, x, y, z) of proper rotation matrices (Shepperd's method)."""
    r = np.asarray(rotation, dtype=np.float64)
    m00, m01, m02 = r[:, 0, 0], r[:, 0, 1], r[:, 0, 2]
    m10, m11, m12 = r[:, 1, 0], r[:, 1, 1], r[:, 1, 2]
    m20, m21, m22 = r[:, 2, 0], r[:, 2, 1], r[:, 2, 2]
    trace = m00 + m11 + m22
    candidates = np.stack([trace, m00, m11, m22], axis=1)
    case = np.argmax(candidates, axis=1)
    q = np.empty((len(r), 4))
    for k in range(4):
        sel = case == k
        if not sel.any():
            continue
        a00, a01, a02 = m00[sel], m01[sel], m02[sel]
        a10, a11, a12 = m10[sel], m11[sel], m12[sel]
        a20, a21, a22 = m20[sel], m21[sel], m22[sel]
        if k == 0:
            s = 2.0 * np.sqrt(1.0 + a00 + a11 + a22)
            q[sel] = np.stack([0.25 * s, (a21 - a12) / s, (a02 - a20) / s, (a10 - a01) / s], 1)
        elif k == 1:
            s = 2.0 * np.sqrt(1.0 + a00 - a11 - a22)
            q[sel] = np.stack([(a21 - a12) / s, 0.25 * s, (a01 + a10) / s, (a02 + a20) / s], 1)
        elif k == 2:
            s = 2.0 * np.sqrt(1.0 + a11 - a00 - a22)
            q[sel] = np.stack([(a02 - a20) / s, (a01 + a10) / s, 0.25 * s, (a12 + a21) / s], 1)
        else:
            s = 2.0 * np.sqrt(1.0 + a22 - a00 - a11)
            q[sel] = np.stack([(a10 - a01) / s, (a02 + a20) / s, (a12 + a21) / s, 0.25 * s], 1)
    return q / np.sqrt((q * q).sum(1))[:, None]


def _rotation(q):
    """Rotation matrices of unit quaternions (w, x, y, z)."""
    w, x, y, z = q[:, 0], q[:, 1], q[:, 2], q[:, 3]
    r = np.empty((len(q), 3, 3))
    r[:, 0, 0] = 1.0 - 2.0 * (y * y + z * z)
    r[:, 0, 1] = 2.0 * (x * y - w * z)
    r[:, 0, 2] = 2.0 * (x * z + w * y)
    r[:, 1, 0] = 2.0 * (x * y + w * z)
    r[:, 1, 1] = 1.0 - 2.0 * (x * x + z * z)
    r[:, 1, 2] = 2.0 * (y * z - w * x)
    r[:, 2, 0] = 2.0 * (x * z - w * y)
    r[:, 2, 1] = 2.0 * (y * z + w * x)
    r[:, 2, 2] = 1.0 - 2.0 * (x * x + y * y)
    return r


def encode(basis):
    """uint32 codes of frames ``basis[e] = [fiber | sheet | normal]`` (columns, orthonormal)."""
    frames = np.array(basis, dtype=np.float64)
    if frames.ndim != 3 or frames.shape[1:] != (3, 3):
        raise ValueError("basis must be (n, 3, 3) with the frame vectors as columns")
    gram = np.einsum("nij,nik->njk", frames, frames)
    if not np.isfinite(frames).all() or np.abs(gram - np.eye(3)).max() > 1e-6:
        raise ValueError("fibre frames must be finite and orthonormal")
    left = np.linalg.det(frames) < 0
    frames[left, :, 2] *= -1.0  # same tensor: every consumer is sign-invariant per axis
    q = _quaternion(frames)
    largest = np.argmax(np.abs(q), axis=1)
    rows = np.arange(len(q))
    q *= np.where(q[rows, largest] < 0, -1.0, 1.0)[:, None]
    keep = np.ones(q.shape, bool)
    keep[rows, largest] = False
    rest = q[keep].reshape(-1, 3)
    levels = np.rint((rest + LIMIT) * (LEVELS / (2.0 * LIMIT))).clip(0, LEVELS).astype(np.uint32)
    return (
        (largest.astype(np.uint32) << np.uint32(3 * BITS))
        | (levels[:, 0] << np.uint32(2 * BITS))
        | (levels[:, 1] << np.uint32(BITS))
        | levels[:, 2]
    )


def decode(codes):
    """Proper orthonormal float64 frames (columns fiber, sheet, normal) of uint32 codes."""
    codes = np.asarray(codes)
    if codes.dtype != np.uint32 or codes.ndim != 1:
        raise ValueError("fibre codes are a one-dimensional uint32 array")
    mask = np.uint32(LEVELS)
    largest = (codes >> np.uint32(3 * BITS)).astype(np.int64)
    rest = np.stack(
        [(codes >> np.uint32(2 * BITS)) & mask, (codes >> np.uint32(BITS)) & mask, codes & mask],
        axis=1,
    ).astype(np.float64)
    rest = rest * (2.0 * LIMIT / LEVELS) - LIMIT
    square = rest[:, 0] * rest[:, 0] + rest[:, 1] * rest[:, 1] + rest[:, 2] * rest[:, 2]
    q = np.empty((len(codes), 4))
    rows = np.arange(len(codes))
    keep = np.ones(q.shape, bool)
    keep[rows, largest] = False
    q[keep] = rest.reshape(-1)
    q[rows, largest] = np.sqrt(np.maximum(0.0, 1.0 - square))
    q /= np.sqrt(q[:, 0] * q[:, 0] + q[:, 1] * q[:, 1] + q[:, 2] * q[:, 2] + q[:, 3] * q[:, 3])[
        :, None
    ]
    return _rotation(q)


def axis_error_deg(original, decoded):
    """Per-frame largest angle (deg) between corresponding axes, sign ignored."""
    cos = np.abs(np.einsum("nik,nik->nk", np.asarray(original), np.asarray(decoded)))
    return np.degrees(np.arccos(np.clip(cos, 0.0, 1.0))).max(axis=1)


def error_summary(original, decoded):
    error = axis_error_deg(original, decoded)
    return {
        "median_deg": float(np.median(error)),
        "p99_deg": float(np.percentile(error, 99)),
        "max_deg": float(error.max()),
    }


# --------------------------------------------------------------------------- data version
REGENERATED_PREPARED = ("ecg-main", "ring-valves")


def _with_suffix(text):
    return text if text.endswith(SUFFIX) else text + SUFFIX


def prepare_fibre_code(data, output, *, log=print):
    """Write ``output``: ``data`` with ``fibre-q32-v1`` EP fiber frames.

    Only ``prepared/feedback`` (the code, ``basis.npy`` = its decoding, ``feedback.json`` marking
    the encoding) and the ECG weights (``prepared/ecg-main``, from the decoded frames) change. The
    stored EP stiffness/mass matrices are copied unchanged: FULL feedback rebuilds both from
    ``basis.npy`` before every step of a coupled run. The ring-fit shells are not copied (````
    prepares them on the output).
    """
    from cardioforger.core.main_preparation import (
        MANIFEST,
        _files_sha256,
        _preparation_hashes,
        portable_path,
        read_main_manifest,
    )
    from cardioforger.ecg.prepare import prepare_real

    data, output = Path(data).resolve(), Path(output).resolve()
    if output.exists():
        raise FileExistsError(f"Use a fresh output directory: {output}")
    record = read_main_manifest(data)
    if str(record.get("anatomy", "")).endswith(SUFFIX):
        raise ValueError("The data version already carries coded fibre frames")
    stage = output.with_name(f".{output.name}.preparing-{uuid4().hex}")
    skip = {f"prepared/{name}" for name in REGENERATED_PREPARED}

    def ignore(folder, names):
        relative = Path(folder).relative_to(data)
        return [
            name
            for name in names
            if (relative / name).as_posix() in skip
            or ((Path(folder) / name).is_symlink() and relative == Path("."))
        ]

    log("Copying the data version")
    shutil.copytree(data, stage, ignore=ignore, symlinks=True)
    feedback = stage / "prepared/feedback"
    log("Coding the EP fibre frames (fibre-q32-v1)")
    original = np.load(data / "prepared/feedback/basis.npy")
    codes = encode(original)
    decoded = decode(codes)
    np.save(feedback / CODE_FILE, codes)
    np.save(feedback / "basis.npy", decoded)
    metadata = json.loads((feedback / "feedback.json").read_text())
    metadata["basis_encoding"] = {
        "version": VERSION,
        "code": CODE_FILE,
        "basis": "basis.npy = fibre_code.decode(code); proper rotations (sign-invariant use)",
    }
    (feedback / "feedback.json").write_text(json.dumps(metadata, indent=2) + "\n")
    error = error_summary(original, decoded)
    del original, decoded
    log(f"fibre frame error {json.dumps(error)}")
    log("ECG weights from the decoded frames")
    prepare_real(stage / "prepared/electrical-main", feedback, stage / "prepared/ecg-main")
    report = {
        "version": VERSION,
        "frames": len(codes),
        "code_bits": 32,
        "left_handed_frames_flipped": int(
            (np.linalg.det(np.load(data / "prepared/feedback/basis.npy", mmap_mode="r")) < 0).sum()
        ),
        "axis_error_vs_source": error,
        "source": str(data),
        "source_manifest_sha256": file_sha256(data / MANIFEST),
        "source_basis_sha256": file_sha256(data / "prepared/feedback/basis.npy"),
    }
    (stage / REPORT).write_text(json.dumps(report, indent=1) + "\n")
    shutil.copy2(data / MANIFEST, stage / f"source-{MANIFEST}")
    files = _files_sha256(stage)
    manifest = dict(record)
    manifest.update(
        model=_with_suffix(record["model"]),
        anatomy=_with_suffix(record["anatomy"]),
        source_data=portable_path(data),
        source_model=record["model"],
        source_manifest_sha256=report["source_manifest_sha256"],
        preparation_staging_directory=portable_path(stage),
        preparation_sha256=_preparation_hashes(),
        files_sha256=files,
        fibre_code={
            "version": VERSION,
            "report": REPORT,
            "code": f"prepared/feedback/{CODE_FILE}",
            "axis_error_vs_source": error,
        },
    )
    (stage / MANIFEST).write_text(json.dumps(manifest, indent=2) + "\n")
    stage.rename(output)
    return report
