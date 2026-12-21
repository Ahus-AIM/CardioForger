"""Build small unified beat records for tests of modules that read through ``BeatRecord``.

Consumers do not open ``frame-*.npz`` themselves, so fixtures write a record from plain arrays (one
dict of arrays per accepted step, any array name of the array dictionary in ``docs/beat-record.md``)
in the exact files the loader expects.
"""

import hashlib
import json
from pathlib import Path

import numpy as np

from cardioforger.core.beat_record import COORDINATE_SYSTEM, MANIFEST, SCHEMA, STATIC


def write_case_run(directory, case_directory, steps, **kwargs):
    """Write a current record with its exact prepared mesh and case fingerprint."""
    case_path = Path(case_directory) / "case.npz"
    with np.load(case_path, allow_pickle=False) as case:
        static = {
            "mesh_node_count": np.int64(len(case["nodes"])),
            "mesh_cells": case["cells"].copy(),
            "mesh_cell_labels": case["parameters"][:, 10].astype(np.int32),
            "mesh_triangles": case["triangles"].copy(),
            "mesh_surface_ids": case["surface_ids"].copy(),
        }
    static.update(kwargs.pop("static", {}))
    provenance = dict(kwargs.pop("provenance", {}))
    provenance["case_npz_sha256"] = hashlib.sha256(case_path.read_bytes()).hexdigest()
    return write_run(directory, steps, static=static, provenance=provenance, **kwargs)


def write_run(
    directory,
    steps,
    *,
    static=None,
    voltage=None,
    voltage_meta=None,
    ecg_identity=None,
    chunk_steps=100,
    provenance=None,
):
    """Write ``steps`` (``[{"time_s": t, "position": ..., ...}]``) as a unified record.

    Missing heart arrays (velocity, acceleration, stretch, tension_pa) are zero.
    ``voltage`` is a list of float16 tissue vectors, one per step (folded into the chunks)
    described by ``voltage_meta``; ``ecg_identity`` writes a minimal ``ecg/manifest.json``.
    ``static`` are the ``beat-static.npz`` arrays. Returns the run directory.
    """
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    np.savez(
        directory / STATIC,
        coordinate_system=np.str_(COORDINATE_SYSTEM),
        **(static or {}),
    )
    rows = []
    for number, step in enumerate(steps):
        step = {k: np.asarray(v) for k, v in step.items()}
        position = np.asarray(step["position"], dtype=np.float64)
        step["position"] = position
        for name, default in (
            ("velocity", np.zeros_like(position)),
            ("acceleration", np.zeros_like(position)),
            ("stretch", np.ones(1)),
            ("tension_pa", np.zeros(1)),
        ):
            step.setdefault(name, default)
        if voltage is not None:
            step["voltage_mv"] = np.asarray(voltage[number], np.float16)
        rows.append(step)
    chunks = []
    for first in range(0, len(rows), chunk_steps):
        part = rows[first : first + chunk_steps]
        name = f"beat-{len(chunks):06d}.npz"
        arrays = {key: np.stack([row[key] for row in part]) for key in part[0]}
        np.savez(directory / name, **arrays)
        chunks.append(
            {
                "file": name,
                "sha256": hashlib.sha256((directory / name).read_bytes()).hexdigest(),
                "n_steps": len(part),
                "first_step": first,
                "t_first": float(part[0]["time_s"]),
                "t_last": float(part[-1]["time_s"]),
            }
        )
    manifest = {
        "schema": SCHEMA,
        "coordinate_system": COORDINATE_SYSTEM,
        "chunks": chunks,
        "voltage": {"mode": "folded", **(voltage_meta or {})}
        if voltage is not None
        else {"mode": "none"},
        "ecg": {"mode": "separate", "directory": "ecg"},
        "provenance": provenance or {},
        "status": "complete",
        "steps": len(rows),
    }
    (directory / MANIFEST).write_text(json.dumps(manifest))
    if ecg_identity is not None:
        (directory / "ecg").mkdir(exist_ok=True)
        (directory / "ecg/manifest.json").write_text(
            json.dumps({"source_identity": ecg_identity, "chunks": []})
        )
    return directory


def stub_orchestration_writer(monkeypatch):
    from types import SimpleNamespace

    from cardioforger import cli
    from cardioforger.core import beat_record

    monkeypatch.setattr(cli, "frame_arrays", lambda *a, **k: {})
    monkeypatch.setattr(
        beat_record,
        "open_writer_for_run",
        lambda *a, **k: SimpleNamespace(
            manifest={},
            fold_voltage=False,
            world_shells=None,
            append=lambda *a, **k: None,
            checkpoint=lambda: None,
            close=lambda: None,
            abort=lambda error: None,
        ),
    )
