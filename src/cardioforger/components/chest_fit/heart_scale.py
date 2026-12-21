"""Derived, isotropically scaled copy of a simulated heart (case + saved beat) for a small chest.

    heart_scale.py --case CASE_DIR --run RUN_DIR --scale S --output OUT_DIR [--flow REPLAY]
    heart_scale.py ... --output OUT_DIR --flow REPLAY --flow-only   (flow for an existing OUT_DIR)

Mechanics not re-solved; nodes and flow scale by s, velocities by s (same timing), wall
thickness by s, volumes by s^3. The map is a similarity about ``c``, the reference-state cavity
centroid: the mean of case ``initial_position`` over the unique nodes of the four chamber
cavity surfaces (surface ids 130 RV, 131 LV, 132 RA, 133 LA; ``CAVITY_SURFACES``).

    world positions (m)                   x' = c + s (x - c)
    annulus-local shell template (m)      x' = s x   (the solver frame of the shell sidecar and
                                                       of the static shell templates; c is a world
                                                       point, a rigid registration absorbs it)
    velocities, accelerations             x s, x s, x s (accelerations x s too: same timing)
    lengths (chord rest, thickness)       x s
    areas (m^2)                           x s^2
    volumes (m^3), flows (m^3/s), mass    x s^3
    shape-function gradients (1/m)        / s
    kinetic energy (J)                    x s^5

Unchanged: fiber basis, material parameters, pressures, tension, stretch, voltages, activation,
ECG and time. The lumped circulation state scales with the similarity: cavity and vascular
volumes (mL) and volumetric flows (mL/s) x s^3, valve states unchanged (CIRCULATION_POWERS).
Anything whose scaling is not known (fluid potential coefficients, checkpoints, metrics.json,
any unrecognized float array or file) is left out of the derived run and listed in
``heart-scale.json``, so consumers fail loudly instead of reading unscaled data. Pericardial fat
thickness is not part of this tool; it stays native.

Layout-3 quantized arrays are re-encoded exactly: for an affine map only the per-chunk, per-axis
``scale``/``offset`` change (positions: scale' = s scale, offset' = c + s (offset - c); velocity:
scale' = s scale, offset' = s offset), so their integer chunk files are hard-linked unchanged.
Float arrays that scale are re-encoded with the source codecs (bytes, shuffle, zstd at the source
level). Every untouched file is hard-linked (copied when the output is on another file system;
``heart-scale.json`` records which). Every chunk sha256/byte count and array scale/offset/bytes in
``beat-manifest.json`` is recomputed with ``record_zarr._tree_digest``, the reader's own rule.
The run's layout-3 flow replay (``--flow``) is derived the same way into ``OUT_DIR/replay``
(``scale_flow``) so the scanners read flow on the scaled grid with velocities x s.
"""

import argparse
import json
import math
import os
import re
import shutil
import time
from pathlib import Path

import numpy as np

from cardioforger.anatomy.chest_mesh import case_fingerprint
from cardioforger.core import record_zarr
from cardioforger.core.beat_record import ACTIVATION_ARRAY, MANIFEST, STATIC, ZARR_STORE
from cardioforger.core.hashing import file_sha256

FORMAT = "heart-scale-v1"
RECORD = "heart-scale.json"
CAVITY_SURFACES = (130, 131, 132, 133)  # RV, LV, RA, LA cavity surfaces (label_table)
STATEMENT = (
    "mechanics not re-solved; nodes and flow scale by s, velocities by s (same timing), "
    "wall thickness by s, volumes by s^3"
)
CENTROID_RULE = (
    "mean of case.npz initial_position over the unique nodes of the triangles whose surface_ids "
    "are the chamber cavity surfaces 130, 131, 132, 133 (RV, LV, RA, LA)"
)
UNCHANGED_NOTE = (
    "unchanged: fibre basis, material parameters, pressures, tension, stretch, voltages, "
    "activation, ECG, time, circulation valve states; native (not scaled): imaging wall bands, "
    "shell thickness configuration, materials and pericardial fat thickness (not part of this "
    "tool)"
)

# Rule names: "affine" (world positions), "local" (annulus-local positions), "velocity", and the
# power of s for plain magnitudes; "keep" unchanged; "drop" left out.
CASE_RULES = {
    "nodes": "affine",
    "original_nodes": "affine",
    "initial_position": "affine",
    "gradient": -1,
    "original_gradient": -1,
    "volume": 3,
    "original_volume": 3,
    "basis": "keep",
    "original_basis": "keep",
    "parameters": "keep",  # material parameters, density, labels (no length units)
    "fixed": "keep",
    "cells": "keep",
    "triangles": "keep",
    "surface_ids": "keep",
}
_CHUNK_KEEP = {
    "time_s",
    "shell_valid",
    "stretch",
    "tension_pa",
    "voltage_mv",
    "voltage_purkinje_mv",
    "pressure_mmhg_lv_ra_rv_la",
}
# power of s per coupling.circulation.STATE_NAMES entry: 8 volumes (mL) and 4 flows (mL/s) s^3,
# 4 valve states unchanged, StrokeVolumeDiff (mL) s^3
CIRCULATION_POWERS = (3,) * 12 + (0,) * 4 + (3,)
_CHUNK_RULES = (
    (r"position|shell_\w+_position_m|shell_\w+_root_position_m|shell_\w+_chord_anchor_m", "affine"),
    (r"velocity|acceleration|shell_\w+_velocity_m_s", "velocity"),
    (r"shell_\w+_pressure_pa", "keep"),
    (r"shell_\w+_area_m2", 2),
    (r"fluid_flow_m3_s_av_mv_pv", 3),
    (r"circulation", CIRCULATION_POWERS),
    (r"fluid_kinetic_energy_j", 5),
    (r"fluid_\w+_potential_coefficients", "drop"),
)
_SHELL_FIELD_RULES = (  # fields of beat-static shell_<valve>_<field> and shell-valves <valve>_<field>
    (r"frames|reference_vertices_m|chord_anchors_m|root_vertices_m|vertices_m", "local"),
    (r"chord_rest_m|triangle_thickness_m|vertex_thickness_m", 1),
    (r"disk_area_m2", 2),
    (r"nodal_mass_kg", 3),
)
SHELL_VALVES = ("aortic", "mitral", "tricuspid", "pulmonary")
# shell-valves.npz series columns that are areas (m^2), by series width
_SERIES_AREAS = {7: (4, 5), 10: (4, 5, 7, 8)}
DROP_REASONS = {
    "fluid_LV_potential_coefficients": "potential-flow coefficients: scaling not determined",
    "fluid_LA_potential_coefficients": "potential-flow coefficients: scaling not determined",
}


_REPLAY_KEEP = {  # clocks, quantized integers, masks, grid indices
    "clock_ms",
    "time_s",
    "velocity_q",
    "velocity_offsets",
    "mask_bits",
    "mask_offsets",
    "full_grid_shape",
    "crop_lower_index",
    "crop_upper_index",
}
_REPLAY_RULES = (
    (r"velocity_scale|velocity_offset|leaflet_\w+_velocity_m_s", "velocity"),
    (r"origin_m|(right_)?source_position_m|leaflet_\w+_position_m", "affine"),
    (r"spacing_m", 1),
)
REPLAY_METRICS_KEPT = (  # qualifiers and policies of the replay; per-step series are left out
    "numerical_policy",
    "scope",
    "heart",
    "source_motion",
    "source_flow",
    "replay_derivative_contract",
    "aortic_root_included",
    "resolved_aortic_leaflets",
    "aortic_leaflet_constraints",
    "fluid_domain_connected",
    "mitral_section_flow_is_prescribed",
    "resolved_two_way_fluid_structure_coupling",
    "resolved_mitral_leaflets",
    "mitral_leaflet_constraints",
    "tricuspid_leaflet_constraints",
    "pulmonary_leaflet_constraints",
    "leaflet_selection",
    "pulmonary_cusps",
    "leaflet_impermeability_qualified",
    "connector_assumption",
    "right_connector",
    "pressure_scope",
    "complete",
)


def replay_rule(name):
    if name in _REPLAY_KEEP:
        return "keep"
    for pattern, rule in _REPLAY_RULES:
        if re.fullmatch(pattern, name):
            return rule
    return "drop"


def chunk_rule(name):
    if name in _CHUNK_KEEP:
        return "keep"
    for pattern, rule in _CHUNK_RULES:
        if re.fullmatch(pattern, name):
            return rule
    return "drop"


def shell_rule(field, dtype):
    for pattern, rule in _SHELL_FIELD_RULES:
        if re.fullmatch(pattern, field):
            return rule
    return "keep" if dtype.kind in "biuUS" else "drop"


def static_rule(name, dtype):
    if name.startswith("mesh_") or name in ("label_ids", "coordinate_system"):
        return "keep" if dtype.kind in "biuUS" else "drop"
    for valve in SHELL_VALVES:
        if name.startswith(f"shell_{valve}_"):
            return shell_rule(name[len(f"shell_{valve}_") :], dtype)
    return "keep" if dtype.kind in "biuUS" else "drop"


def sidecar_rule(name, dtype):
    if name == "series":
        return "series"
    for valve in SHELL_VALVES:
        if name.startswith(f"{valve}_"):
            return shell_rule(name[len(f"{valve}_") :], dtype)
    return "keep" if dtype.kind in "biuUS" else "drop"


def apply(rule, values, scale, centroid):
    """``values`` under ``rule`` (computed in float64, returned in the stored dtype)."""
    values = np.asarray(values)
    dtype = values.dtype
    x = values.astype(np.float64)
    if rule == "affine":
        y = centroid + scale * (x - centroid)
    elif rule in ("local", "velocity"):
        y = scale * x
    elif isinstance(rule, int):
        y = x * scale**rule
    elif isinstance(rule, tuple):  # one power per entry of the last axis
        if x.shape[-1] != len(rule):
            raise ValueError(f"{x.shape[-1]} entries for {len(rule)} powers")
        y = x * scale ** np.asarray(rule, np.float64)
    else:
        raise ValueError(f"no transform for rule {rule!r}")
    return y.astype(dtype)


def quantisation(rule, scale_q, offset_q, scale, centroid):
    """Exact affine update of a chunk's ``(scale, offset)`` lists."""
    q, o = np.asarray(scale_q, np.float64), np.asarray(offset_q, np.float64)
    if rule == "affine":
        return (scale * q).tolist(), (centroid + scale * (o - centroid)).tolist()
    if rule == "velocity":
        return (scale * q).tolist(), (scale * o).tolist()
    raise ValueError(f"quantised arrays are only re-encoded for affine maps, not {rule!r}")


def validate_scale(scale):
    if not isinstance(scale, (int, float)) or not math.isfinite(scale) or scale <= 0:
        raise ValueError("scale must be a positive finite number")
    if scale == 1.0:
        raise ValueError("scale 1 uses the original case and run")
    return float(scale)


class Linker:
    """Hard links (copy across file systems) of untouched files; counts each mode."""

    def __init__(self):
        self.modes = {"hardlink": 0, "copy": 0}

    def __call__(self, source, target):
        target = Path(target)
        target.parent.mkdir(parents=True, exist_ok=True)
        try:
            os.link(source, target)
            self.modes["hardlink"] += 1
        except OSError:
            shutil.copy2(source, target)
            self.modes["copy"] += 1

    def tree(self, source, target):
        for path in sorted(Path(source).rglob("*")):
            if path.is_file():
                self(path, Path(target) / path.relative_to(source))


def cavity_centroid(case):
    triangles, ids = np.asarray(case["triangles"]), np.asarray(case["surface_ids"])
    mask = np.isin(ids, CAVITY_SURFACES)
    if not mask.any():
        raise ValueError(f"case has none of the cavity surfaces {CAVITY_SURFACES}")
    nodes = np.unique(triangles[mask])
    return np.asarray(case["initial_position"], np.float64)[nodes].mean(0), len(nodes)


# ----------------------------------------------------------------------------------- the case


def scale_case(case_dir, scale, output):
    """Write the scaled ``case.npz``/``case.json`` under ``output``; returns the case record."""
    case_dir, output = Path(case_dir), Path(output)
    with np.load(case_dir / "case.npz", allow_pickle=False) as data:
        case = {k: data[k] for k in data.files}
    unknown = sorted(set(case) - set(CASE_RULES))
    if unknown:
        raise ValueError(f"case arrays with no known scaling (refusing): {unknown}")
    centroid, count = cavity_centroid(case)
    scaled = {
        k: v if CASE_RULES[k] == "keep" else apply(CASE_RULES[k], v, scale, centroid)
        for k, v in case.items()
    }
    output.mkdir(parents=True, exist_ok=False)
    np.savez(output / "case.npz", **scaled)  # the source is stored uncompressed too
    metadata = json.loads((case_dir / "case.json").read_text())
    source_sha = file_sha256(case_dir / "case.npz")
    derived_sha = file_sha256(output / "case.npz")
    record = {
        "scale": scale,
        "centroid_m": centroid.tolist(),
        "centroid_rule": CENTROID_RULE,
        "centroid_nodes": count,
        "source_case_dir": str(case_dir.resolve()),
        "source_case_npz_sha256": source_sha,
        "source_case_fingerprint": case_fingerprint(case),
        "case_npz_sha256": derived_sha,
        "case_fingerprint": case_fingerprint(scaled),
        "rules": {k: str(v) for k, v in CASE_RULES.items()},
        "statement": STATEMENT,
    }
    metadata["heart_scale"] = record
    (output / "case.json").write_text(json.dumps(metadata, indent=2))
    if (case_dir / "sac_field.npz").is_file():
        # a case with the simulation's fixed pericardial sac: the field and sheet scale with it
        from cardioforger.anatomy.fixed_sac import scale_sac_field

        scale_sac_field(case_dir, scale, output / "sac_field.npz", centroid)
        record["sac_field_sha256"] = file_sha256(output / "sac_field.npz")
        metadata["heart_scale"] = record
        (output / "case.json").write_text(json.dumps(metadata, indent=2))
    return record


# ----------------------------------------------------------------------------- Zarr re-encode


def _chunk_key(index, ndim):
    return "c" if ndim == 0 else "c/" + "/".join([str(index)] + ["0"] * (ndim - 1))


def write_like(source_dir, target_dir, values, attributes=None):
    """Write ``values`` as a Zarr v3 array with the codecs/chunking of ``source_dir``'s array.

    Chunks along the first axis only (what ``record_zarr.write_chunk`` writes and
    ``FastArray`` reads): bytes (little endian), optional shuffle, optional zstd.
    """
    from numcodecs import Shuffle, Zstd

    meta = json.loads((Path(source_dir) / "zarr.json").read_text())
    values = np.ascontiguousarray(values, dtype=np.dtype(meta["data_type"]).newbyteorder("<"))
    if list(values.shape) != meta["shape"]:
        raise ValueError(f"{source_dir}: shape changed")
    shuffle = level = None
    for codec in meta["codecs"]:
        if codec["name"].endswith("shuffle"):
            shuffle = int(codec["configuration"]["elementsize"])
        elif codec["name"].endswith("zstd"):
            level = int(codec["configuration"]["level"])
        elif codec["name"] == "bytes":
            if codec.get("configuration", {}).get("endian", "little") != "little":
                raise ValueError("only little-endian Zarr arrays are re-encoded")
        else:
            raise ValueError(f"unsupported codec {codec['name']}")
    if attributes is not None:
        meta["attributes"] = attributes
    target = Path(target_dir)
    target.mkdir(parents=True, exist_ok=False)
    (target / "zarr.json").write_text(json.dumps(meta, indent=2))
    if not values.size:
        return
    chunk = tuple(meta["chunk_grid"]["configuration"]["chunk_shape"])
    rows = chunk[0] if values.ndim else 1
    count = math.ceil(values.shape[0] / rows) if values.ndim else 1
    for index in range(count):
        block = values[index * rows : (index + 1) * rows] if values.ndim else values
        if values.ndim and block.shape[0] < rows:  # edge chunks are stored full size
            pad = np.zeros((rows - block.shape[0], *block.shape[1:]), block.dtype)
            block = np.concatenate([block, pad])
        raw = block.tobytes()
        if shuffle and shuffle > 1:
            raw = Shuffle(elementsize=shuffle).encode(raw)
        if level is not None:
            raw = Zstd(level=level).encode(raw)
        path = target / _chunk_key(index, values.ndim)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(bytes(raw))


def _array_bytes(path):
    return sum(f.stat().st_size for f in Path(path).rglob("*") if f.is_file())


def scale_chunk(source, target, meta, scale, centroid, link, rule_of=chunk_rule):
    """One Zarr time-chunk group; returns ``(new chunk meta, dropped array names)``."""
    source, target = Path(source), Path(target)
    target.mkdir(parents=True, exist_ok=False)
    shutil.copyfile(source / "zarr.json", target / "zarr.json")
    arrays, dropped = {}, []
    for name in record_zarr.list_arrays(source):
        info = dict(meta["arrays"].get(name, {}))
        rule = rule_of(name)
        array_meta = json.loads((source / name / "zarr.json").read_text())
        attrs = array_meta.get("attributes", {})
        if rule == "drop":
            dropped.append(name)
            continue
        if rule == "keep":
            link.tree(source / name, target / name)
        elif attrs.get("quantised"):
            new_scale, new_offset = quantisation(
                rule, attrs["scale"], attrs["offset"], scale, centroid
            )
            array_meta["attributes"] = {**attrs, "scale": new_scale, "offset": new_offset}
            (target / name).mkdir()
            (target / name / "zarr.json").write_text(json.dumps(array_meta, indent=2))
            for path in sorted((source / name).rglob("*")):
                if path.is_file() and path.name != "zarr.json":
                    link(path, target / name / path.relative_to(source / name))
            info.update(scale=new_scale, offset=new_offset, max_error=float(max(new_scale)) / 2)
        else:
            stored = record_zarr.FastArray(source / name).all()
            write_like(source / name, target / name, apply(rule, stored, scale, centroid))
        info["bytes"] = _array_bytes(target / name)
        arrays[name] = info
    missing = set(meta["arrays"]) - set(arrays) - set(dropped)
    if missing:
        raise ValueError(f"{source}: manifest arrays not stored: {sorted(missing)}")
    sha, size = record_zarr._tree_digest(target)
    return {**meta, "arrays": arrays, "sha256": sha, "bytes": size}, dropped


# ------------------------------------------------------------------------------- npz sidecars


def scale_npz(source, target, rule_of, scale, centroid, *, compressed, series_areas=None):
    """Scaled copy of an npz; returns the names left out (no known scaling)."""
    with np.load(source, allow_pickle=False) as data:
        arrays = {k: data[k] for k in data.files}
    out, dropped = {}, []
    for name, value in arrays.items():
        rule = rule_of(name, value.dtype)
        if rule == "drop":
            dropped.append(name)
        elif rule == "keep":
            out[name] = value
        elif rule == "series":
            columns = (series_areas or {}).get(value.shape[1])
            if columns is None:
                raise ValueError(f"{source}: unknown shell series layout {value.shape}")
            value = value.astype(np.float64, copy=True)
            value[:, list(columns)] *= scale**2
            out[name] = value
        else:
            out[name] = apply(rule, value, scale, centroid)
    Path(target).parent.mkdir(parents=True, exist_ok=True)
    (np.savez_compressed if compressed else np.savez)(target, **out)
    return out, dropped


def _compressed(path):
    import zipfile

    with zipfile.ZipFile(path) as archive:
        return any(i.compress_type != zipfile.ZIP_STORED for i in archive.infolist())


def scale_shell_sidecar(source, target, scale, centroid):
    from cardioforger.valves.shell_identity import (
        GEOMETRY_ARRAYS,
        shell_geometry_identity,
    )

    summary = json.loads((source / "shell-valves.json").read_text())
    if summary.get("coordinate_system", "local") != "local":
        raise ValueError("world-coordinate shell sidecars are not supported by heart_scale")
    with np.load(source / "shell-valves.npz", allow_pickle=False) as data:
        before = {k: data[k] for k in data.files}
    out, dropped = scale_npz(
        source / "shell-valves.npz",
        target / "shell-valves.npz",
        sidecar_rule,
        scale,
        centroid,
        compressed=_compressed(source / "shell-valves.npz"),
        series_areas=_SERIES_AREAS,
    )
    identities = {}
    for name in summary.get("valves", []):
        old = shell_geometry_identity({k: before[f"{name}_{k}"] for k in GEOMETRY_ARRAYS})
        if old != (summary.get("geometry_identities") or {}).get(name, old):
            raise ValueError(f"source {name} shell geometry differs from its recorded identity")
        identities[name] = shell_geometry_identity({k: out[f"{name}_{k}"] for k in GEOMETRY_ARRAYS})
    source_identities = summary.get("geometry_identities")
    if source_identities is not None:
        summary["geometry_identities"] = identities
        configuration = summary.get("physical_configuration") or {}
        if configuration.get("geometry_identities") == source_identities:
            configuration["geometry_identities"] = identities
    for key in list(summary):
        if key.startswith("area_") and key.endswith("_m2_min_max"):
            summary[key] = [v * scale**2 for v in summary[key]]
    summary["heart_scale"] = {
        "scale": scale,
        "statement": STATEMENT,
        "local_frame_rule": "annulus-local template, frames and root vertices: x' = s x",
        "series_area_columns_scaled_by_s2": list(_SERIES_AREAS.get(len(summary["columns"]), ())),
        "source_geometry_identities": source_identities,
        "native_solver_parameters": "physical_configuration, leak_m2 and the wall/geometry "
        "sha256 inside it describe the native solve that produced this history (not rescaled)",
    }
    (target / "shell-valves.json").write_text(json.dumps(summary, indent=1) + "\n")
    return [f"shell-valves/shell-valves.npz:{name}" for name in dropped]


# --------------------------------------------------------------------------------- the run


def scale_run(run_dir, scale, centroid, output, case_record, case_npz, link):
    run, output = Path(run_dir), Path(output)
    manifest = json.loads((run / MANIFEST).read_text())
    if manifest.get("schema") != "beat-record-v1" or int(manifest.get("layout_version", 1)) != 3:
        raise ValueError("heart_scale reads layout-3 (Zarr) beat-record-v1 records only")
    if manifest.get("world_shell_protocol") is not None:
        raise ValueError("WORLD shell records are not supported by heart_scale")
    recorded_case = (manifest.get("provenance") or {}).get("case_npz_sha256")
    if recorded_case is not None and recorded_case != case_record["source_case_npz_sha256"]:
        raise ValueError("the run was not recorded on this case (case_npz_sha256 differs)")
    output.mkdir(parents=True, exist_ok=False)
    dropped = {}
    handled = {MANIFEST, STATIC, ZARR_STORE, "shell-valves"}

    # record.zarr: store root, activation (time; unchanged) and the time chunks
    store = run / ZARR_STORE
    (output / ZARR_STORE).mkdir()
    shutil.copyfile(store / "zarr.json", output / ZARR_STORE / "zarr.json")
    chunk_dirs = {Path(c["file"]).name for c in manifest["chunks"]}
    for entry in sorted(store.iterdir()):
        if entry.name == ACTIVATION_ARRAY:
            link.tree(entry, output / ZARR_STORE / entry.name)
        elif entry.is_dir() and entry.name not in chunk_dirs:
            dropped[f"{ZARR_STORE}/{entry.name}"] = "unrecognised store member"
    chunks, chunk_dropped = [], set()
    for chunk in manifest["chunks"]:
        new, names = scale_chunk(
            run / chunk["file"], output / chunk["file"], chunk, scale, centroid, link
        )
        chunks.append(new)
        chunk_dropped.update(names)
    for name in sorted(chunk_dropped):
        dropped[f"{ZARR_STORE}/c*/{name}"] = DROP_REASONS.get(name, "scaling not determined")

    # beat-static.npz (shell templates are annulus-local)
    _, static_dropped = scale_npz(
        run / STATIC,
        output / STATIC,
        static_rule,
        scale,
        centroid,
        compressed=_compressed(run / STATIC),
    )
    for name in static_dropped:
        dropped[f"{STATIC}:{name}"] = "scaling not determined"

    if (run / "shell-valves").is_dir():
        for name in scale_shell_sidecar(
            run / "shell-valves", output / "shell-valves", scale, centroid
        ):
            dropped[name] = "scaling not determined"
        for path in (run / "shell-valves").iterdir():
            if path.name not in ("shell-valves.json", "shell-valves.npz"):
                dropped[f"shell-valves/{path.name}"] = "unrecognised shell sidecar file"

    # unchanged sidecars: ECG, activation state (times, mV), invalid-deformation log (time, cell)
    linked = []
    for name in (
        "ecg",
        "activation-state.npz",
        manifest.get("invalid_deformation", {}).get("log_file"),
    ):
        if name and (run / name).exists():
            if (run / name).is_dir():
                link.tree(run / name, output / name)
            else:
                link(run / name, output / name)
            linked.append(name)
            handled.add(name)
    for path in sorted(run.iterdir()):
        if path.name in handled:
            continue
        if path.name.startswith("checkpoint"):
            dropped[path.name] = "solver checkpoint: state scaling not determined"
        elif path.name == "metrics.json":
            dropped[path.name] = (
                "run metrics (volumes, energies, residuals): scaling not determined"
            )
        else:
            dropped[path.name] = "unrecognised run file"

    # manifest: chunks, arrays, static, provenance, dropped arrays, checkpoints
    source_manifest_sha = file_sha256(run / MANIFEST)
    manifest["chunks"] = chunks
    for name in chunk_dropped:
        manifest.get("arrays", {}).pop(name, None)
        manifest.setdefault("dropped_arrays", {})[name] = (
            f"left out by heart_scale: {DROP_REASONS.get(name, 'scaling not determined')}"
        )
    manifest["static"] = {
        "file": STATIC,
        "sha256": file_sha256(output / STATIC),
        "bytes": (output / STATIC).stat().st_size,
    }
    manifest["checkpoints"] = {
        "files": [],
        "heart_scale": "solver checkpoints are left out of a scaled record (not re-solved)",
    }
    provenance = manifest.setdefault("provenance", {})
    provenance["heart_scale_source"] = {
        "case_npz": provenance.get("case_npz"),
        "case_npz_sha256": provenance.get("case_npz_sha256"),
        "run": str(run.resolve()),
        "beat_manifest_sha256": source_manifest_sha,
    }
    provenance["case_npz"] = str(Path(case_npz).resolve())
    provenance["case_npz_sha256"] = case_record["case_npz_sha256"]
    manifest["heart_scale"] = {
        "format": FORMAT,
        "scale": scale,
        "centroid_m": centroid.tolist(),
        "statement": STATEMENT,
        "unchanged": UNCHANGED_NOTE,
        "dropped": dropped,
    }
    text = json.dumps(manifest, indent=1, allow_nan=False) + "\n"
    (output / MANIFEST).write_text(text)
    return {
        "source_run": str(run.resolve()),
        "source_beat_manifest_sha256": source_manifest_sha,
        "beat_manifest_sha256": file_sha256(output / MANIFEST),
        "chunks": len(chunks),
        "linked_unchanged": linked,
        "dropped": dropped,
    }


# 0-D circulation parameters (mL, mmHg, s): the similarity keeps pressures and timing, so
# volumes, compliances and flows x s^3, resistances / s^3, valve reference areas x s^2
_CIRCULATION_POWERS = ((r"\w*Resist", -3), (r"\w*AreaRef", 2), (r"\w*(Compli|Volume\w*|Flow)", 3))
SETTINGS = "settings-heart-scale.xml"


def scale_settings(text, scale):
    """The ``Circ_1`` block of a settings XML under ``_CIRCULATION_POWERS`` (text-level, so the
    file keeps its layout); every other line unchanged. Returns ``(text, {tag: power})``."""
    start, end = text.index("<Circ_1>"), text.index("</Circ_1>")
    changed = {}

    def edit(match):
        tag, value = match.group(1), match.group(2)
        for pattern, power in _CIRCULATION_POWERS:
            if re.fullmatch(pattern, tag):
                changed[tag] = power
                return match.group(0).replace(value, repr(float(value) * scale**power), 1)
        return match.group(0)

    block = re.sub(r"<(\w+)>\s*([-+0-9.eE]+)\s*</\1>", edit, text[start:end])
    return text[:start] + block + text[end:], changed


def scale_run_settings(output):
    """Circulation settings and the run ``metrics.json`` field the scanners' vessel waveforms
    read (``configuration.runtime_settings_sha256``) for the derived run of ``output``; the
    manifest's recorded ``--settings`` then names the scaled XML."""
    output = Path(output)
    record = json.loads((output / RECORD).read_text())
    run = output / "run"
    manifest = json.loads((run / MANIFEST).read_text())
    argv = manifest["provenance"]["argv"]
    source = Path(argv[argv.index("--settings") + 1])
    if "heart_scale_settings" in manifest["provenance"]:
        raise FileExistsError(f"{run} already has scaled settings")
    text, changed = scale_settings(source.read_text(), record["scale"])
    (run / SETTINGS).write_text(text)
    argv[argv.index("--settings") + 1] = str((run / SETTINGS).resolve())
    manifest["provenance"]["heart_scale_settings"] = {
        "source": str(source),
        "source_sha256": file_sha256(source),
        "powers": changed,
    }
    (run / MANIFEST).write_text(json.dumps(manifest, indent=1, allow_nan=False) + "\n")
    metrics = {
        "configuration": {"runtime_settings_sha256": file_sha256(run / SETTINGS)},
        "heart_scale": {
            "format": FORMAT,
            "scale": record["scale"],
            "statement": STATEMENT,
            "circulation": "0-D parameters scaled to keep pressures: volumes, compliances and "
            "flows x s^3, resistances / s^3, valve reference areas x s^2",
            "left_out": "every other run metric (volumes, energies, residuals): not derived",
        },
    }
    (run / "metrics.json").write_text(json.dumps(metrics, indent=1) + "\n")
    record["run"]["settings"] = manifest["provenance"]["heart_scale_settings"]
    record["run"]["dropped"].pop("metrics.json", None)
    record["run"]["beat_manifest_sha256"] = file_sha256(run / MANIFEST)
    (output / RECORD).write_text(json.dumps(record, indent=1) + "\n")
    return changed


def replay_provenance(metrics, run, case, record, frames):
    """Provenance blocks of a replay re-pointed at the derived run and case. A left-heart replay
    records ``right_heart_provenance: null``, which has nothing to re-point."""
    derived = {}
    for key in ("source_provenance", "right_heart_provenance"):
        if not metrics.get(key):
            continue
        provenance = {
            k: v
            for k, v in metrics[key].items()
            if k not in ("source_boundary_sha256", "source_geometry_fingerprint")
        }
        provenance.update(
            source_directory=str(run.resolve()),
            source_case_path=str(case.resolve()),
            source_case_sha256=record["case"]["case_npz_sha256"],
            source_frame_sha256=frames,
        )
        derived[key] = provenance
    return derived


def scale_flow(flow_dir, output, link=None):
    """Scaled copy of a layout-3 flow replay (``replay.zarr``) as ``output/replay``, beside the
    derived case and run of ``output`` (read from its ``heart-scale.json``). Velocity integers are
    hard-linked (per-field ``velocity_scale``/``velocity_offset`` x s), grid origin and boundary
    and leaflet positions map affinely, spacing and leaflet thickness x s. ``metrics.json`` keeps
    the replay's qualifiers, points at the derived run and case, and leaves out the per-step
    series; the boundary preparations and checkpoint (not read by the scanners) are not derived."""
    from cardioforger.flow import replay_zarr

    flow, output = Path(flow_dir), Path(output)
    record = json.loads((output / RECORD).read_text())
    scale, centroid = record["scale"], np.asarray(record["centroid_m"], np.float64)
    link = link or Linker()
    index = json.loads((flow / replay_zarr.INDEX).read_text())
    if index.get("schema") != "replay-zarr-1" or index.get("layout_version") != 3:
        raise ValueError("heart_scale reads layout-3 replay-zarr-1 flow replays only")
    target = output / "replay"
    (target / index["store"]).mkdir(parents=True, exist_ok=False)
    shutil.copyfile(flow / index["store"] / "zarr.json", target / index["store"] / "zarr.json")
    groups, dropped = [], set()
    for group in index["groups"]:
        name = f"{index['store']}/{group['group']}"
        new, names = scale_chunk(
            flow / name, target / name, group, scale, centroid, link, rule_of=replay_rule
        )
        groups.append(new)
        dropped.update(names)
    if dropped:
        raise ValueError(f"replay arrays without a known scaling: {sorted(dropped)}")
    index = {**index, "groups": groups, "bytes": sum(g["bytes"] for g in groups)}
    (target / replay_zarr.INDEX).write_text(json.dumps(index, indent=1) + "\n")
    left_out = {}
    static = flow / "flow-static.npz"
    if static.exists():
        _, names = scale_npz(
            static,
            target / static.name,
            lambda n, d: (
                1 if n.endswith("_thickness_m") else ("keep" if d.kind in "biu" else "drop")
            ),
            scale,
            centroid,
            compressed=_compressed(static),
        )
        left_out.update({f"flow-static.npz:{n}": "scaling not determined" for n in names})
    metrics = json.loads((flow / "metrics.json").read_text())
    run, case = output / "run", output / "mechanics/case.npz"
    manifest = json.loads((run / MANIFEST).read_text())
    frames = {MANIFEST: file_sha256(run / MANIFEST)}
    frames.update({c["file"]: c["sha256"] for c in manifest["chunks"]})
    derived = {k: metrics[k] for k in REPLAY_METRICS_KEPT if k in metrics}
    derived.update(replay_provenance(metrics, run, case, record, frames))
    grid = metrics["grid"]
    derived.update(
        source=str(run.resolve()),
        grid={
            **grid,
            "spacing_m": grid["spacing_m"] * scale,
            "origin_corner_m": apply("affine", grid["origin_corner_m"], scale, centroid).tolist(),
        },
        field_store=index,
        heart_scale={
            "format": FORMAT,
            "scale": scale,
            "centroid_m": centroid.tolist(),
            "statement": STATEMENT,
            "source_replay": str(flow.resolve()),
            "source_metrics_sha256": file_sha256(flow / "metrics.json"),
            "left_out": sorted(set(metrics) - set(derived) - {"source", "grid", "field_store"}),
        },
    )
    (target / "metrics.json").write_text(json.dumps(derived, indent=1) + "\n")
    for path in sorted(flow.iterdir()):
        if path.name not in (index["store"], replay_zarr.INDEX, "flow-static.npz", "metrics.json"):
            left_out[path.name] = "replay preparation or checkpoint: not read by the scanners"
    record["flow"] = {
        "source_replay": str(flow.resolve()),
        "groups": len(groups),
        "left_out": left_out,
        "untouched_files": link.modes,
    }
    (output / RECORD).write_text(json.dumps(record, indent=1) + "\n")
    return record["flow"]


def heart_scale(case_dir, run_dir, scale, output, flow=None):
    scale = validate_scale(scale)
    output = Path(output)
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"{output} is not empty; use a fresh output directory")
    started = time.perf_counter()
    case_record = scale_case(case_dir, scale, output / "mechanics")
    centroid = np.asarray(case_record["centroid_m"], np.float64)
    link = Linker()
    run_record = scale_run(
        run_dir, scale, centroid, output / "run", case_record, output / "mechanics/case.npz", link
    )
    record = {
        "format": FORMAT,
        "statement": STATEMENT,
        "unchanged": UNCHANGED_NOTE,
        "scale": scale,
        "centroid_m": case_record["centroid_m"],
        "centroid_rule": CENTROID_RULE,
        "transform": {
            "world_position_m": "x' = c + s (x - c)",
            "annulus_local_shell_m": "x' = s x",
            "velocity_m_s": "x s (same timing)",
            "length_m": "x s (chord rest, wall/leaflet thickness)",
            "area_m2": "x s^2",
            "volume_m3_flow_m3_s": "x s^3",
            "gradient_1_m": "/ s",
            "kinetic_energy_j": "x s^5",
            "quantised_position": "scale' = s scale, offset' = c + s (offset - c), integers kept",
            "quantised_velocity": "scale' = s scale, offset' = s offset, integers kept",
        },
        "case": case_record,
        "run": run_record,
        "untouched_files": {
            **link.modes,
            "policy": "untouched files and quantised integer chunk files are hard links to the "
            "source (copies across file systems); JSON metadata is always written fresh",
        },
        "seconds": time.perf_counter() - started,
    }
    (output / RECORD).write_text(json.dumps(record, indent=1) + "\n")
    if flow is not None:
        scale_run_settings(output)
        scale_flow(flow, output, link)
    return json.loads((output / RECORD).read_text())


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--case", type=Path, required=True, help="mechanics case directory")
    parser.add_argument("--run", type=Path, required=True, help="saved unified beat record")
    parser.add_argument("--scale", type=float, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--flow", type=Path, help="layout-3 flow replay of the run (scanners)")
    parser.add_argument(
        "--flow-only",
        action="store_true",
        help="add the scanner inputs (circulation settings, flow) to an existing derived OUTPUT",
    )
    a = parser.parse_args(argv)
    if a.flow_only:
        if a.flow is None:
            parser.error("--flow-only needs --flow")
        scale_run_settings(a.output)
        print(json.dumps(scale_flow(a.flow, a.output), indent=1))
        return
    try:
        validate_scale(a.scale)
    except ValueError as error:
        parser.error(str(error))
    record = heart_scale(a.case, a.run, a.scale, a.output, a.flow)
    print(
        json.dumps(
            {
                "output": str(a.output),
                "scale": record["scale"],
                "case_fingerprint": record["case"]["case_fingerprint"],
                "dropped": sorted(record["run"]["dropped"]),
                "untouched_files": record["untouched_files"],
            },
            indent=1,
        )
    )


if __name__ == "__main__":
    main()
