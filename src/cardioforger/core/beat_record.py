"""Unified beat record: one saved-state format, one loader (see docs/beat-record.md).

Writer: ``BeatRecordWriter`` stores accepted export steps in world metres (mechanics
frame, node order of ``prepared/mechanics/case.npz``) in a few chunk files.
Reader: ``BeatRecord.open(run)`` requires a unified manifest. Old per-frame archives
are supported only by the explicit offline conversion command.

No physics lives here. World shells are produced by
``valves.shell_frames.register_local_shell`` on the host snapshot of the accepted
step, the same function the display path calls, so both layouts agree.
"""

import hashlib
import json
import math
import os
import shutil
import struct
import sys
import time
import zipfile
from collections import OrderedDict, deque
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field, fields
from pathlib import Path

import numpy as np

from cardioforger.core.hashing import file_sha256

SCHEMA = "beat-record-v1"
ACTIVATION_STATE = "activation-state.npz"
# Layout 1: float64 heart state at the export cadence, every array written ().
# Layout 2: the manifest also records ``layout_version``, ``record_detail`` and the
# stored dtypes; the economic detail stores float32 kinematics and no acceleration. The loader
# serves both (a manifest without ``layout_version`` is layout 1).
# Layout 3: the economic record is a Zarr v3 store (``record.zarr``, one group per time
# chunk, one array per field, quantized integers + shuffle + zstd; core/record_zarr.py), the
# voltage is stored once per mechanics cell (the reader interpolation of the EP field applied at
# write time) and the first-upstroke activation time per cell is written at the end. The detailed
# record stays layout 2 (npz chunks, exact float64, full EP voltage).
LAYOUT_VERSION = 3
ZARR_STORE = "record.zarr"
ZARR_CHUNK_PATTERN = "c{:06d}"
ACTIVATION_ARRAY = "activation_time_s"
ACTIVATION_THRESHOLD_MV = -20.0  # scripts/scenario_signature.THRESHOLD_MV
RECORD_DETAILS = ("economic", "detailed")
DEFAULT_RECORD_DETAIL = "detailed"  # the writer default; the launcher profile selects economic
COORDINATE_SYSTEM = "world-metres-mechanics-frame"
MANIFEST = "beat-manifest.json"
STATIC = "beat-static.npz"
CHUNK_PATTERN = "beat-{:06d}.npz"
DEFAULT_CHUNK_STEPS = 100
SHELL_VALVES = ("aortic", "mitral", "tricuspid", "pulmonary")
RIGHT_SHELL_VALVES = ("tricuspid", "pulmonary")
HEART_ARRAYS = ("position", "velocity", "acceleration", "stretch", "tension_pa")
# Economic record: float32 heart state; acceleration is not stored (no reader needs it: it is
# the Newmark update of velocity/position and lives in the checkpoint; ``detailed`` keeps it).
ECONOMIC_HEART_ARRAYS = ("position", "velocity", "stretch", "tension_pa")
ECONOMIC_DTYPE = np.dtype(np.float32)


def heart_arrays_for(record_detail):
    """``(name, stored dtype or None for as-computed)`` of the heart state of a record detail."""
    if record_detail == "economic":
        return tuple((name, ECONOMIC_DTYPE) for name in ECONOMIC_HEART_ARRAYS)
    if record_detail == "detailed":
        return tuple((name, None) for name in HEART_ARRAYS)
    raise ValueError(f"record detail must be one of {RECORD_DETAILS}")


SCALAR_ARRAYS = (
    "pressure_mmhg_lv_ra_rv_la",
    "circulation",
    "aortic_lumen_pressure_mmhg",
    "aortic_lumen_volume_ml",
    "aortic_wave_pressure_mmhg",
    "aortic_wave_volume_ml",
    "aortic_wave_flow_ml_s",
    "pericardial_pressure_mmhg",
    "pericardial_gap_volume_ml",
    "pericardial_fluid_volume_ml",
    "fluid_flow_m3_s_av_mv_pv",
    "fluid_kinetic_energy_j",
    "fluid_LV_potential_coefficients",
    "fluid_LA_potential_coefficients",
)
# Series row of shell-valves.npz: [t_s, p_mv_pa, p_tv_pa, p_av_pa, area_av, area_mv, frame];
# with right shells [..., area_mv, p_pv_pa, area_tv, area_pv, frame].
_SERIES_COLUMNS = {
    "pressure_mitral": 1,
    "pressure_aortic": 3,
    "area_aortic": 4,
    "area_mitral": 5,
    "pressure_tricuspid": 2,
    "pressure_pulmonary": 6,
    "area_tricuspid": 7,
    "area_pulmonary": 8,
}
_REDUCED_STATIC_SUFFIXES = ("_triangles", "_leaflet_ids", "_chord_edges")
_UNITS = {
    "time_s": "s",
    "position": "m",
    "velocity": "m/s",
    "acceleration": "m/s^2",
    "stretch": "1",
    "tension_pa": "Pa",
    "pressure_mmhg_lv_ra_rv_la": "mmHg",
    "circulation": "circulation state (model units)",
    "aortic_lumen_pressure_mmhg": "mmHg",
    "aortic_lumen_volume_ml": "ml",
    "aortic_wave_pressure_mmhg": "mmHg",
    "aortic_wave_volume_ml": "ml",
    "aortic_wave_flow_ml_s": "ml/s",
    "pericardial_pressure_mmhg": "mmHg",
    "pericardial_gap_volume_ml": "ml",
    "pericardial_fluid_volume_ml": "ml",
    "fluid_flow_m3_s_av_mv_pv": "m^3/s",
    "fluid_kinetic_energy_j": "J",
    "fluid_LV_potential_coefficients": "model units",
    "fluid_LA_potential_coefficients": "model units",
    "voltage_mv": "mV",
    "voltage_purkinje_mv": "mV",
    "shell_valid": "bool",
}


def _units(name):
    if name in _UNITS:
        return _UNITS[name]
    if name.startswith(("shell_", "world_shell_")):
        if name.endswith("_time_s") or name.endswith("_interval_start_s"):
            return "s"
        if name.endswith("_velocity_m_s"):
            return "m/s"
    for suffix, unit in (("_m2", "m^2"), ("_pa", "Pa"), ("_m", "m"), ("_mv", "mV")):
        if name.endswith(suffix):
            return unit
    return "model units" if name.startswith("valve_") else "1"


def _atomic_json(path, document):
    path = Path(path)
    temporary = path.with_name(path.name + ".partial")
    temporary.write_text(json.dumps(document, indent=1, allow_nan=False) + "\n")
    temporary.replace(path)


def _savez_atomic(path, arrays):
    """Uncompressed chunk (speed) published atomically; returns (sha256, bytes)."""
    path = Path(path)
    temporary = path.with_name(path.name + ".partial")
    with temporary.open("wb") as stream:
        np.savez(stream, **arrays)
    temporary.replace(path)
    return file_sha256(path), path.stat().st_size


# --------------------------------------------------------------------------------------
# Dataclasses shared by both layouts


@dataclass(frozen=True)
class ShellStatic:
    """Constant description of one shell (arrays as exported by the run)."""

    name: str
    triangles: np.ndarray
    leaflet: np.ndarray
    fixed: np.ndarray
    triangle_thickness_m: np.ndarray
    chords: np.ndarray
    chord_anchors_m: np.ndarray
    reference_vertices_m: np.ndarray
    root: dict = field(default_factory=dict)  # contact-root topology (aortic, rounded root)
    chord_rest_m: np.ndarray | None = None
    coordinate_system: str = "definition-local"
    native_wall: dict = field(default_factory=dict)
    reference_cage: dict = field(default_factory=dict)
    source_attachment: dict = field(default_factory=dict)
    physical_configuration: dict = field(default_factory=dict)
    initialization_provenance: dict = field(default_factory=dict)
    phase_initial_vertices_world_m: np.ndarray | None = None
    phase_initial_velocities_world_m_s: np.ndarray | None = None
    vertex_thickness_m: np.ndarray | None = None
    nodal_mass_kg: np.ndarray | None = None

    def geometry_identity(self):
        """Canonical material-geometry hash (same function the shell dynamics use)."""
        from cardioforger.valves.shell_identity import shell_geometry_identity

        return shell_geometry_identity(
            {
                "reference_vertices_m": self.reference_vertices_m,
                "triangles": self.triangles,
                "leaflet": self.leaflet,
                "fixed": self.fixed,
                "chords": self.chords,
                "chord_anchors_m": self.chord_anchors_m,
                "chord_rest_m": self.chord_rest_m,
                "triangle_thickness_m": self.triangle_thickness_m,
            }
        )


@dataclass(frozen=True)
class BeatStatic:
    coordinate_system: str
    node_count: int | None
    mesh: dict  # triangles, surface_ids, cell_labels, cells (empty if unavailable)
    labels: dict  # label_ids + descriptions
    shells: dict  # valve name -> ShellStatic
    reduced_valves: dict  # topology of reduced valves still recorded (e.g. tricuspid)
    world_shell_protocol: dict = field(default_factory=dict)


@dataclass(frozen=True)
class BeatFrame:
    """One accepted export step, world metres. Missing quantities are ``None``."""

    index: int
    time_s: float
    position: np.ndarray
    velocity: np.ndarray | None = None
    acceleration: np.ndarray | None = None
    stretch: np.ndarray | None = None
    tension_pa: np.ndarray | None = None
    shell_aortic_position_m: np.ndarray | None = None
    shell_mitral_position_m: np.ndarray | None = None
    shell_aortic_root_position_m: np.ndarray | None = None
    shell_mitral_chord_anchor_m: np.ndarray | None = None
    shell_aortic_area_m2: float | None = None
    shell_mitral_area_m2: float | None = None
    shell_aortic_pressure_pa: float | None = None
    shell_mitral_pressure_pa: float | None = None
    shell_tricuspid_position_m: np.ndarray | None = None
    shell_pulmonary_position_m: np.ndarray | None = None
    shell_pulmonary_root_position_m: np.ndarray | None = None
    shell_tricuspid_chord_anchor_m: np.ndarray | None = None
    shell_tricuspid_area_m2: float | None = None
    shell_pulmonary_area_m2: float | None = None
    shell_tricuspid_pressure_pa: float | None = None
    shell_pulmonary_pressure_pa: float | None = None
    pressure_mmhg_lv_ra_rv_la: np.ndarray | None = None
    circulation: np.ndarray | None = None
    aortic_lumen_pressure_mmhg: np.ndarray | None = None
    aortic_lumen_volume_ml: np.ndarray | None = None
    aortic_wave_pressure_mmhg: np.ndarray | None = None  # per segment
    aortic_wave_volume_ml: np.ndarray | None = None  # per segment
    aortic_wave_flow_ml_s: np.ndarray | None = None  # between segments (N - 1)
    pericardial_pressure_mmhg: np.ndarray | None = None
    pericardial_gap_volume_ml: np.ndarray | None = None
    pericardial_fluid_volume_ml: np.ndarray | None = None
    fluid_flow_m3_s_av_mv_pv: np.ndarray | None = None
    fluid_kinetic_energy_j: np.ndarray | None = None
    fluid_LV_potential_coefficients: np.ndarray | None = None
    fluid_LA_potential_coefficients: np.ndarray | None = None
    voltage_mv: np.ndarray | None = None
    voltage_purkinje_mv: np.ndarray | None = None
    ecg_independent_v: np.ndarray | None = None
    ecg_leads_v: np.ndarray | None = None
    reduced_valves: dict = field(default_factory=dict)  # valve_* per-step arrays still recorded
    shell_aortic_velocity_m_s: np.ndarray | None = None
    shell_mitral_velocity_m_s: np.ndarray | None = None
    shell_tricuspid_velocity_m_s: np.ndarray | None = None
    shell_pulmonary_velocity_m_s: np.ndarray | None = None
    shell_mitral_chord_anchor_velocity_m_s: np.ndarray | None = None
    shell_tricuspid_chord_anchor_velocity_m_s: np.ndarray | None = None


FRAME_FIELDS = tuple(f.name for f in fields(BeatFrame))
_SHELL_SCALARS = {
    "shell_aortic_area_m2": ("aortic", "area"),
    "shell_mitral_area_m2": ("mitral", "area"),
    "shell_aortic_pressure_pa": ("aortic", "pressure"),
    "shell_mitral_pressure_pa": ("mitral", "pressure"),
    "shell_tricuspid_area_m2": ("tricuspid", "area"),
    "shell_pulmonary_area_m2": ("pulmonary", "area"),
    "shell_tricuspid_pressure_pa": ("tricuspid", "pressure"),
    "shell_pulmonary_pressure_pa": ("pulmonary", "pressure"),
}


# --------------------------------------------------------------------------------------
# Shell registration at write time


class ShellRegistrar:
    """World registration of the local shells of an accepted step (host, float64).

    Holds the prepared valve definitions, the fixed chord anchors of the archive, the
    recorded rigid placement correction and the local contact root, and calls the same
    ``register_local_shell`` / ``registered_shell_positions`` the display readers use.
    """

    def __init__(
        self, definitions, anchors, correction, root_local=None, anchors_follow=False, right=None
    ):
        self.anchors_follow = anchors_follow  # moving anchors are not recorded (as in older)
        self.definitions = definitions
        # {"tricuspid": TricuspidRegistration, "pulmonary": PulmonaryRegistration}
        self.right = dict(right or {})
        self.anchors = anchors
        self.correction = correction
        self.root_local = root_local
        self.root_binding = None  # valves.root_binding.RootWallBinding ("wall" registration)
        self.device = "cpu"

    def bind_root_to_wall(self, root_triangles, inlet, outlet, lumen_triangles, device="cpu"):
        """Switch the aortic shell to the wall registration (``valves.root_binding``)."""
        from cardioforger.valves.root_binding import build_root_wall_binding
        from cardioforger.valves.shell_frames import registered_shell_positions

        if self.root_local is None or "aortic" not in self.definitions:
            raise ValueError("Wall registration needs the rounded aortic shell and its root")
        definition = self.definitions["aortic"]
        reference = definition.reference_source_nodes_m
        rotation, translation = self.correction.get("aortic", (np.eye(3), np.zeros(3)))
        root = registered_shell_positions(
            self.root_local @ rotation + translation, definition, reference
        )
        self.root_binding = build_root_wall_binding(
            root, root_triangles, inlet, outlet, reference, lumen_triangles
        )
        self.device = device
        return self.root_binding.summary()

    @property
    def names(self):
        return tuple(dict.fromkeys((*self.definitions, *self.right)))

    @classmethod
    def from_override(cls, override, valve_directory):
        from cardioforger.valves.valve_geometry import load_valve_geometry

        ring_left = bool(getattr(override, "left_ring_refit", False))
        ring_mitral = ring_left and bool(getattr(override, "ring_mitral", True))
        names = tuple(n for n in override.valves if n not in RIGHT_SHELL_VALVES)
        definitions = {
            name: load_valve_geometry(Path(valve_directory) / f"{name}.npz")
            for name in names
            if not ring_left or (name == "mitral" and not ring_mitral)
        }
        anchors = {name: np.asarray(override.valves[name]["mesh"].chord_anchors) for name in names}
        correction = {
            name: (np.asarray(c["rotation"], float), np.asarray(c["translation_m"], float))
            for name, c in (override.placement or {}).items()
        }
        static = getattr(override, "rounded_static", None)
        root = None if static is None or ring_left else np.asarray(static["root_vertices_m"])
        right = {}
        if getattr(override, "right_static", None) is not None:
            from cardioforger.core.right_valves_prepare import load_right_valves
            from cardioforger.valves.right_valve_binding import (
                PulmonaryRegistration,
                TricuspidRegistration,
            )

            arrays, _ = load_right_valves(override.right_valves_directory)
            device = str(getattr(override, "device", "cpu"))
            right = {
                "tricuspid": TricuspidRegistration(arrays["tricuspid"]),
                "pulmonary": PulmonaryRegistration(arrays["pulmonary"], device),
            }
            if ring_left:
                # Ring-refit AV/MV: the same ring-bound registrations as the right shells.
                if ring_mitral:
                    right["mitral"] = TricuspidRegistration(arrays["mitral"], "mitral")
                right["aortic"] = PulmonaryRegistration(arrays["aortic"], device, "aortic")
        return cls(
            definitions,
            anchors,
            correction,
            root,
            override.papillary_follow is not None,
            right,
        )

    def register(self, positions, local):
        """Return ``{name: (vertices, anchors)}`` and the contact root (or ``None``)."""
        from cardioforger.valves.shell_frames import (
            register_local_shell,
            registered_shell_positions,
        )

        world = {
            name: register_local_shell(
                local[name],
                self.anchors[name],
                self.definitions[name],
                positions,
                self.correction.get(name),
            )
            for name in local
            if name in self.definitions
        }
        # Right shells: (vertices, chord anchors) for the TV, (cusps, contact root) for the PV;
        # ring-refit MV/AV likewise ((vertices, anchors), (cusps, contact root)).
        for name, registration in self.right.items():
            if name in local:
                world[name] = registration.register(local[name], positions)
        if "aortic" in self.right and "aortic" in world:
            return world, world["aortic"][1]
        root = None
        if self.root_binding is not None and "aortic" in world:
            definition = self.definitions["aortic"]
            reference, _ = register_local_shell(
                local["aortic"],
                self.anchors["aortic"],
                definition,
                definition.reference_source_nodes_m,
                self.correction.get("aortic"),
            )
            vertices = self.root_binding.carry(reference, positions, self.device)
            world["aortic"] = (vertices, world["aortic"][1])
            return world, self.root_binding.root(positions)
        if self.root_local is not None and "aortic" in self.definitions:
            rotation, translation = self.correction.get("aortic", (np.eye(3), np.zeros(3)))
            root = registered_shell_positions(
                self.root_local @ rotation + translation, self.definitions["aortic"], positions
            )
        return world, root


# --------------------------------------------------------------------------------------
# Writer


class BeatRecordWriter:
    """Chunked, bounded-threaded writer of accepted export steps.

    ``append`` buffers one accepted step; a chunk is published when it holds
    ``chunk_steps`` accepted steps (the initial resumed state rides in the first
    chunk without counting) and by ``flush`` at checkpoint/error/final boundaries
    (a partial chunk is allowed; the manifest records each chunk's length).
    At most two chunks are outstanding; nothing here touches device state.
    """

    def __init__(
        self,
        output,
        *,
        chunk_steps=DEFAULT_CHUNK_STEPS,
        static_arrays,
        registrar=None,
        world_shells=None,
        provenance=None,
        cadence=None,
        voltage=None,
        ecg=None,
        record_detail=DEFAULT_RECORD_DETAIL,
        layout_version=None,
        zstd_level=None,
        voltage_cells=None,
        checkpoints=(
            "checkpoint.pt",
            "checkpoint.shell-valves.pt",
            "checkpoint-last-accepted.pt",
            "checkpoint-last-accepted.shell-valves.pt",
        ),
    ):
        if not isinstance(chunk_steps, int) or isinstance(chunk_steps, bool) or chunk_steps < 1:
            raise ValueError("Record chunk size must be a positive integer")
        self.world_shells = None
        self._last_world_epoch = None
        world_metadata = None
        if world_shells is not None:
            from cardioforger.core.world_shell_record import (
                from_static_arrays,
                validate_native_source_faces,
            )
            from cardioforger.core.world_shell_record import (
                static_arrays as world_static_arrays,
            )

            if registrar is not None:
                raise ValueError("WORLD snapshots and legacy registration are mutually exclusive")
            world_arrays, world_metadata = world_static_arrays(world_shells)
            if "mesh_triangles" not in static_arrays:
                raise ValueError("WORLD native-wall export needs authenticated heart source faces")
            validate_native_source_faces(world_shells, static_arrays["mesh_triangles"])
            if (
                "mesh_node_count" in static_arrays
                and int(static_arrays["mesh_node_count"]) != world_shells.node_count
            ):
                raise ValueError("WORLD source node count differs from the heart static mesh")
            for key, value in world_arrays.items():
                if key in static_arrays and not np.array_equal(static_arrays[key], value):
                    raise ValueError("Incoming WORLD static arrays contradict the typed producer")
            static_arrays = {**static_arrays, **world_arrays}
            self.world_shells, _ = from_static_arrays(world_arrays)
            recorded_case = (provenance or {}).get("case_npz_sha256")
            if recorded_case is not None and recorded_case != world_shells.case_identity:
                raise ValueError("WORLD shell case identity differs from the source heart")
        elif "world_shell_protocol_json" in static_arrays:
            raise ValueError("WORLD shell static data require the explicit typed writer protocol")
        self.output = Path(output)
        self.output.mkdir(parents=True, exist_ok=True)
        self.chunk_steps = chunk_steps
        if layout_version is None:
            layout_version = 3 if record_detail == "economic" and world_shells is None else 2
        if layout_version not in (2, 3):
            raise ValueError("The writer produces layout 2 or 3")
        if layout_version == 3 and (record_detail != "economic" or world_shells is not None):
            raise ValueError("Layout 3 (Zarr) stores the economic record without WORLD shells")
        self.layout_version = layout_version
        self.zarr = layout_version == 3
        self.zstd_level = zstd_level
        self.cells = None
        if voltage_cells is not None:
            self.cells = {
                "points": np.asarray(voltage_cells["points"], np.int64),
                "weights": np.asarray(voltage_cells["weights"], np.float32),
                "sha256": voltage_cells.get("sha256"),
            }
        self.heart = heart_arrays_for(record_detail)
        self.record_detail = record_detail
        self.registrar = registrar
        self.voltage = voltage or {"mode": "none"}
        self.fold_voltage = self.voltage.get("mode") == "folded"
        self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="beat-record")
        self._pending = deque()
        self._error = None
        self._buffer = []
        self._accepted = 0
        self._closed = False
        self._dictionary = {}
        self.skipped_duplicate_times = 0
        self.timers = {
            "append_s": 0.0,
            "stack_s": 0.0,
            "write_thread_s": 0.0,
            "hash_s": 0.0,
            "stall_s": 0.0,
            "encode_s": 0.0,
            "encode_cpu_s": 0.0,
            "encode_max_chunk_s": 0.0,
            "append_voltage_s": 0.0,
        }
        self._pool = (
            ThreadPoolExecutor(max_workers=min(8, os.cpu_count() or 1), thread_name_prefix="rz")
            if self.zarr
            else None
        )
        self._activation = None  # (first-crossing times, previous cell voltage) of the writer
        manifest_path = self.output / MANIFEST
        if manifest_path.exists():
            self.manifest = json.loads(manifest_path.read_text())
            if self.zarr and self.zstd_level is None:
                # Set on a new record by _zarr_description, which a resume does not call.
                from cardioforger.core import record_zarr

                self.zstd_level = record_zarr.ZSTD_LEVEL
            if self.manifest.get("schema") != SCHEMA:
                raise ValueError("Existing beat manifest has another schema")
            if self.manifest.get("record_detail", "detailed") != record_detail:
                raise ValueError("Existing beat record has another record detail; cannot append")
            if self.manifest.get("world_shell_protocol") != world_metadata:
                raise ValueError(
                    "Cannot mix WORLD/legacy protocols or change WORLD source identities"
                )
            if int(self.manifest.get("layout_version", 1)) != self.layout_version:
                raise ValueError("Existing beat record has another layout version; cannot append")
            listed = {c["file"] for c in self.manifest["chunks"]}
            if self.zarr:
                store = self.output / ZARR_STORE
                for stale in store.glob("*.partial"):
                    shutil.rmtree(stale)
                found = {f"{ZARR_STORE}/{p.name}" for p in store.glob("c[0-9]*")}
                state = self.output / ACTIVATION_STATE
                if state.is_file():
                    with np.load(state) as saved:
                        self._activation = (saved["first"].copy(), saved["previous"].copy())
            else:
                found = {p.name for p in self.output.glob("beat-[0-9]*.npz")}
            if found != listed:
                raise ValueError("Beat record directory has orphan or missing chunk files")
            if self.manifest["static"]["sha256"] != file_sha256(self.output / STATIC):
                raise ValueError("Existing beat static file changed; refuse to append")
            if self.world_shells is not None:
                with np.load(self.output / STATIC, allow_pickle=False) as saved:
                    if any(
                        k not in saved or not np.array_equal(saved[k], v)
                        for k, v in world_arrays.items()
                    ):
                        raise ValueError(
                            "WORLD material/rest/initialization data changed on resume"
                        )
                if self.manifest["chunks"]:
                    from cardioforger.core.world_shell_record import validate_stored_step

                    with np.load(
                        self.output / self.manifest["chunks"][-1]["file"], allow_pickle=False
                    ) as saved:
                        snapshot = validate_stored_step(
                            self.world_shells, {k: saved[k][-1] for k in saved.files}
                        )
                    self._last_world_epoch = snapshot.accepted_epoch
            self._dictionary = self.manifest["arrays"]
            self.manifest["resumed_segments"] = self.manifest.get("resumed_segments", 0) + 1
        else:
            if any(self.output.glob("beat-[0-9]*.npz")) or (self.output / ZARR_STORE).exists():
                raise ValueError("Beat record directory has chunks without a manifest")
            static_sha, static_bytes = _savez_atomic(self.output / STATIC, static_arrays)
            self.manifest = {
                "schema": SCHEMA,
                "coordinate_system": COORDINATE_SYSTEM,
                "units": "metres, seconds, pascals; ECG volts; voltage millivolts",
                "layout_version": self.layout_version,
                "record_detail": record_detail,
                "dropped_arrays": (
                    {"acceleration": "not stored in the economic record (in checkpoints)"}
                    if record_detail == "economic"
                    else {}
                ),
                "chunk_steps": chunk_steps,
                "cadence": cadence or {},
                **({"zarr": self._zarr_description()} if self.zarr else {}),
                "static": {"file": STATIC, "sha256": static_sha, "bytes": static_bytes},
                "arrays": {},
                "chunks": [],
                "voltage": self.voltage,
                "ecg": ecg or {"mode": "none"},
                "checkpoints": {"files": list(checkpoints)},
                "provenance": provenance or {},
                "created_unix_s": time.time(),
                "status": "open",
            }
            if world_metadata is not None:
                self.manifest["world_shell_protocol"] = world_metadata
            if self.zarr:
                import zarr

                zarr.open_group(self.output / ZARR_STORE, mode="w", zarr_format=3)
        self._write_manifest()

    def _zarr_description(self):
        from cardioforger.core import record_zarr

        level = record_zarr.ZSTD_LEVEL if self.zstd_level is None else self.zstd_level
        self.zstd_level = level
        return {
            "store": ZARR_STORE,
            "format": "zarr-v3",
            "group_per_chunk": ZARR_CHUNK_PATTERN,
            "codecs": ["shuffle", f"zstd-{level}"],
            "quantised_bits": dict(record_zarr.QUANTISED_BITS),
            "quantisation": "per time chunk and array (per axis for position/velocity): "
            "x = q * scale + offset, scale and offset in the Zarr array attributes; "
            "offset = (min + max) / 2, scale = (max - min) / (2 * qmax)",
            "voltage_domain": "mechanics_cells" if self.cells is not None else "ep_nodes",
            "voltage_interpolation": (
                {
                    "mapping": "prepared/mapping/mapping.npz points, weights",
                    "rule": "voltage_mv[cell] = sum(ep_voltage[points[cell]] * weights[cell])",
                    "mapping_sha256": self.cells["sha256"],
                }
                if self.cells is not None
                else None
            ),
            "activation": {
                "array": ACTIVATION_ARRAY,
                "threshold_mv": ACTIVATION_THRESHOLD_MV,
                "rule": "first upward crossing of the threshold by the cell voltage at the "
                "export cadence (value of the first sample at or above it); NaN if none",
            }
            if self.cells is not None
            else None,
        }

    # ---- bookkeeping

    @property
    def last_time_s(self):
        if self._buffer:
            return float(self._buffer[-1]["time_s"])
        chunks = self.manifest["chunks"]
        return chunks[-1]["t_last"] if chunks else None

    def validate_world_resume_cursor(
        self, cursor, *, accepted_time_s, accepted_epoch, history_sha256
    ):
        """Check an externally authenticated durable prefix; no physical mutation.

        Call before the initial resumed export. The checkpoint loader authenticates
        the immutable prefix identity; this checks its writer counts and clocks.
        """
        if self.world_shells is None or self._buffer or self._pending:
            raise ValueError("WORLD resume cursor needs a drained authenticated writer")
        chunks = self.manifest["chunks"]
        count = sum(c["n_steps"] for c in chunks)
        last = self.last_time_s
        if (
            type(accepted_epoch) is not int
            or accepted_epoch < 0
            or not math.isfinite(accepted_time_s)
            or type(cursor.frames_total) is not int
            or cursor.frames_total < 0
            or cursor.history_sha256 != history_sha256
            or (
                history_sha256 is not None
                and (
                    not isinstance(history_sha256, str)
                    or len(history_sha256) != 64
                    or any(c not in "0123456789abcdef" for c in history_sha256)
                )
            )
            or cursor.frames_total != count
            or cursor.last_frame_time_s != last
            or cursor.last_frame_epoch != self._last_world_epoch
            or (count and history_sha256 is None)
        ):
            raise ValueError("WORLD writer and authenticated checkpoint recording cursor differ")
        if last is not None and (
            last > accepted_time_s + 1e-12
            or self._last_world_epoch > accepted_epoch
            or (
                math.isclose(last, accepted_time_s, rel_tol=0, abs_tol=1e-12)
                != (self._last_world_epoch == accepted_epoch)
            )
        ):
            raise ValueError(
                "WORLD writer cursor is ahead of or inconsistent with physical checkpoint"
            )

    def _write_manifest(self):
        _atomic_json(self.output / MANIFEST, self.manifest)

    def _collect(self):
        while self._pending and self._pending[0].done():
            self._finish_one()

    def _finish_one(self):
        future = self._pending.popleft()
        try:
            record = future.result()
        except Exception as error:
            if self._error is None:
                self._error = error
            return
        self.manifest["chunks"].append(record)
        if self.zarr:
            for name, info in record["arrays"].items():
                self._dictionary.setdefault(
                    name,
                    {
                        "dtype": info["dtype"],
                        "shape": info["shape"][1:],
                        "units": _units(name),
                        "stored": info["stored"],
                    },
                )
            self.manifest["arrays"] = self._dictionary

    def _raise(self):
        if self._error is not None:
            raise self._error

    # ---- append / flush

    def append(self, time_s, arrays, *, shell=None, voltage=None, initial=False, extra=None):
        """Buffer one accepted step.

        ``arrays``: the host arrays of the step exactly as the older frame stores them.
        ``shell``: older ``ShellHeartValves.export_snapshot`` or, with the explicit
        WORLD protocol, a typed ``WorldShellSnapshot`` copied without registration.
        ``voltage``: ``{"tissue": f16, "purkinje": f16|None, "time_s": float}`` when folded.
        ``extra``: step arrays that are already in record form (world shells, ``shell_valid``
        and the shell scalars); used by ``scripts/convert_record_layout.py``, never by a live run.
        """
        if self._closed:
            raise RuntimeError("Beat record writer is closed")
        self._raise()
        started = time.perf_counter()
        last = self.last_time_s
        world_step = None
        if self.world_shells is not None:
            from cardioforger.core.world_shell_record import pack_snapshot

            if extra and any(k.startswith(("shell_", "world_shell_")) for k in extra):
                raise ValueError(
                    "WORLD snapshot fields cannot be overridden by untyped extra arrays"
                )
            world_step = pack_snapshot(
                self.world_shells,
                shell,
                arrays["position"],
                time_s=time_s,
                initial=initial,
                previous_time=last,
                previous_epoch=self._last_world_epoch,
            )
        if last is not None and abs(time_s - last) <= 1e-9:
            if world_step is not None:
                keys = ["position", "velocity"] + [
                    k
                    for k in world_step
                    if k.endswith(
                        (
                            "position_m",
                            "velocity_m_s",
                            "chord_anchor_m",
                            "measured_area_m2",
                            "current_pressure_pa",
                        )
                    )
                ]
                incoming = {**arrays, **world_step}
                for heart_name, heart_dtype in self.heart:
                    if heart_name in incoming and heart_dtype is not None:
                        incoming[heart_name] = np.asarray(incoming[heart_name], dtype=heart_dtype)
                if self._buffer:
                    previous = self._buffer[-1]
                else:
                    with np.load(
                        self.output / self.manifest["chunks"][-1]["file"], allow_pickle=False
                    ) as saved:
                        previous = {k: saved[k][-1] for k in keys}
                if any(not np.array_equal(incoming[k], previous[k], equal_nan=True) for k in keys):
                    raise ValueError(
                        "WORLD resumed initial epoch differs from its recorded physical state"
                    )
            self.skipped_duplicate_times += 1  # resumed segment re-exporting its start state
            return
        if last is not None and time_s < last:
            raise ValueError("Beat record times must increase")
        step = {"time_s": float(time_s)}
        for name, dtype in self.heart:
            step[name] = np.asarray(arrays[name], dtype=dtype)
        for name in SCALAR_ARRAYS:
            if name in arrays:
                step[name] = np.asarray(arrays[name])
        shell_names = (
            tuple(self.world_shells.valves)
            if self.world_shells is not None
            else self.registrar.names
            if self.registrar is not None
            else ()
        )
        for key, value in arrays.items():
            if not key.startswith("valve_"):
                continue
            if any(key.startswith(f"valve_{name}_") for name in shell_names):
                continue  # reduced copy of a valve that has a shell: not recorded
            if key.endswith(_REDUCED_STATIC_SUFFIXES):
                continue  # constant topology lives in beat-static.npz
            step[key] = np.asarray(value)
        if self.registrar is not None:
            self._add_shell(step, arrays["position"], shell)
        elif world_step is not None:
            step.update(world_step)
        if extra:
            step.update({key: np.asarray(value) for key, value in extra.items()})
        if self.fold_voltage:
            if voltage is None or abs(voltage["time_s"] - time_s) > 1e-9:
                raise ValueError("Folded voltage frame missing at an exported step")
            began = time.perf_counter()
            step["voltage_mv"] = (
                self._to_cells(voltage["tissue"])
                if self.cells is not None
                else np.asarray(voltage["tissue"])
            )
            self.timers["append_voltage_s"] += time.perf_counter() - began
            if voltage.get("purkinje") is not None:
                step["voltage_purkinje_mv"] = np.asarray(voltage["purkinje"])
        self._buffer.append(
            {k: v.copy() if isinstance(v, np.ndarray) else v for k, v in step.items()}
        )
        if world_step is not None:
            self._last_world_epoch = shell.accepted_epoch
        self.timers["append_s"] += time.perf_counter() - started
        if not initial:
            self._accepted += 1
            if self._accepted >= self.chunk_steps:
                self.flush(manifest=False)

    def _to_cells(self, tissue):
        """EP-node voltage to one value per mechanics cell with the reader interpolation."""
        values = np.asarray(tissue, dtype=np.float32)
        return np.einsum("ij,ij->i", values[self.cells["points"]], self.cells["weights"])

    def _add_shell(self, step, position, snapshot):
        names = self.registrar.names
        valid = snapshot is not None
        if valid:
            world, root = self.registrar.register(np.asarray(position), snapshot["local"])
            row = snapshot["row"]
            for name in names:
                step[f"shell_{name}_position_m"] = world[name][0]
            if root is not None:
                step["shell_aortic_root_position_m"] = root
            moving = self.registrar.anchors_follow
            if len(self.registrar.anchors.get("mitral", ())) and "mitral" in world and not moving:
                step["shell_mitral_chord_anchor_m"] = world["mitral"][1]
            if "tricuspid" in world:
                step["shell_tricuspid_chord_anchor_m"] = world["tricuspid"][1]
            if "pulmonary" in world:
                step["shell_pulmonary_root_position_m"] = world["pulmonary"][1]
            for name in names:
                step[f"shell_{name}_area_m2"] = np.float64(
                    np.nan if row is None else row[_SERIES_COLUMNS[f"area_{name}"]]
                )
                step[f"shell_{name}_pressure_pa"] = np.float64(
                    np.nan if row is None else row[_SERIES_COLUMNS[f"pressure_{name}"]]
                )
        step["shell_valid"] = np.bool_(valid)

    def _filled(self, buffer=None):
        """Stack the buffer into per-step arrays; invalid shell steps become NaN."""
        buffer = self._buffer if buffer is None else buffer
        keys = {}
        for step in buffer:
            for key, value in step.items():
                if key.startswith("_"):
                    continue
                if key not in keys or (np.asarray(value).size > keys[key].size):
                    keys[key] = np.asarray(value)
        out = {}
        for key, template in keys.items():
            rows = []
            for step in buffer:
                if key in step:
                    rows.append(np.asarray(step[key]))
                elif key.startswith("shell_") and template.dtype.kind == "f":
                    rows.append(np.full(template.shape, np.nan, template.dtype))
                else:
                    raise ValueError(f"Beat record step lacks {key!r}")
            out[key] = np.stack(rows)
        return out

    def flush(self, *, manifest=True):
        """Publish the buffered (possibly partial) chunk; with ``manifest`` also drain."""
        if self._buffer and self.zarr:
            self._submit_zarr()
        if self._buffer:
            started = time.perf_counter()
            arrays = self._filled()
            self.timers["stack_s"] += time.perf_counter() - started
            index = len(self.manifest["chunks"]) + len(self._pending)
            first = sum(c["n_steps"] for c in self.manifest["chunks"]) + sum(
                getattr(f, "n_steps", 0) for f in self._pending
            )
            n = len(self._buffer)
            t_first, t_last = float(arrays["time_s"][0]), float(arrays["time_s"][-1])
            for name, value in arrays.items():
                self._dictionary.setdefault(
                    name,
                    {
                        "dtype": str(value.dtype),
                        "shape": list(value.shape[1:]),
                        "units": _units(name),
                    },
                )
            self.manifest["arrays"] = self._dictionary
            name = CHUNK_PATTERN.format(index)
            path = self.output / name

            def write():
                begun = time.perf_counter()
                sha, size = _savez_atomic(path, arrays)
                self.timers["write_thread_s"] += time.perf_counter() - begun
                return {
                    "file": name,
                    "index": index,
                    "first_step": first,
                    "n_steps": n,
                    "t_first": t_first,
                    "t_last": t_last,
                    "sha256": sha,
                    "bytes": size,
                }

            started = time.perf_counter()
            while len(self._pending) >= 2:
                self._finish_one()
            self.timers["stall_s"] += time.perf_counter() - started
            future = self._executor.submit(write)
            future.n_steps = n
            self._pending.append(future)
            self._buffer = []
            self._accepted = 0
        self._collect()
        self._raise()
        if manifest:
            self.drain()

    def _submit_zarr(self):
        """Hand the buffered steps to the writer thread: stack, quantize, compress, publish.

        Everything but the hand-over runs off the solver thread; the arrays of one chunk are
        encoded in parallel on ``self._pool``.
        """
        from cardioforger.core import record_zarr

        buffer, self._buffer, self._accepted = self._buffer, [], 0
        index = len(self.manifest["chunks"]) + len(self._pending)
        first = sum(c["n_steps"] for c in self.manifest["chunks"]) + sum(
            getattr(f, "n_steps", 0) for f in self._pending
        )
        n = len(buffer)
        name = f"{ZARR_STORE}/{ZARR_CHUNK_PATTERN.format(index)}"
        path = self.output / name
        t_first, t_last = float(buffer[0]["time_s"]), float(buffer[-1]["time_s"])

        def write():
            begun = time.perf_counter()
            arrays = self._filled(buffer)
            self.timers["stack_s"] += time.perf_counter() - begun
            if self.cells is not None and "voltage_mv" in arrays:
                self._track_activation(arrays["voltage_mv"], arrays["time_s"])
            meta, seconds = record_zarr.write_chunk(
                path, arrays, pool=self._pool, level=self.zstd_level, rows=record_zarr.ROW_CHUNK
            )
            self.timers["encode_s"] += seconds["encode_s"]
            self.timers["encode_cpu_s"] += seconds["cpu_s"]
            self.timers["encode_max_chunk_s"] = max(
                self.timers["encode_max_chunk_s"], seconds["encode_s"]
            )
            self.timers["write_thread_s"] += time.perf_counter() - begun
            return {
                "file": name,
                "index": index,
                "first_step": first,
                "n_steps": n,
                "t_first": t_first,
                "t_last": t_last,
                "sha256": meta["sha256"],
                "bytes": meta["bytes"],
                "arrays": meta["arrays"],
            }

        started = time.perf_counter()
        while len(self._pending) >= 2:
            self._finish_one()
        self.timers["stall_s"] += time.perf_counter() - started
        future = self._executor.submit(write)
        future.n_steps = n
        self._pending.append(future)

    def _track_activation(self, voltage, times):
        """First upward crossing time per cell (the reader rule), carried across chunks."""
        threshold = np.float32(ACTIVATION_THRESHOLD_MV)
        if self._activation is None:
            first = np.full(voltage.shape[1], np.nan, np.float32)
            previous = None
        else:
            first, previous = self._activation
        above = voltage >= threshold
        for row in range(len(voltage)):
            if previous is not None:
                crossing = above[row] & (previous < threshold) & np.isnan(first)
                first[crossing] = times[row]
            previous = voltage[row]
        self._activation = (first, previous.copy())
        state = self.output / ACTIVATION_STATE
        temporary = state.with_name(state.name + ".partial")
        with temporary.open("wb") as stream:
            np.savez(stream, first=first, previous=self._activation[1])
        temporary.replace(state)

    def _write_activation(self):
        import zarr

        from cardioforger.core import record_zarr

        first = self._activation[0]
        group = zarr.open_group(self.output / ZARR_STORE, mode="r+", zarr_format=3)
        attrs = {
            "threshold_mv": ACTIVATION_THRESHOLD_MV,
            "units": "s",
            "rule": "first upward crossing of the cell voltage at the export cadence; NaN if none",
        }
        # A resumed record closes again: the earlier close already wrote this array.
        existing = self.output / ZARR_STORE / ACTIVATION_ARRAY
        if existing.exists():
            shutil.rmtree(existing)
        record_zarr._store_array(group, ACTIVATION_ARRAY, first, 3, attrs)
        sha, size = record_zarr._tree_digest(self.output / ZARR_STORE / ACTIVATION_ARRAY)
        self.manifest["activation"] = {
            "file": f"{ZARR_STORE}/{ACTIVATION_ARRAY}",
            "sha256": sha,
            "bytes": size,
            "cells": len(first),
            "activated_cells": int(np.isfinite(first).sum()),
            **attrs,
        }

    def drain(self):
        while self._pending:
            self._finish_one()
        self._raise()
        self.manifest["chunks"].sort(key=lambda c: c["index"])
        self.manifest["skipped_duplicate_times"] = (
            self.manifest.get("skipped_duplicate_times", 0) + self.skipped_duplicate_times
        )
        self.skipped_duplicate_times = 0
        self.manifest["status"] = "open"
        self.manifest["steps"] = sum(c["n_steps"] for c in self.manifest["chunks"])
        self._write_manifest()

    def checkpoint(self):
        """Checkpoint/error boundary: publish everything accepted so far."""
        self.flush(manifest=True)

    def close(self, status="complete"):
        if self._closed:
            return
        try:
            self.checkpoint()
            if self.zarr and self._activation is not None:
                self._write_activation()
            started = time.perf_counter()
            for name in self.manifest["checkpoints"]["files"]:  # final files, hashed once
                path = self.output / name
                if path.exists():
                    self.manifest["checkpoints"][name] = {"sha256": file_sha256(path)}
            self.timers["hash_s"] += time.perf_counter() - started
            self.manifest["timing_s"] = dict(self.timers)
            self.manifest["status"] = status
            self._write_manifest()
        finally:
            self._closed = True
            self._executor.shutdown(wait=True)
            if self._pool is not None:
                self._pool.shutdown(wait=True)

    def abort(self, error=None):
        """Error exit: keep accepted work, never mask the original error."""
        try:
            self.close(status="error-exit")
        except Exception as write_error:
            if error is not None:
                error.add_note(f"Accepted beat record write also failed: {write_error!r}")

    def __enter__(self):
        return self

    def __exit__(self, kind, error, traceback):
        if error is None:
            self.close()
        else:
            self.abort(error)
        return False


# --------------------------------------------------------------------------------------
# Static arrays and CLI helper


def _static_mesh(case_directory):
    """Self-describing mesh arrays from the prepared case (node order unchanged)."""
    from cardioforger.imaging import parts

    with np.load(Path(case_directory) / "case.npz", allow_pickle=False) as case:
        labels = case["parameters"][:, 10].astype(np.int64)
        arrays = {
            "mesh_triangles": case["triangles"].copy(),
            "mesh_surface_ids": case["surface_ids"].copy(),
            "mesh_cell_labels": labels,
            "mesh_cells": case["cells"].copy(),
            "mesh_node_count": np.int64(len(case["nodes"])),
        }
    ids = np.unique(labels)
    arrays["label_ids"] = ids
    descriptions = {
        "cell_labels": {
            int(i): parts.LABEL_DESCRIPTIONS.get(int(i), "unlabelled by parts.py") for i in ids
        },
        "chamber_surfaces": dict(parts.CHAMBER_SURFACES),
        "distal_outlet_surface": parts.DISTAL_OUTLET_SURFACE,
        "lumen_proxy_labels": list(parts.LUMEN_PROXY_LABELS),
        "myocardium_labels": list(parts.MYOCARDIUM_LABELS),
    }
    return arrays, descriptions


def _static_shells(override, reduced_example):
    from cardioforger.valves.shell_identity import shell_geometry_arrays

    arrays = {}
    for name, entry in override.valves.items():
        geometry = shell_geometry_arrays(
            entry["mesh"], entry["shell"].vertex_thickness.detach().cpu().numpy()
        )
        for key, value in geometry.items():
            arrays[f"shell_{name}_{key}"] = np.asarray(value)
    rounded = getattr(override, "rounded_static", None)
    if rounded is not None:
        for key, value in rounded.items():
            if key != "root_vertices_m":  # local frame; the world root is a per-step array
                arrays[f"shell_aortic_{key}"] = np.asarray(value)
    right = getattr(override, "right_static", None)
    if right is not None:
        for key, value in right["pulmonary"].items():
            if key != "root_vertices_m":
                arrays[f"shell_pulmonary_{key}"] = np.asarray(value)
        for name in RIGHT_SHELL_VALVES:
            arrays[f"shell_{name}_disk_area_m2"] = np.float64(right[f"{name}_disk_area_m2"])
    for key, value in reduced_example.items():
        has_shell = any(key.startswith(f"valve_{n}_") for n in override.valves)
        if key.startswith("valve_") and key.endswith(_REDUCED_STATIC_SUFFIXES) and not has_shell:
            arrays[f"reduced_{key}"] = np.asarray(value)
    return arrays


def open_writer_for_run(
    args, heart, state, example_arrays, *, mechanical_dt_s, voltage_every_ms=None, ecg_output=None
):
    """Build the writer of a ``simulate`` run (unified layout)."""
    override = getattr(getattr(heart, "coarse_flow", None), "area_override", None)
    world_shells = None
    if callable(getattr(override, "world_record_static", None)):
        from cardioforger.core.world_shell_record import validate_static

        world_shells = override.world_record_static()
        validate_static(world_shells)
        if not callable(getattr(override, "export_snapshot", None)):
            raise ValueError("WORLD shell producer promises static data but has no snapshot export")
    shells = override is not None and hasattr(override, "export_snapshot")
    right = shells and getattr(override, "right_static", None) is not None
    registrar = None
    static = {}
    if world_shells is not None:
        pass  # Typed writer serializes WORLD rest/native-wall data; no registrar is constructed.
    elif shells:
        registrar = ShellRegistrar.from_override(override, Path(args.passive_valves))
        static.update(_static_shells(override, example_arrays))
    else:
        static.update(_static_shells_none(example_arrays))
    mesh, label_table = _static_mesh(Path(args.case))
    static.update(mesh)
    registration = getattr(args, "shell_aortic_root_registration", "annular")
    binding = None
    if registration == "wall" and world_shells is None:
        if registrar is None:
            raise ValueError("--shell-aortic-root-registration wall needs the rounded shells")
        roots = override.rounded_static
        surfaces = np.asarray(mesh["mesh_surface_ids"])
        override.aortic_root_registration = registration
        binding = registrar.bind_root_to_wall(
            np.asarray(roots["root_triangles"]),
            np.asarray(roots["root_inlet_vertex_ids"]),
            np.asarray(roots["root_outlet_vertex_ids"]),
            np.asarray(mesh["mesh_triangles"])[surfaces == 175],
            device=getattr(override, "device", "cpu"),
        )
    static["coordinate_system"] = np.str_(COORDINATE_SYSTEM)
    export_s = args.export_every * mechanical_dt_s
    voltage = {"mode": "none"}
    if voltage_every_ms is not None:
        folded = math.isclose(voltage_every_ms * 1e-3, export_s, rel_tol=0, abs_tol=1e-12)
        voltage = {
            "mode": "folded" if folded else "separate",
            "every_ms": voltage_every_ms,
            **({} if folded else {"directory": "voltage-frames"}),
        }
    ecg = {"mode": "none"}
    if ecg_output is not None:
        ecg = {"mode": "separate", "directory": str(Path(ecg_output).name)}
    case_npz = Path(args.case) / "case.npz"
    world_provenance = None
    if world_shells is not None:
        case_identity = file_sha256(case_npz)
        if (
            case_identity != world_shells.case_identity
            or int(mesh["mesh_node_count"]) != world_shells.node_count
        ):
            raise ValueError("WORLD shell producer differs from the actual prepared heart case")
        world_provenance = {
            "argv": [str(x) for x in sys.argv],
            "run_id": getattr(heart, "run_id", None),
            "case_npz": str(case_npz),
            "case_npz_sha256": case_identity,
            "world_prepared_identity": world_shells.prepared_identity,
            "world_source_epoch_id": world_shells.source_epoch_id,
            "label_table": label_table,
            "segment_start_time_s": float(state.time_s),
            "resume": str(args.resume) if getattr(args, "resume", None) else None,
            "shell_registration": "none; solved WORLD bodies/anchors copied verbatim",
            "shell_aortic_root_registration": "authoritative native source wall; "
            "reference cage is scaffold-only",
            "reduced_valves": "all four reduced copies omitted; typed WORLD shell cohort",
        }
    provenance = (
        world_provenance
        if world_shells is not None
        else {
            "argv": [str(x) for x in sys.argv],
            "run_id": getattr(heart, "run_id", None),
            "case_npz": str(case_npz),
            "case_npz_sha256": file_sha256(case_npz),
            "passive_valves": str(args.passive_valves)
            if getattr(args, "passive_valves", None)
            else None,
            "label_table": label_table,
            "segment_start_time_s": float(state.time_s),
            "resume": str(args.resume) if getattr(args, "resume", None) else None,
            "shell_registration": (
                (
                    "valves.right_valve_binding for all four shells (ring-refit AV/MV): "
                    "MV/TV by the "
                    "regional affine map of their annulus plus the hinge-row fade, AV/PV contact "
                    "roots bound to rings 35/34 and cusps by mean-value coordinates "
                    "of the root cage"
                    if getattr(override, "ring_mitral", True)
                    else "valves.right_valve_binding for the ring-refit AV, TV and PV (TV by the "
                    "regional affine map of its annulus plus the hinge-row fade, "
                    "AV/PV contact roots "
                    "bound to rings 35/34, cusps by mean-value coordinates of the root cage); the "
                    "reference MV by valves.shell_frames.register_local_shell"
                )
                if shells and getattr(override, "left_ring_refit", False)
                else "valves.shell_frames.register_local_shell on the host float32 local pose and "
                "the saved float64 heart positions of the same step"
                + (
                    "; aortic shell and contact root: wall registration (valves.root_binding: root "
                    "bound to lumen surface 175, leaflets by mean-value coordinates "
                    "of the root cage "
                    "from their annular pose at the definition reference state)"
                    if binding is not None
                    else ""
                )
                if shells
                else None
            ),
            "shell_aortic_root_registration": registration if shells else None,
            "shell_aortic_root_binding": binding,
            "placement_correction": (override.placement if shells else None),
            "reduced_valves": (
                "valve_<name>_* of the reduced model omitted for every valve that has a shell"
                + (" (the reduced tricuspid is held, not solved)" if right else "")
                if shells
                else "all reduced valves recorded"
            ),
            "right_shell_registration": (
                "valves.right_valve_binding: tricuspid by the regional affine map of ring 36 and "
                "the annular myocardium plus the hinge/post fade; pulmonary contact root bound to "
                "ring 34, cusps by mean-value coordinates of the root cage"
                if right
                else None
            ),
            "right_valves_directory": override.right_valves_directory if right else None,
            "left_ring_refit": bool(shells and getattr(override, "left_ring_refit", False)),
        }
    )
    cadence = {
        "export_every_steps": args.export_every,
        "mechanical_dt_seconds": mechanical_dt_s,
        "export_interval_s": export_s,
    }
    record_detail = getattr(args, "record_detail", DEFAULT_RECORD_DETAIL)
    voltage_cells = None
    if record_detail == "economic" and world_shells is None and voltage["mode"] == "folded":
        mapping_file = Path(args.mapping) / "mapping.npz"
        with np.load(mapping_file) as mapping:
            voltage_cells = {
                "points": mapping["points"],
                "weights": mapping["weights"],
                "sha256": file_sha256(mapping_file),
            }
    writer = BeatRecordWriter(
        args.output,
        chunk_steps=getattr(args, "record_chunk_steps", DEFAULT_CHUNK_STEPS),
        voltage_cells=voltage_cells,
        zstd_level=getattr(args, "record_zstd_level", None),
        static_arrays=static,
        registrar=registrar,
        world_shells=world_shells,
        provenance=provenance,
        cadence=cadence,
        voltage=voltage,
        ecg=ecg,
        record_detail=record_detail,
    )
    return writer


def _static_shells_none(example):
    return {
        f"reduced_{key}": np.asarray(value)
        for key, value in example.items()
        if key.startswith("valve_") and key.endswith(_REDUCED_STATIC_SUFFIXES)
    }


class VoltageTap:
    """Latest voltage frame of the recorder, taken by the exporter of the same step."""

    def __init__(self):
        self.latest = None

    def __call__(self, frame):
        self.latest = {
            "time_s": float(frame["time_s"]),
            "tissue": frame["tissue"].numpy(),
            "purkinje": frame["purkinje"].numpy() if "purkinje" in frame else None,
        }

    def take(self, time_s):
        latest = self.latest
        return latest if latest is not None and abs(latest["time_s"] - time_s) <= 1e-9 else None


# --------------------------------------------------------------------------------------
# Reader


# --------------------------------------------------------------------------------------
# Sidecar readers shared with the standalone EP-trace tools


class VoltageFrameReader:
    """Random access to recorded EP voltage snapshots by time (``index.json`` + chunks).

    Used by the loader for voltage that is not folded into the chunks and, through
    :func:`open_voltage_frames`, by the standalone ``ecg-trace`` wave videos that have no
    mechanical record.
    """

    def __init__(self, directory):
        self.directory = Path(directory)
        self.index = json.loads((self.directory / "index.json").read_text())
        self.every_s = self.index["every_ms"] * 1e-3
        self.start_time_s = self.index["start_time_s"]
        self.count = sum(c["frames"] for c in self.index["chunks"])
        self.offsets = np.cumsum([0] + [c["frames"] for c in self.index["chunks"]])
        self._cached = (None, None)

    @property
    def end_time_s(self):
        return self.start_time_s + (self.count - 1) * self.every_s

    def frame_number(self, time_s):
        position = (time_s - self.start_time_s) / self.every_s
        number = round(position)
        if abs(position - number) > 1e-6 or not 0 <= number < self.count:
            raise ValueError(f"No recorded voltage frame at {time_s:.6f} s")
        return number

    def __getitem__(self, time_s):
        number = self.frame_number(time_s)
        chunk = int(np.searchsorted(self.offsets, number, side="right") - 1)
        if self._cached[0] != chunk:
            with np.load(self.directory / self.index["chunks"][chunk]["file"]) as data:
                self._cached = (chunk, {k: data[k] for k in data.files})
        data, row = self._cached[1], number - self.offsets[chunk]
        return {k: v[row] for k, v in data.items() if k != "time_s"}

    def files(self):
        return [self.directory / "index.json"] + [
            self.directory / c["file"] for c in self.index["chunks"]
        ]


def open_voltage_frames(run_dir):
    """Reader of the voltage recording of an ``ecg-trace`` or coupled run directory."""
    return VoltageFrameReader(Path(run_dir) / "voltage-frames")


def read_ecg_store(directory, start_s=None, end_s=None, *, verify=True):
    """Committed ECG samples of an ECG store directory (``manifest.json`` + chunks).

    Returns a dict with ``time_s``, ``leads_v`` (n, 12), ``independent_v``, the manifest,
    its sha256 and the files read. Chunk checksums are verified; samples are restricted to
    ``[start_s, end_s]`` (1e-10 s slack) when given; nothing is filtered or normalized.
    """
    directory = Path(directory)
    raw = (directory / "manifest.json").read_bytes()
    manifest = json.loads(raw)
    times, leads, independent, files = [], [], [], [directory / "manifest.json"]
    for chunk in manifest["chunks"]:
        path = directory / chunk["path"]
        if verify and file_sha256(path) != chunk["sha256"]:
            raise ValueError("Recorded ECG chunk checksum differs")
        with np.load(path, allow_pickle=False) as data:
            t, v = data["time_s"], data["leads_v"]
            if t.ndim != 1 or v.ndim != 2 or len(v) != len(t):
                raise ValueError("Invalid recorded ECG sample dimensions")
            times.append(t.copy())
            leads.append(v.copy())
            if "independent_v" in data.files:
                independent.append(data["independent_v"].copy())
        files.append(path)
    if not times:
        raise ValueError("No recorded ECG chunks")
    times, leads = np.concatenate(times), np.concatenate(leads)
    independent = np.concatenate(independent) if independent else None
    keep = np.ones(len(times), bool)
    if start_s is not None:
        keep &= times >= start_s - 1e-10
    if end_s is not None:
        keep &= times <= end_s + 1e-10
    return {
        "time_s": times[keep],
        "leads_v": leads[keep],
        "independent_v": None if independent is None else independent[keep],
        "manifest": manifest,
        "manifest_sha256": hashlib.sha256(raw).hexdigest(),
        "files": files,
    }


def run_ecg(run_dir, start_s=None, end_s=None, *, verify=True):
    """Committed ECG of a run directory (see :func:`read_ecg_store`), or ``None`` if absent."""
    run = Path(run_dir)
    directory = run / "ecg"
    if (run / MANIFEST).is_file():
        entry = json.loads((run / MANIFEST).read_text()).get("ecg") or {}
        directory = run / entry.get("directory", "ecg")
    if not (directory / "manifest.json").is_file():
        return None
    return read_ecg_store(directory, start_s, end_s, verify=verify)


def frame_digest(frame):
    """sha256 of the content of a :class:`BeatFrame` (names, dtypes, shapes and bytes).

    Layout independent: the same accepted step has the same digest in either layout, so it
    replaces the per-file hashes of the old one-file-per-step format.
    """
    digest = hashlib.sha256()
    items = [(f.name, getattr(frame, f.name)) for f in fields(frame) if f.name != "reduced_valves"]
    items += sorted((f"reduced/{k}", v) for k, v in frame.reduced_valves.items())
    for name, value in items:
        if value is None:
            continue
        array = np.ascontiguousarray(value)
        digest.update(f"{name}|{array.dtype}|{array.shape}|".encode())
        digest.update(array.tobytes())
    return digest.hexdigest()


def rigid_basis(local, world):
    """Rigid ``world = local @ basis + offset`` through corresponding points (Kabsch).

    Shell supports are fixed in the shell's own frame, so fitting the recorded world
    positions of the fixed vertices to their ``reference_vertices_m`` recovers the placement
    of a shell at any step without re-registering it.
    """
    mean_local, mean_world = local.mean(0), world.mean(0)
    u, _, vh = np.linalg.svd((local - mean_local).T @ (world - mean_world))
    basis = u @ np.diag([1, 1, np.linalg.det(u @ vh)]) @ vh
    return basis, mean_world - mean_local @ basis


def frame_key(time_s):
    """Stable name of the accepted step at ``time_s`` (microsecond clock) in provenance maps."""
    return f"beat-us-{round(float(time_s) * 1e6):09d}"


def step_names(time_s):
    """Names under which older producers recorded the stored step at ``time_s`` (ms/µs clocks)."""
    ms, us = round(float(time_s) * 1000), round(float(time_s) * 1e6)
    return (f"trajectory/frame-{ms:06d}.npz", f"frame-{ms:06d}.npz", f"frame-us-{us:09d}.npz")


def producer_step_digest(recorded, record, time_s):
    """Digest a producer recorded for the stored step at ``time_s`` (``source_digests`` map).

    ``recorded`` maps stored-file names to sha256 (``source_digests``; older producers also
    used ``trajectory/``-prefixed or microsecond-clock names). With a ``record`` the entry
    must be the step's own stored file and match its checksum. Raises ``KeyError`` when the
    producer recorded nothing for the step and ``ValueError`` when the checksum differs.
    """
    names = list(step_names(time_s))
    expected = None
    if record is not None:
        name, expected = record.step_file(record.step_index(time_s))
        names.insert(0, name)
    for name in names:
        if name in recorded:
            if expected is not None and recorded[name] != expected:
                raise ValueError(f"Stored step {name} differs from what the producer recorded")
            return recorded[name]
    raise KeyError(f"Producer did not record the stored step at {time_s} s")


def display_arrays(frame, static, *, shells=True):
    """Display-source dictionary of one frame: ``position``, pressures, potentials, ``valve_*``.

    Shell valves appear as ``valve_<name>_position_m`` (vertices followed by the chord
    anchors when recorded), ``_triangles``, ``_chord_edges`` and ``_triangle_thickness_m``;
    reduced valves still recorded (tricuspid) come from the frame and static topology.
    Anything absent from the record is absent here, never filled.
    """
    out = {"time_s": np.array(frame.time_s), "position": frame.position}
    for name in (
        "pressure_mmhg_lv_ra_rv_la",
        "circulation",
        "fluid_LV_potential_coefficients",
        "fluid_LA_potential_coefficients",
        "velocity",
        "tension_pa",
    ):
        value = getattr(frame, name)
        if value is not None:
            out[name] = value
    out.update(static.reduced_valves)
    out.update(frame.reduced_valves)
    if shells:
        for name, shell in static.shells.items():
            vertices = getattr(frame, f"shell_{name}_position_m")
            if vertices is None:
                continue
            anchors = getattr(frame, f"shell_{name}_chord_anchor_m", None)
            anchors = np.zeros((0, 3)) if anchors is None else anchors
            prefix = f"valve_{name}"
            out[f"{prefix}_position_m"] = np.concatenate((vertices, anchors))
            out[f"{prefix}_triangles"] = shell.triangles
            if static.world_shell_protocol and len(anchors):
                # Actual WORLD anchors retain the prepared chord's target IDs;
                # several physical chords may share one anchor.
                out[f"{prefix}_chord_edges"] = np.column_stack(
                    (shell.chords[:, 0], len(vertices) + shell.chords[:, 1])
                )
            elif len(anchors) and len(shell.chords) == len(anchors):
                out[f"{prefix}_chord_edges"] = np.column_stack(
                    (shell.chords[:, 0], len(vertices) + np.arange(len(anchors)))
                )
            else:
                out[f"{prefix}_chord_edges"] = np.empty((0, 2), dtype=np.int64)
            out[f"{prefix}_triangle_thickness_m"] = shell.triangle_thickness_m
    return out


def npz_member_memmap(path, name):
    """Read-only memmap of one stored (uncompressed) array of an ``.npz``, or ``None``.

    ``np.savez`` stores members uncompressed, so a row window of a chunk array can be read
    without loading the whole member (a 100-step ``position`` is 100 MB). Compressed members,
    object arrays and empty arrays return ``None`` and the caller falls back to ``np.load``.
    """
    try:
        with zipfile.ZipFile(path) as archive:
            info = archive.getinfo(name + ".npy")
        if info.compress_type != zipfile.ZIP_STORED:
            return None
        with open(path, "rb") as stream:
            stream.seek(info.header_offset)
            header = stream.read(30)
            if header[:4] != b"PK\x03\x04":
                return None
            name_length, extra_length = struct.unpack("<HH", header[26:30])
            stream.seek(info.header_offset + 30 + name_length + extra_length)
            version = np.lib.format.read_magic(stream)
            if version == (1, 0):
                shape, fortran, dtype = np.lib.format.read_array_header_1_0(stream)
            elif version == (2, 0):
                shape, fortran, dtype = np.lib.format.read_array_header_2_0(stream)
            else:
                return None
            offset = stream.tell()
        if dtype.hasobject or not shape or 0 in shape:
            return None
        return np.memmap(
            path, dtype=dtype, mode="r", offset=offset, shape=shape, order="F" if fortran else "C"
        )
    except (KeyError, OSError, ValueError, zipfile.BadZipFile):
        return None


def _open_chunk(path):
    """A chunk of either layout: an ``NpzFile`` (layout 1/2) or a Zarr group (layout 3)."""
    if Path(path).is_dir():
        from cardioforger.core.record_zarr import ZarrChunk

        return ZarrChunk(path)
    return np.load(path, allow_pickle=False)


class _ChunkCache:
    """Lazily loaded arrays of one chunk (one chunk held at a time)."""

    def __init__(self):
        self.key = None
        self.archive = None
        self.arrays = {}
        self._world_archives = None

    def enable_world(self):
        # Open archives are immutable snapshots. No disk-mutation detection is
        # promised: invalidate/reload (or a new reader) starts a new certificate.
        self._world_archives = OrderedDict()

    def world_entry(self, path):
        entries = self._world_archives
        if path not in entries:
            entries[path] = {
                "archive": _open_chunk(path),
                "generation": object(),
                "validated": {},
            }
            if len(entries) > 8:
                _, old = entries.popitem(last=False)
                old["archive"].close()
        entries.move_to_end(path)
        entry = entries[path]
        if self.key != path:
            # Handles/certificates may survive, decoded body arrays do not.
            self.key, self.archive, self.arrays = path, entry["archive"], {}
        return entry

    def invalidate(self, path=None):
        """Drop WORLD archive snapshots and certificates before explicit reload."""
        if self._world_archives is None:
            return
        for key in list(self._world_archives):
            if path is None or key == path:
                self._world_archives.pop(key)["archive"].close()
        if path is None or self.key == path:
            self.key, self.archive, self.arrays = None, None, {}

    def get(self, path, name):
        if self._world_archives is not None:
            self.world_entry(path)
        elif self.key != path:
            if self.archive is not None:
                self.archive.close()
            self.archive = _open_chunk(path)
            self.key, self.arrays = path, {}
        if name not in self.arrays:
            mapped = (
                None
                if self._world_archives is not None or Path(path).is_dir()
                else npz_member_memmap(path, name)
            )
            self.arrays[name] = self.archive[name] if mapped is None else mapped
            if self._world_archives is not None:
                self.arrays[name].flags.writeable = False
        return self.arrays[name]

    def files(self, path):
        """Names for membership tests; a Zarr chunk reads only the metadata asked about."""
        self.get(path, "time_s")
        if Path(path).is_dir() and self._world_archives is None:
            return self.archive
        return set(self.archive.files)


class _SidecarStores:
    """Voltage/ECG stores kept outside the chunks; lookup by clock, ``None`` if absent."""

    def __init__(self, run, voltage, ecg):
        self.run = Path(run)
        self._voltage = None
        self._ecg = None
        directory = (voltage or {}).get("directory")
        if directory and (self.run / directory / "index.json").is_file():
            self._voltage = VoltageFrameReader(self.run / directory)
        self._ecg_dir = (ecg or {}).get("directory", "ecg")
        manifest = self.run / self._ecg_dir / "manifest.json"
        self._ecg_rows = {}
        if manifest.is_file():
            for chunk in json.loads(manifest.read_text())["chunks"]:
                path = self.run / self._ecg_dir / chunk["path"]
                self._ecg_rows[(chunk["first_tick"], chunk["last_tick"])] = path
        self._ecg_cache = (None, None)

    def voltage(self, time_s):
        if self._voltage is None:
            return {}
        try:
            frame = self._voltage[time_s]
        except ValueError:
            return {}
        out = {"voltage_mv": frame["tissue"]}
        if "purkinje" in frame:
            out["voltage_purkinje_mv"] = frame["purkinje"]
        return out

    def ecg(self, time_s):
        tick = round(time_s * 1e10)
        for (first, last), path in self._ecg_rows.items():
            if first <= tick <= last:
                if self._ecg_cache[0] != path:
                    with np.load(path) as data:
                        self._ecg_cache = (path, {k: data[k] for k in data.files})
                data = self._ecg_cache[1]
                rows = np.flatnonzero(np.round(data["time_s"] * 1e10).astype(np.int64) == tick)
                if len(rows):
                    return {
                        "ecg_independent_v": data["independent_v"][rows[0]],
                        "ecg_leads_v": data["leads_v"][rows[0]],
                    }
        return {}


class BeatRecord:
    """The public read API for unified saved beat state."""

    layout = None

    @staticmethod
    def open(run_dir, *, native_dtypes=False):
        """Open a saved beat (a run directory with ``beat-manifest.json``)."""
        run = Path(run_dir)
        if not (run / MANIFEST).is_file():
            raise FileNotFoundError(f"No {MANIFEST} in {run}")
        return _UnifiedRecord(run, native_dtypes=native_dtypes)

    # common API implemented by the two backends -------------------------------------
    def __len__(self):
        return len(self.times)

    layout_version = 1
    record_detail = "detailed"
    voltage_domain = "ep_nodes"
    activation_time_s = None
    position_quantisation_allowance_m = 0.0  # layouts 1 and 2 store the positions exactly

    @property
    def cadence_s(self):
        """Seconds between consecutive exported steps (manifest value, else the median step)."""
        times = self.times
        return float(np.median(np.diff(times))) if len(times) > 1 else None

    @property
    def stored_dtypes(self):
        """``{array name: stored dtype string}`` as the record declares it (older: float64)."""
        return {}

    def solver_shell_frames(self, valve):
        """Solver-frame (annulus-local) shell poses of ``valve`` from the record's sidecar.

        ``{"times", "local", "triangles", "leaflet", "fixed", "reference_vertices_m"}`` or
        ``None`` when the run has no shell archive. Diagnostics only; consumers use the world
        shells of :meth:`frame`.
        """
        return None

    def step_index(self, time_s, *, tolerance_s=1e-9):
        index = int(np.argmin(abs(self.times - time_s)))
        if abs(self.times[index] - time_s) > tolerance_s:
            raise ValueError(f"No saved beat step at {time_s:.9f} s")
        return index

    def at_time(self, time_s, *, tolerance_s=1e-6):
        return self.frame(self.step_index(time_s, tolerance_s=tolerance_s))

    def step_file(self, index):
        """``(name relative to the run, sha256)`` of the stored file holding step ``index``:
        the per-step file (older) or the chunk (unified), as ``source_digests`` records."""
        raise NotImplementedError

    def step_source(self, index):
        """``(origin, sha256 or None)`` naming the stored step: the frame file and its hash for
        an older run; for a unified record a ``<run>#<index>`` label and ``None`` (the caller
        hashes clock and positions)."""
        return f"{getattr(self, 'run', '')}#{index % len(self)}", None

    def iter_frames(self, start=0, stop=None):
        stop = len(self) if stop is None else min(stop, len(self))
        for index in range(max(start, 0), stop):
            yield self.frame(index)

    def positions(self, index):
        """Node positions (float64, metres) of step ``index``: the ``position`` array alone, as
        ``frame(index).position`` serves it, without decoding the step's other arrays (about nine
        times faster for a unified record)."""
        return np.asarray(self._arrays(index, ("position",))["position"], np.float64)

    def iter_arrays(self, names, start=0, stop=None):
        """Stream only the named arrays per step: dicts with ``index``, ``time_s`` and ``names``.

        For readers that need a few fields of every step (replay wall motion, shell
        histories) without assembling whole frames. ``names`` are BeatFrame array names
        (heart state, scalar arrays, ``shell_*``); values absent at a step are ``None``.
        Voltage and ECG are not served here (use ``frame``).
        """
        names = tuple(names)
        bad = [n for n in names if n not in FRAME_FIELDS or n.startswith(("voltage", "ecg"))]
        if bad:
            raise KeyError(f"iter_arrays cannot serve {bad}")
        stop = len(self) if stop is None else min(stop, len(self))
        for index in range(max(start, 0), stop):
            yield self._arrays(index, names)

    def series(self, name):
        """Stack ``name`` (a BeatFrame field or stored array) over all steps."""
        if name == "time_s":
            return self.times.copy()
        return self._series(name)

    def ecg(self, start_s=None, end_s=None, *, verify=True):
        """Committed ECG samples of the run (see :func:`read_ecg_store`); ``None`` if absent."""
        return run_ecg(self.run, start_s, end_s, verify=verify)

    @property
    def ecg_manifest(self):
        """The ECG store manifest (source identity, chunks) without reading samples."""
        path = self.run / self._sidecars._ecg_dir / "manifest.json"
        return json.loads(path.read_text()) if path.is_file() else None

    @property
    def voltage_index(self):
        """Recording description of the voltage store (``index.json`` content), or ``None``.

        When voltage is folded into the chunks (cadence equal to the export cadence) this is
        the manifest ``voltage`` entry.
        """
        if self._sidecars._voltage is not None:
            return self._sidecars._voltage.index
        entry = (self.provenance or {}).get("voltage") if self.layout == "unified" else None
        if entry and entry.get("mode") == "folded":
            # Folded voltage is the carried EP state at accepted export endpoints by construction.
            return {
                **entry,
                "units": "millivolt, float16",
                "start_time_s": float(self.times[0]),
                "nodes": None,
                "coupled_sampling": {
                    "policy": "initial-loaded-state-and-accepted-coupled-endpoints-v1",
                    "run_id": self.provenance.get("provenance", {}).get("run_id"),
                },
            }
        return None

    def files(self):
        """Every file the record is made of, by role, for provenance hashing.

        Keys: ``heart`` (chunks or per-step files), ``static``, ``shell`` (older shell
        archive only), ``voltage``, ``ecg``. Callers hash these; they never name them.
        """
        out = {"heart": self._heart_files(), "static": [], "shell": [], "voltage": [], "ecg": []}
        out.update(self._extra_files())
        if self._sidecars._voltage is not None:
            out["voltage"] = self._sidecars._voltage.files()
        manifest = self.ecg_manifest
        if manifest is not None:
            directory = self.run / self._sidecars._ecg_dir
            out["ecg"] = [directory / "manifest.json"] + [
                directory / c["path"] for c in manifest["chunks"]
            ]
        return out

    def _extra_files(self):
        return {}

    def world_shell_snapshot(self, index):
        """Typed WORLD state, or ``None`` for older protocols.

        The typed state exposes measured/used areas and current/applied pressures
        with their actual clocks. Compatibility ``shell_*_pressure_pa`` fields
        denote applied pressure, which is unknown (NaN) at an initial export.
        """
        return None


class _UnifiedRecord(BeatRecord):
    layout = "unified"

    def __init__(self, run, native_dtypes=False, manifest=None):
        # ``manifest``: a manifest document to serve instead of the file (the followed view
        # of a record that is still being written, flow/replay_follow.py).
        self.run = Path(run)
        self.provenance = (
            json.loads((self.run / MANIFEST).read_text()) if manifest is None else manifest
        )
        manifest = self.provenance
        if manifest.get("schema") != SCHEMA:
            raise ValueError("Unsupported beat record schema")
        self.layout_version = int(manifest.get("layout_version", 1))
        if self.layout_version > LAYOUT_VERSION:
            raise ValueError(f"Beat record layout {self.layout_version} is newer than this loader")
        self.record_detail = manifest.get("record_detail", "detailed")
        self.native_dtypes = bool(native_dtypes)
        self.chunks = manifest["chunks"]
        for chunk in self.chunks:
            if not (self.run / chunk["file"]).exists():
                raise FileNotFoundError(f"Beat chunk missing: {chunk['file']}")
        self._offsets = np.cumsum([0] + [c["n_steps"] for c in self.chunks])
        self._cache = _ChunkCache()
        self._times = None
        self._static = None
        self._activation = None
        self._sidecars = _SidecarStores(self.run, manifest.get("voltage"), manifest.get("ecg"))
        self._world_bundle = None
        with np.load(self.run / STATIC, allow_pickle=False) as saved:
            if ("world_shell_protocol_json" in saved.files) != (
                manifest.get("world_shell_protocol") is not None
            ):
                raise ValueError("WORLD static protocol marker and manifest disagree")
        if manifest.get("world_shell_protocol") is not None:
            from cardioforger.core.world_shell_record import (
                from_static_arrays,
                validate_native_source_faces,
            )

            with np.load(self.run / STATIC, allow_pickle=False) as saved:
                self._world_bundle, metadata = from_static_arrays(
                    {k: saved[k] for k in saved.files}
                )
                if "mesh_triangles" not in saved.files:
                    raise ValueError("WORLD record lacks authenticated native-wall source faces")
                validate_native_source_faces(self._world_bundle, saved["mesh_triangles"])
            if metadata != manifest["world_shell_protocol"]:
                raise ValueError("WORLD static/manifest source identities disagree")
            case_identity = manifest.get("provenance", {}).get("case_npz_sha256")
            if case_identity is not None and case_identity != self._world_bundle.case_identity:
                raise ValueError("WORLD source case identity differs from the heart manifest")
            self._cache.enable_world()

    @property
    def cadence_s(self):
        value = (self.provenance.get("cadence") or {}).get("export_interval_s")
        if isinstance(value, (int, float)) and math.isfinite(value) and value > 0:
            return float(value)
        return super().cadence_s

    @property
    def stored_dtypes(self):
        return {k: v.get("dtype") for k, v in (self.provenance.get("arrays") or {}).items()}

    def solver_shell_frames(self, valve):
        path = self.run / "shell-valves" / "shell-valves.npz"
        if not path.is_file():
            return None
        with np.load(path) as data:
            if f"{valve}_frames" not in data.files:
                return None
            series = data["series"]
            frames = data[f"{valve}_frames"]
            if len(series) != len(frames) and series.shape[1] > 1:
                # frames are cut on the export grid; the last series column flags them
                series = series[series[:, -1] == 1.0]
            return {
                "times": np.round(series[:, 0], 6),
                "local": frames.astype(float),
                "triangles": data[f"{valve}_triangles"],
                "leaflet": data[f"{valve}_leaflet"],
                "fixed": data[f"{valve}_fixed"].astype(bool),
                "reference_vertices_m": data[f"{valve}_reference_vertices_m"],
            }

    def _serve(self, value, name=None):
        """Stored float32 heart state is widened (consumers see one dtype per quantity); other
        arrays (shell positions, voltage) are served as stored."""
        if (
            not self.native_dtypes
            and name in HEART_ARRAYS
            and getattr(value, "dtype", None) == np.float32
        ):
            return value.astype(np.float64)
        return value

    def step_file(self, index):
        chunk = self.chunks[int(np.searchsorted(self._offsets, index % len(self), "right")) - 1]
        return chunk["file"], chunk["sha256"]

    def _heart_files(self):
        if self.layout_version >= 3:
            from cardioforger.core.record_zarr import chunk_files

            files = [f for c in self.chunks for f in chunk_files(self.run / c["file"])]
            return [*files, self.run / ZARR_STORE / "zarr.json"]
        return [self.run / c["file"] for c in self.chunks]

    def _extra_files(self):
        files = [self.run / MANIFEST, self.run / STATIC]
        if self.activation_time_s is not None:
            from cardioforger.core.record_zarr import chunk_files

            files += chunk_files(self.run / ZARR_STORE / ACTIVATION_ARRAY)
        return {"static": files}

    @property
    def position_quantisation_allowance_m(self):
        """Largest error of a stored node position (half the largest quantization step, metres);
        0 for layouts 1 and 2. A gap measured against the positions of a layout-3 record may
        exceed the true gap by this much."""
        steps = [
            max(c["arrays"]["position"]["scale"])
            for c in self.chunks
            if "scale" in c.get("arrays", {}).get("position", {})
        ]
        return max(steps) / 2 if steps else 0.0

    @property
    def voltage_domain(self):
        """``"mechanics_cells"``: ``voltage_mv`` is one value per mechanics cell (the EP field
        already interpolated with the prepared mapping, layout 3); ``"ep_nodes"``: the EP
        node field (earlier layouts, detailed); ``None``: no voltage in the chunks."""
        return (self.provenance.get("zarr") or {}).get("voltage_domain", "ep_nodes")

    @property
    def activation_time_s(self):
        """Stored first-upstroke time per mechanics cell (float32 s, NaN = none) or ``None``."""
        entry = self.provenance.get("activation")
        if not entry:
            return None
        if self._activation is None:
            from cardioforger.core.record_zarr import ZarrChunk

            self._activation = ZarrChunk(self.run / ZARR_STORE)[ACTIVATION_ARRAY]
        return self._activation

    @property
    def times(self):
        if self._times is None:
            parts = [_open_chunk(self.run / c["file"])["time_s"] for c in self.chunks]
            self._times = np.concatenate(parts) if parts else np.zeros(0)
            self._times.flags.writeable = False
        return self._times

    @property
    def static(self):
        if self._static is None:
            with np.load(self.run / STATIC, allow_pickle=False) as data:
                arrays = {k: data[k] for k in data.files}
            self._static = _static_from_arrays(arrays, self.provenance)
        return self._static

    def _locate(self, index):
        if not -len(self) <= index < len(self):
            raise IndexError(index)
        index %= len(self)
        chunk = int(np.searchsorted(self._offsets, index, side="right") - 1)
        return chunk, index - int(self._offsets[chunk])

    def frame(self, index):
        chunk, row = self._locate(index)
        self._validate_world_row(chunk, row)
        path = self.run / self.chunks[chunk]["file"]
        available = self._cache.files(path)
        get = lambda name: self._serve(np.array(self._cache.get(path, name)[row]), name)  # noqa: E731
        values = {"index": index % len(self), "time_s": float(self._cache.get(path, "time_s")[row])}
        valid = "shell_valid" in available and bool(self._cache.get(path, "shell_valid")[row])
        reduced = {}
        for name in available:
            if name in ("time_s", "shell_valid"):
                continue
            if name.startswith("shell_") and not valid:
                continue
            if name.startswith("valve_"):
                reduced[name] = get(name)
            elif name in FRAME_FIELDS:
                value = get(name)
                values[name] = float(value) if name in _SHELL_SCALARS else value
        side = self._sidecars
        for name, value in {**side.voltage(values["time_s"]), **side.ecg(values["time_s"])}.items():
            values.setdefault(name, value)
        return BeatFrame(**values, reduced_valves=reduced)

    def _arrays(self, index, names):
        chunk, row = self._locate(index)
        self._validate_world_row(chunk, row)
        path = self.run / self.chunks[chunk]["file"]
        available = self._cache.files(path)
        valid = "shell_valid" in available and bool(self._cache.get(path, "shell_valid")[row])
        out = {"index": index % len(self), "time_s": float(self._cache.get(path, "time_s")[row])}
        derived = self.provenance.get("heart_scale")  # a scaled copy left some arrays out
        for name in names:
            if derived is not None and name in self.provenance.get("dropped_arrays", {}):
                raise KeyError(
                    f"{name!r} is not in this heart-scale {derived['scale']} derived dataset "
                    f"({self.provenance['dropped_arrays'][name]}); read the source run"
                )
            if name in available and (valid or not name.startswith("shell_")):
                value = self._serve(np.array(self._cache.get(path, name)[row]), name)
                out[name] = float(value) if name in _SHELL_SCALARS else value
            else:
                out[name] = None
        return out

    def _series(self, name):
        parts = []
        for ci, chunk in enumerate(self.chunks):
            if self._world_bundle is not None:
                for row in range(chunk["n_steps"]):
                    self._validate_world_row(ci, row)
            path = self.run / chunk["file"]
            if name not in self._cache.files(path):
                derived = self.provenance.get("heart_scale")
                if derived is not None and name in self.provenance.get("dropped_arrays", {}):
                    raise KeyError(
                        f"{name!r} is not in this heart-scale {derived['scale']} derived "
                        f"dataset ({self.provenance['dropped_arrays'][name]}); read the source run"
                    )
                raise KeyError(f"{name!r} is not stored in the unified record")
            parts.append(np.array(self._cache.get(path, name)))
        return self._serve(np.concatenate(parts), name) if parts else np.zeros(0)

    def _validate_world_row(self, chunk, row, *, snapshot=False):
        if self._world_bundle is None:
            return None
        from cardioforger.core.world_shell_record import (
            from_step,
            required_frame_keys,
            validate_stored_step,
        )

        path = self.run / self.chunks[chunk]["file"]
        entry = self._cache.world_entry(path)
        dependency = None
        if chunk and row == 0:
            previous = self.run / self.chunks[chunk - 1]["file"]
            dependency = self._cache.world_entry(previous)["generation"]
        elif row:
            dependency = entry["generation"]
        cached = row in entry["validated"] and entry["validated"][row] is dependency
        if cached and not snapshot:
            return None
        if cached:
            step = {k: np.array(self._cache.get(path, k)[row]) for k in required_frame_keys()}
            return from_step(self._world_bundle, step)
        available = self._cache.files(path)
        missing = required_frame_keys() - set(available)
        if missing:
            raise ValueError(f"Promised four-valve WORLD fields missing: {sorted(missing)}")
        if any(f"shell_{n}_root_position_m" in available for n in SHELL_VALVES):
            raise ValueError("WORLD reference cages cannot masquerade as physical root frames")
        previous_time = previous_epoch = None
        index = int(self._offsets[chunk]) + row
        if index:
            pc, pr = self._locate(index - 1)
            previous = self.run / self.chunks[pc]["file"]
            epochs = self._cache.get(previous, "world_shell_accepted_epoch")
            if epochs.dtype.kind not in "iu":
                raise ValueError("WORLD source accepted epochs must be integers")
            previous_epoch = int(epochs[pr])
            previous_time = float(self._cache.get(previous, "time_s")[pr])
            if (
                str(self._cache.get(previous, "world_shell_source_epoch_id")[pr])
                != self._world_bundle.source_epoch_id
            ):
                raise ValueError("WORLD source cohort epoch changed between frames")
        step = {k: np.array(self._cache.get(path, k)[row]) for k in required_frame_keys()}
        result = validate_stored_step(
            self._world_bundle, step, previous_time=previous_time, previous_epoch=previous_epoch
        )
        entry["validated"][row] = dependency
        return result if snapshot else None

    def world_shell_snapshot(self, index):
        return self._validate_world_row(*self._locate(index), snapshot=True)

    def native_wall_world_positions(self, index, name):
        """Exact native heart-node gather; never a reference cage or body registration."""
        if self._world_bundle is None or name not in self._world_bundle.valves:
            raise ValueError("An explicit WORLD native-wall source is required")
        from cardioforger.core.world_shell_record import native_wall_positions

        frame = self.frame(index)
        return native_wall_positions(frame.position, self._world_bundle.valves[name]).copy()


def _static_from_arrays(arrays, provenance=None):
    world_bundle = None
    world_metadata = {}
    if "world_shell_protocol_json" in arrays:
        from cardioforger.core.world_shell_record import from_static_arrays

        world_bundle, world_metadata = from_static_arrays(arrays)
    labels = {"label_ids": arrays.get("label_ids")}
    labels.update((provenance or {}).get("provenance", {}).get("label_table", {}))
    mesh = {
        key: arrays[f"mesh_{key}"]
        for key in ("triangles", "surface_ids", "cell_labels", "cells")
        if f"mesh_{key}" in arrays
    }
    shells = {}
    for name in SHELL_VALVES:
        if f"shell_{name}_triangles" not in arrays:
            continue
        prefix = f"shell_{name}_"
        root = {
            key[len(prefix) :]: value
            for key, value in arrays.items()
            if name in ("aortic", "pulmonary")
            and key.startswith(prefix)
            and key[len(prefix) :].startswith(("root_", "attachment_", "basal_"))
        }
        shells[name] = ShellStatic(
            name=name,
            triangles=arrays[prefix + "triangles"],
            leaflet=arrays[prefix + "leaflet"],
            fixed=arrays[prefix + "fixed"],
            triangle_thickness_m=arrays[prefix + "triangle_thickness_m"],
            chords=arrays[prefix + "chords"],
            chord_anchors_m=arrays[prefix + "chord_anchors_m"],
            reference_vertices_m=arrays[prefix + "reference_vertices_m"],
            root=root,
            chord_rest_m=arrays.get(prefix + "chord_rest_m"),
            vertex_thickness_m=arrays.get(prefix + "vertex_thickness_m"),
            nodal_mass_kg=arrays.get(prefix + "nodal_mass_kg"),
            **(
                {
                    "coordinate_system": "world",
                    "native_wall": world_bundle.valves[name].native_wall,
                    "reference_cage": world_bundle.valves[name].reference_cage,
                    "source_attachment": world_bundle.valves[name].source_attachment,
                    "physical_configuration": world_bundle.valves[name].physical_configuration,
                    "initialization_provenance": world_bundle.valves[
                        name
                    ].initialization_provenance,
                    "phase_initial_vertices_world_m": world_bundle.valves[
                        name
                    ].phase_initial_vertices_world_m,
                    "phase_initial_velocities_world_m_s": world_bundle.valves[
                        name
                    ].phase_initial_velocities_world_m_s,
                }
                if world_bundle is not None
                else {}
            ),
        )
    reduced = {k[len("reduced_") :]: v for k, v in arrays.items() if k.startswith("reduced_")}
    return BeatStatic(
        coordinate_system=str(arrays.get("coordinate_system", COORDINATE_SYSTEM)),
        node_count=int(arrays["mesh_node_count"]) if "mesh_node_count" in arrays else None,
        mesh=mesh,
        labels=labels,
        shells=shells,
        reduced_valves=reduced,
        world_shell_protocol=world_metadata,
    )


def open_source_run(source):
    """Open the beat record of a heart run directory."""
    return BeatRecord.open(Path(source))


def _zarr_tree_digest(path):
    from cardioforger.core import record_zarr

    return record_zarr._tree_digest(path)[0]


def source_digests(record, relative_to):
    """sha256 of the saved files behind a record, keyed by path relative to ``relative_to``.

    Older: one entry per ``frame-*.npz``. Unified: the manifest and its chunks (the
    digests the writer recorded, re-verified here).
    """
    relative_to = Path(relative_to)
    # One record object is the same open run: both hearts of a replay share one read of its bytes.
    cached = getattr(record, "_source_digests", {}).get(str(relative_to))
    if cached is not None:
        return dict(cached)
    out = {
        str((record.run / MANIFEST).relative_to(relative_to)): file_sha256(record.run / MANIFEST)
    }
    for chunk in record.chunks:
        path = record.run / chunk["file"]
        digest = _zarr_tree_digest(path) if path.is_dir() else file_sha256(path)
        if digest != chunk["sha256"]:
            raise ValueError(f"Beat chunk {chunk['file']} differs from its recorded sha256")
        out[str(path.relative_to(relative_to))] = digest
    record._source_digests = {**getattr(record, "_source_digests", {}), str(relative_to): out}
    return dict(out)


def shell_histories(record, *, names=None):
    """World shell histories at the steps that carry a shell sample (replay leaflet source).

    ``{valve: {times_s, positions_m, triangles, triangle_thickness_m, fixed_vertex_ids,
    metadata}}`` read from the same frames as the wall motion; missing shell samples are
    skipped, a valve without any is an error.
    """
    static = record.static
    if names is None:
        names = tuple(name for name in SHELL_VALVES if name in static.shells)
    for name in names:
        if name not in static.shells:
            raise ValueError(f"Beat record has no {name} shell")
    times = {name: [] for name in names}
    positions = {name: [] for name in names}
    fields = [f"shell_{name}_position_m" for name in names]
    for row in record.iter_arrays(fields):
        for name, field_name in zip(names, fields, strict=True):
            if row[field_name] is not None:
                times[name].append(row["time_s"])
                positions[name].append(np.asarray(row[field_name], dtype=np.float64))
    out = {}
    for name in names:
        if not times[name]:
            raise ValueError(f"Beat record holds no {name} shell samples")
        shell = static.shells[name]
        out[name] = {
            "times_s": np.asarray(times[name]),
            "positions_m": np.asarray(positions[name]),
            "triangles": np.asarray(shell.triangles),
            "triangle_thickness_m": np.asarray(shell.triangle_thickness_m),
            "fixed_vertex_ids": np.flatnonzero(shell.fixed),
            "metadata": {
                "source": "beat-record",
                "layout": record.layout,
                "run": str(record.run),
                "coordinate_system": static.coordinate_system,
            },
        }
    return out
