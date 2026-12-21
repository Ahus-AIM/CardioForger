"""Typed, opt-in accepted-source WORLD shell record protocol."""

import json
import math
from dataclasses import dataclass, field, replace

import numpy as np

PROTOCOL = "world-native-shells-v1"
UNAVAILABLE_SEED_PRESSURE = "unavailable-no-accepted-coarse-local-report"
VALVES = ("aortic", "mitral", "tricuspid", "pulmonary")
PRESSURE_ORDER = ("mitral", "tricuspid", "aortic", "pulmonary")
GEOMETRY_KEYS = (
    "reference_vertices_m",
    "triangles",
    "leaflet",
    "fixed",
    "triangle_thickness_m",
    "chords",
    "chord_anchors_m",
    "chord_rest_m",
    "vertex_thickness_m",
    "nodal_mass_kg",
)
WALL_KEYS = (
    "reference_world_vertices_m",
    "source_node_ids",
    "boundary_triangles",
    "physical_face_mask",
    "boundary_group_ids",
    "boundary_source_triangle_ids",
)


@dataclass(frozen=True)
class WorldValveStatic:
    """WORLD material rest, separate phase-initial state and authenticated wall source.

    ``geometry`` uses GEOMETRY_KEYS; preparation identities are physical source
    identities, not hashes of GPU diagnostics. Initialization provenance carries
    any held-source preconditioning duration without changing the source clock.
    """

    geometry: dict
    native_wall: dict
    prepared_geometry_identity: str
    physical_configuration: dict
    initialization_provenance: dict
    phase_initial_vertices_world_m: np.ndarray
    phase_initial_velocities_world_m_s: np.ndarray
    reference_cage: dict = field(default_factory=dict)
    source_attachment: dict = field(default_factory=dict)


@dataclass(frozen=True)
class WorldShellRecordStatic:
    """Exact four-valve cohort; its presence does not assert physical validity."""

    case_identity: str
    prepared_identity: str
    source_epoch_id: str
    node_count: int
    valves: dict[str, WorldValveStatic]
    pressure_clock_policy: str = "interval-start"


@dataclass(frozen=True)
class WorldValveState:
    """Solved end-state and named load/area samples; no registration is performed.

    Measured area/current pressure use the accepted end clock. An explicitly
    declared INITIAL seed without a coarse-local report uses None for both current
    pressure and its clock; a zero initial load convention is separate metadata.
    Used area and
    applied pressure describe the completed interval and are absent at initial
    export. Actual anchors and their velocities are supplied, never reconstructed.
    """

    position_world_m: np.ndarray
    velocity_world_m_s: np.ndarray
    chord_anchor_world_m: np.ndarray
    chord_anchor_velocity_world_m_s: np.ndarray
    native_wall_position_world_m: np.ndarray
    measured_area_m2: float
    current_pressure_pa: float | None
    geometry_time_s: float
    support_time_s: float
    current_pressure_time_s: float | None
    measured_area_time_s: float
    accepted_epoch: int
    source_epoch_id: str
    used_area_m2: float | None = None
    used_area_time_s: float | None = None
    applied_pressure_pa: float | None = None
    applied_pressure_time_s: float | None = None


@dataclass(frozen=True)
class WorldShellSnapshot:
    """Accepted source-heart state; export cadence may skip accepted epoch numbers.

    ``initial=True`` denotes an output boundary with no interval attached to this
    row; a resumed physical state may retain its completed interval elsewhere. A held
    preconditioning clock is not an accepted-source clock and is refused here.
    """

    time_s: float
    source_heart_time_s: float
    accepted_epoch: int
    source_epoch_id: str
    case_identity: str
    prepared_identity: str
    valves: dict[str, WorldValveState]
    initial: bool = False
    interval_start_s: float | None = None
    clock_kind: str = "accepted-source"
    pressure_clock_policy: str = "interval-start"


def _text(value):
    return isinstance(value, str) and bool(value)


def _points(value, count=None):
    value = np.asarray(value)
    return (
        value.ndim == 2
        and value.shape[1] == 3
        and (count is None or len(value) == count)
        and value.dtype in (np.dtype("float32"), np.dtype("float64"))
        and np.isfinite(value).all()
    )


def _integers(value, shape, limit=None):
    value = np.asarray(value)
    return (
        value.shape == shape
        and value.dtype.kind in "iu"
        and (not value.size or (value.min() >= 0 and (limit is None or value.max() < limit)))
    )


def _unavailable_seed_time(bundle):
    if any(
        not isinstance(v, WorldValveStatic) or not isinstance(v.initialization_provenance, dict)
        for v in bundle.valves.values()
    ):
        raise ValueError("WORLD initialization provenance requires typed valve definitions")
    declarations = [v.initialization_provenance for v in bundle.valves.values()]
    key = "current_pressure_status_at_initialization"
    if not any(key in value for value in declarations):
        return None
    times = []
    for value in declarations:
        time = value.get("source_time_s")
        zero = value.get("initial_lagged_load_convention_pa")
        if (
            value.get(key) != UNAVAILABLE_SEED_PRESSURE
            or type(time) not in (int, float)
            or not math.isfinite(time)
            or time < 0
            or type(zero) not in (int, float)
            or zero != 0
        ):
            raise ValueError(
                "Four seed pressures need unavailable status/time and explicit zero load convention"
            )
        times.append(float(time))
    if len(times) != 4 or any(
        not math.isclose(t, times[0], rel_tol=0, abs_tol=1e-12) for t in times
    ):
        raise ValueError("Four-valve unavailable-pressure seed clocks differ")
    return times[0]


def recording_view(snapshot, bundle, *, time_s, initial):
    """Pure output view: never reset a producer's physical completed interval.

    The writer's authenticated static bundle is reused. Initial/resume views omit
    only row interval history. An explicitly unavailable seed head stays unknown;
    its zero first lagged load is a separate initialization convention.
    """
    if (
        not isinstance(snapshot, WorldShellSnapshot)
        or type(initial) is not bool
        or not math.isfinite(time_s)
        or snapshot.case_identity != bundle.case_identity
        or snapshot.prepared_identity != bundle.prepared_identity
        or snapshot.source_epoch_id != bundle.source_epoch_id
        or snapshot.clock_kind != "accepted-source"
        or snapshot.pressure_clock_policy != bundle.pressure_clock_policy
        or set(snapshot.valves) != set(VALVES)
        or not math.isclose(snapshot.time_s, time_s, rel_tol=0, abs_tol=1e-12)
        or not math.isclose(snapshot.source_heart_time_s, time_s, rel_tol=0, abs_tol=1e-12)
    ):
        raise ValueError("WORLD recording view requires the actual accepted source clock/identity")
    seed = _unavailable_seed_time(bundle)
    unknown = seed is not None and math.isclose(time_s, seed, rel_tol=0, abs_tol=1e-12)
    if unknown and (not initial or not snapshot.initial or snapshot.interval_start_s is not None):
        raise ValueError(
            "Unavailable seed pressure requires an INITIAL boundary without a completed interval"
        )
    if not initial and snapshot.initial:
        raise ValueError("A continued export requires an actual completed interval")
    values = {}
    point_fields = (
        "position_world_m",
        "velocity_world_m_s",
        "chord_anchor_world_m",
        "chord_anchor_velocity_world_m_s",
        "native_wall_position_world_m",
    )
    for name, value in snapshot.valves.items():
        if (
            value.accepted_epoch != snapshot.accepted_epoch
            or value.source_epoch_id != snapshot.source_epoch_id
            or any(
                not math.isclose(t, time_s, rel_tol=0, abs_tol=1e-12)
                for t in (
                    value.geometry_time_s,
                    value.support_time_s,
                    value.measured_area_time_s,
                )
            )
        ):
            raise ValueError("WORLD recording body/support/area clocks differ from accepted source")
        if unknown:
            if not (
                value.current_pressure_pa is None and value.current_pressure_time_s is None
            ) and not (value.current_pressure_pa == 0 and value.current_pressure_time_s == seed):
                raise ValueError(
                    "Seed pressure must be unavailable or its explicit zero-load convention"
                )
        elif (
            value.current_pressure_pa is None
            or not math.isfinite(value.current_pressure_pa)
            or value.current_pressure_time_s is None
            or not math.isclose(value.current_pressure_time_s, time_s, rel_tol=0, abs_tol=1e-12)
        ):
            raise ValueError("WORLD recording requires a current accepted pressure report")
        changes = {key: np.array(getattr(value, key), copy=True) for key in point_fields}
        if initial:
            changes.update(
                used_area_m2=None,
                used_area_time_s=None,
                applied_pressure_pa=None,
                applied_pressure_time_s=None,
            )
        if unknown:
            changes.update(current_pressure_pa=None, current_pressure_time_s=None)
        values[name] = replace(value, **changes)
    return replace(
        snapshot,
        valves=values,
        initial=initial,
        interval_start_s=None if initial else snapshot.interval_start_s,
    )


def validate_static(bundle):
    if (
        not isinstance(bundle, WorldShellRecordStatic)
        or not all(
            _text(v)
            for v in (bundle.case_identity, bundle.prepared_identity, bundle.source_epoch_id)
        )
        or type(bundle.node_count) is not int
        or bundle.node_count < 1
        or set(bundle.valves) != set(VALVES)
        or bundle.pressure_clock_policy not in ("interval-start", "accepted-endpoint")
    ):
        raise ValueError(
            "WORLD static protocol requires exact four names, identities and clock policy"
        )
    _unavailable_seed_time(bundle)
    for name, entry in bundle.valves.items():
        if not isinstance(entry, WorldValveStatic) or not _text(entry.prepared_geometry_identity):
            raise ValueError(f"WORLD {name} static identity is missing")
        if (
            entry.physical_configuration.get("applied_pressure_clock_policy", "interval-start")
            != bundle.pressure_clock_policy
        ):
            raise ValueError(
                "WORLD nondefault pressure sampling needs an explicit physical configuration"
            )
        g, w = entry.geometry, entry.native_wall
        if not all(k in g for k in GEOMETRY_KEYS) or not all(k in w for k in WALL_KEYS):
            raise ValueError(f"WORLD {name} rest/native-wall fields are incomplete")
        if set(g) != set(GEOMETRY_KEYS):
            raise ValueError("WORLD material geometry excludes legacy root/cage aliases")
        x, tri, anchors = (
            np.asarray(g["reference_vertices_m"]),
            np.asarray(g["triangles"]),
            np.asarray(g["chord_anchors_m"]),
        )
        n, t = len(x), len(tri)
        if (
            not _points(x)
            or not n
            or tri.ndim != 2
            or tri.shape[1] != 3
            or not t
            or not _integers(tri, (t, 3), n)
            or not _integers(g["leaflet"], (t,))
            or np.asarray(g["fixed"]).shape != (n,)
            or np.asarray(g["fixed"]).dtype != bool
            or np.asarray(g["triangle_thickness_m"]).shape != (t,)
            or not np.isfinite(g["triangle_thickness_m"]).all()
            or (np.asarray(g["triangle_thickness_m"]) <= 0).any()
            or not _points(anchors)
        ):
            raise ValueError(f"WORLD {name} reference/material topology is invalid")
        if (
            not _points(entry.phase_initial_vertices_world_m, n)
            or not _points(entry.phase_initial_velocities_world_m_s, n)
            or any(
                np.asarray(g[k]).shape != (n,)
                or not np.isfinite(g[k]).all()
                or (np.asarray(g[k]) <= 0).any()
                for k in ("vertex_thickness_m", "nodal_mass_kg")
            )
            or not entry.physical_configuration
            or not entry.initialization_provenance
        ):
            raise ValueError(
                f"WORLD {name} phase initialization/thickness/mass provenance is missing"
            )
        chords = np.asarray(g["chords"])
        rest = np.asarray(g["chord_rest_m"])
        if (
            chords.ndim != 2
            or chords.shape[1] != 2
            or not _integers(chords, chords.shape)
            or (len(chords) and (chords[:, 0].max() >= n or chords[:, 1].max() >= len(anchors)))
            or rest.shape != (len(chords),)
            or not np.isfinite(rest).all()
            or (rest <= 0).any()
        ):
            raise ValueError(f"WORLD {name} chord material rest is invalid")
        wx = np.asarray(w["reference_world_vertices_m"])
        wt = np.asarray(w["boundary_triangles"])
        wn, nt = len(wx), len(wt)
        if (
            not _points(wx)
            or not wn
            or wt.ndim != 2
            or wt.shape[1] != 3
            or not nt
            or not _integers(wt, (nt, 3), wn)
            or not _integers(w["source_node_ids"], (wn,), bundle.node_count)
            or len(np.unique(w["source_node_ids"])) != wn
            or np.asarray(w["physical_face_mask"]).shape != (nt,)
            or np.asarray(w["physical_face_mask"]).dtype != bool
            or not np.asarray(w["physical_face_mask"]).any()
            or not _integers(w["boundary_group_ids"], (nt,))
            or not _integers(w["boundary_source_triangle_ids"], (nt,))
        ):
            raise ValueError(f"WORLD {name} native source-wall ownership is invalid")
        if entry.reference_cage and entry.reference_cage.get("role") != "reference-scaffold-only":
            raise ValueError("WORLD reference cage must be explicitly scaffold-only")
        if (
            entry.source_attachment
            and entry.source_attachment.get("role") != "authoritative-source-binding"
        ):
            raise ValueError("WORLD source attachment must be labelled authoritative")
        json.dumps([entry.physical_configuration, entry.initialization_provenance], allow_nan=False)


def static_arrays(bundle):
    validate_static(bundle)
    metadata = {
        "protocol": PROTOCOL,
        "case_identity": bundle.case_identity,
        "prepared_identity": bundle.prepared_identity,
        "source_epoch_id": bundle.source_epoch_id,
        "node_count": bundle.node_count,
        "area_order": list(VALVES),
        "pressure_order": list(PRESSURE_ORDER),
        "pressure_clock_policy": bundle.pressure_clock_policy,
        "coordinate_system": "world",
        "native_wall_role": "authoritative-source-node-gather",
        "valves": {},
    }
    arrays = {}
    for name in VALVES:
        entry = bundle.valves[name]
        prefix = f"shell_{name}_"
        for key, value in entry.geometry.items():
            arrays[prefix + key] = np.array(value, copy=True)
        for key, value in entry.native_wall.items():
            arrays[prefix + "native_wall_" + key] = np.array(value, copy=True)
        for key, value in entry.reference_cage.items():
            arrays[prefix + "reference_cage_" + key] = np.array(value, copy=True)
        for key, value in entry.source_attachment.items():
            arrays[prefix + "source_attachment_" + key] = np.array(value, copy=True)
        arrays[prefix + "phase_initial_vertices_world_m"] = np.array(
            entry.phase_initial_vertices_world_m, copy=True
        )
        arrays[prefix + "phase_initial_velocities_world_m_s"] = np.array(
            entry.phase_initial_velocities_world_m_s, copy=True
        )
        metadata["valves"][name] = {
            "prepared_geometry_identity": entry.prepared_geometry_identity,
            "physical_configuration": entry.physical_configuration,
            "initialization_provenance": entry.initialization_provenance,
            "material_reference_pose": "case-reference WORLD; distinct from phase initial body",
            "reference_cage_role": "reference-scaffold-only",
        }
    metadata = json.loads(json.dumps(metadata, sort_keys=True, allow_nan=False))
    if any(np.asarray(value).dtype.hasobject for value in arrays.values()):
        raise ValueError(
            "WORLD portable static arrays cannot contain Python objects; use JSON metadata"
        )
    arrays["world_shell_protocol_json"] = np.asarray(
        json.dumps(metadata, sort_keys=True, allow_nan=False)
    )
    return arrays, metadata


def from_static_arrays(arrays):
    metadata = json.loads(str(arrays["world_shell_protocol_json"]))
    required = {
        "protocol",
        "case_identity",
        "prepared_identity",
        "source_epoch_id",
        "node_count",
        "area_order",
        "pressure_order",
        "pressure_clock_policy",
        "coordinate_system",
        "valves",
    }
    if not isinstance(metadata, dict) or not required <= metadata.keys():
        raise ValueError("Incomplete WORLD shell static metadata")
    if (
        metadata.get("protocol") != PROTOCOL
        or metadata.get("coordinate_system") != "world"
        or metadata.get("area_order") != list(VALVES)
        or metadata.get("pressure_order") != list(PRESSURE_ORDER)
        or set(metadata.get("valves", {})) != set(VALVES)
    ):
        raise ValueError("Malformed WORLD shell static protocol/names/orders")
    valves = {}
    for name in VALVES:
        prefix = f"shell_{name}_"
        m = metadata["valves"][name]
        if (
            not isinstance(m, dict)
            or not {
                "prepared_geometry_identity",
                "physical_configuration",
                "initialization_provenance",
            }
            <= m.keys()
        ):
            raise ValueError("Incomplete WORLD valve preparation/material provenance")
        expected = {
            prefix + k
            for k in (
                *GEOMETRY_KEYS,
                "phase_initial_vertices_world_m",
                "phase_initial_velocities_world_m_s",
            )
        }
        if not expected <= arrays.keys():
            raise ValueError("Promised WORLD material-rest/phase-initial arrays are missing")
        if any(k.startswith(prefix + "root_") for k in arrays):
            raise ValueError("WORLD physical native wall cannot be a legacy reference-root alias")
        geometry = {k: arrays[prefix + k] for k in GEOMETRY_KEYS}
        wall = {
            k[len(prefix + "native_wall_") :]: v
            for k, v in arrays.items()
            if k.startswith(prefix + "native_wall_")
        }
        cage = {
            k[len(prefix + "reference_cage_") :]: v
            for k, v in arrays.items()
            if k.startswith(prefix + "reference_cage_")
        }
        if "role" in cage:
            cage["role"] = str(cage["role"])
        attachment = {
            k[len(prefix + "source_attachment_") :]: v
            for k, v in arrays.items()
            if k.startswith(prefix + "source_attachment_")
        }
        if "role" in attachment:
            attachment["role"] = str(attachment["role"])
        valves[name] = WorldValveStatic(
            geometry,
            wall,
            m["prepared_geometry_identity"],
            m["physical_configuration"],
            m["initialization_provenance"],
            arrays[prefix + "phase_initial_vertices_world_m"],
            arrays[prefix + "phase_initial_velocities_world_m_s"],
            cage,
            attachment,
        )
    bundle = WorldShellRecordStatic(
        metadata["case_identity"],
        metadata["prepared_identity"],
        metadata["source_epoch_id"],
        metadata["node_count"],
        valves,
        metadata["pressure_clock_policy"],
    )
    validate_static(bundle)
    if "mesh_node_count" in arrays and int(arrays["mesh_node_count"]) != bundle.node_count:
        raise ValueError("WORLD native-wall source node count differs from the heart static mesh")
    return bundle, metadata


def native_wall_positions(source_position, entry):
    return np.asarray(source_position)[np.asarray(entry.native_wall["source_node_ids"])]


def validate_native_source_faces(bundle, source_triangles):
    """Authenticate case face-row IDs; an ordinal invented by a provider is insufficient."""
    faces = np.asarray(source_triangles)
    if faces.ndim != 2 or faces.shape[1] != 3 or faces.dtype.kind not in "iu":
        raise ValueError("WORLD native-wall source faces require the complete heart triangle table")
    for name, entry in bundle.valves.items():
        wall = entry.native_wall
        ids = np.asarray(wall["boundary_source_triangle_ids"])
        native = np.asarray(wall["source_node_ids"])[np.asarray(wall["boundary_triangles"])]
        if not _integers(ids, (len(native),), len(faces)) or not np.array_equal(
            np.sort(native, axis=1), np.sort(faces[ids], axis=1)
        ):
            raise ValueError(
                f"WORLD {name} native-wall source faces are not authenticated case rows"
            )


def pack_snapshot(
    bundle, snapshot, source_position, *, time_s, initial, previous_time=None, previous_epoch=None
):
    if (
        not isinstance(snapshot, WorldShellSnapshot)
        or snapshot.clock_kind != "accepted-source"
        or snapshot.pressure_clock_policy != bundle.pressure_clock_policy
        or type(snapshot.initial) is not bool
        or snapshot.initial != initial
        or set(snapshot.valves) != set(VALVES)
        or snapshot.case_identity != bundle.case_identity
        or snapshot.prepared_identity != bundle.prepared_identity
        or snapshot.source_epoch_id != bundle.source_epoch_id
        or type(snapshot.accepted_epoch) is not int
        or snapshot.accepted_epoch < 0
        or not math.isfinite(time_s)
        or not math.isclose(snapshot.time_s, time_s, rel_tol=0, abs_tol=1e-12)
        or not math.isclose(snapshot.source_heart_time_s, time_s, rel_tol=0, abs_tol=1e-12)
        or not _points(source_position, bundle.node_count)
    ):
        raise ValueError("WORLD snapshot needs complete four-valve accepted-source identity/clocks")
    seed = _unavailable_seed_time(bundle)
    unknown_pressure = seed is not None and math.isclose(time_s, seed, rel_tol=0, abs_tol=1e-12)
    if unknown_pressure and not initial:
        raise ValueError("Unavailable current seed pressure is only valid on an INITIAL row")
    begin = snapshot.interval_start_s
    if initial:
        if begin is not None:
            raise ValueError("WORLD initial/resume snapshot has no completed interval")
    elif (
        begin is None
        or not math.isfinite(begin)
        or not begin < time_s
        or (previous_time is not None and begin < previous_time - 1e-12)
    ):
        raise ValueError("WORLD accepted interval is inconsistent with source export history")
    if previous_epoch is not None:
        duplicate = initial and previous_time is not None and abs(time_s - previous_time) <= 1e-9
        if (duplicate and snapshot.accepted_epoch != previous_epoch) or (
            not duplicate and snapshot.accepted_epoch <= previous_epoch
        ):
            raise ValueError(
                "WORLD source epochs must increase consistently; export gaps are allowed"
            )
    step = {
        "shell_valid": np.bool_(True),
        "world_shell_source_time_s": np.float64(snapshot.source_heart_time_s),
        "world_shell_accepted_epoch": np.int64(snapshot.accepted_epoch),
        "world_shell_source_epoch_id": np.asarray(snapshot.source_epoch_id),
        "world_shell_case_identity": np.asarray(snapshot.case_identity),
        "world_shell_prepared_identity": np.asarray(snapshot.prepared_identity),
        "world_shell_clock_kind": np.asarray(snapshot.clock_kind),
        "world_shell_pressure_clock_policy": np.asarray(snapshot.pressure_clock_policy),
        "world_shell_initial": np.bool_(initial),
        "world_shell_interval_start_s": np.float64(np.nan if begin is None else begin),
    }
    pressure_time = (
        time_s if initial or bundle.pressure_clock_policy == "accepted-endpoint" else begin
    )
    for name in VALVES:
        value = snapshot.valves[name]
        entry = bundle.valves[name]
        prefix = f"shell_{name}_"
        if (
            not isinstance(value, WorldValveState)
            or value.source_epoch_id != bundle.source_epoch_id
            or value.accepted_epoch != snapshot.accepted_epoch
            or type(value.accepted_epoch) is not int
            or any(
                not math.isclose(t, time_s, rel_tol=0, abs_tol=1e-12)
                for t in (
                    value.geometry_time_s,
                    value.support_time_s,
                    value.measured_area_time_s,
                )
            )
            or not math.isfinite(value.measured_area_m2)
            or value.measured_area_m2 < 0
            or (
                (value.current_pressure_pa is not None or value.current_pressure_time_s is not None)
                if unknown_pressure
                else (
                    value.current_pressure_pa is None
                    or not math.isfinite(value.current_pressure_pa)
                    or value.current_pressure_time_s is None
                    or not math.isclose(
                        value.current_pressure_time_s, time_s, rel_tol=0, abs_tol=1e-12
                    )
                )
            )
            or not _points(value.position_world_m, len(entry.geometry["reference_vertices_m"]))
            or not _points(value.velocity_world_m_s, len(entry.geometry["reference_vertices_m"]))
            or not _points(value.chord_anchor_world_m, len(entry.geometry["chord_anchors_m"]))
            or not _points(
                value.chord_anchor_velocity_world_m_s, len(entry.geometry["chord_anchors_m"])
            )
            or not _points(
                value.native_wall_position_world_m, len(entry.native_wall["source_node_ids"])
            )
            or not np.allclose(
                value.native_wall_position_world_m,
                native_wall_positions(source_position, entry),
                rtol=0,
                atol=1e-12,
            )
        ):
            raise ValueError(f"WORLD {name} body/anchor/source-wall/clock data are inconsistent")
        history = (
            value.used_area_m2,
            value.used_area_time_s,
            value.applied_pressure_pa,
            value.applied_pressure_time_s,
        )
        if initial:
            if any(v is not None for v in history):
                raise ValueError(
                    "WORLD initial snapshot must not fabricate used-area/applied-load history"
                )
        elif (
            any(v is None or not math.isfinite(v) for v in history)
            or value.used_area_m2 < 0
            or not math.isclose(value.used_area_time_s, begin, rel_tol=0, abs_tol=1e-12)
            or not math.isclose(
                value.applied_pressure_time_s, pressure_time, rel_tol=0, abs_tol=1e-12
            )
        ):
            raise ValueError("WORLD used-area/applied-pressure interval clocks are inconsistent")
        used, used_time, applied, applied_time = (np.nan,) * 4 if initial else history
        step.update(
            {
                prefix + "position_m": np.asarray(value.position_world_m),
                prefix + "velocity_m_s": np.asarray(value.velocity_world_m_s),
                prefix + "area_m2": np.float64(value.measured_area_m2),
                prefix + "pressure_pa": np.float64(applied),
                prefix + "measured_area_m2": np.float64(value.measured_area_m2),
                prefix + "current_pressure_pa": np.float64(
                    np.nan if value.current_pressure_pa is None else value.current_pressure_pa
                ),
                prefix + "used_area_m2": np.float64(used),
                prefix + "used_area_time_s": np.float64(used_time),
                prefix + "applied_pressure_pa": np.float64(applied),
                prefix + "applied_pressure_time_s": np.float64(applied_time),
                prefix + "geometry_time_s": np.float64(value.geometry_time_s),
                prefix + "support_time_s": np.float64(value.support_time_s),
                prefix + "measured_area_time_s": np.float64(value.measured_area_time_s),
                prefix + "current_pressure_time_s": np.float64(
                    np.nan
                    if value.current_pressure_time_s is None
                    else value.current_pressure_time_s
                ),
                prefix + "accepted_epoch": np.int64(value.accepted_epoch),
                prefix + "source_epoch_id": np.asarray(value.source_epoch_id),
            }
        )
        if name in ("mitral", "tricuspid"):
            step[prefix + "chord_anchor_m"] = np.asarray(value.chord_anchor_world_m)
            step[prefix + "chord_anchor_velocity_m_s"] = np.asarray(
                value.chord_anchor_velocity_world_m_s
            )
    return step


def from_step(bundle, step):
    string_keys = (
        "world_shell_case_identity",
        "world_shell_prepared_identity",
        "world_shell_source_epoch_id",
        "world_shell_clock_kind",
        "world_shell_pressure_clock_policy",
    )
    if any(np.asarray(step[k]).dtype.kind not in "US" for k in string_keys):
        raise ValueError("WORLD source identities and clock kind must be strings")
    if (
        np.asarray(step["world_shell_initial"]).dtype != bool
        or np.asarray(step["shell_valid"]).dtype != bool
    ):
        raise ValueError("WORLD initial/valid flags must be boolean")
    time_s = float(step["time_s"])
    initial = bool(step["world_shell_initial"])
    if initial and not np.isnan(step["world_shell_interval_start_s"]):
        raise ValueError("WORLD initial state must not fabricate a completed interval")
    if np.asarray(step["world_shell_accepted_epoch"]).dtype.kind not in "iu":
        raise ValueError("WORLD accepted epoch must be an integer")
    if not bool(step["shell_valid"]):
        raise ValueError("Promised WORLD shell sample is missing")
    seed = _unavailable_seed_time(bundle)
    unknown_pressure = (
        initial and seed is not None and math.isclose(time_s, seed, rel_tol=0, abs_tol=1e-12)
    )
    values = {}
    for name in VALVES:
        p = f"shell_{name}_"
        entry = bundle.valves[name]
        if np.asarray(step[p + "accepted_epoch"]).dtype.kind not in "iu":
            raise ValueError("WORLD valve accepted epoch must be an integer")
        if np.asarray(step[p + "source_epoch_id"]).dtype.kind not in "US":
            raise ValueError("WORLD valve source epoch must be a string")
        history = [
            float(step[p + k])
            for k in (
                "used_area_m2",
                "used_area_time_s",
                "applied_pressure_pa",
                "applied_pressure_time_s",
            )
        ]
        if initial and not np.isnan(history).all():
            raise ValueError("WORLD initial row fabricates applied-load/used-area history")
        if not np.array_equal(
            step[p + "area_m2"], step[p + "measured_area_m2"], equal_nan=True
        ) or not np.array_equal(
            step[p + "pressure_pa"], step[p + "applied_pressure_pa"], equal_nan=True
        ):
            raise ValueError("WORLD compatibility aliases contradict named area/pressure data")
        empty = np.zeros((0, 3), dtype=np.float64)
        values[name] = WorldValveState(
            step[p + "position_m"],
            step[p + "velocity_m_s"],
            step.get(p + "chord_anchor_m", empty),
            step.get(p + "chord_anchor_velocity_m_s", empty),
            native_wall_positions(step["position"], entry),
            float(step[p + "measured_area_m2"]),
            None
            if unknown_pressure and np.isnan(step[p + "current_pressure_pa"])
            else float(step[p + "current_pressure_pa"]),
            float(step[p + "geometry_time_s"]),
            float(step[p + "support_time_s"]),
            None
            if unknown_pressure and np.isnan(step[p + "current_pressure_time_s"])
            else float(step[p + "current_pressure_time_s"]),
            float(step[p + "measured_area_time_s"]),
            int(step[p + "accepted_epoch"]),
            str(step[p + "source_epoch_id"]),
            *((None,) * 4 if initial else history),
        )
    return WorldShellSnapshot(
        time_s,
        float(step["world_shell_source_time_s"]),
        int(step["world_shell_accepted_epoch"]),
        str(step["world_shell_source_epoch_id"]),
        str(step["world_shell_case_identity"]),
        str(step["world_shell_prepared_identity"]),
        values,
        initial,
        None if initial else float(step["world_shell_interval_start_s"]),
        str(step["world_shell_clock_kind"]),
        str(step["world_shell_pressure_clock_policy"]),
    )


def required_frame_keys():
    keys = {
        "time_s",
        "position",
        "shell_valid",
        "world_shell_source_time_s",
        "world_shell_accepted_epoch",
        "world_shell_source_epoch_id",
        "world_shell_initial",
        "world_shell_interval_start_s",
        "world_shell_case_identity",
        "world_shell_prepared_identity",
        "world_shell_clock_kind",
        "world_shell_pressure_clock_policy",
    }
    suffixes = (
        "position_m",
        "velocity_m_s",
        "area_m2",
        "pressure_pa",
        "measured_area_m2",
        "current_pressure_pa",
        "used_area_m2",
        "used_area_time_s",
        "applied_pressure_pa",
        "applied_pressure_time_s",
        "geometry_time_s",
        "support_time_s",
        "measured_area_time_s",
        "current_pressure_time_s",
        "accepted_epoch",
        "source_epoch_id",
    )
    for name in VALVES:
        keys.update(f"shell_{name}_{suffix}" for suffix in suffixes)
        if name in ("mitral", "tricuspid"):
            keys.update((f"shell_{name}_chord_anchor_m", f"shell_{name}_chord_anchor_velocity_m_s"))
    return keys


def validate_stored_step(bundle, step, *, previous_time=None, previous_epoch=None):
    try:
        if previous_time is not None and float(step["time_s"]) <= previous_time + 1e-9:
            raise ValueError("Stored WORLD source times must strictly increase")
        snapshot = from_step(bundle, step)
        pack_snapshot(
            bundle,
            snapshot,
            step["position"],
            time_s=float(step["time_s"]),
            initial=snapshot.initial,
            previous_time=previous_time,
            previous_epoch=previous_epoch,
        )
    except KeyError as error:
        raise ValueError(f"Promised WORLD shell field missing: {error}") from error
    return snapshot


def clock_metadata(snapshot):
    return {
        "protocol": PROTOCOL,
        "clock_kind": snapshot.clock_kind,
        "pressure_clock_policy": snapshot.pressure_clock_policy,
        "source_heart_time_s": snapshot.source_heart_time_s,
        "source_epoch_id": snapshot.source_epoch_id,
        "accepted_epoch": snapshot.accepted_epoch,
        "initial": snapshot.initial,
        "interval_start_s": snapshot.interval_start_s,
        "valves": {
            name: {
                "measured_area_m2": v.measured_area_m2,
                "measured_area_time_s": v.measured_area_time_s,
                "used_area_m2": v.used_area_m2,
                "used_area_time_s": v.used_area_time_s,
                "applied_pressure_pa": v.applied_pressure_pa,
                "applied_pressure_time_s": v.applied_pressure_time_s,
                "current_pressure_pa": v.current_pressure_pa,
                "current_pressure_time_s": v.current_pressure_time_s,
                "current_pressure_status": (
                    UNAVAILABLE_SEED_PRESSURE
                    if v.current_pressure_pa is None
                    else "accepted-current-model-report"
                ),
            }
            for name, v in snapshot.valves.items()
        },
    }
