"""Native annular flow and field-sampled jet-core diagnostics; never Q/area jets."""

import hashlib
import json
from pathlib import Path

import numpy as np

from cardioforger.flow.flow_tracers import CompositeBSplineVelocityGrid
from cardioforger.flow.valve_domain import annulus_frame
from cardioforger.valves.valve_geometry import load_valve_geometry

SCHEMA = "native-annular-valve-flow-v1"
VALVES = ("mitral", "aortic")
CORE_FRACTION = 0.8


def _clock(times):
    times = np.asarray(times, dtype=float)
    if (
        times.ndim != 1
        or len(times) < 2
        or not np.isfinite(times).all()
        or np.any(np.diff(times) <= 0)
    ):
        raise ValueError("Valve flow requires at least two strictly increasing native clocks")
    return times


def _slopes(points, times):
    """Producer linear motion: right derivative internally, left at final time."""
    slope = np.diff(points, axis=0) / np.diff(times).reshape((-1,) + (1,) * (points.ndim - 1))
    return np.concatenate((slope, slope[-1:]), axis=0)


def _inside(points, polygon):
    x, y = np.asarray(points).T
    inside = np.zeros(len(points), bool)
    for a, b in zip(polygon, np.roll(polygon, -1, axis=0), strict=True):
        if a[1] != b[1]:
            crossing = (a[1] > y) != (b[1] > y)
            inside ^= crossing & (x < (b[0] - a[0]) * (y - a[1]) / (b[1] - a[1]) + a[0])
    return inside


def _quadrature():
    x, w = np.polynomial.legendre.leggauss(4)
    x, w = (x + 1) / 2, w / 2
    u, v = np.meshgrid(x, x, indexing="ij")
    weights = (2 * (1 - u) * w[:, None] * w[None]).ravel()
    return np.stack(((1 - u) * (1 - v), u, (1 - u) * v), axis=-1).reshape(-1, 3), weights


def _sample(grid, points):
    if not np.all(grid.inside_grid(points)):
        raise ValueError("Annular measurement lies outside valid native interpolation support")
    value = grid.sample(points)
    if value.shape != points.shape or not np.isfinite(value).all():
        raise ValueError("Annular velocity samples are missing or nonfinite")
    return value


def measure_annulus(grid, ring, ring_velocity, centre, basis, normal, *, spacing_m):
    """Integrate one moving planar native ring and locate its strongest signed axial core."""
    ring, ring_velocity = np.asarray(ring), np.asarray(ring_velocity)
    centre, basis, normal = np.asarray(centre), np.asarray(basis), np.asarray(normal)
    if (
        ring.ndim != 2
        or ring.shape[1:] != (3,)
        or len(ring) < 3
        or ring_velocity.shape != ring.shape
        or not np.isfinite(ring).all()
        or not np.isfinite(ring_velocity).all()
    ):
        raise ValueError("Finite annulus vertices and matching plane velocities required")
    if (
        centre.shape != (3,)
        or basis.shape != (2, 3)
        or normal.shape != (3,)
        or not np.isfinite(centre).all()
        or not np.isfinite(basis).all()
        or not np.isfinite(normal).all()
        or not np.allclose(
            np.vstack((basis, normal)) @ np.vstack((basis, normal)).T, np.eye(3), atol=1e-8, rtol=0
        )
    ):
        raise ValueError("Finite orthonormal annular measurement frame required")
    if np.max(np.abs((ring - centre) @ normal)) > 1e-10:
        raise ValueError("Measurement ring must lie in the recorded annular plane")
    xy = (ring - centre) @ basis.T
    areas = np.linalg.norm(np.cross(ring - centre, np.roll(ring, -1, axis=0) - centre), axis=1) / 2
    turns = np.cross(
        np.column_stack((xy, np.zeros(len(xy)))),
        np.column_stack((np.roll(xy, -1, axis=0), np.zeros(len(xy)))),
    )[:, 2]
    if np.any(areas <= 0) or not (np.all(turns > 0) or np.all(turns < 0)):
        raise ValueError("Annular ring must form a nondegenerate star-shaped ordered disk")
    shape, weights = _quadrature()
    triangles = np.stack(
        (np.broadcast_to(centre, ring.shape), ring, np.roll(ring, -1, axis=0)), axis=1
    )
    speeds = np.stack(
        (
            np.broadcast_to(ring_velocity.mean(0), ring.shape),
            ring_velocity,
            np.roll(ring_velocity, -1, axis=0),
        ),
        axis=1,
    )
    points = np.einsum("qv,fvc->fqc", shape, triangles)
    wall = np.einsum("qv,fvc->fqc", shape, speeds)
    sampled = _sample(grid, points.reshape(-1, 3)).reshape(points.shape)
    measures = areas[:, None] * weights[None]
    relative = ((sampled - wall) * normal).sum(-1)
    flow = float(np.sum(relative * measures) * 1e6)
    mask = grid.contains(points.reshape(-1, 3)).reshape(measures.shape)
    centre_velocity = float(_sample(grid, centre[None])[0] @ normal)
    step = spacing_m / 2
    if not np.isfinite(step) or step <= 0:
        raise ValueError("Positive native field spacing required")
    axes = [
        np.arange(np.ceil(xy[:, k].min() / step), np.floor(xy[:, k].max() / step) + 1) * step
        for k in (0, 1)
    ]
    xx, yy = np.meshgrid(*axes, indexing="ij")
    lattice = np.column_stack((xx.ravel(), yy.ravel()))
    polygon = _inside(lattice, xy).reshape(xx.shape)
    world = centre + lattice @ basis
    if not polygon.any():
        raise ValueError("No native-resolution samples inside annular polygon")
    velocity = _sample(grid, world[polygon.ravel()]) @ normal
    fluid = grid.contains(world[polygon.ravel()])
    if not fluid.any():
        raise ValueError("Annular plane has no saved-fluid-mask jet samples")
    axial = np.full(xx.shape, -np.inf)
    axial[polygon] = np.where(fluid, velocity, -np.inf)
    peak = max(0.0, float(axial.max()))
    magnitude = np.where(np.isfinite(axial), np.abs(axial), -np.inf)
    absolute_peak = max(0.0, float(magnitude.max()))
    core_position, core_velocity, present = np.full(3, np.nan), 0.0, absolute_peak > 0
    direction = 0
    if present:
        seed = tuple(np.unravel_index(np.argmax(magnitude), axial.shape))
        direction = 1 if axial[seed] > 0 else -1
        eligible = np.isfinite(axial) & (direction * axial >= CORE_FRACTION * absolute_peak)
        pending, component = [seed], set()
        while pending:
            point = pending.pop()
            if point in component or not eligible[point]:
                continue
            component.add(point)
            for axis in (0, 1):
                for delta in (-1, 1):
                    neighbour = list(point)
                    neighbour[axis] += delta
                    if 0 <= neighbour[axis] < axial.shape[axis]:
                        pending.append(tuple(neighbour))
        ids = np.array(sorted(component))
        local = np.column_stack((xx[tuple(ids.T)], yy[tuple(ids.T)]))
        strength = direction * axial[tuple(ids.T)]
        centroid = np.average(local, axis=0, weights=strength)
        chosen = np.argmin(np.linalg.norm(local - centroid, axis=1))
        core_position = centre + local[chosen] @ basis
        core_velocity = float(_sample(grid, core_position[None])[0] @ normal)
    return {
        "volume_flow_ml_s": flow,
        "jet_core_axial_velocity_m_s": core_velocity,
        "core_present": present,
        "jet_core_direction": direction,
        "annular_peak_absolute_axial_velocity_m_s": absolute_peak,
        "jet_core_position_m": core_position,
        "annular_centroid_axial_velocity_m_s": centre_velocity,
        "annular_peak_forward_axial_velocity_m_s": peak,
        "annular_centroid_m": centre,
        "annular_normal": normal,
        "annular_area_m2": float(areas.sum()),
        "quadrature_fluid_mask_fraction": float(np.sum(mask * measures) / areas.sum()),
        "jet_fluid_mask_fraction": float(fluid.mean()),
    }


def _read_field(path):
    with np.load(path, allow_pickle=False) as saved:
        if (
            str(saved["velocity_layout"]) != "mac-lower-faces"
            or str(saved["interpolation_kernel"]) != "cbs4-3"
        ):
            raise ValueError("Valve flow requires the saved native MAC CBS4/3 field")
        velocity = saved["velocity_m_s"]
        precision = str(saved["velocity_storage"])
        dtype = str(velocity.dtype)
        grid = CompositeBSplineVelocityGrid(
            velocity.astype(np.float32),
            saved["fluid_mask"],
            saved["origin_m"],
            float(saved["spacing_m"]),
        )
        return (
            float(saved["time_s"]),
            grid,
            saved["source_position_m"],
            {
                "storage_dtype": dtype,
                "storage_description": precision,
                "layout": "mac-lower-faces",
                "interpolation_kernel": "cbs4-3",
                "spacing_m": float(saved["spacing_m"]),
            },
        )


def _rings(arrays, prepared, case_identity=None):
    from cardioforger.flow.coarse_flow_geometry import load_coarse_flow_geometry

    geometry = load_coarse_flow_geometry(prepared / "coarse-flow.npz")
    if case_identity is not None and geometry.provenance.get("source_case_sha256") != case_identity:
        raise ValueError("Native annular cap topology belongs to another mechanics case")
    result = {}
    for name, group, outward_sign in (("mitral", 1, -1), ("aortic", 2, 1)):
        definition = load_valve_geometry(prepared / "valves" / (name + ".npz"))
        faces = geometry.source_node_ids[geometry.triangles[geometry.boundary_group_ids == group]]
        reference = geometry.reference_source_nodes_m[faces]
        direction = outward_sign * np.cross(
            reference[:, 1] - reference[:, 0], reference[:, 2] - reference[:, 0]
        ).sum(0)
        native, bases, normals = [], [], []
        order = None
        for index in range(len(arrays["frame_times_s"])):
            positions = arrays[f"frame/{index}/position_mm"] / 1000
            ring = definition.annulus.interpolate(positions)
            _, frame = annulus_frame(definition, positions)
            centre = ring.mean(0)
            xy = (ring - centre) @ frame[:2].T
            if order is None:
                order = np.argsort(np.arctan2(xy[:, 1], xy[:, 0]), kind="stable")
                sign = 1 if np.dot(frame[2], direction) > 0 else -1
            native.append(centre + xy[order] @ frame[:2])
            bases.append(frame[:2])
            normals.append(sign * frame[2])
        result[name] = (np.asarray(native), np.asarray(bases), np.asarray(normals))
    return result


def build_valve_flow(metadata, arrays, prepared, replay):
    """Stream each exact native detailed field once; no solver or bulk cache loading."""
    prepared, replay = Path(prepared).resolve(), Path(replay).resolve()
    if (prepared / "prepared").is_dir():
        prepared = prepared / "prepared"
    times = _clock(arrays["frame_times_s"])
    producer = json.loads((replay / "metrics.json").read_text())
    if producer.get("source_motion") != "linear":
        raise ValueError("Valve flow currently requires producer linear source motion")
    provenance = metadata.get("physiology", {}).get("provenance", {})
    case_identity = producer.get("source_provenance", {}).get("source_case_sha256")
    if (
        not case_identity
        or provenance.get("case_sha256") != case_identity
        or Path(provenance.get("case", "/missing")).resolve()
        != (prepared / "mechanics/case.npz").resolve()
    ):
        raise ValueError("Detailed replay, native bundle and prepared mechanics identities differ")
    source = provenance.get("source")
    if source is not None and Path(producer["source"]).resolve() != Path(source).resolve():
        raise ValueError("Detailed fields and native inspection source differ")
    rows = producer["steps"]
    clocks = np.asarray([row["time_s"] for row in rows])
    matches = []
    for stamp in times:
        found = np.flatnonzero(np.abs(clocks - stamp) <= 1e-10)
        if len(found) != 1:
            raise ValueError("Missing or ambiguous exact native detailed field clock")
        matches.append(rows[int(found[0])])
    files = [row.get("field_file") for row in matches]
    if any(
        not isinstance(name, str)
        or Path(name).name != name
        or not (replay / name).is_file()
        or not (replay / name).resolve().is_relative_to(replay.resolve())
        for name in files
    ) or len(set(files)) != len(times):
        raise ValueError("Distinct existing local field files required for every native clock")
    with np.load(replay / "prepared-connected-boundary.npz", allow_pickle=False) as saved:
        source_ids = saved["source_node_ids"]
    rings = _rings(arrays, prepared, case_identity=case_identity)
    speeds = {name: _slopes(rings[name][0], times) for name in VALVES}
    collected, precision = {}, None
    for index, (stamp, name) in enumerate(zip(times, files, strict=True)):
        field_time, grid, source_positions, field_precision = _read_field(replay / name)
        if abs(field_time - stamp) > 1e-10:
            raise ValueError("Saved field payload clock differs from native measurement clock")
        expected = arrays[f"frame/{index}/position_mm"][source_ids] / 1000
        if source_positions.shape != expected.shape or not np.allclose(
            source_positions, expected, rtol=0, atol=1e-12
        ):
            raise ValueError("Saved detailed field geometry differs from native body source")
        if precision is not None and field_precision != precision:
            raise ValueError("Detailed field precision/layout/grid spacing changed within history")
        precision = field_precision
        for column, valve in enumerate(VALVES):
            ring, bases, normals = rings[valve]
            values = measure_annulus(
                grid,
                ring[index],
                speeds[valve][index],
                ring[index].mean(0),
                bases[index],
                normals[index],
                spacing_m=float(grid.spacing_m[0]),
            )
            for key, value in values.items():
                if key not in collected:
                    collected[key] = np.empty(
                        (len(times), 2, *np.shape(value)),
                        dtype=bool
                        if key == "core_present"
                        else (np.int8 if key == "jet_core_direction" else float),
                    )
                collected[key][index, column] = value
    result = {"time_s": times.copy(), **collected}
    info = {
        "schema": SCHEMA,
        "valves": list(VALVES),
        "flow_units": "ml/s",
        "velocity_units": "m/s",
        "title": "Jet-core axial speed",
        "flow_title": "Full-annular-plane field flux",
        "prepared": str(prepared.resolve()),
        "replay": str(replay.resolve()),
        "source_bundle_archive_sha256": metadata.get("archive_sha256"),
        "source": producer["source"],
        "case_sha256": case_identity,
        "field_files": files,
        "field_precision": precision,
        "native_field_clock_coverage": (
            "one distinct exact payload per requested native endpoint; no temporal interpolation"
        ),
        "positive_flow": {"mitral": "LA to LV", "aortic": "LV to aorta"},
        "measurement": (
            "Native source-weighted annulus projected into its Kabsch registration plane; "
            "ordered centroid fan, independent Duffy Gauss 4x4 quadrature"
        ),
        "flow_definition": (
            "1e6 integral (u minus moving-plane velocity) dot forward normal dA; signed "
            "reverse flow retained; no coarse-flow or distal aortic substitution"
        ),
        "plane_motion": (
            "Piecewise-linear measurement-plane endpoint convention: right segment "
            "internally, left segment at final endpoint. Projection/Kabsch motion is "
            "nonlinear: these endpoint slopes approximate its instantaneous velocity, "
            "rather than reproduce an exact instantaneous native-cap derivative."
        ),
        "jet_definition": (
            "Signed lab-frame axial CBS4/3 velocity at the nearest valid lattice sample "
            "to the magnitude-flux-weighted centre of the four-connected >=80% peak "
            "component containing the largest absolute axial sample. Either flow "
            "direction may dominate; direction follows that sample, independent of net Q."
        ),
        "jet_sampling_spacing": (
            "half saved native grid spacing; polygon and actual fluid mask; ties use "
            "deterministic lattice order"
        ),
        "no_core": (
            "All valid axial samples zero: velocity 0, core_present false, direction 0 "
            "and core position NaN; centroid velocity remains a separate diagnostic"
        ),
        "coverage": (
            "Q uses all valid-stencil annular quadrature samples as the producer dense "
            "audit does, without zeroing masked points; fluid-mask area fraction is "
            "reported separately. Jet core excludes masked samples."
        ),
        "limits": (
            "Full-annular-plane field flux, not certified physical blood flow or exact "
            "instantaneous native-cap flux. Annular-plane velocity is not downstream "
            "jet maximum or Doppler "
            "calibration, clinical validation or hydraulic seal. Saved field quantization "
            "retained. Actual MV crossings and one-way penalty-flow limitations remain "
            "unchanged."
        ),
    }
    validate_valve_flow(info, result, frame_times_s=times)
    for value in result.values():
        value.setflags(write=False)
    return info, result


def validate_valve_flow(info, arrays, *, frame_times_s=None):
    if (
        info.get("schema") != SCHEMA
        or info.get("valves") != list(VALVES)
        or info.get("flow_units") != "ml/s"
        or info.get("velocity_units") != "m/s"
    ):
        raise ValueError("Unsupported valve flow definition or units")
    times = _clock(arrays["time_s"])
    if frame_times_s is not None and not np.array_equal(times, frame_times_s):
        raise ValueError("Valve flow sidecar does not match native frame clocks")
    vector = {"jet_core_position_m", "annular_centroid_m", "annular_normal"}
    required = {
        "volume_flow_ml_s",
        "jet_core_axial_velocity_m_s",
        "core_present",
        "jet_core_position_m",
        "annular_centroid_axial_velocity_m_s",
        "annular_peak_forward_axial_velocity_m_s",
        "annular_peak_absolute_axial_velocity_m_s",
        "jet_core_direction",
        "annular_centroid_m",
        "annular_normal",
        "annular_area_m2",
        "quadrature_fluid_mask_fraction",
        "jet_fluid_mask_fraction",
    }
    for key in required:
        value = np.asarray(arrays[key])
        if value.shape != (len(times), 2) + ((3,) if key in vector else ()):
            raise ValueError("Valve flow sidecar shape differs from native history")
        if key != "jet_core_position_m" and not np.isfinite(value).all():
            raise ValueError("Valve flow sidecar contains nonfinite measurements")
    core = arrays["core_present"]
    if (
        np.asarray(core).dtype != bool
        or not np.isfinite(arrays["jet_core_position_m"][core]).all()
        or not np.isnan(arrays["jet_core_position_m"][~core]).all()
    ):
        raise ValueError("Jet core validity/location flags disagree")
    if (
        np.any(arrays["jet_core_axial_velocity_m_s"][~core] != 0)
        or np.any(arrays["jet_core_direction"][~core] != 0)
        or np.any(np.abs(arrays["jet_core_direction"][core]) != 1)
        or np.any(
            arrays["jet_core_axial_velocity_m_s"][core] * arrays["jet_core_direction"][core] <= 0
        )
        or np.any(arrays["annular_area_m2"] <= 0)
    ):
        raise ValueError("Invalid signed jet core or annular area")
    for key in ("quadrature_fluid_mask_fraction", "jet_fluid_mask_fraction"):
        if np.any((arrays[key] < 0) | (arrays[key] > 1 + 1e-12)):
            raise ValueError("Invalid native fluid-mask coverage")


def save_valve_flow(path, info, arrays):
    path = Path(path)
    archive = path.with_suffix(".npz")
    if path.suffix != ".json" or path.exists() or archive.exists():
        raise ValueError("Fresh .json/.npz valve flow sidecar paths required")
    validate_valve_flow(info, arrays)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(archive, **arrays)
    record = {
        **info,
        "archive": archive.name,
        "archive_sha256": hashlib.sha256(archive.read_bytes()).hexdigest(),
    }
    path.write_text(json.dumps(record, indent=2, allow_nan=False) + "\n")
    return path


def load_valve_flow(path, *, frame_times_s=None, source_bundle_archive_sha256=None):
    path = Path(path)
    info = json.loads(path.read_text())
    name = Path(info["archive"])
    if name.is_absolute() or len(name.parts) != 1:
        raise ValueError("Valve flow archive must be a local filename")
    archive = path.parent / name
    if hashlib.sha256(archive.read_bytes()).hexdigest() != info["archive_sha256"]:
        raise ValueError("Valve flow sidecar archive changed")
    if (
        source_bundle_archive_sha256 is not None
        and info.get("source_bundle_archive_sha256") != source_bundle_archive_sha256
    ):
        raise ValueError("Valve flow sidecar source bundle differs")
    with np.load(archive, allow_pickle=False) as saved:
        arrays = {key: saved[key] for key in saved.files}
    validate_valve_flow(info, arrays, frame_times_s=frame_times_s)
    for value in arrays.values():
        value.setflags(write=False)
    return info, arrays
