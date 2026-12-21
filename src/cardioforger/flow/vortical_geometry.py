"""CPU preparation of exact moving cardiac surfaces for immersed boundaries.

This is a boundary replay, not a volumetric mesh or a resolved leaflet model.
The distinct LA/LV mitral caps remain a conservative reduced interface. Uniform
relative normal speed on each complete cap is an explicit profile assumption;
the source hydraulic aperture gains are not converted into invented jet shapes.
"""

import json
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

from cardioforger.core.beat_record import open_source_run, source_digests
from cardioforger.core.hashing import file_sha256
from cardioforger.flow.coarse_flow_geometry import (
    CHAMBER_NAMES,
    PORT_NAMES,
    PULMONARY_VENOUS_CAPS,
    _closed_oriented,
    load_coarse_flow_geometry,
)


def _sum_by_marker(values, marker_ids, count):
    result = np.zeros((count, *values.shape[1:]), dtype=np.float64)
    np.add.at(result, marker_ids, values)
    return result


def _triangles(nodes, triangles):
    points = nodes[triangles]
    area_vectors = np.cross(points[:, 1] - points[:, 0], points[:, 2] - points[:, 0]) / 2
    areas = np.linalg.norm(area_vectors, axis=1)
    if np.any(areas <= 1e-16):
        raise ValueError("Degenerate replay boundary triangle")
    return points.mean(1), area_vectors, areas


@dataclass(frozen=True)
class SurfaceQuadrature:
    """Fixed connected patches of an unchanged oriented source triangle mesh.

    ``spacing_m`` targets patch area, not a guaranteed nearest-neighbor gap.
    Patches never mix named ports, chambers or disconnected surface sheets.
    Source faces are retained; the markers themselves do not define topology.
    """

    triangles: np.ndarray
    triangle_marker_ids: np.ndarray
    chamber_ids: np.ndarray
    boundary_group_ids: np.ndarray
    spacing_m: float
    diagnostics: dict

    @property
    def marker_count(self):
        return len(self.chamber_ids)

    def evaluate(self, nodes_m, velocity_m_s=None):
        """Aggregate exact centroid quadrature and its analytic time derivative.

        Scalar source area and oriented vector area are separately retained.
        ``areas_m2`` is the vector-area norm used by the marker flux quadrature;
        ``surface_areas_m2`` is the exact sum of constituent triangle areas.
        """
        center, vector, area = _triangles(nodes_m, self.triangles)
        ids, count = self.triangle_marker_ids, self.marker_count
        scalar_area = _sum_by_marker(area, ids, count)
        marker_vector = _sum_by_marker(vector, ids, count)
        effective_area = np.linalg.norm(marker_vector, axis=1)
        if np.any(effective_area <= 1e-16):
            raise ValueError("Collapsed or cancelling replay quadrature patch")
        position = _sum_by_marker(center * area[:, None], ids, count) / scalar_area[:, None]
        velocity = np.zeros_like(position)
        source_flux = np.zeros(2)
        if velocity_m_s is not None:
            point = np.asarray(nodes_m)[self.triangles]
            speed = np.asarray(velocity_m_s)[self.triangles]
            dvector = (
                np.cross(speed[:, 1] - speed[:, 0], point[:, 2] - point[:, 0])
                + np.cross(point[:, 1] - point[:, 0], speed[:, 2] - speed[:, 0])
            ) / 2
            darea = np.einsum("ij,ij->i", vector, dvector) / area
            velocity = (
                _sum_by_marker(
                    speed.mean(1) * area[:, None] + (center - position[ids]) * darea[:, None],
                    ids,
                    count,
                )
                / scalar_area[:, None]
            )
            face_flux = np.einsum("ij,ij->i", speed.mean(1), vector)
            source_flux = np.bincount(self.chamber_ids[ids], weights=face_flux, minlength=2)
        return {
            "positions_m": position,
            "normals": marker_vector / effective_area[:, None],
            "areas_m2": effective_area,
            "surface_areas_m2": scalar_area,
            "area_vectors_m2": marker_vector,
            "wall_velocity_m_s": velocity,
            "source_volume_rate_m3_s": source_flux,
        }


def prepare_surface_quadrature(nodes_m, triangles, chamber_ids, boundary_group_ids, *, spacing_m):
    """Greedily collect edge-connected, bounded-radius centroid quadrature patches.

    Each source triangle contributes its full area once. At most 60 degrees of
    normal deviation from the seed and a radius of ``spacing_m`` are allowed.
    Large source triangles stay intact: no mesh interpolation or remeshing is
    needed. Diagnostics report achieved resolution, rather than claiming an
    exact requested spacing or an exact geometric representation by markers.
    """
    nodes = np.asarray(nodes_m, dtype=np.float64)
    faces = np.asarray(triangles)
    chambers, groups = np.asarray(chamber_ids), np.asarray(boundary_group_ids)
    if (
        not np.isfinite(spacing_m)
        or spacing_m <= 0
        or nodes.ndim != 2
        or nodes.shape[1] != 3
        or not np.isfinite(nodes).all()
        or faces.ndim != 2
        or faces.shape[1] != 3
        or not np.issubdtype(faces.dtype, np.integer)
        or not len(faces)
        or faces.min() < 0
        or faces.max() >= len(nodes)
        or chambers.shape != (len(faces),)
        or groups.shape != (len(faces),)
        or not np.isin(chambers, (0, 1)).all()
        or not np.isin(groups, np.arange(8)).all()
    ):
        raise ValueError("Invalid boundary quadrature geometry or spacing")
    for chamber in np.unique(chambers):
        _closed_oriented(faces[chambers == chamber])
    center, vector, area = _triangles(nodes, faces)
    normal = vector / area[:, None]
    # Only edge neighbors can belong to the same marker. Nearby opposite walls
    # or two disconnected pieces of a small port can never merge spatially.
    adjacency = [[] for _ in faces]
    edge_owner = {}
    for face_id, face in enumerate(faces):
        for edge in ((face[0], face[1]), (face[1], face[2]), (face[2], face[0])):
            key = tuple(sorted(map(int, edge)))
            other = edge_owner.get(key)
            if other is None:
                edge_owner[key] = face_id
            elif (chambers[other], groups[other]) == (chambers[face_id], groups[face_id]):
                adjacency[face_id].append(other)
                adjacency[other].append(face_id)
    marker_ids = np.full(len(faces), -1, dtype=np.int64)
    marker_chambers, marker_groups = [], []
    for seed in range(len(faces)):
        if marker_ids[seed] >= 0:
            continue
        marker = len(marker_chambers)
        marker_ids[seed] = marker
        marker_chambers.append(int(chambers[seed]))
        marker_groups.append(int(groups[seed]))
        patch_area = area[seed]
        frontier = set(adjacency[seed])
        while frontier:
            candidate = min(frontier, key=lambda i: (np.linalg.norm(center[i] - center[seed]), i))
            frontier.remove(candidate)
            if (
                marker_ids[candidate] >= 0
                or patch_area + area[candidate] > 1.5 * spacing_m**2
                or np.linalg.norm(center[candidate] - center[seed]) > spacing_m
                or normal[candidate] @ normal[seed] < 0.5
            ):
                continue
            marker_ids[candidate] = marker
            patch_area += area[candidate]
            frontier.update(adjacency[candidate])
    quadrature = SurfaceQuadrature(
        faces.copy(),
        marker_ids,
        np.asarray(marker_chambers, dtype=np.int64),
        np.asarray(marker_groups, dtype=np.int64),
        float(spacing_m),
        {},
    )
    sample = quadrature.evaluate(nodes)
    displacement = np.linalg.norm(center - sample["positions_m"][marker_ids], axis=1)
    nearest = cKDTree(sample["positions_m"]).query(sample["positions_m"], k=2)[0][:, 1]
    diagnostics = {
        "source_triangle_count": len(faces),
        "marker_count": quadrature.marker_count,
        "target_spacing_m": spacing_m,
        "maximum_source_centroid_displacement_m": float(displacement.max()),
        "area_weighted_rms_centroid_displacement_m": float(
            np.sqrt(np.sum(area * displacement**2) / area.sum())
        ),
        "vector_area_norm_loss_fraction": float(1 - sample["areas_m2"].sum() / area.sum()),
        "nearest_marker_distance_m_percentiles_0_10_50_90_100": (
            np.percentile(nearest, [0, 10, 50, 90, 100]).tolist()
        ),
        "triangles_larger_than_target_area": int(np.sum(area > spacing_m**2)),
        "method": (
            "edge-connected bounded-area triangle-centroid patches; exact source mesh retained"
        ),
    }
    return replace(quadrature, diagnostics=diagnostics)


def port_incidence(port_count):
    """Outward chamber flux for the independent MV, AV and declared PV fluxes."""
    incidence = np.zeros((2, port_count - 1))
    incidence[:, :2] = ((-1, 1), (1, 0))
    incidence[1, 2:] = 1
    return incidence


def conservative_port_correction(port_areas_m2, chamber_residual_m3_s):
    """Minimum area-weighted speed correction with a conservative MV junction.

    Outward cap flows are ordered as the source ports. The two MV corrections
    are equal and opposite. All hydraulic caps, including the source's leakage
    channels, are eligible; no arbitrary threshold silently closes a port.
    The minimum is of sum(delta_Q**2 / area), the integrated squared change in
    uniform normal speed. The applied correction and original Q remain separate.
    """
    areas = np.asarray(port_areas_m2, dtype=np.float64)
    residual = np.asarray(chamber_residual_m3_s, dtype=np.float64)
    if (
        areas.shape not in ((6,), (7,))
        or residual.shape != (2,)
        or not np.isfinite(areas).all()
        or not np.isfinite(residual).all()
        or np.any(areas <= 0)
    ):
        raise ValueError("Positive finite areas for all declared hydraulic caps required")
    # Independent flow changes are MV, AV and the native PVs, with outward
    # MV sign chosen positive from LA to LV. PV signs below are outward from LA.
    incidence = port_incidence(len(areas))
    compliance = np.r_[1 / (1 / areas[0] + 1 / areas[2]), areas[1], areas[3:]]
    multiplier = np.linalg.solve((incidence * compliance) @ incidence.T, -residual)
    delta = compliance * (incidence.T @ multiplier)
    return np.r_[-delta[0], delta[1], delta[0], delta[2:]]


@dataclass(frozen=True)
class VorticalBoundaryFrame:
    time_s: float
    positions_m: np.ndarray
    normals: np.ndarray
    areas_m2: np.ndarray
    surface_areas_m2: np.ndarray
    wall_velocity_m_s: np.ndarray
    target_velocity_m_s: np.ndarray
    chamber_ids: np.ndarray
    boundary_group_ids: np.ndarray
    port_flow_m3_s: np.ndarray
    raw_port_flow_m3_s: np.ndarray
    port_correction_m3_s: np.ndarray
    source_volume_rate_m3_s: np.ndarray
    marker_volume_rate_m3_s: np.ndarray
    raw_compatibility_residual_m3_s: np.ndarray
    corrected_compatibility_residual_m3_s: np.ndarray

    def chamber(self, chamber_id):
        """Select a separate chamber's marker constraints, retaining the flux ledger."""
        if chamber_id not in (0, 1):
            raise ValueError("chamber_id must be 0 (LV) or 1 (LA)")
        selected = self.chamber_ids == chamber_id
        names = (
            "positions_m",
            "normals",
            "areas_m2",
            "surface_areas_m2",
            "wall_velocity_m_s",
            "target_velocity_m_s",
            "chamber_ids",
            "boundary_group_ids",
        )
        return replace(self, **{name: getattr(self, name)[selected] for name in names})


@dataclass(frozen=True)
class VorticalReplay:
    times_s: np.ndarray
    source_positions_m: np.ndarray
    hydraulic_flows_m3_s: np.ndarray
    quadrature: SurfaceQuadrature
    positions_m: np.ndarray
    area_vectors_m2: np.ndarray
    provenance: dict
    source_velocities_m_s: np.ndarray | None = None
    motion_mode: str = "linear"

    def __post_init__(self):
        if "port_names" in self.provenance:
            names = self.port_names
            if (
                len(names) not in (6, 7)
                or names != PORT_NAMES[: len(names)]
                or set(self.boundary_group_ids) != set(range(len(names) + 1))
            ):
                raise ValueError("Replay groups differ from the declared native ports")

    @property
    def chamber_ids(self):
        return self.quadrature.chamber_ids

    @property
    def boundary_group_ids(self):
        return self.quadrature.boundary_group_ids

    @property
    def port_names(self):
        return tuple(self.provenance.get("port_names", PORT_NAMES))

    def interpolate_source_motion(self, time_s):
        """Return positions and their analytic derivative, never extrapolating.

        Hermite motion preserves exact saved positions and velocities, with C1
        continuity. Linear motion is an explicit comparison mode with velocity
        jumps at the frame times. Both integrate displacement consistently.
        """
        if not np.isfinite(time_s) or not self.times_s[0] <= time_s <= self.times_s[-1]:
            raise ValueError("Replay time lies outside the saved accepted trajectory")
        interval = min(
            np.searchsorted(self.times_s, time_s, side="right") - 1, len(self.times_s) - 2
        )
        dt = self.times_s[interval + 1] - self.times_s[interval]
        fraction = (time_s - self.times_s[interval]) / dt
        nodes = (1 - fraction) * self.source_positions_m[
            interval
        ] + fraction * self.source_positions_m[interval + 1]
        speed = (self.source_positions_m[interval + 1] - self.source_positions_m[interval]) / dt
        if self.motion_mode == "hermite":
            if self.source_velocities_m_s is None:
                raise ValueError("Hermite boundary motion requires saved source velocities")
            s = fraction
            first, last = self.source_positions_m[interval : interval + 2]
            v0, v1 = self.source_velocities_m_s[interval : interval + 2]
            nodes = (
                (2 * s**3 - 3 * s**2 + 1) * first
                + (s**3 - 2 * s**2 + s) * dt * v0
                + (-2 * s**3 + 3 * s**2) * last
                + (s**3 - s**2) * dt * v1
            )
            speed = (
                (6 * s**2 - 6 * s) * (first - last) / dt
                + (3 * s**2 - 4 * s + 1) * v0
                + (3 * s**2 - 2 * s) * v1
            )
        elif self.motion_mode != "linear":
            raise ValueError("motion_mode must be 'hermite' or 'linear'")
        return nodes, speed

    def sample(self, time_s):
        """Interpolate motion and saved hydraulic Q with explicit compatibility correction."""
        nodes, speed = self.interpolate_source_motion(time_s)
        interval = min(
            np.searchsorted(self.times_s, time_s, side="right") - 1, len(self.times_s) - 2
        )
        fraction = (time_s - self.times_s[interval]) / (
            self.times_s[interval + 1] - self.times_s[interval]
        )
        geometry = self.quadrature.evaluate(nodes, speed)
        flow = (1 - fraction) * self.hydraulic_flows_m3_s[
            interval
        ] + fraction * self.hydraulic_flows_m3_s[interval + 1]
        group = self.boundary_group_ids
        areas = np.bincount(
            group, weights=geometry["areas_m2"], minlength=len(self.port_names) + 1
        )[1:]
        # Native PVs share the total source hydraulic Q in proportion to their
        # instantaneous cap areas: a single uniform PV speed, not measured splits.
        raw_port = np.r_[-flow[1], flow[0], flow[1], -flow[2] * areas[3:] / areas[3:].sum()]
        wall_flux = np.einsum(
            "ij,ij->i", geometry["wall_velocity_m_s"], geometry["area_vectors_m2"]
        )
        marker_rate = np.bincount(self.chamber_ids, weights=wall_flux, minlength=2)
        raw_relative_flux = np.array([raw_port[:2].sum(), raw_port[2:].sum()])
        residual = marker_rate + raw_relative_flux
        correction = conservative_port_correction(areas, residual)
        port_flow = raw_port + correction
        target = geometry["wall_velocity_m_s"].copy()
        opened = group > 0
        target[opened] += (port_flow[group[opened] - 1] / areas[group[opened] - 1])[
            :, None
        ] * geometry["normals"][opened]
        final_flux = np.einsum("ij,ij->i", target, geometry["area_vectors_m2"])
        corrected_residual = np.bincount(self.chamber_ids, weights=final_flux, minlength=2)
        return VorticalBoundaryFrame(
            float(time_s),
            geometry["positions_m"],
            geometry["normals"],
            geometry["areas_m2"],
            geometry["surface_areas_m2"],
            geometry["wall_velocity_m_s"],
            target,
            self.chamber_ids,
            group,
            port_flow,
            raw_port,
            correction,
            geometry["source_volume_rate_m3_s"],
            marker_rate,
            residual,
            corrected_residual,
        )

    def compatibility_report(self):
        """Audit saved frame times and interval midpoints, including source mismatch."""
        frames = [
            self.sample(float(time))
            for time in np.r_[self.times_s, (self.times_s[:-1] + self.times_s[1:]) / 2]
        ]
        source_rates = np.array([frame.source_volume_rate_m3_s for frame in frames])
        marker_rates = np.array([frame.marker_volume_rate_m3_s for frame in frames])
        corrections = np.array([frame.port_correction_m3_s for frame in frames])
        residual = np.array([frame.raw_compatibility_residual_m3_s for frame in frames])
        raw_relative = np.array(
            [
                [frame.raw_port_flow_m3_s[:2].sum(), frame.raw_port_flow_m3_s[2:].sum()]
                for frame in frames
            ]
        )
        peak_ids = np.argmax(np.abs(residual), axis=0)
        face_chamber = self.chamber_ids[self.quadrature.triangle_marker_ids]
        volumes = []
        for nodes in self.source_positions_m:
            center, vector, _ = _triangles(nodes, self.quadrature.triangles)
            volumes.append(
                np.bincount(
                    face_chamber,
                    weights=np.einsum("ij,ij->i", center, vector) / 3,
                    minlength=2,
                )
            )
        volumes = np.asarray(volumes)
        interval_dt = np.diff(self.times_s)
        geometric_mean_rate = np.diff(volumes, axis=0) / interval_dt[:, None]
        endpoint_outflow = np.column_stack(
            (
                self.hydraulic_flows_m3_s[:, 0] - self.hydraulic_flows_m3_s[:, 1],
                self.hydraulic_flows_m3_s[:, 1] - self.hydraulic_flows_m3_s[:, 2],
            )
        )
        hydraulic_mean_outflow = (endpoint_outflow[:-1] + endpoint_outflow[1:]) / 2
        interval_residual = geometric_mean_rate + hydraulic_mean_outflow
        return {
            "sample_count": len(frames),
            "motion_mode": self.motion_mode,
            "port_names": list(self.port_names),
            "chamber_names": list(CHAMBER_NAMES),
            "maximum_absolute_port_correction_m3_s": np.abs(corrections).max(0).tolist(),
            "rms_port_correction_m3_s": np.sqrt(np.mean(corrections**2, axis=0)).tolist(),
            "maximum_absolute_raw_chamber_residual_m3_s": np.abs(residual).max(0).tolist(),
            "rms_raw_chamber_residual_m3_s": np.sqrt(np.mean(residual**2, axis=0)).tolist(),
            "maximum_absolute_exact_source_compatibility_residual_m3_s": (
                np.abs(source_rates + raw_relative).max(0).tolist()
            ),
            "maximum_absolute_saved_frame_residual_m3_s": (
                np.abs(residual[: len(self.times_s)]).max(0).tolist()
            ),
            "maximum_absolute_interval_midpoint_residual_m3_s": (
                np.abs(residual[len(self.times_s) :]).max(0).tolist()
            ),
            "peak_residual_times_s": [frames[index].time_s for index in peak_ids],
            "maximum_absolute_interval_volume_rate_plus_mean_saved_hydraulic_outflow_m3_s": (
                np.abs(interval_residual).max(0).tolist()
            ),
            "rms_interval_volume_rate_plus_mean_saved_hydraulic_outflow_m3_s": (
                np.sqrt(np.mean(interval_residual**2, axis=0)).tolist()
            ),
            "net_saved_volume_change_plus_integrated_raw_hydraulic_outflow_m3": (
                np.sum(interval_residual * interval_dt[:, None], axis=0).tolist()
            ),
            "maximum_absolute_marker_minus_source_volume_rate_m3_s": (
                np.abs(marker_rates - source_rates).max(0).tolist()
            ),
            "maximum_absolute_corrected_chamber_flux_m3_s": (
                np.abs([frame.corrected_compatibility_residual_m3_s for frame in frames])
                .max(0)
                .tolist()
            ),
            "correction_policy": "minimum integrated squared cap-normal speed; conservative MV",
            "all_caps_eligible_including_hydraulic_leakage": True,
        }

    def motion_bounds_report(self):
        """Exact coordinate-wise cubic extrema for grid padding and overshoot audit."""
        first, last = self.source_positions_m[:-1], self.source_positions_m[1:]
        lower, upper = np.minimum(first, last).copy(), np.maximum(first, last).copy()
        frame_lower = self.source_positions_m.min(axis=(0, 1))
        frame_upper = self.source_positions_m.max(axis=(0, 1))
        if self.motion_mode == "hermite":
            dt = np.diff(self.times_s)[:, None, None]
            v0, v1 = self.source_velocities_m_s[:-1], self.source_velocities_m_s[1:]
            a = 2 * first - 2 * last + dt * (v0 + v1)
            b = -3 * first + 3 * last - dt * (2 * v0 + v1)
            c = dt * v0
            discriminant = (2 * b) ** 2 - 12 * a * c
            root = np.sqrt(np.maximum(discriminant, 0))
            quadratic = np.abs(a) > 1e-16
            roots = [
                np.divide(
                    -2 * b + sign * root,
                    6 * a,
                    out=np.full_like(a, np.nan),
                    where=quadratic & (discriminant >= 0),
                )
                for sign in (-1, 1)
            ]
            roots.append(
                np.divide(
                    -c,
                    2 * b,
                    out=np.full_like(b, np.nan),
                    where=(~quadratic) & (np.abs(b) > 1e-16),
                )
            )
            for s in roots:
                valid = np.isfinite(s) & (s > 0) & (s < 1)
                value = ((a * s + b) * s + c) * s + first
                lower = np.minimum(lower, np.where(valid, value, lower))
                upper = np.maximum(upper, np.where(valid, value, upper))
        interval_overshoot = np.maximum(
            np.minimum(first, last) - lower,
            upper - np.maximum(first, last),
        )
        global_lower, global_upper = lower.min(axis=(0, 1)), upper.max(axis=(0, 1))
        return {
            "motion_mode": self.motion_mode,
            "continuous_source_bounds_m": [global_lower.tolist(), global_upper.tolist()],
            "saved_frame_bounds_m": [frame_lower.tolist(), frame_upper.tolist()],
            "maximum_coordinate_overshoot_beyond_interval_endpoints_m": float(
                interval_overshoot.max()
            ),
            "maximum_coordinate_overshoot_beyond_all_saved_frame_bounds_m": float(
                np.maximum(frame_lower - global_lower, global_upper - frame_upper).max()
            ),
            "scope": "exact per-coordinate extrema; not a boundary self-intersection certificate",
        }


def prepare_vortical_replay(source_directory, *, spacing_m=0.002, motion_mode="hermite"):
    """Load the exact accepted boundary/trajectory files and record their digests.

    Preparation and hashes run on CPU. No checkpoint deserialization, synthesized
    mechanics, guessed valve aperture or volumetric star mesh is involved.
    """
    source = Path(source_directory).resolve()
    if motion_mode not in ("hermite", "linear"):
        raise ValueError("motion_mode must be 'hermite' or 'linear'")
    boundary = source / "inputs" / "left-heart-boundaries-v1.npz"
    geometry = load_coarse_flow_geometry(boundary)
    record = open_source_run(source)
    if len(record) < 2:
        raise ValueError("At least two accepted source trajectory frames are required")
    times, positions, flows, saved_velocities = [], [], [], []
    wanted = ("position", "velocity", "fluid_flow_m3_s_av_mv_pv")
    for frame in record.iter_arrays(wanted):
        if frame["fluid_flow_m3_s_av_mv_pv"] is None:
            raise KeyError("Source frame has no coarse-flow port flows")
        times.append(frame["time_s"])
        positions.append(frame["position"][geometry.source_node_ids].copy())
        saved_velocities.append(frame["velocity"][geometry.source_node_ids].copy())
        flows.append(frame["fluid_flow_m3_s_av_mv_pv"].copy())
    digests = source_digests(record, source)
    times, positions, flows = np.asarray(times), np.asarray(positions), np.asarray(flows)
    stored = np.asarray(saved_velocities)
    if (
        not np.isfinite(times).all()
        or np.any(np.diff(times) <= 0)
        or positions.shape != (len(times), len(geometry.source_node_ids), 3)
        or flows.shape != (len(times), 3)
        or not np.isfinite(positions).all()
        or not np.isfinite(flows).all()
        or stored.shape != positions.shape
        or not np.isfinite(stored).all()
    ):
        raise ValueError("Source replay must have finite positions/flows and increasing timestamps")
    quadrature = prepare_surface_quadrature(
        geometry.reference_nodes_m,
        geometry.triangles,
        geometry.chamber_ids,
        geometry.boundary_group_ids,
        spacing_m=spacing_m,
    )
    poses = [quadrature.evaluate(position) for position in positions]
    interval_velocity = np.diff(positions, axis=0) / np.diff(times)[:, None, None]
    velocity_difference = interval_velocity - (stored[:-1] + stored[1:]) / 2
    provenance = {
        "identity": "exact-moving-cardiac-immersed-boundary-replay-v2",
        "units": "m, s, m2, m3/s; outward cap flow positive",
        "source_directory": str(source),
        "source_boundary_sha256": file_sha256(boundary),
        "source_geometry_fingerprint": geometry.fingerprint(),
        "source_frame_sha256": digests,
        "source_frame_count": len(times),
        "time_range_s": [float(times[0]), float(times[-1])],
        "maximum_interval_s": float(np.diff(times).max()),
        "motion_mode": motion_mode,
        "motion": (
            "C1 cubic Hermite exact source positions and saved velocities; analytic derivative"
            if motion_mode == "hermite"
            else "piecewise-linear exact source vertices; analytic patch-centroid derivative"
        ),
        "stored_velocity_not_used_for_boundary_motion": motion_mode != "hermite",
        "interval_velocity_minus_mean_stored_velocity_rms_m_s": float(
            np.sqrt(np.mean(velocity_difference**2))
        ),
        "interval_velocity_minus_mean_stored_velocity_maximum_m_s": float(
            np.abs(velocity_difference).max()
        ),
        "port_profile": "uniform relative normal speed on each full virtual cap",
        "pulmonary_vein_split": "instantaneous vector-area weights; unmeasured profile assumption",
        "mitral_interface": (
            "separate LV/LA caps, equal opposite total relative Q including correction"
        ),
        "source_hydraulics": "saved AV/MV/PV flows; source aperture gains retained in source run",
        "limitations": (
            "One-way accepted motion/flow replay; no resolved leaflets or anatomical valve jets. "
            "Full caps represent hydraulic ports including leakage. Finite geometry/Q sampling "
            "requires an explicit conservative compatibility correction, separately reported."
        ),
        "marker_coarsening": quadrature.diagnostics,
    }
    if PULMONARY_VENOUS_CAPS in geometry.provenance:
        provenance["port_names"] = [port.name for port in geometry.ports]
        provenance[PULMONARY_VENOUS_CAPS] = geometry.provenance[PULMONARY_VENOUS_CAPS]
    source_metadata = source / "validation" / "summary.json"
    if source_metadata.exists():
        provenance["source_summary_sha256"] = file_sha256(source_metadata)
        provenance["source_summary"] = json.loads(source_metadata.read_text())

        # Retain the complete source record and expose its explicit area gains
        # for callers displaying replay assumptions. Never infer a missing gain.
        def hydraulic_options(value):
            if isinstance(value, dict):
                if "aortic_area_gain" in value and "mitral_area_gain" in value:
                    return value
                for child in value.values():
                    found = hydraulic_options(child)
                    if found is not None:
                        return found
            return None

        source_options = hydraulic_options(provenance["source_summary"])
        if source_options is not None:
            provenance["source_hydraulic_area_gains"] = {
                "aortic": source_options["aortic_area_gain"],
                "mitral": source_options["mitral_area_gain"],
                "assumption": (
                    "source reduced hydraulic gains, not measured apertures or resolved jets"
                ),
            }
    replay = VorticalReplay(
        times,
        positions,
        flows,
        quadrature,
        np.asarray([pose["positions_m"] for pose in poses]),
        np.asarray([pose["area_vectors_m2"] for pose in poses]),
        provenance,
        stored,
        motion_mode,
    )
    replay.provenance["motion_bounds"] = replay.motion_bounds_report()
    return replay


def save_vortical_replay(path, replay):
    """Persist prepared arrays at an explicit external artifact path without pickle."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    metadata = {"provenance": replay.provenance, "compatibility": replay.compatibility_report()}
    with path.open("xb") as stream:
        np.savez_compressed(
            stream,
            times_s=replay.times_s,
            source_positions_m=replay.source_positions_m,
            hydraulic_flows_m3_s=replay.hydraulic_flows_m3_s,
            source_velocities_m_s=(
                replay.source_velocities_m_s
                if replay.source_velocities_m_s is not None
                else np.zeros((0, 3), dtype=float)
            ),
            motion_mode=np.asarray(replay.motion_mode),
            triangles=replay.quadrature.triangles,
            triangle_marker_ids=replay.quadrature.triangle_marker_ids,
            chamber_ids=replay.chamber_ids,
            boundary_group_ids=replay.boundary_group_ids,
            positions_m=replay.positions_m,
            area_vectors_m2=replay.area_vectors_m2,
            metadata=np.asarray(json.dumps(metadata, sort_keys=True, allow_nan=False)),
        )
