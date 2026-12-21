"""CPU passive-tracer replay from saved Navier-Stokes fields and exact moving walls.

Run with ``uv run python -m cardioforger.flow.vortical_tracer_replay``.
This is postprocessing: no CUDA work, synthetic velocity or pressure feedback.
"""

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np

from cardioforger.core.hashing import file_sha256
from cardioforger.flow.coarse_flow_geometry import surface_geometry
from cardioforger.flow.flow_tracers import (
    CompositeBSplineVelocityGrid,
    ExitClassification,
    MACVelocityGrid,
    TracerCloud,
    TracerStatus,
    VelocityGrid,
    advance_tracers,
    sample_cap_injection,
)
from cardioforger.flow.tracer_budget import (
    TracerDeadline,
    TracerDeadlineExceeded,
    process_started_s,
    record_incomplete,
    supervise_worker,
    validate_wall_budget,
)
from cardioforger.flow.vortical_audit import SurfaceLocator
from cardioforger.flow.vortical_geometry import SurfaceQuadrature, VorticalReplay


def load_prepared_replay(path):
    with np.load(path, allow_pickle=False) as data:
        metadata = json.loads(str(data["metadata"]))
        quadrature = SurfaceQuadrature(
            data["triangles"].copy(),
            data["triangle_marker_ids"].copy(),
            data["chamber_ids"].copy(),
            data["boundary_group_ids"].copy(),
            float(metadata["provenance"].get("marker_spacing_m", 0.0015)),
            {},
        )
        return VorticalReplay(
            data["times_s"].copy(),
            data["source_positions_m"].copy(),
            data["hydraulic_flows_m3_s"].copy(),
            quadrature,
            data["positions_m"].copy(),
            data["area_vectors_m2"].copy(),
            metadata["provenance"],
            data["source_velocities_m_s"].copy(),
            str(data["motion_mode"]),
        )


def widen_half(values):
    """Copy of a saved velocity array; ``--field-dtype float16`` exports widen to float32."""
    return values.astype(np.float32) if values.dtype == np.float16 else values.copy()


def read_field(path):
    from cardioforger.flow.replay_fields import open_flow_file

    with open_flow_file(path) as data:
        layout = str(data["velocity_layout"]) if "velocity_layout" in data else "cell-centered"
        kernel = (
            str(data["interpolation_kernel"]) if "interpolation_kernel" in data else "trilinear"
        )
        layouts = {
            ("cell-centered", "trilinear"): VelocityGrid,
            ("mac-lower-faces", "trilinear"): MACVelocityGrid,
            ("mac-lower-faces", "cbs4-3"): CompositeBSplineVelocityGrid,
        }
        if (layout, kernel) not in layouts:
            raise ValueError(f"Unknown saved velocity layout/kernel: {layout}/{kernel}")
        return (
            float(data["time_s"]),
            layouts[layout, kernel](
                widen_half(data["velocity_m_s"]),
                data["fluid_mask"].copy(),
                data["origin_m"].copy(),
                float(data["spacing_m"]),
            ),
            data["source_position_m"].copy(),
            data["source_triangles"].copy(),
            data["source_group_ids"].copy(),
        )


def load_inlet_profile(producer, fields, replay, override=None):
    """Use the producer's actual P1 profile, never infer it from older provenance."""
    mode = producer.get(
        "boundary_mode", producer.get("arguments", {}).get("boundary_mode", "legacy")
    )
    if mode != "distributed":
        if override is not None:
            raise ValueError(
                "A nodal profile override cannot change uniform-profile producer physics"
            )
        return None, {"mode": "legacy_uniform_cap"}
    canonical = producer.get("boundary_profile_path")
    if not canonical:
        raise ValueError(
            "Distributed producer must identify its authoritative boundary_profile_path"
        )
    canonical = Path(canonical)
    if not canonical.is_absolute():
        canonical = Path(fields) / canonical
    selected = Path(override) if override is not None else canonical

    def values(path):
        from cardioforger.flow.vortical_boundary import load_rim_cap_profile

        profile = load_rim_cap_profile(path)
        value = profile.node_values
        if (
            value.shape != (replay.source_positions_m.shape[1],)
            or not np.isfinite(value).all()
            or np.any(value < 0)
        ):
            raise ValueError("Cap profile must match finite nonnegative source nodal values")
        expected = replay.provenance.get("source_geometry_fingerprint")
        if expected is not None and expected != profile.source_geometry_fingerprint:
            raise ValueError("Cap profile source geometry differs from the replay")
        return profile

    canonical_profile, profile = values(canonical), values(selected)
    canonical_values = canonical_profile.node_values
    canonical_hash = hashlib.sha256(np.ascontiguousarray(canonical_values).tobytes()).hexdigest()
    profile_hash = hashlib.sha256(np.ascontiguousarray(profile.node_values).tobytes()).hexdigest()
    if (
        canonical_hash != profile_hash
        or canonical_profile.source_geometry_fingerprint != profile.source_geometry_fingerprint
    ):
        raise ValueError("Nodal profile override differs from the producer's cap physics")
    expected = producer.get("boundary_profile_sha256")
    if expected is not None and file_sha256(canonical) != expected:
        raise ValueError("Producer cap profile file changed after the flow replay")
    return profile, {
        "mode": "distributed_rim_P1",
        "path": str(selected.resolve()),
        "file_sha256": file_sha256(selected),
        "node_values_float64_sha256": profile_hash,
        "producer_path": str(canonical.resolve()),
        "producer_file_sha256": file_sha256(canonical),
        "profile_fingerprint": profile.fingerprint(),
        "source_geometry_fingerprint": profile.source_geometry_fingerprint,
        "profile_model": profile.metadata,
        "flow_closure": "distributed_boundary_data exact source volume / full current cap area",
        "sampling": "face area*mean(w), exact mixture of Dirichlet(2,1,1) barycentric densities",
    }


def write_json(path, value):
    temporary = path.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def contains_vectorized(locator, points_m):
    """Batched ray tests matching SurfaceLocator, including exact tangent fallback."""
    points = np.asarray(points_m, dtype=float)
    if points.ndim != 2 or points.shape[1] != 3 or not np.isfinite(points).all():
        raise ValueError("Finite (N,3) query points required")
    result = np.zeros(len(points), dtype=bool)
    valid = np.flatnonzero(
        np.all((points >= locator.minimum) & (points <= locator.maximum), axis=1)
    )
    if not len(valid):
        return result
    keys = np.floor((points[valid, :2] - locator.minimum[:2]) / locator.bin_width).astype(int)
    unique, inverse = np.unique(keys, axis=0, return_inverse=True)
    for bin_id, key in enumerate(unique):
        candidates = locator.bins.get(tuple(key))
        if candidates is None:
            continue
        indices = valid[inverse == bin_id]
        tri = locator.points[candidates]
        a, b = tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]
        determinant = a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0]
        usable = np.abs(determinant) > 1e-18
        tri, a, b, determinant = tri[usable], a[usable], b[usable], determinant[usable]
        if not len(tri):
            continue
        offset = points[indices, None, :2] - tri[None, :, 0, :2]
        u = (offset[..., 0] * b[None, :, 1] - offset[..., 1] * b[None, :, 0]) / determinant
        v = (a[None, :, 0] * offset[..., 1] - a[None, :, 1] * offset[..., 0]) / determinant
        hit = (u >= -1e-10) & (v >= -1e-10) & (u + v <= 1 + 1e-10)
        ambiguous = np.any(
            hit & (np.minimum.reduce((np.abs(u), np.abs(v), np.abs(1 - u - v))) < 1e-9), axis=1
        )
        heights = np.sort(
            np.where(hit, tri[None, :, 0, 2] + u * a[:, 2] + v * b[:, 2], np.inf), axis=1
        )
        distinct = np.ones_like(heights, dtype=bool)
        distinct[:, 1:] = np.diff(np.where(np.isfinite(heights), heights, 1e30), axis=1) > 1e-11
        result[indices] = (
            np.sum(distinct & np.isfinite(heights) & (heights > points[indices, None, 2]), axis=1)
            % 2
            == 1
        )
        if ambiguous.any():
            result[indices[ambiguous]] = locator._winding_inside(points[indices[ambiguous]])
        on_boundary = np.any(np.abs(heights - points[indices, None, 2]) <= 1e-11, axis=1)
        result[indices[on_boundary]] = False
    return result


def triangle_distances(point, triangles):
    """Exact Euclidean distance to every closed triangle, including its edges."""
    a, b, c = triangles[:, 0], triangles[:, 1], triangles[:, 2]
    edge0, edge1 = b - a, c - a
    normal = np.cross(edge0, edge1)
    norm_squared = np.sum(normal**2, axis=1)
    relative = point - a
    signed = np.sum(relative * normal, axis=1)
    projected = relative - (signed / norm_squared)[:, None] * normal
    d00, d01, d11 = (
        np.sum(x * y, axis=1)
        for x, y in (
            (edge0, edge0),
            (edge0, edge1),
            (edge1, edge1),
        )
    )
    d20, d21 = np.sum(projected * edge0, axis=1), np.sum(projected * edge1, axis=1)
    divisor = d00 * d11 - d01**2
    u, v = (d11 * d20 - d01 * d21) / divisor, (d00 * d21 - d01 * d20) / divisor
    interior = (u >= 0) & (v >= 0) & (u + v <= 1)
    distance_squared = np.where(interior, signed**2 / norm_squared, np.inf)
    for first, last in ((a, b), (b, c), (c, a)):
        edge = last - first
        fraction = np.clip(np.sum((point - first) * edge, axis=1) / np.sum(edge**2, axis=1), 0, 1)
        closest = first + fraction[:, None] * edge
        distance_squared = np.minimum(distance_squared, np.sum((point - closest) ** 2, axis=1))
    return np.sqrt(np.maximum(distance_squared, 0))


class MovingSurface:
    """Memoized exact faceted source poses; no per-frame voxel mask approximation."""

    def __init__(self, replay, triangles, groups, *, check_deadline=None):
        self.replay, self.triangles, self.groups = replay, triangles, groups
        self.locators = {}
        self.events = []
        self.cloud = None
        self.chamber_id = 0
        self.check_deadline = check_deadline or (lambda: None)

    def locator(self, stamp):
        self.check_deadline()
        key = round(float(stamp), 12)
        if key not in self.locators:
            stamp = np.clip(stamp, self.replay.times_s[0], self.replay.times_s[-1])
            nodes, _ = self.replay.interpolate_source_motion(stamp)
            self.locators[key] = SurfaceLocator(nodes, self.triangles, self.groups)
        return self.locators[key]

    def contains(self, points, stamp):
        self.check_deadline()
        finite = np.isfinite(points).all(1)
        result = np.zeros(len(points), bool)
        if finite.any():
            result[finite] = contains_vectorized(self.locator(stamp), points[finite])
        return result

    def classify(self, first, last, stamp):
        groups = self.locator(stamp).crossing_groups(first, last)
        return np.where(groups > 0, TracerStatus.CAP_EXIT, TracerStatus.WALL_CROSSING)

    def classify_timed(self, first, last, first_s, last_s):
        """Refine a paired space-time containment bracket, then certify its group.

        Geometry is evaluated at each particle's actual interpolated clock.
        A later static surface cannot classify an earlier segment, particularly
        when both segment endpoints lie beyond an inward-moving cap. Facets of
        different groups within 1 micrometre remain ambiguous numerical walls.
        The returned point lies on the particle segment, never on a projected
        boundary. This refines the first sampled exit bracket, not unresolved
        multiple crossings hidden between the sampling probes.
        """
        last_s = np.broadcast_to(last_s, (len(first),))
        statuses = np.full(len(first), TracerStatus.WALL_CROSSING, np.int8)
        event_times = last_s.copy()
        interior_points = first.copy()
        cloud_ids = None
        if self.cloud is not None:
            cloud_ids = {
                tuple(p): int(i)
                for p, i in zip(self.cloud.position_m, self.cloud.particle_id, strict=True)
            }

        def pose(stamp):
            self.check_deadline()
            nodes, _ = self.replay.interpolate_source_motion(
                np.clip(stamp, self.replay.times_s[0], self.replay.times_s[-1])
            )
            return nodes[self.triangles]

        def inside(point, stamp):
            locator = SurfaceLocator.__new__(SurfaceLocator)
            locator.points = pose(stamp)
            return bool(locator._winding_inside(point[None])[0])

        for index, (old, outside, end) in enumerate(zip(first, last, last_s, strict=True)):
            low, high = 0.0, 1.0
            bracketed = inside(old, first_s) and not inside(outside, end)
            reason = "unbracketed_numerical_exit"
            if bracketed:
                for _ in range(20):
                    middle = (low + high) / 2
                    point = old + middle * (outside - old)
                    stamp = first_s + middle * (end - first_s)
                    if inside(point, stamp):
                        low = middle
                    else:
                        high = middle
                interior_points[index] = old + low * (outside - old)
                event_times[index] = first_s + high * (end - first_s)
            triangles = pose(event_times[index])
            distances = triangle_distances(interior_points[index], triangles)
            nearest = int(np.argmin(distances))
            group = int(self.groups[nearest])
            other = distances[self.groups != group]
            competing = float(other.min()) if len(other) else None
            close = float(distances[nearest]) <= 2e-7
            ambiguous = competing is not None and competing <= max(
                float(distances[nearest]) + 2e-7, 1e-6
            )
            if bracketed and close:
                reason = "ambiguous_boundary_group" if ambiguous else "certified_wall_crossing"
                if group > 0 and not ambiguous:
                    statuses[index] = TracerStatus.CAP_EXIT
                    reason = "certified_moving_cap_exit"
            elif bracketed:
                reason = "unresolved_boundary_distance"
            self.events.append(
                {
                    "particle_id": (cloud_ids.get(tuple(old)) + self.chamber_id * 2**40)
                    if cloud_ids is not None and tuple(old) in cloud_ids
                    else None,
                    "time_s": float(event_times[index]),
                    "bracket_start_s": float(first_s),
                    "bracket_end_s": float(end),
                    "nearest_group": group,
                    "nearest_distance_m": float(distances[nearest]),
                    "competing_group_distance_m": competing,
                    "ambiguous": bool(ambiguous),
                    "reason": reason,
                    "status": int(statuses[index]),
                }
            )
        return ExitClassification(statuses, event_times, interior_points)

    def clear(self):
        self.locators.clear()


def seed_exact(locator, count, rng, *, check_deadline=None):
    """Uniform rejection sample inside the actual faceted cavity, including dim regions."""
    accepted, remaining = [], count
    for _ in range(10000):
        if check_deadline is not None:
            check_deadline()
        if not remaining:
            return np.concatenate(accepted)
        candidates = locator.minimum + rng.random((max(128, 4 * remaining), 3)) * (
            locator.maximum - locator.minimum
        )
        candidates = candidates[contains_vectorized(locator, candidates)][:remaining]
        accepted.append(candidates)
        remaining -= len(candidates)
    raise RuntimeError("Exact cavity seeding did not finish within its bounded budget")


def _run_worker(args, deadline):
    deadline.check()
    source, output = args.fields.resolve(), args.output.resolve()
    producer = json.loads((source / "metrics.json").read_text())
    if not producer.get("complete"):
        raise ValueError("A complete producer field replay is required")
    deadline.check()
    replay = load_prepared_replay(source / "prepared-boundary.npz")
    deadline.check()
    nodal_profile, profile_provenance = load_inlet_profile(
        producer, source, replay, getattr(args, "nodal_profile", None)
    )
    distributed_data = None
    if nodal_profile is not None:
        from cardioforger.flow.vortical_boundary import distributed_boundary_data

        distributed_data = distributed_boundary_data
    deadline.check()
    paths = {name: sorted(source.glob(f"flow-{name}-*.npz")) for name in ("LV", "LA")}
    if len(paths["LV"]) != len(paths["LA"]) or len(paths["LV"]) < 2:
        raise ValueError("Matched LV and LA complete fields required")
    started = time.perf_counter()
    state = {}
    ledger = []
    manifest = {
        "scope": "CPU passive 3-D tracers through saved Navier-Stokes velocity fields",
        "complete": False,
        "wall_budget_s": args.wall_budget_s,
        "fields": str(source),
        "source_anatomy": str(args.source.resolve()),
        "producer_metrics_sha256": file_sha256(source / "metrics.json"),
        "prepared_boundary_sha256": file_sha256(source / "prepared-boundary.npz"),
        "seed": args.seed,
        "integration_max_dt_s": args.max_dt_ms / 1000,
        "velocity_sampling": (
            "Declared physical velocity layout/kernel; linear temporal interpolation"
        ),
        "geometry": "Actual source faceted chambers and Hermite motion; +z ray containment",
        "exits": "Paired space-time bracket, exact H1 moving surface, bounded nearest-facet group",
        "event_geometry_tolerance_m": 2e-7,
        "event_competing_group_rim_tolerance_m": 1e-6,
        "event_bisection_steps": 20,
        "event_scope": (
            "Exact moving faceted geometry; first sampled exit bracket refined on the "
            "straight particle segment, not an unsampled multiple-crossing certificate"
        ),
        "mitral": (
            "Separate chambers; MV inlet births are new identities, never teleported LA particles"
        ),
        "inlet_profile": profile_provenance,
        "injection_offset_m": args.inlet_offset_mm / 1000,
        "initial_sampling": "Uniform volume rejection inside exact source cavity",
        "frames": [],
        "birth_ledger": ledger,
        "field_sha256": {},
        "chambers": {},
    }
    module_names = [
        "flow_tracers.py",
        "vortical_tracer_replay.py",
        "vortical_audit.py",
        "vortical_geometry.py",
    ]
    if nodal_profile is not None:
        module_names.append("vortical_boundary.py")
    manifest["executed_module_sha256"] = {
        name: file_sha256(Path(__file__).parent / name) for name in module_names
    }
    for chamber_id, (name, count) in enumerate((("LV", args.lv_count), ("LA", args.la_count))):
        deadline.check()
        stamp, grid, nodes, triangles, groups = read_field(paths[name][0])
        surface = MovingSurface(replay, triangles, groups, check_deadline=deadline.check)
        rng = np.random.default_rng(args.seed + chamber_id)
        points = seed_exact(surface.locator(stamp), count, rng, check_deadline=deadline.check)
        cloud = TracerCloud.empty()
        cloud.inject(points, time_s=stamp, source=f"{name}_initial_uniform")
        surface.cloud, surface.chamber_id = cloud, chamber_id
        volume = surface_geometry(nodes, triangles)["volume_m3"]
        state[name] = {
            "cloud": cloud,
            "grid": grid,
            "surface": surface,
            "rng": rng,
            "volume_per_particle_m3": float(volume / count),
            "chamber_id": chamber_id,
            "pending_m3": {int(group): 0.0 for group in np.unique(groups) if group > 0},
            "inflow_m3": {int(group): 0.0 for group in np.unique(groups) if group > 0},
            "rejected_injection_m3": 0.0,
        }
        manifest["chambers"][name] = {
            "velocity_layout": grid.layout,
            "interpolation_kernel": grid.interpolation_kernel,
            "initial_count": count,
            "initial_exact_volume_m3": float(volume),
            "volume_per_particle_m3": float(volume / count),
            "particle_density_m3_inverse": float(count / volume),
        }

    def save_frame(index, stamp):
        deadline.check()
        arrays = {}
        speeds = []
        for item in state.values():
            deadline.check()
            cloud, grid = item["cloud"], item["grid"]
            snapshot = cloud.snapshot()
            snapshot["particle_id"] += item["chamber_id"] * 2**40
            snapshot["chamber_id"] = np.full(len(cloud.status), item["chamber_id"], np.int8)
            snapshot["volume_per_particle_m3"] = np.full(
                len(cloud.status), item["volume_per_particle_m3"]
            )
            for key, value in snapshot.items():
                arrays.setdefault(key, []).append(value)
            speed = np.zeros(len(cloud.status))
            active = cloud.status == TracerStatus.ACTIVE
            speed[active] = np.linalg.norm(grid.sample(cloud.position_m[active]), axis=1)
            speeds.append(speed)
        merged = {key: np.concatenate(values) for key, values in arrays.items()}
        merged["speed_m_s"] = np.concatenate(speeds)
        filename = f"tracers-{round(stamp * 1000):06d}.npz"
        temporary = output / (filename + ".tmp")
        deadline.check()
        with temporary.open("xb") as stream:
            np.savez_compressed(stream, time_s=stamp, **merged)
        deadline.check()
        temporary.replace(output / filename)
        counts = {status.name: int(np.sum(merged["status"] == status)) for status in TracerStatus}
        row = {
            "time_s": stamp,
            "file": filename,
            "sha256": file_sha256(output / filename),
            "born": len(merged["status"]),
            "status_counts": counts,
            "wall_seconds": time.perf_counter() - started,
        }
        manifest["frames"].append(row)
        for name, item in state.items():
            manifest["chambers"][name]["exit_events"] = item["surface"].events
        write_json(output / "manifest.json", manifest)
        print(json.dumps({"frame": index, **row}), flush=True)

    first_time = read_field(paths["LV"][0])[0]
    save_frame(0, first_time)
    for index in range(1, len(paths["LV"])):
        deadline.check()
        for name, item in state.items():
            deadline.check()
            first_path, last_path = paths[name][index - 1 : index + 1]
            start = read_field(first_path)[0]
            deadline.check()
            end, last_grid, _, triangles, groups = read_field(last_path)
            first_grid, surface, cloud = item["grid"], item["surface"], item["cloud"]
            substeps = int(np.ceil((end - start) / (args.max_dt_ms / 1000)))
            dt = (end - start) / substeps
            for substep in range(substeps):
                deadline.check()
                before, after = start + substep * dt, start + (substep + 1) * dt
                # Keep the source field interpolation anchored to its saved clock.

                # Sampling callback avoids materializing whole interpolated grids per millisecond.
                def velocity(points, time_s, first=first_grid, last=last_grid, a=start, b=end):
                    fraction = (time_s - a) / (b - a)
                    return (1 - fraction) * first.sample(points) + fraction * last.sample(points)

                advance_tracers(
                    cloud,
                    first_grid,
                    last_grid,
                    start_s=before,
                    end_s=after,
                    max_step_s=args.max_dt_ms / 1000,
                    contains=surface.contains,
                    classify_exit_timed=surface.classify_timed,
                    sample_velocity=velocity,
                    check_deadline=deadline.check,
                )
                deadline.check()
                midpoint = np.clip((before + after) / 2, replay.times_s[0], replay.times_s[-1])
                port_flow = (
                    replay.sample(midpoint).port_flow_m3_s
                    if distributed_data is None
                    else distributed_data(replay, nodal_profile, midpoint)["port_flow_m3_s"]
                )
                nodes, _ = replay.interpolate_source_motion(
                    np.clip(after, replay.times_s[0], replay.times_s[-1])
                )
                for group in item["pending_m3"]:
                    deadline.check()
                    inflow = max(0.0, -float(port_flow[group - 1])) * dt
                    item["inflow_m3"][group] += inflow
                    item["pending_m3"][group] += inflow
                    volume_per_particle = item["volume_per_particle_m3"]
                    requested = int(np.floor(item["pending_m3"][group] / volume_per_particle))
                    if not requested:
                        continue
                    item["pending_m3"][group] -= requested * volume_per_particle
                    births = sample_cap_injection(
                        nodes,
                        triangles[groups == group],
                        requested,
                        offset_m=args.inlet_offset_mm / 1000,
                        rng=item["rng"],
                        nodal_profile=nodal_profile.node_values
                        if nodal_profile is not None
                        else None,
                    )
                    valid = surface.contains(births, after)
                    accepted = int(valid.sum())
                    ids = cloud.inject(
                        births[valid], time_s=after, source=f"{replay.port_names[group - 1]}_inflow"
                    )
                    rejected = requested - accepted
                    item["rejected_injection_m3"] += rejected * volume_per_particle
                    ledger.append(
                        {
                            "time_s": after,
                            "chamber": name,
                            "cap_group": group,
                            "source": replay.port_names[group - 1],
                            "corrected_outward_cap_flow_m3_s": float(port_flow[group - 1]),
                            "flow_quadrature_time_s": float(midpoint),
                            "birth_volume_m3_per_particle": float(volume_per_particle),
                            "requested_count": requested,
                            "born_count": accepted,
                            "rejected_outside_count": rejected,
                            "born_volume_m3": accepted * volume_per_particle,
                            "unrepresented_rejected_volume_m3": rejected * volume_per_particle,
                            "particle_id_first": int(ids[0] + item["chamber_id"] * 2**40)
                            if accepted
                            else None,
                            "particle_id_last": int(ids[-1] + item["chamber_id"] * 2**40)
                            if accepted
                            else None,
                        }
                    )
            item["grid"] = last_grid
            surface.clear()
            manifest["field_sha256"][first_path.name] = file_sha256(first_path)
            manifest["field_sha256"][last_path.name] = file_sha256(last_path)
        save_frame(index, end)
    for name, item in state.items():
        statuses = item["cloud"].status
        counts = {status.name: int(np.sum(statuses == status)) for status in TracerStatus}
        manifest["chambers"][name].update(
            {
                "total_born": len(statuses),
                "status_counts": counts,
                "wall_crossing_fraction_of_born": counts["WALL_CROSSING"] / len(statuses),
                "inflow_volume_m3_by_cap": item["inflow_m3"],
                "quantization_pending_volume_m3_by_cap": item["pending_m3"],
                "unrepresented_rejected_injection_volume_m3": item["rejected_injection_m3"],
                "advected_distance_m_total": float(item["cloud"].distance_m.sum()),
                "exit_events": item["surface"].events,
            }
        )
    deadline.check()
    manifest["complete"] = True
    manifest["wall_seconds"] = time.perf_counter() - started
    write_json(output / "manifest.json", manifest)
    return manifest


def run(args):
    """Supervise optional replay; return its committed manifest, complete or not.

    CLI startup and worker startup count toward the hard 30-second maximum.
    Direct library callers get a fresh budget measured from this invocation.
    """
    cli = getattr(args, "command", None) == "vortical-tracers" or Path(sys.argv[0]).name in {
        "cardioforger",
        "vortical_tracer_replay.py",
    }
    started = process_started_s() if cli else time.monotonic()
    budget = validate_wall_budget(getattr(args, "wall_budget_s", 30.0))
    output = Path(args.output).resolve()
    if output.exists() and any(output.iterdir()):
        raise FileExistsError("Keep prior tracer artifacts; choose a new empty output directory")
    output.mkdir(parents=True, exist_ok=True)
    write_json(
        output / "manifest.json",
        {
            "complete": False,
            "stop_reason": "worker_not_started",
            "frames": [],
            "wall_budget_s": budget,
            "budget_includes_startup": True,
            "fields": str(Path(args.fields).resolve()),
        },
    )
    cleanup = min(0.2, budget / 4)
    config = {
        "arguments": {
            key: str(value) if isinstance(value, Path) else value
            for key, value in vars(args).items()
        },
        "deadline_monotonic_s": started + budget - 2 * cleanup,
        "started_monotonic_s": started,
    }
    config["arguments"]["wall_budget_s"] = budget
    config_path = output / "worker-config.json"
    write_json(config_path, config)
    return supervise_worker(
        [
            sys.executable,
            str(Path(__file__).with_name("tracer_budget.py")),
            "--_worker-config",
            str(config_path),
        ],
        output=output,
        started_s=started,
        wall_budget_s=budget,
    )


def _worker_main(path):
    config = json.loads(Path(path).read_text())
    args = argparse.Namespace(**config["arguments"])
    for name in ("fields", "source", "output", "nodal_profile"):
        if getattr(args, name, None) is not None:
            setattr(args, name, Path(getattr(args, name)))
    deadline = TracerDeadline(config["deadline_monotonic_s"])
    try:
        _run_worker(args, deadline)
    except (TracerDeadlineExceeded, KeyboardInterrupt) as error:
        reason = (
            "wall_budget_exceeded"
            if isinstance(error, TracerDeadlineExceeded)
            else "user_interrupted"
        )
        record_incomplete(
            args.output, reason, elapsed_s=time.monotonic() - config["started_monotonic_s"]
        )
        return 124 if isinstance(error, TracerDeadlineExceeded) else 130
    return 0


def add_arguments(parser):
    parser.add_argument(
        "--wall-budget-s",
        type=validate_wall_budget,
        default=30.0,
        help="Hard wall budget including startup (maximum 30 seconds)",
    )
    parser.add_argument("--fields", type=Path, required=True)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=20261021)
    parser.add_argument("--lv-count", type=int, default=2200)
    parser.add_argument("--la-count", type=int, default=1000)
    parser.add_argument("--max-dt-ms", type=float, default=1.0)
    parser.add_argument("--inlet-offset-mm", type=float, default=0.2)
    parser.add_argument(
        "--nodal-profile", type=Path, help="Producer-equivalent P1 cap profile override"
    )


def main():
    if len(sys.argv) == 3 and sys.argv[1] == "--_worker-config":
        raise SystemExit(_worker_main(sys.argv[2]))
    parser = argparse.ArgumentParser(description=__doc__)
    add_arguments(parser)
    result = run(parser.parse_args())
    if not result.get("complete"):
        raise SystemExit(124)


if __name__ == "__main__":
    main()
