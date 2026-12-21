"""Device-resident resolved-flow replay of accepted moving cardiac boundaries.

This experiment preserves the existing two-way coarse electromechanics. Saved
wall motion and net hydraulic flows drive separate viscous LV/LA domains; the
new spatial pressure/velocity does not feed back into the source trajectory.
"""

import hashlib
import json
import math
import time
from pathlib import Path

import numpy as np
import torch

from cardioforger.flow.vortical_flow import MarkerBoundary, VorticalFlow
from cardioforger.flow.vortical_geometry import (
    port_incidence,
    prepare_vortical_replay,
    save_vortical_replay,
)


def add_arguments(parser):
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--spacing-mm", type=float, default=1.5)
    parser.add_argument("--marker-spacing-mm", type=float, default=1.5)
    parser.add_argument("--padding-mm", type=float, default=15)
    parser.add_argument("--max-dt-ms", type=float, default=0.25)
    parser.add_argument("--boundary-iterations", type=int, default=100)
    parser.add_argument("--boundary-regularization", type=float, default=1e-5)
    parser.add_argument("--boundary-rtol", type=float, default=1e-4)
    parser.add_argument(
        "--boundary-preconditioner", choices=("diagonal", "normal-block"), default="diagonal"
    )
    parser.add_argument("--start-offset-ms", type=float, default=0)
    parser.add_argument("--duration-ms", type=float, default=800)
    parser.add_argument("--chambers", nargs="+", choices=("LV", "LA"), default=["LV", "LA"])
    parser.add_argument("--motion-mode", choices=("hermite", "linear"), default="hermite")
    parser.add_argument("--boundary-mode", choices=("point", "distributed"), default="point")
    parser.add_argument(
        "--interpolation-kernel", choices=("trilinear", "cbs4-3"), default="trilinear"
    )
    parser.add_argument(
        "--max-actual-cfl",
        type=float,
        help="Transactional internal-step retry limit; no velocity clipping",
    )
    parser.add_argument("--precision", choices=("float32", "float64"), default="float32")
    parser.add_argument(
        "--field-layout",
        choices=("native-mac", "cell-centered"),
        default="native-mac",
        help="Native face velocities preserve the solver's tracer sampling",
    )
    parser.add_argument(
        "--field-stride",
        type=int,
        default=1,
        help="Save every Nth output-clock frame; always save endpoints",
    )
    parser.add_argument(
        "--field-interval-ms",
        type=int,
        help="Also export at this integer-millisecond interval; source knots are retained",
    )
    parser.add_argument(
        "--crop-field-margins",
        action="store_true",
        help="Export unchanged grid samples around each chamber with a three-cell margin",
    )
    parser.add_argument(
        "--velocity-only-fields",
        action="store_true",
        help="Omit spatial pressure from field exports; final checkpoints retain pressure",
    )


def _write_json(path, data):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def output_times(source_times, start, end, interval_ms=None):
    """Retain native source clocks while adding explicitly requested field times."""
    if interval_ms is not None and interval_ms < 1:
        raise ValueError("Field intervals must be positive integer milliseconds")
    native = np.asarray(source_times)
    times = np.r_[start, native[(native > start + 1e-10) & (native < end - 1e-10)], end]
    if interval_ms is not None:
        interval = interval_ms / 1000
        count = int(np.floor((end - start + 1e-10) / interval))
        times = np.r_[times, start + interval * np.arange(1, count + 1)]
    result = []
    for stamp in np.sort(times):
        stamp = float(np.clip(stamp, start, end))
        if not result or stamp - result[-1] > 1e-9:
            result.append(stamp)
    result[-1] = float(end)
    result = np.asarray(result)
    if len(np.unique(np.rint(1000 * result).astype(np.int64))) != len(result):
        raise ValueError("Requested field clocks collide at the millisecond file resolution")
    return result


def field_grid_arrays(velocity, mask, origin, spacing, *, pressure=None, crop_points=None):
    """Crop only exterior storage; preserve exact native samples and physical locations.

    ``origin`` is the cell-center origin used in exported files. Component face
    offsets are unchanged by the common integer crop. Three cells beyond the
    complete source-surface bounds retain support for the CBS sampler.
    """
    shape = np.asarray(mask.shape)
    lower, upper = np.zeros(3, dtype=int), shape.copy()
    if crop_points is not None:
        points = np.asarray(crop_points)
        lower = np.maximum(np.floor((points.min(0) - origin) / spacing).astype(int) - 3, 0)
        upper = np.minimum(np.ceil((points.max(0) - origin) / spacing).astype(int) + 4, shape)
    slices = tuple(slice(int(a), int(b)) for a, b in zip(lower, upper, strict=True))
    arrays = {
        "velocity_m_s": velocity[(slice(None), *slices)],
        "fluid_mask": mask[slices],
        "origin_m": np.asarray(origin) + lower * spacing,
        "spacing_m": spacing,
        "full_grid_shape": shape,
        "crop_lower_index": lower,
        "crop_upper_index": upper,
        "cropping": "integer grid selection; no resampling or quantization",
    }
    if pressure is not None:
        arrays["pressure_fluctuation_pa"] = pressure[slices]
    return arrays


class DeviceBoundaryReplay:
    """Analytic moving-triangle/patch geometry and compatibility closure on CUDA.

    Only interval selection uses the CPU clock. Geometry, differentiated motion,
    native port profiles and the conservative two-chamber correction are computed
    on device. The independent NumPy preparation is retained as a cross-check.
    """

    def __init__(self, replay, *, device="cuda", dtype=torch.float32):
        if replay.motion_mode not in ("linear", "hermite"):
            raise ValueError("Replay motion mode must be linear or hermite")
        if replay.motion_mode == "hermite" and replay.source_velocities_m_s is None:
            raise ValueError("Hermite motion requires saved source velocities")
        self.replay = replay
        self.device, self.dtype = torch.device(device), dtype
        self.times = replay.times_s
        self.positions = torch.tensor(replay.source_positions_m, device=device, dtype=torch.float64)
        self.velocities = torch.tensor(
            np.zeros_like(replay.source_positions_m)
            if replay.source_velocities_m_s is None
            else replay.source_velocities_m_s,
            device=device,
            dtype=torch.float64,
        )
        self.flows = torch.tensor(replay.hydraulic_flows_m3_s, device=device, dtype=torch.float64)
        quadrature = replay.quadrature
        self.triangles = torch.tensor(quadrature.triangles, device=device, dtype=torch.long)
        self.ids = torch.tensor(quadrature.triangle_marker_ids, device=device, dtype=torch.long)
        self.chambers = torch.tensor(quadrature.chamber_ids, device=device, dtype=torch.long)
        self.groups = torch.tensor(quadrature.boundary_group_ids, device=device, dtype=torch.long)
        self.count = quadrature.marker_count
        self.group_count = len(replay.port_names) + 1
        self.incidence = self.positions.new_tensor(port_incidence(self.group_count - 1))
        self.chamber_selection = [self.chambers == chamber for chamber in range(2)]
        self.face_chambers = self.chambers[self.ids]
        self.face_groups = self.groups[self.ids]
        self.last_geometry = None

    def _sum(self, value, *, ids=None, count=None):
        ids = self.ids if ids is None else ids
        count = self.count if count is None else count
        return value.new_zeros((count, *value.shape[1:])).index_add_(0, ids, value)

    def source_pose(self, stamp):
        if (
            not math.isfinite(stamp)
            or stamp < self.times[0] - 1e-10
            or stamp > self.times[-1] + 1e-10
        ):
            raise ValueError("Fluid clock left the accepted source trajectory")
        stamp = float(np.clip(stamp, self.times[0], self.times[-1]))
        interval = min(np.searchsorted(self.times, stamp, side="right") - 1, len(self.times) - 2)
        dt = float(self.times[interval + 1] - self.times[interval])
        fraction = float((stamp - self.times[interval]) / dt)
        p0, p1 = self.positions[interval], self.positions[interval + 1]
        if self.replay.motion_mode == "hermite":
            v0, v1 = self.velocities[interval], self.velocities[interval + 1]
            s = fraction
            position = (
                (2 * s**3 - 3 * s**2 + 1) * p0
                + (s**3 - 2 * s**2 + s) * dt * v0
                + (-2 * s**3 + 3 * s**2) * p1
                + (s**3 - s**2) * dt * v1
            )
            velocity = (
                (6 * s**2 - 6 * s) / dt * p0
                + (3 * s**2 - 4 * s + 1) * v0
                + (-6 * s**2 + 6 * s) / dt * p1
                + (3 * s**2 - 2 * s) * v1
            )
        else:
            position = (1 - fraction) * p0 + fraction * p1
            velocity = (p1 - p0) / dt
        flow = (1 - fraction) * self.flows[interval] + fraction * self.flows[interval + 1]
        return position, velocity, flow

    def sample(self, stamp, chamber_id):
        position, velocity, hydraulic = self.source_pose(stamp)
        points, speeds = position[self.triangles], velocity[self.triangles]
        center = points.mean(1)
        vector = torch.linalg.cross(points[:, 1] - points[:, 0], points[:, 2] - points[:, 0]) / 2
        area = vector.norm(dim=1)
        dvector = (
            torch.linalg.cross(speeds[:, 1] - speeds[:, 0], points[:, 2] - points[:, 0])
            + torch.linalg.cross(points[:, 1] - points[:, 0], speeds[:, 2] - speeds[:, 0])
        ) / 2
        darea = (vector * dvector).sum(1) / area
        scalar_area, marker_vector = self._sum(area), self._sum(vector)
        marker_area = marker_vector.norm(dim=1)
        marker_position = self._sum(center * area[:, None]) / scalar_area[:, None]
        wall_velocity = (
            self._sum(
                speeds.mean(1) * area[:, None]
                + (center - marker_position[self.ids]) * darea[:, None]
            )
            / scalar_area[:, None]
        )
        normal = marker_vector / marker_area[:, None]
        port_area = self._sum(marker_area, ids=self.groups, count=self.group_count)[1:]
        raw = torch.cat(
            (
                torch.stack((-hydraulic[1], hydraulic[0], hydraulic[1])),
                -hydraulic[2] * port_area[3:] / port_area[3:].sum(),
            )
        )
        marker_rate = self._sum((wall_velocity * marker_vector).sum(1), ids=self.chambers, count=2)
        residual = marker_rate + torch.stack((raw[:2].sum(), raw[2:].sum()))
        compliance = torch.cat(
            (
                (1 / (1 / port_area[0] + 1 / port_area[2])).reshape(1),
                port_area[1:2],
                port_area[3:],
            )
        )
        multiplier = torch.linalg.solve((self.incidence * compliance) @ self.incidence.T, -residual)
        independent_correction = compliance * (self.incidence.T @ multiplier)
        correction = torch.cat(
            (
                torch.stack(
                    (
                        -independent_correction[0],
                        independent_correction[1],
                        independent_correction[0],
                    )
                ),
                independent_correction[2:],
            )
        )
        port_flow = raw + correction
        relative_speed = torch.cat((port_flow.new_zeros(1), port_flow / port_area))
        target = wall_velocity + relative_speed[self.groups, None] * normal
        selection = self.chamber_selection[chamber_id]
        self.last_geometry = {
            "position": position,
            "velocity": velocity,
            "face_center": center,
            "face_area_vector": vector,
            "face_area": area,
            "face_wall_velocity": speeds.mean(1),
            "raw_port_flow_m3_s": raw,
            "port_correction_m3_s": correction,
            "port_flow_m3_s": port_flow,
            "raw_compatibility_residual_m3_s": residual,
        }
        return MarkerBoundary(
            position_m=marker_position[selection].to(self.dtype),
            target_velocity_m_s=target[selection].to(self.dtype),
            normal=normal[selection].to(self.dtype),
            area_m2=marker_area[selection].to(self.dtype),
            wall_velocity_m_s=wall_velocity[selection].to(self.dtype),
            port_id=self.groups[selection],
        )

    def dense_audit(self, solver, stamp, chamber_id):
        self.sample(stamp, chamber_id)
        state = self.last_geometry
        selected = self.face_chambers == chamber_id
        groups = self.face_groups[selected]
        area = state["face_area"][selected]
        vectors = state["face_area_vector"][selected]
        sample = solver.sample_velocity(state["face_center"][selected].to(solver.dtype)).double()
        relative = sample - state["face_wall_velocity"][selected]
        normal_error = (relative * vectors).sum(1) / area
        wall = groups == 0
        port_groups = (1, 2) if chamber_id == 0 else range(3, self.group_count)
        measured = {
            str(g): float((relative[groups == g] * vectors[groups == g]).sum() * 1e6)
            for g in port_groups
        }
        target = {str(g): float(state["port_flow_m3_s"][g - 1] * 1e6) for g in port_groups}
        return {
            "wall_normal_rms_m_s": float(
                (normal_error[wall].square() * area[wall]).sum().div(area[wall].sum()).sqrt()
            ),
            "wall_net_leak_ml_s": float((normal_error[wall] * area[wall]).sum() * 1e6),
            "wall_absolute_leak_ml_s": float((normal_error[wall].abs() * area[wall]).sum() * 1e6),
            "relative_port_flux_ml_s": measured,
            "target_relative_port_flux_ml_s": target,
            "port_flux_error_ml_s": {g: measured[g] - target[g] for g in measured},
            "raw_port_flow_ml_s": (state["raw_port_flow_m3_s"] * 1e6).tolist(),
            "port_compatibility_correction_ml_s": (state["port_correction_m3_s"] * 1e6).tolist(),
        }


def _grid(replay, chamber_id, spacing_m, padding_m):
    selected_faces = replay.quadrature.triangles[
        replay.quadrature.chamber_ids[replay.quadrature.triangle_marker_ids] == chamber_id
    ]
    nodes = np.unique(selected_faces)
    lower = replay.source_positions_m[:, nodes].min((0, 1)) - padding_m
    upper = replay.source_positions_m[:, nodes].max((0, 1)) + padding_m
    origin = np.floor(lower / spacing_m) * spacing_m
    # FFT-friendly even dimensions, no speculative convex/star domain shortcut.
    shape = tuple(int(8 * math.ceil((upper[i] - origin[i]) / spacing_m / 8)) for i in range(3))
    return shape, origin


def run(args):
    for name in ("spacing_mm", "marker_spacing_mm", "padding_mm", "max_dt_ms", "duration_ms"):
        if not math.isfinite(getattr(args, name)) or getattr(args, name) <= 0:
            raise ValueError(f"{name} must be finite and positive")
    if not args.device.startswith("cuda") or not torch.cuda.is_available():
        raise RuntimeError("Detailed cardiac replay requires an available CUDA GPU")
    if args.field_stride < 1:
        raise ValueError("field-stride must be a positive integer")
    if args.field_interval_ms is not None and args.field_interval_ms < 1:
        raise ValueError("Field intervals must be positive integer milliseconds")
    if args.boundary_mode == "distributed" and args.interpolation_kernel != "cbs4-3":
        raise ValueError("Distributed boundary qualification currently requires cbs4-3")
    if args.interpolation_kernel == "cbs4-3" and args.field_layout != "native-mac":
        raise ValueError("CBS exports must preserve native staggered velocities")
    output = args.output.resolve()
    if output.exists() and any(output.iterdir()):
        raise ValueError("Use a new output directory; accepted replay files are never overwritten")
    output.mkdir(parents=True, exist_ok=True)
    torch.cuda.set_device(args.device)
    started = time.perf_counter()
    replay = prepare_vortical_replay(
        args.source, spacing_m=args.marker_spacing_mm / 1000, motion_mode=args.motion_mode
    )
    start = float(replay.times_s[0] + args.start_offset_ms / 1000)
    end = min(float(replay.times_s[-1]), start + args.duration_ms / 1000)
    if start < replay.times_s[0] or end <= start or start > replay.times_s[-1]:
        raise ValueError("Requested duration must lie within the saved source trajectory")
    save_vortical_replay(output / "prepared-boundary.npz", replay)
    device_replay = DeviceBoundaryReplay(
        replay, device=args.device, dtype=getattr(torch, args.precision)
    )
    boundary_manager = device_replay
    profile_path = None
    if args.boundary_mode == "distributed":
        from cardioforger.flow.vortical_boundary import (
            DeviceDistributedBoundary,
            prepare_rim_cap_profile,
            save_rim_cap_profile,
        )

        profile = prepare_rim_cap_profile(args.source / "inputs/left-heart-boundaries-v1.npz")
        profile_path = output / "cap-profile.npz"
        save_rim_cap_profile(profile_path, profile)
        boundary_manager = DeviceDistributedBoundary(
            device_replay, profile, spacing_m=args.spacing_mm / 1000
        )
    compatibility = replay.compatibility_report()
    compatibility["scope"] = (
        "Preparation-stage marker/uniform-profile closure; distributed runtime uses exact "
        "source facets and the separate P1 cap profile, audited per saved field below"
        if args.boundary_mode == "distributed"
        else "Point-boundary runtime marker/uniform-profile closure"
    )
    report = {
        "scope": "One-way 3D viscous Navier-Stokes replay of accepted wall motion and net flows",
        "source": str(args.source.resolve()),
        "device": torch.cuda.get_device_name(args.device),
        "arguments": {
            k: str(v) if isinstance(v, Path) else v
            for k, v in vars(args).items()
            if k != "numerical_policy"
        },
        "source_provenance": replay.provenance,
        "compatibility": compatibility,
        "initialization": (
            "minimum-norm projected boundary constraint from zero velocity; no spin-up"
        ),
        "mean_source_pressures_are_replay_inputs_not_independent_predictions": True,
        "resolved_pressure": "zero-mean periodic-box pressure fluctuation from projection impulses",
        "virtual_caps": "separate LV/LA domains; reduced MV flow transfer, no resolved leaflets",
        "steps": [],
        "complete": False,
        "boundary_mode": args.boundary_mode,
        "interpolation_kernel": args.interpolation_kernel,
        "boundary_profile_path": str(profile_path) if profile_path is not None else None,
        "boundary_profile_sha256": (
            hashlib.sha256(profile_path.read_bytes()).hexdigest()
            if profile_path is not None
            else None
        ),
        "boundary_profile_assumption": (
            "Reference P1 zero-rim Poisson full-cap profile; exact-source volume closure; "
            "distributed normal constraints. Leaflets and their jets are unresolved."
            if args.boundary_mode == "distributed"
            else "Uniform full-cap speed; point constraints; known off-marker wall leakage."
        ),
        "displayed_source_pressures_are_not_independent_resolved_flow_predictions": True,
    }
    module_directory = Path(__file__).parent
    report["executed_module_sha256"] = {
        name: hashlib.sha256((module_directory / name).read_bytes()).hexdigest()
        for name in (
            "vortical_replay.py",
            "vortical_flow.py",
            "vortical_geometry.py",
            "vortical_audit.py",
            "vortical_boundary.py",
            "vortical_transfer.py",
        )
        if (module_directory / name).exists()
    }
    sample_times = output_times(replay.times_s, start, end, args.field_interval_ms)
    report["saved_field_time_interpolation"] = (
        "Postprocessing interpolates physical native fields linearly in time. "
        "Saved-field cadence is distinct from the smaller adaptive solver timestep."
    )
    for name in args.chambers:
        chamber_id = ("LV", "LA").index(name)
        shape, origin = _grid(replay, chamber_id, args.spacing_mm / 1000, args.padding_mm / 1000)
        solver = VorticalFlow(
            shape,
            origin,
            args.spacing_mm / 1000,
            device=args.device,
            dtype=getattr(torch, args.precision),
            numerical_policy=getattr(args, "numerical_policy", None),
            max_timestep_s=args.max_dt_ms / 1000,
            boundary_max_iterations=args.boundary_iterations,
            boundary_regularization=args.boundary_regularization,
            boundary_rtol=args.boundary_rtol,
            boundary_preconditioner=args.boundary_preconditioner,
            interpolation_kernel=args.interpolation_kernel,
            max_actual_cfl=args.max_actual_cfl,
        )
        solver.time_s = start
        boundary = boundary_manager.sample(start, chamber_id)
        initialization = solver.initialize_boundary(boundary)
        report.setdefault("grids", {})[name] = {
            "shape": shape,
            "origin_corner_m": origin.tolist(),
            "spacing_m": args.spacing_mm / 1000,
            "initialization": initialization,
            "numerical_policy": solver.numerical_policy_snapshot(),
        }
        for frame_index, stamp in enumerate(sample_times):
            frame_started = time.perf_counter()
            if stamp > solver.time_s + 1e-10:
                try:
                    metrics = solver.advance(
                        float(stamp - solver.time_s),
                        boundary=lambda time_s, c=chamber_id: boundary_manager.sample(time_s, c),
                    )
                except Exception as error:
                    report["failure"] = {
                        "chamber": name,
                        "requested_time_s": float(stamp),
                        "state_time_s": solver.time_s,
                        "error": str(error),
                        "interval_rollback_enabled": args.max_actual_cfl is not None,
                    }
                    torch.save(
                        {
                            "velocity": solver.velocity,
                            "pressure_pa": solver.pressure_pa,
                            "time_s": solver.time_s,
                            "step_count": solver.step_count,
                            "arguments": report["arguments"],
                            "grid": report["grids"][name],
                            "failure": report["failure"],
                        },
                        output / f"checkpoint-last-state-{name}.pt",
                    )
                    _write_json(output / "metrics.json", report)
                    raise
            else:
                metrics = solver.diagnostics()
            audit = boundary_manager.dense_audit(solver, float(stamp), chamber_id)
            position, _, _ = device_replay.source_pose(float(stamp))
            faces = replay.quadrature.triangles[
                replay.quadrature.chamber_ids[replay.quadrature.triangle_marker_ids] == chamber_id
            ]
            groups = replay.quadrature.boundary_group_ids[replay.quadrature.triangle_marker_ids][
                replay.quadrature.chamber_ids[replay.quadrature.triangle_marker_ids] == chamber_id
            ]
            from cardioforger.flow.vortical_audit import SurfaceLocator

            locator = SurfaceLocator(position.cpu().numpy(), faces, groups)
            cell_origin = origin + args.spacing_mm / 2000
            mask = locator.grid_mask(shape, cell_origin, args.spacing_mm / 1000)
            velocity = solver.cell_center_velocity_m_s().cpu().numpy()
            curl = solver.vorticity_s_inv().cpu().numpy()
            cell_volume = (args.spacing_mm / 1000) ** 3
            metrics.update(
                {
                    "chamber": name,
                    "source_time_s": float(stamp),
                    "dense_surface": audit,
                    "kinetic_energy_blood_j": float(
                        0.5 * solver.density_kg_m3 * np.sum(velocity[:, mask] ** 2) * cell_volume
                    ),
                    "enstrophy_blood_m3_s2": float(0.5 * np.sum(curl[:, mask] ** 2) * cell_volume),
                    "voxel_blood_volume_ml": float(mask.sum() * cell_volume * 1e6),
                    "vorticity_blood_rms_s_inv": float(
                        np.sqrt(np.mean(np.sum(curl[:, mask] ** 2, axis=0)))
                    ),
                }
            )
            filename = f"flow-{name}-{round(stamp * 1000):06d}.npz"
            if frame_index % args.field_stride == 0 or frame_index == len(sample_times) - 1:
                grid_arrays = field_grid_arrays(
                    solver.velocity.cpu().numpy()
                    if args.field_layout == "native-mac"
                    else velocity,
                    mask,
                    cell_origin,
                    args.spacing_mm / 1000,
                    pressure=None
                    if args.velocity_only_fields
                    else solver.pressure_pa.cpu().numpy(),
                    crop_points=position.cpu().numpy()[np.unique(faces)]
                    if args.crop_field_margins
                    else None,
                )
                np.savez_compressed(
                    output / filename,
                    time_s=float(stamp),
                    velocity_layout=(
                        "mac-lower-faces" if args.field_layout == "native-mac" else "cell-centered"
                    ),
                    interpolation_kernel=args.interpolation_kernel,
                    **grid_arrays,
                    source_position_m=position.cpu().numpy(),
                    source_triangles=faces,
                    source_group_ids=groups,
                )
                metrics["field_file"] = filename
            metrics["frame_wall_seconds"] = time.perf_counter() - frame_started
            report["steps"].append(metrics)
            report["wall_seconds"] = time.perf_counter() - started
            _write_json(output / "metrics.json", report)
            print(
                json.dumps(
                    {
                        "chamber": name,
                        "time_s": float(stamp),
                        "elapsed_s": report["wall_seconds"],
                        "wall_normal_rms_m_s": audit["wall_normal_rms_m_s"],
                        "port_error_ml_s": audit["port_flux_error_ml_s"],
                    }
                ),
                flush=True,
            )
        checkpoint = {
            "velocity": solver.velocity,
            "pressure_pa": solver.pressure_pa,
            "time_s": solver.time_s,
            "step_count": solver.step_count,
            "grid": report["grids"][name],
            "arguments": report["arguments"],
            "source_prepared_sha256": hashlib.sha256(
                (output / "prepared-boundary.npz").read_bytes()
            ).hexdigest(),
        }
        torch.save(checkpoint, output / f"checkpoint-{name}.pt")
        del solver
        torch.cuda.empty_cache()
    report["complete"] = True
    report["wall_seconds"] = time.perf_counter() - started
    _write_json(output / "metrics.json", report)
    return 0
