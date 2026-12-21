"""Bounded CUDA component pressure preflight on actual rounded angular-root geometry.

No whole-heart dynamics, hydraulic EOA, sealing certificate or beat is created. Reference geometry
is closed; open-start is an independent strained initial condition. Wall port caps close coverage
only and never exert forces.
"""

import argparse
import hashlib
import json
import os
import subprocess
import threading
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch

from cardioforger.components.leaflet_shell import BenchOptions, LeafletShell, ShellMesh
from cardioforger.components.shell_bench import (
    Orifice,
    default_args,
    extension_options,
    material,
)
from cardioforger.components.shell_wall_contact import NativeShellWall


def validate_step_count(duration_s, dt_s, replay_steps):
    if (
        not np.isfinite([duration_s, dt_s]).all()
        or duration_s <= 0
        or dt_s <= 0
        or type(replay_steps) is not int
        or replay_steps < 1
    ):
        raise ValueError("Positive finite duration/dt and integer replay block required")
    steps = round(duration_s / dt_s)
    if steps < 1 or abs(steps * dt_s - duration_s) > 1e-12 or steps % replay_steps:
        raise ValueError("Duration must be an exact positive multiple of replay substeps")
    return steps


def mesh_digest(mesh):
    digest = hashlib.sha256()
    for value in [mesh.vertices, mesh.triangles, mesh.fixed, mesh.thickness_scale]:
        array = np.ascontiguousarray(value)
        digest.update(str((array.shape, array.dtype.str)).encode())
        digest.update(array.tobytes())
    return digest.hexdigest()


def capped_inward_root(vertices, triangles):
    """Cap each actual boundary loop; preserve physical facets and flag caps false."""
    vertices, triangles = np.asarray(vertices), np.asarray(triangles)
    incidence = {}
    for tri in triangles:
        for a, b in zip(tri, np.roll(tri, -1), strict=True):
            incidence.setdefault(tuple(sorted((int(a), int(b)))), []).append((int(a), int(b)))
    if any(len(v) > 2 for v in incidence.values()):
        raise ValueError("Nonmanifold physical root")
    boundary = [v[0] for v in incidence.values() if len(v) == 1]
    remaining = set(boundary)
    points, faces = vertices.tolist(), triangles.tolist()
    while remaining:
        first = next(iter(remaining))
        loop, edge = [], first
        while True:
            if edge not in remaining:
                raise ValueError("Root boundary is not a directed simple loop")
            remaining.remove(edge)
            loop.append(edge)
            if edge[1] == first[0]:
                break
            following = [v for v in remaining if v[0] == edge[1]]
            if len(following) != 1:
                raise ValueError("Inconsistent root boundary winding")
            edge = following[0]
        center = len(points)
        points.append(vertices[[v[0] for v in loop]].mean(0).tolist())
        faces.extend([b, a, center] for a, b in loop)
    points, faces = np.asarray(points), np.asarray(faces, dtype=np.int64)
    corners = points[faces]
    volume = np.einsum("ij,ij->i", corners[:, 0], np.cross(corners[:, 1], corners[:, 2])).sum() / 6
    if volume == 0:
        raise ValueError("Zero enclosed root volume")
    if volume > 0:
        faces = faces[:, ::-1].copy()
    return points, faces, np.arange(len(faces)) < len(triangles)


def load_mesh(path, start, remesh_edge_mm=None):
    with np.load(path, allow_pickle=False) as saved:
        geometry = {key: saved[key].copy() for key in saved.files}
    if remesh_edge_mm is not None:
        from cardioforger.components.rounded_aortic_mechanical_geometry import (
            build_rounded_mechanical_geometry,
        )

        result = build_rounded_mechanical_geometry(
            geometry, target_edge_m=remesh_edge_mm / 1000, reference_reach_m=0.0
        )
        mesh = result["mesh"]
        mesh.start_vertices = (
            mesh.vertices.copy() if start == "closed" else result["open_positions_m"]
        )
    else:
        mesh = ShellMesh(
            geometry.get("leaflet_closed_vertices_m", geometry.get("reference_vertices_m")).copy(),
            geometry.get("sharedleaflet_triangles", geometry.get("triangles")).copy(),
            geometry["triangle_leaflet_ids"].copy(),
            geometry["fixed_mask"].copy(),
        )
        mesh.thickness_scale = geometry["vertex_thickness_m"] / 0.00045
        mesh.start_vertices = (
            mesh.vertices.copy()
            if start == "closed"
            else geometry.get("leaflet_open_vertices_m", geometry.get("open_vertices_m")).copy()
        )
    return geometry, mesh


def construct(path, start, dt, remesh_edge_mm=None, wall_candidates=128):
    geometry, mesh = load_mesh(path, start, remesh_edge_mm)
    args = default_args("aortic", "cuda:0", "v2r-img-ch4-root5")
    options = BenchOptions(
        thickness_m=args.thickness_m,
        dt_s=dt,
        damping_per_s=args.damping_per_s,
        edge_viscosity_per_s=args.edge_viscosity_per_s,
        contact_friction_per_s=args.contact_friction_per_s,
        contact_normal_damping_per_s=args.contact_normal_damping_per_s,
        wall_radius_m=None,
        wall_profile=None,
        **extension_options(args),
    )
    shell = LeafletShell(
        mesh, material("aortic", args), options, device="cuda:0", dtype=torch.float64
    )
    vertices, faces, physical = capped_inward_root(
        geometry["root_vertices_m"], geometry["root_triangles"]
    )
    wall = NativeShellWall(
        vertices,
        faces,
        physical,
        device="cuda:0",
        dtype=torch.float64,
        node_count=len(mesh.vertices),
        candidates=wall_candidates,
        closed_boundary=True,
    )
    shell.set_native_wall(wall)
    return shell, mesh


def snapshot(shell, x, v, elapsed, pressure):
    """CUDA raw surface metric before material det(C) clamp; never volume J."""
    corners = shell._corners(x)
    ds = torch.stack((corners[1] - corners[0], corners[2] - corners[0]), -1)
    deformation = ds @ shell.dm_inv
    metric = deformation.transpose(-1, -2) @ deformation
    det_c = metric[..., 0, 0] * metric[..., 1, 1] - metric[..., 0, 1] * metric[..., 1, 0]
    finite = bool(torch.isfinite(x).all() & torch.isfinite(v).all() & torch.isfinite(det_c).all())
    row = {
        "time_s": elapsed,
        "pressure_pa": pressure,
        "pressure_mmhg": pressure / 133.322,
        "finite": finite,
    }
    if not finite:
        return row, det_c.detach().cpu().numpy()
    stretch = torch.linalg.svdvals(deformation)
    area = 0.5 * torch.linalg.cross(ds[..., 0], ds[..., 1]).norm(dim=-1) / shell.ref_area
    energies = {}
    energy_finite = True
    for name in ("membrane_energy", "bending_energy", "contact_energy", "wall_energy"):
        value = getattr(shell, name)(x)
        number = float(value[0] if value.ndim else value)
        energy_finite &= np.isfinite(number)
        energies[name] = number if np.isfinite(number) else None
    row.update(
        raw_det_c_min=float(det_c.min()),
        raw_det_c_max=float(det_c.max()),
        area_ratio_min=float(area.min()),
        area_ratio_max=float(area.max()),
        principal_stretch_min=float(stretch.min()),
        principal_stretch_max=float(stretch.max()),
        max_speed_m_s=float(v.norm(dim=-1).max()),
        energy_j=energies,
        wall_cache_coverage=bool(shell.native_wall.candidate_coverage()),
    )
    row["finite"] &= bool(
        energy_finite
        and torch.isfinite(area).all()
        and torch.isfinite(stretch).all()
        and torch.isfinite(v.norm(dim=-1)).all()
    )
    return row, det_c.detach().cpu().numpy()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--geometry", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--duration-ms", type=float, default=0.1)
    parser.add_argument("--dts-us", type=float, nargs="+", default=[2, 1])
    parser.add_argument("--ramp-ms", type=float, default=10)
    parser.add_argument("--max-wall-seconds", type=float, default=120)
    parser.add_argument("--remesh-edge-mm", type=float)
    parser.add_argument("--rays-only", action="store_true")
    parser.add_argument("--skip-rays", action="store_true")
    parser.add_argument("--ray-radii-mm", type=float, nargs="+", default=[12.4, 16])
    parser.add_argument(
        "--wall-candidates", type=int, default=128, help="0 selects exact dense wall"
    )
    parser.add_argument("--steps-per-replay", type=int, default=1)
    parser.add_argument("--targets-mmhg", type=float, nargs="+", default=[0.0, -80.0])
    parser.add_argument("--diagnostic-interval-ms", type=float, default=0.0)
    parser.add_argument(
        "--starts", nargs="+", choices=["closed", "open"], default=["closed", "open"]
    )

    args = parser.parse_args()
    if args.duration_ms <= 0 or args.ramp_ms <= 0 or min(args.dts_us) <= 0:
        parser.error("Positive duration/ramp/timesteps required")
    for timestep in args.dts_us:
        validate_step_count(args.duration_ms / 1000, timestep * 1e-6, args.steps_per_replay)
    args.output.mkdir(parents=True, exist_ok=False)
    gpu = subprocess.check_output(
        [
            "nvidia-smi",
            "--query-gpu=index,uuid,memory.used,memory.free,utilization.gpu",
            "--format=csv",
        ],
        text=True,
    )
    (args.output / "gpu-before.csv").write_text(gpu)
    record = {
        "scope": __doc__,
        "geometry": str(args.geometry.resolve()),
        "geometry_sha256": hashlib.sha256(args.geometry.read_bytes()).hexdigest(),
        "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "conditions": [],
        "status": "running",
    }
    status = args.output / "pressure-review.json"

    def save():
        def clean(value):
            if isinstance(value, float) and not np.isfinite(value):
                return None
            if isinstance(value, dict):
                return {k: clean(v) for k, v in value.items()}
            if isinstance(value, list):
                return [clean(v) for v in value]
            return value

        status.write_text(json.dumps(clean(record), indent=2, allow_nan=False) + "\n")

    source_dir = args.output / "source"
    source_dir.mkdir()
    source_files = [
        Path(__file__),
        Path(__file__).with_name("leaflet_shell.py"),
        Path(__file__).with_name("shell_wall_contact.py"),
        Path(__file__).with_name("shell_bench.py"),
    ]
    record["source_snapshots"] = {}
    for source in source_files:
        target = source_dir / source.name
        target.write_bytes(source.read_bytes())
        record["source_snapshots"][source.name] = hashlib.sha256(target.read_bytes()).hexdigest()
    record["arguments"] = {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}
    save()
    stop_monitor = threading.Event()
    sampled_memory = []

    def monitor():
        with (args.output / "gpu-monitor.jsonl").open("x") as stream:
            while not stop_monitor.is_set():
                try:
                    result = subprocess.run(
                        [
                            "nvidia-smi",
                            "--query-compute-apps=pid,gpu_uuid,used_gpu_memory",
                            "--format=csv,noheader,nounits",
                        ],
                        capture_output=True,
                        text=True,
                        timeout=5,
                    )
                    stream.write(
                        json.dumps(
                            {
                                "unix": time.time(),
                                "returncode": result.returncode,
                                "stdout": result.stdout,
                                "stderr": result.stderr,
                            }
                        )
                        + "\n"
                    )
                    stream.flush()
                    for line in result.stdout.splitlines():
                        parts = [v.strip() for v in line.split(",")]
                        if len(parts) == 3 and parts[0] == str(os.getpid()):
                            sampled_memory.append(float(parts[2]))
                except Exception as error:
                    stream.write(json.dumps({"error": repr(error)}) + "\n")
                    stream.flush()
                stop_monitor.wait(0.5)

    thread = threading.Thread(target=monitor, daemon=True)
    thread.start()
    record["pid"] = os.getpid()
    record["cuda_visible_devices"] = os.environ.get("CUDA_VISIBLE_DEVICES")
    began = time.monotonic()
    for dt_us in args.dts_us:
        for start in args.starts:
            for target_mmhg in args.targets_mmhg:
                condition = {
                    "start": start,
                    "target_pressure_mmhg": target_mmhg,
                    "dt_us": dt_us,
                    "requested_duration_s": args.duration_ms / 1000,
                    "ramp_s": args.ramp_ms / 1000,
                    "rows": [],
                    "status": "initializing",
                }
                record["conditions"].append(condition)
                save()
                poses, raw_metrics = [], []
                shell = x = v = mesh = None
                unsafe_state = None
                condition["last_qualified_time_s"] = 0.0
                condition["coverage_passed_substeps"] = 0
                try:
                    shell, mesh = construct(
                        args.geometry,
                        start,
                        dt_us * 1e-6,
                        args.remesh_edge_mm,
                        None if args.wall_candidates == 0 else args.wall_candidates,
                    )
                    condition["mesh_sha256"] = mesh_digest(mesh)
                    condition["mesh_vertices"] = len(mesh.vertices)
                    condition["mesh_triangles"] = len(mesh.triangles)
                    condition["remesh_edge_mm"] = args.remesh_edge_mm
                    condition["geometry_kind"] = (
                        "mechanical_archive"
                        if "mechanical-geometry" in args.geometry.name
                        else "prototype_archive"
                    )
                    condition["material"] = asdict(shell.material)
                    condition["options"] = asdict(shell.options)
                    condition["unit_pressure_force_sum_n_per_pa"] = (
                        shell.pressure_forces(
                            shell.X64[None], torch.ones(1, device=shell.device, dtype=torch.float64)
                        )
                        .sum(1)[0]
                        .cpu()
                        .numpy()
                        .tolist()
                    )
                    x, v = shell.initial_state()
                    row, raw = snapshot(shell, x, v, 0.0, 0.0)
                    condition["rows"].append(row)
                    poses.append(x[0].cpu().numpy())
                    raw_metrics.append(raw[0])
                    if not args.skip_rays and "initial_closed_projected_rays" not in record:
                        closed = shell.X64[None]
                        rays = []
                        for radius_mm in args.ray_radii_mm:
                            for resolution in [160, 320]:
                                oracle = Orifice(shell, radius_mm / 1000, resolution=resolution)
                                tissue = float(oracle.area(closed)[0])
                                oracle.half_thickness.zero_()
                                midsurface = float(oracle.area(closed)[0])
                                rays.append(
                                    {
                                        "radius_mm": radius_mm,
                                        "footprint": "Nominal12.4mm inlet"
                                        if radius_mm == 12.4
                                        else "Secondary expanded root footprint",
                                        "resolution": resolution,
                                        "with_nominal_thickness_mm2": tissue * 1e6,
                                        "mid_surface_only_mm2": midsurface * 1e6,
                                    }
                                )
                        record["initial_closed_projected_rays"] = rays
                    if args.rays_only:
                        condition["status"] = "rays_only_no_dynamics"
                        save()
                        record["status"] = "complete"
                        save()
                        return
                    if not row["finite"] or row["raw_det_c_min"] <= 1e-12:
                        condition["status"] = "failed_initial_metric_or_energy"
                        save()
                        continue
                    run, x, v, p = shell.graph_runner(args.steps_per_replay)
                    steps = validate_step_count(
                        args.duration_ms / 1000, shell.options.dt_s, args.steps_per_replay
                    )
                    for step in range(0, steps, args.steps_per_replay):
                        elapsed = (step + args.steps_per_replay) * shell.options.dt_s
                        load = target_mmhg * 133.322 * min(elapsed / (args.ramp_ms / 1000), 1.0)
                        condition["attempted_time_s"] = elapsed
                        condition["attempted_pressure_pa"] = load
                        p.fill_(load)
                        run()
                        condition["coverage_passed_substeps"] += args.steps_per_replay
                        if args.diagnostic_interval_ms > 0 and step + args.steps_per_replay < steps:
                            sample_steps = validate_step_count(
                                args.diagnostic_interval_ms / 1000,
                                shell.options.dt_s,
                                args.steps_per_replay,
                            )
                            if (step + args.steps_per_replay) % sample_steps:
                                if time.monotonic() - began > args.max_wall_seconds:
                                    condition["status"] = "bounded_wall_budget_stop"
                                    break
                                continue
                        row, raw = snapshot(shell, x, v, elapsed, load)
                        row["preflight_qualified"] = bool(
                            row["finite"]
                            and row.get("raw_det_c_min", 0) > 1e-12
                            and row.get("max_speed_m_s", float("inf")) <= 100
                            and row.get("wall_cache_coverage", False)
                        )
                        condition["rows"].append(row)
                        poses.append(x[0].cpu().numpy())
                        raw_metrics.append(raw[0])
                        if row["preflight_qualified"]:
                            condition["last_qualified_time_s"] = elapsed
                        condition["progress_elapsed_s"] = elapsed
                        condition["progress_wall_s"] = time.monotonic() - began
                        if elapsed >= 0.001:
                            save()
                        if not row["preflight_qualified"]:
                            condition["failure_reason"] = (
                                "nonfinite"
                                if not row["finite"]
                                else (
                                    "material_metric_clamp"
                                    if row["raw_det_c_min"] <= 1e-12
                                    else "speed_guard_100m_s"
                                )
                            )
                            condition["status"] = "failed_numerical_preflight"
                            break
                        if time.monotonic() - began > args.max_wall_seconds:
                            condition["status"] = "bounded_wall_budget_stop"
                            break
                    else:
                        condition["status"] = "completed_short_window_not_convergence"
                    condition["sample_policy"] = (
                        "Rows/positions include attempted rejected endpoints; "
                        "accepted counts exclude unqualified endpoints."
                    )
                    condition["actual_duration_s"] = condition["rows"][-1]["time_s"]
                    force = shell.forces(
                        x,
                        torch.tensor(
                            [condition.get("attempted_pressure_pa", 0.0)],
                            device=shell.device,
                            dtype=torch.float64,
                        ),
                    )[:, ~shell.fixed]
                    condition["final_free_force_l2_n"] = float(force.norm())
                    condition["final_kinetic_energy_j"] = float(shell.kinetic_energy(v)[0])
                    if condition["status"] == "completed_short_window_not_convergence":
                        oracle = Orifice(shell, 0.0124, resolution=320)
                        condition["final_nominal_inlet_thickness_area_mm2"] = (
                            float(oracle.area(x)[0]) * 1e6
                        )
                        oracle.half_thickness.zero_()
                        condition["final_nominal_inlet_midsurface_area_mm2"] = (
                            float(oracle.area(x)[0]) * 1e6
                        )
                except Exception as error:
                    condition.update(status="failed_exception", error=repr(error))
                    if shell is not None and x is not None:
                        unsafe_state = x[0].detach().cpu().numpy()
                        try:
                            trial, _ = snapshot(
                                shell,
                                x,
                                v,
                                condition.get("attempted_time_s", 0.0),
                                condition.get("attempted_pressure_pa", 0.0),
                            )
                            condition["unaccepted_trial_diagnostic"] = {
                                **trial,
                                "scope": (
                                    "Unaccepted state after exception at attempted time/load; "
                                    "no accepted trajectory or trusted wall energy."
                                ),
                            }
                        except Exception as diagnostic_error:
                            condition["unaccepted_diagnostic_error"] = repr(diagnostic_error)

                finally:
                    folder = args.output / f"{start}-p{target_mmhg:g}-dt{dt_us:g}us"
                    folder.mkdir()
                    if poses:
                        np.savez_compressed(
                            folder / "states.npz",
                            positions_m=np.asarray(poses),
                            raw_det_c=np.asarray(raw_metrics),
                            triangles=mesh.triangles,
                            reference_vertices_m=mesh.vertices,
                            fixed=mesh.fixed,
                            unaccepted_state_m=np.array([])
                            if unsafe_state is None
                            else unsafe_state,
                        )
                    condition["accepted_mechanical_steps"] = round(
                        condition["last_qualified_time_s"] / (dt_us * 1e-6)
                    )
                    condition["actual_accepted_duration_s"] = condition["last_qualified_time_s"]
                    save()
                if time.monotonic() - began > args.max_wall_seconds:
                    stop_monitor.set()
                    thread.join(timeout=6)
                    record["own_gpu_sampled_peak_mib"] = max(sampled_memory, default=None)
                    record["status"] = "bounded_wall_budget_stop"
                    save()
                    return
    stop_monitor.set()
    thread.join(timeout=6)
    record["own_gpu_sampled_peak_mib"] = max(sampled_memory, default=None)
    record["status"] = "complete_component_preflight"
    record["wall_seconds"] = time.monotonic() - began
    record["limits"] = [
        "Surface metric det(C)/area only, not volume Jacobian or seal.",
        "Actual angular prescribed root; artificial caps exert no force.",
        (
            "Cross-cusp penalty excludes attached target triangles; "
            "no CCD/edge-edge/finite-thickness certificate."
        ),
        "Short stability does not establish closure convergence or timestep accuracy.",
    ]
    save()
    print(status)


if __name__ == "__main__":
    main()
