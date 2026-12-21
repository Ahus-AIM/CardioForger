"""One-way world shell coupling driven by the heart motion.

Hydraulics uses A_n. Only after a heart candidate converges do shells advance
with p_n along the two accepted support poses and produce A_(n+1). There is no
support prediction and no leaflet reaction load on the heart. The projected
annular aperture is a geometric surrogate, not effective hydraulic orifice area.
"""

import copy
import json
import math
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch

from cardioforger.components.leaflet_shell import (
    BenchOptions,
    LeafletShell,
    ShellMaterial,
    options_identity,
)
from cardioforger.components.shell_bench import Orifice
from cardioforger.components.shell_heart_valves import (
    AREA_INDEX,
    PRESSURE_INDEX,
    _frame_grid_index,
)
from cardioforger.valves.shell_identity import (
    shell_geometry_arrays,
    shell_geometry_identity,
)


def _cpu(value):
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().clone()
    if isinstance(value, dict):
        return {key: _cpu(item) for key, item in value.items()}
    return copy.deepcopy(value)


def _validate_initial_pose(source, reference, native_state):
    if source.shape != reference.shape:
        raise ValueError("Native source node shape differs from prepared reference")
    if native_state is None and not torch.allclose(source, reference, rtol=0, atol=1e-10):
        raise ValueError(
            "Native insertion requires the prepared reference pose; a different accepted "
            "pose needs an explicit mechanically relaxed native fork/checkpoint"
        )


def _annular_pose(entry, source):
    """Transport the reference annular frame using its actual source ring."""
    ring = (source[entry["ring_ids"]] * entry["ring_weights"][..., None]).sum(1)
    reference = entry["ring_reference"]
    a, b = reference.mean(0), ring.mean(0)
    u, _, vh = torch.linalg.svd((reference - a).T @ (ring - b))
    sign = torch.ones(3, dtype=source.dtype, device=source.device)
    sign[-1] = torch.linalg.det(u @ vh)
    rotation = (u * sign[None]) @ vh  # row-vector world transport
    return entry["reference_frame"] @ rotation, (entry["reference_center"] - a) @ rotation + b


class NativeShellHeartValves:
    """Native shell history; format 3 deliberately cannot ingest local v1/v2 states."""

    accepted_support_motion = True

    def __init__(
        self,
        device,
        *,
        bundle_path,
        source_positions_m,
        initial_time_s=0.0,
        valves=("aortic", "mitral"),
        modulus_factor=1.0,
        modulus_factors=None,
        leak_m2=0.3e-6,
        ramp_s=0.01,
        steps_per_replay=50,
        frame_every_s=0.004,
        automatic_frames=True,
        preset="v3",
        native_state=None,
    ):
        from cardioforger.components.native_shell_bundle import load_native_shell_bundle
        from cardioforger.components.shell_wall_contact import NativeShellWall

        self.device = torch.device(device)
        if self.device.type != "cuda":
            raise ValueError("Native shell mechanics requires CUDA")
        if steps_per_replay < 1 or frame_every_s <= 0 or ramp_s < 0 or leak_m2 < 0:
            raise ValueError("Invalid native shell cadence, ramp or leak")
        bundle = load_native_shell_bundle(bundle_path)
        if bundle.metadata.get("preset") != preset:
            raise ValueError("Native bundle preset differs from requested shell preset")
        source = self._source(source_positions_m)
        reference = torch.as_tensor(
            bundle.reference_source_nodes_m, dtype=torch.float64, device=self.device
        )
        _validate_initial_pose(source, reference, native_state)
        self.leak, self.ramp_s, self.frame_every_s = leak_m2, ramp_s, frame_every_s
        self.automatic_frames = bool(automatic_frames)
        self.preset = preset
        self.modulus_factors = {name: modulus_factor for name in valves}
        self.modulus_factors.update(modulus_factors or {})
        self.valves = {}
        for name in valves:
            prepared = bundle.valves[name]
            options = BenchOptions(**prepared.options)
            if options.wall_radius_m is not None:
                raise ValueError("Native bundle must disable the bench cylindrical wall")
            shell = LeafletShell(
                prepared.mesh,
                ShellMaterial(**prepared.material),
                options,
                device=self.device,
                modulus_factors=[self.modulus_factors[name]],
                moving_supports=True,
            )
            wall = NativeShellWall(
                bundle.reference_source_nodes_m,
                np.asarray(bundle.closed_wall_triangles)[:, [0, 2, 1]],
                bundle.physical_face_mask,
                device=self.device,
                dtype=shell.dtype,
                node_count=len(shell.X64),
                batch=1,
                closed_boundary=True,
            )
            shell.set_native_wall(wall)
            run, x, v, pressure = shell.graph_runner(steps_per_replay)
            # A separate one-step graph handles non-block-multiple accepted intervals.
            run_one, one_x, one_v, one_pressure = shell.graph_runner(1)
            ring_local = (
                prepared.annulus_reference_points_m - prepared.annulus_center_m
            ) @ np.asarray(prepared.annulus_frame_rows).T
            radius = float(np.linalg.norm(ring_local[:, :2], axis=1).max())
            self.valves[name] = {
                "shell": shell,
                "mesh": prepared.mesh,
                "wall": wall,
                "run": run,
                "x": x,
                "v": v,
                "pressure": pressure,
                "run_one": run_one,
                "one_x": one_x,
                "one_v": one_v,
                "one_pressure": one_pressure,
                "steps_per_replay": steps_per_replay,
                "fixed_bindings": prepared.fixed_bindings.device(
                    device=self.device, reference_source_nodes_m=bundle.reference_source_nodes_m
                ),
                "anchor_bindings": None
                if prepared.anchor_bindings is None
                else prepared.anchor_bindings.device(
                    device=self.device, reference_source_nodes_m=bundle.reference_source_nodes_m
                ),
                "fixed_ids": torch.as_tensor(prepared.fixed_vertex_ids, device=self.device),
                "ring_ids": torch.as_tensor(
                    prepared.annulus_source_node_ids, dtype=torch.long, device=self.device
                ),
                "ring_weights": torch.as_tensor(
                    prepared.annulus_source_weights, dtype=torch.float64, device=self.device
                ),
                "ring_reference": torch.as_tensor(
                    prepared.annulus_reference_points_m, dtype=torch.float64, device=self.device
                ),
                "reference_center": torch.as_tensor(
                    prepared.annulus_center_m, dtype=torch.float64, device=self.device
                ),
                "reference_frame": torch.as_tensor(
                    prepared.annulus_frame_rows, dtype=torch.float64, device=self.device
                ),
                "orifice": Orifice(
                    shell,
                    radius,
                    frame=prepared.annulus_frame_rows,
                    center=prepared.annulus_center_m,
                ),
                "frames": [],
                "anchor_frames": [],
                "frame_times": [],
            }
        self.geometry_identities = {
            name: shell_geometry_identity(
                shell_geometry_arrays(entry["mesh"], entry["shell"].vertex_thickness.cpu().numpy())
            )
            for name, entry in self.valves.items()
        }
        self.initialization_provenance = copy.deepcopy(bundle.metadata.get("initialization"))
        self.physical_configuration = {
            "schema": "native-shell-heart-physical-configuration-v1",
            "bundle_fingerprint": bundle.fingerprint,
            "initialization_provenance": self.initialization_provenance,
            "geometry_identities": self.geometry_identities,
            "preset": preset,
            "modulus_factors": self.modulus_factors,
            "leak_m2": leak_m2,
            "ramp_s": ramp_s,
            "contact_refresh_steps": steps_per_replay,
            "coupling": "one-way-accepted-endpoint-linear-supports-pressure-lag",
            "initialization": (
                "new prepared-reference history; zero velocity and zero applied pressure; "
                "distinct preset start may contain initial internal strain; "
                "not equilibrated preload"
            ),
            "wall": "native-closed-source-inward-group0-contact-only",
            "valves": {
                name: {
                    "material": asdict(entry["shell"].material),
                    "options": options_identity(entry["shell"].options),
                    "wall_identity": entry["wall"].reference_identity,
                }
                for name, entry in self.valves.items()
            },
        }
        self.elapsed_s = 0.0
        self.accepted_time_s = float(initial_time_s)
        self.accepted_source_positions_m = source.clone()
        self.accepted_pressure = torch.zeros(3, dtype=torch.float64, device=self.device)
        self.rows = []
        self.last_report = None
        self.areas = torch.full((2,), float("nan"), dtype=torch.float64, device=self.device)
        self._trial = None
        self._snapshot = None
        self._measure(source)
        if native_state is not None:
            self.load_state_dict(native_state, initial_time_s)
            if not torch.equal(source, self.accepted_source_positions_m):
                raise ValueError(
                    "Native restart heart pose differs from saved accepted source pose"
                )

    def _source(self, value):
        if not isinstance(value, torch.Tensor) or value.device != self.device:
            raise ValueError(
                "Accepted native source positions must be a tensor on the shell CUDA device"
            )
        if value.ndim != 2 or value.shape[1] != 3 or not torch.isfinite(value).all():
            raise ValueError("Accepted native source positions must be finite (N,3)")
        return value.detach().to(torch.float64)

    def _measure(self, source):
        for name, entry in self.valves.items():
            frame, center = _annular_pose(entry, source)
            entry["orifice"].set_measurement_frame(frame, center)
            self.areas[AREA_INDEX[name]] = entry["orifice"].area(entry["x"])[0].clamp_min(self.leak)
        if any(not torch.isfinite(self.areas[AREA_INDEX[name]]) for name in self.valves):
            raise FloatingPointError("Nonfinite native shell aperture")

    def _capture(self):
        return {
            "valves": {
                name: {
                    "x": entry["x"].clone(),
                    "v": entry["v"].clone(),
                    "pressure": entry["pressure"].clone(),
                    "support": entry["shell"].support_motion_state(),
                    "wall": entry["wall"].state_dict(),
                    "candidates": entry["shell"].candidates.clone(),
                    "candidate_valid": entry["shell"].candidate_valid.clone(),
                    "frame_count": len(entry["frames"]),
                }
                for name, entry in self.valves.items()
            },
            "areas": self.areas.clone(),
            "elapsed_s": self.elapsed_s,
            "accepted_time_s": self.accepted_time_s,
            "source": self.accepted_source_positions_m.clone(),
            "accepted_pressure": None
            if self.accepted_pressure is None
            else self.accepted_pressure.clone(),
            "row_count": len(self.rows),
            "last_row": list(self.rows[-1]) if self.rows else None,
            "last_report": copy.deepcopy(self.last_report),
        }

    def _restore(self, state):
        for name, entry in self.valves.items():
            saved = state["valves"][name]
            for key in ("x", "v", "pressure"):
                entry[key].copy_(saved[key].to(self.device))
            entry["shell"].load_support_motion_state(saved["support"])
            entry["wall"].load_state_dict(saved["wall"])
            for key in ("candidates", "candidate_valid"):
                getattr(entry["shell"], key).copy_(saved[key].to(self.device))
            for key in ("frames", "anchor_frames", "frame_times"):
                del entry[key][saved["frame_count"] :]
        self.areas.copy_(state["areas"].to(self.device))
        self.elapsed_s = state["elapsed_s"]
        self.accepted_time_s = state["accepted_time_s"]
        self.accepted_source_positions_m = state["source"].to(self.device).clone()
        pressure = state["accepted_pressure"]
        self.accepted_pressure = None if pressure is None else pressure.to(self.device).clone()
        del self.rows[state["row_count"] :]
        if self.rows and state.get("last_row") is not None:
            self.rows[-1] = list(state["last_row"])
        self.last_report = copy.deepcopy(state["last_report"])
        for entry in self.valves.values():
            frame, center = _annular_pose(entry, self.accepted_source_positions_m)
            entry["orifice"].set_measurement_frame(frame, center)

    def capture_trial_state(self):
        """Outer heart transaction ownership, including a previously attempted trial."""
        return {
            "current": self._capture(),
            "trial": copy.deepcopy(self._trial),
            "snapshot": copy.deepcopy(self._snapshot),
        }

    def restore_trial_state(self, state):
        self._restore(state["current"])
        self._trial = copy.deepcopy(state["trial"])
        self._snapshot = copy.deepcopy(state["snapshot"])

    def begin_step(self, previous_accepted_pressure, dt_s, time_s, source_positions_m):
        """Return A_n, with no mechanics; repeated begin restores the original trial."""
        if self._trial is not None and math.isclose(time_s, self._trial["time_s"], abs_tol=1e-12):
            self._restore(self._snapshot)
        elif not math.isclose(time_s, self.accepted_time_s, rel_tol=0, abs_tol=1e-12):
            raise ValueError("Native shell begin must use the current accepted time")
        source = self._source(source_positions_m)
        if not torch.equal(source, self.accepted_source_positions_m):
            raise ValueError("Native begin source pose differs from the accepted shell forcing")
        pressure = previous_accepted_pressure.detach().to(self.device, torch.float64)
        if pressure.shape != (3,) or not torch.isfinite(pressure).all():
            raise ValueError("Native shell accepted pressure requires three finite values")
        if not math.isfinite(dt_s) or dt_s <= 0:
            raise ValueError("Native shell interval must be positive and finite")
        for entry in self.valves.values():
            micro = entry["shell"].options.dt_s
            if not math.isclose(dt_s, round(dt_s / micro) * micro, rel_tol=1e-10, abs_tol=1e-15):
                raise ValueError(
                    "Native interval must be an integral number of configured shell microsteps"
                )
        if self._trial is None or not math.isclose(time_s, self._trial["time_s"], abs_tol=1e-12):
            self._snapshot = self._capture()
        self._trial = {
            "time_s": float(time_s),
            "dt_s": float(dt_s),
            "pressure": pressure.clone(),
            "finished": False,
        }
        return self.areas.clone()

    def _advance_entry(self, entry, load, dt_s):
        """Cover exactly dt_s, keeping the preset maximum microstep unchanged."""
        shell = entry["shell"]
        micro = shell.options.dt_s
        count = round(dt_s / micro)
        if not math.isclose(dt_s, count * micro, rel_tol=1e-10, abs_tol=1e-15):
            raise ValueError(
                "Native interval must be an integral number of configured shell microsteps"
            )
        block = entry["steps_per_replay"]
        done = 0.0

        def pressure_at(end):
            weight = (
                1.0
                if self.ramp_s == 0
                else 0.5 * (1 - math.cos(math.pi * min((self.elapsed_s + end) / self.ramp_s, 1.0)))
            )
            return load * weight

        for _ in range(count // block):
            done += micro * block
            entry["pressure"].copy_(pressure_at(done).reshape(1))
            entry["run"]()
        for _ in range(count % block):
            done += micro
            entry["one_x"].copy_(entry["x"])
            entry["one_v"].copy_(entry["v"])
            entry["one_pressure"].copy_(pressure_at(done).reshape(1))
            entry["run_one"]()
            entry["x"].copy_(entry["one_x"])
            entry["v"].copy_(entry["one_v"])
        entry["pressure"].copy_(pressure_at(dt_s).reshape(1))
        if not torch.isfinite(entry["x"]).all() or not torch.isfinite(entry["v"]).all():
            raise FloatingPointError("Nonfinite native shell mechanics")

    def finish_step(self, accepted_source_positions_m):
        """Advance over the same interval using its accepted endpoint, return A_(n+1)."""
        if self._trial is None or self._trial["finished"]:
            raise RuntimeError("Native finish requires one unfinished begin_step")
        end = self._source(accepted_source_positions_m)
        start = self.accepted_source_positions_m
        if end.shape != start.shape:
            raise ValueError("Native accepted source node count changed")
        dt_s = self._trial["dt_s"]
        velocity = (end - start) / dt_s
        used = self.areas.clone()
        for name, entry in self.valves.items():
            shell = entry["shell"]
            fixed = entry["fixed_bindings"].kinematics(start)
            # Endpoint positions define a linear path, including nonlinear normal-offset bindings.
            fixed_end = entry["fixed_bindings"].kinematics(end)
            fixed_v = (fixed_end - fixed) / dt_s
            positions = shell._support_positions.clone()
            rates = torch.zeros_like(positions)
            positions[entry["fixed_ids"]] = fixed
            rates[entry["fixed_ids"]] = fixed_v
            anchors = shell._anchor_positions.clone()
            anchor_end = anchors.clone()
            anchor_v = torch.zeros_like(anchors)
            if entry["anchor_bindings"] is not None:
                anchors = entry["anchor_bindings"].kinematics(start)
                anchor_end = entry["anchor_bindings"].kinematics(end)
                anchor_v = (anchor_end - anchors) / dt_s
            _, center = _annular_pose(entry, start)
            _, center_end = _annular_pose(entry, end)
            shell.set_support_motion(
                fixed_positions=positions,
                fixed_velocities=rates,
                chord_anchors=anchors,
                chord_velocities=anchor_v,
                frame_velocity=(center_end - center) / dt_s,
                center=center,
            )
            entry["wall"].set_motion(start, velocity)
            self._advance_entry(entry, self._trial["pressure"][PRESSURE_INDEX[name]], dt_s)
            # Land on the exact accepted support endpoints rather than accumulated clock drift.
            positions[entry["fixed_ids"]] = fixed_end
            shell.set_support_motion(
                fixed_positions=positions,
                fixed_velocities=rates,
                chord_anchors=anchor_end,
                chord_velocities=anchor_v,
                frame_velocity=(center_end - center) / dt_s,
                center=center_end,
            )
            entry["x"][:, entry["fixed_ids"]] = fixed_end.to(entry["x"].dtype)
            entry["wall"].set_motion(end, velocity)
        self._measure(end)
        time_s = self._trial["time_s"]
        self.rows.append(
            [
                time_s + dt_s,
                *self._trial["pressure"].tolist(),
                *used.tolist(),
                *self.areas.tolist(),
                0.0,
            ]
        )
        self.elapsed_s += dt_s
        self.accepted_time_s = time_s + dt_s
        self.accepted_source_positions_m = end.clone()
        self.accepted_pressure = self._trial["pressure"].clone()
        self._trial["finished"] = True
        if self.automatic_frames and (
            _frame_grid_index(self.accepted_time_s, self.frame_every_s)
            > _frame_grid_index(time_s, self.frame_every_s)
        ):
            self.record_accepted_frame(self.accepted_time_s)
        self.last_report = {
            "accepted_shell_area_m2_av_mv": self.areas.detach().cpu().tolist(),
            "raw_shell_area_m2_av_mv": used.detach().cpu().tolist(),
            "area_time_s": time_s,
            "geometry_time_s": time_s + dt_s,
            "coordinate_system": "world",
            "support_motion": "accepted-endpoint-linear",
            "coupling": "one-way prescribed supports; no heart reaction load",
            "aperture": "axial projected annular surrogate; not hydraulic EOA",
        }
        return self.areas.clone()

    def record_accepted_frame(self, time_s):
        """Export the current accepted boundary once, on the actual heart export clock.

        Initial poses have no accepted-step row: callers may supply a native
        initial checkpoint to readers instead. Recording is output cadence only.
        """
        if self._trial is not None and not self._trial["finished"]:
            raise RuntimeError("Cannot export native geometry during a pending trial")
        if not math.isfinite(time_s) or not math.isclose(
            time_s, self.accepted_time_s, rel_tol=0, abs_tol=1e-12
        ):
            raise ValueError("Native export requires the current accepted clock")
        if not self.rows or not math.isclose(self.rows[-1][0], time_s, rel_tol=0, abs_tol=1e-12):
            raise ValueError(
                "Native export requires an accepted-step row; use an initial checkpoint"
            )
        if self.rows[-1][-1] == 1.0:
            if any(
                not entry["frame_times"] or entry["frame_times"][-1] != self.accepted_time_s
                for entry in self.valves.values()
            ):
                raise RuntimeError("Native recorded frame clocks are inconsistent")
            return
        for entry in self.valves.values():
            entry["frames"].append(entry["x"][0].detach().float().cpu().numpy().copy())
            entry["anchor_frames"].append(
                entry["shell"]._anchor_positions.detach().cpu().numpy().copy()
            )
            entry["frame_times"].append(self.accepted_time_s)
        self.rows[-1][-1] = 1.0

    def state_dict(self, time_s, *, accepted_pressure_pa_mv_tv_av=None):
        """Save an accepted boundary, including the original boundary during a retry."""
        if self._trial is not None and math.isclose(time_s, self._trial["time_s"], abs_tol=1e-12):
            state = self._snapshot
        elif math.isclose(time_s, self.accepted_time_s, rel_tol=0, abs_tol=1e-12):
            state = self._capture()
        else:
            raise ValueError("Native checkpoint time is not an accepted boundary")
        state = _cpu(state)
        if accepted_pressure_pa_mv_tv_av is not None:
            pressure = _cpu(accepted_pressure_pa_mv_tv_av)
            if pressure.shape != (3,) or not torch.isfinite(pressure).all():
                raise ValueError("Native checkpoint pressure requires three finite values")
            state["accepted_pressure"] = pressure
        if state["accepted_pressure"] is None:
            raise ValueError("Native checkpoint requires accepted pressure history")
        return {
            "format": 3,
            "time_s": float(time_s),
            "physical_configuration": copy.deepcopy(self.physical_configuration),
            "state": state,
        }

    def load_state_dict(self, data, time_s):
        if data.get("format") != 3:
            raise ValueError(
                "Native history requires format 3; local histories need an explicit native fork"
            )
        if data.get("physical_configuration") != self.physical_configuration:
            raise ValueError("Native geometry, binding, wall or physical configuration differs")
        if not math.isclose(data["time_s"], time_s, rel_tol=0, abs_tol=1e-12):
            raise ValueError("Native checkpoint and heart time differ")
        state = data["state"]
        if set(state["valves"]) != set(self.valves):
            raise ValueError("Native checkpoint valve set differs")
        if not math.isclose(state["accepted_time_s"], time_s, rel_tol=0, abs_tol=1e-12):
            raise ValueError("Native checkpoint forcing clock differs")
        pressure = state["accepted_pressure"]
        if pressure is None or pressure.shape != (3,) or not torch.isfinite(pressure).all():
            raise ValueError("Native checkpoint lacks finite accepted pressure")
        source = state["source"]
        if (
            source.shape != self.accepted_source_positions_m.shape
            or not torch.isfinite(source).all()
        ):
            raise ValueError("Native checkpoint accepted source pose is invalid")
        if not math.isfinite(state["elapsed_s"]) or state["elapsed_s"] < 0:
            raise ValueError("Native checkpoint elapsed forcing clock is invalid")
        current = self._capture()

        def validate_tensors(saved, expected, key=None):
            if isinstance(expected, torch.Tensor):
                if not isinstance(saved, torch.Tensor) or saved.shape != expected.shape:
                    raise ValueError("Native checkpoint tensor layout differs")
                if saved.dtype != expected.dtype:
                    raise ValueError("Native checkpoint tensor dtype differs")
                if saved.is_floating_point():
                    # +inf means exact all-wall-face cache coverage, not invalid physics.
                    valid = (
                        (not torch.isnan(saved).any() and (saved >= 0).all())
                        if key == "margin"
                        else torch.isfinite(saved).all()
                    )
                    if not valid:
                        raise ValueError("Native checkpoint contains nonfinite mechanics")
            elif isinstance(expected, dict):
                if not isinstance(saved, dict) or set(saved) != set(expected):
                    raise ValueError("Native checkpoint buffer layout differs")
                for key in expected:
                    validate_tensors(saved[key], expected[key], key)

        validate_tensors(state["valves"], current["valves"])
        for name in self.valves:
            if not torch.isfinite(state["areas"][AREA_INDEX[name]]):
                raise ValueError("Native checkpoint accepted area is invalid")
        self._restore(state)
        # Export history starts with this continuation; clocks/physical histories do not reset.
        self.rows = []
        self._trial = None
        self._snapshot = None

    def finalize(self, output):
        output = Path(output)
        output.mkdir(parents=True, exist_ok=True)
        rows = np.asarray(self.rows, dtype=float).reshape(-1, 9)
        summary = {
            "geometry_format": 1,
            "coordinate_system": "world",
            "geometry_identities": self.geometry_identities,
            "physical_configuration": self.physical_configuration,
            "valves": list(self.valves),
            "preset": self.preset,
            "modulus_factors": self.modulus_factors,
            "leak_m2": self.leak,
            "steps": len(rows),
            "area_semantics": "axial annular projected aperture surrogate; not EOA",
            "coupling": "A_n used by hydraulics; A_n+1 measured after accepted support motion",
            "columns": [
                "t_s",
                "p_mv_pa",
                "p_tv_pa",
                "p_av_pa",
                "used_area_av_m2",
                "used_area_mv_m2",
                "area_av_m2",
                "area_mv_m2",
                "frame",
            ],
        }
        arrays = {"series": rows}
        for name, entry in self.valves.items():
            arrays[f"{name}_frames"] = np.asarray(entry["frames"]).reshape(
                -1, len(entry["mesh"].vertices), 3
            )
            arrays[f"{name}_chord_anchor_frames_m"] = np.asarray(entry["anchor_frames"]).reshape(
                len(entry["anchor_frames"]), len(entry["mesh"].chord_anchors), 3
            )
            arrays[f"{name}_frame_times_s"] = np.asarray(entry["frame_times"])
            arrays.update(
                {
                    f"{name}_{key}": value
                    for key, value in shell_geometry_arrays(
                        entry["mesh"], entry["shell"].vertex_thickness.cpu().numpy()
                    ).items()
                }
            )
        (output / "shell-valves.json").write_text(json.dumps(summary, indent=1) + "\n")
        np.savez_compressed(output / "shell-valves.npz", **arrays)
        return summary
