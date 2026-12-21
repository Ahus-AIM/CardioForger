"""Shell-leaflet valves as a lagged side model of the coupled heart (experimental)."""

import json
import math
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch

from cardioforger.components.leaflet_shell import options_identity
from cardioforger.components.shell_bench import Orifice, build, default_args, make_runner
from cardioforger.valves.shell_identity import (
    shell_geometry_arrays,
    shell_geometry_identity,
)

# Index of each valve's local pressure in the coupled leaflet_pressure (mv, tv, av[, pv])
# and of its area in the hydraulics order (av, mv[, tv, pv]).
PRESSURE_INDEX = {"aortic": 2, "mitral": 0, "tricuspid": 1, "pulmonary": 3}
AREA_INDEX = {"aortic": 0, "mitral": 1, "tricuspid": 2, "pulmonary": 3}
RIGHT_VALVES = ("tricuspid", "pulmonary")
# Series row: [t, p_mv, p_tv, p_av, area_av, area_mv, frame]; with the right shells
# [t, p_mv, p_tv, p_av, area_av, area_mv, p_pv, area_tv, area_pv, frame].
LEFT_COLUMNS = ["t_s", "p_mv_pa", "p_tv_pa", "p_av_pa", "area_av_m2", "area_mv_m2", "frame"]
RIGHT_COLUMNS = [*LEFT_COLUMNS[:6], "p_pv_pa", "area_tv_m2", "area_pv_m2", "frame"]


def without_right_valves(configuration):
    """The AV/MV part of a physical configuration (checkpoint fork comparison)."""
    left = json.loads(json.dumps(configuration))
    left.pop("right_valves", None)
    for key in ("geometry_identities", "modulus_factors", "valves"):
        for name in RIGHT_VALVES:
            left.get(key, {}).pop(name, None)
    return left


def registration_frame(definition, source):
    """(frame (3,3), center (3,)) of the rigid annular registration of the local shell
    template (``shell_frames.registered_shell_positions``): world = local @ frame + center."""
    source = np.asarray(source, dtype=np.float64)
    ids, weights = definition.annulus.source_node_ids, definition.annulus.weights
    reference = (definition.reference_source_nodes_m[ids] * weights[..., None]).sum(1)
    target = (source[ids] * weights[..., None]).sum(1)
    a, b = reference - reference.mean(0), target - target.mean(0)
    u, _, vh = np.linalg.svd(a.T @ b)
    rotation = u @ np.diag([1, 1, np.linalg.det(u @ vh)]) @ vh
    annulus = definition.vertices_m[definition.annulus.vertex_ids]
    normal = definition.pressure_normal / np.linalg.norm(definition.pressure_normal)
    x = np.linalg.svd(annulus - annulus.mean(0), full_matrices=False)[2][0]
    x = x - np.dot(x, normal) * normal
    x /= np.linalg.norm(x)
    x *= 1 if x[np.argmax(abs(x))] >= 0 else -1
    frame = np.stack((x, np.cross(normal, x), normal)) @ rotation
    center = target.mean(0) + (annulus.mean(0) - reference.mean(0)) @ rotation
    return frame, center


def papillary_roots_local(definition, source):
    """Prepared papillary-tip proxies (source-node attachments) in the local template frame."""
    source = np.asarray(source, dtype=np.float64)
    roots = definition.roots
    displacement = (
        (source[roots.source_node_ids] - definition.reference_source_nodes_m[roots.source_node_ids])
        * roots.weights[..., None]
    ).sum(1)
    world = definition.vertices_m[roots.vertex_ids] + displacement
    frame, center = registration_frame(definition, source)
    return (world - center) @ frame.T


def _sha256_json(value):
    import hashlib

    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def _frame_grid_index(time_s, interval_s):
    """Classify an export boundary despite accumulated floating clock roundoff."""
    index = time_s / interval_s
    nearest = round(index)
    if math.isclose(index, nearest, rel_tol=1e-10, abs_tol=1e-10):
        index = nearest
    return math.floor(index)


class ShellHeartValves:
    # Left-only defaults (also for adapters/tests that build the object without __init__).
    left_ring_refit = False
    ring_mitral = True
    right_static = None
    right_valves_directory = None
    right_fork = None
    _valve_streams = None
    _right_executor = None

    def __init__(
        self,
        device,
        *,
        valves=("aortic", "mitral"),
        modulus_factor=1.0,
        modulus_factors=None,
        leak_m2=0.3e-6,
        ramp_s=0.01,
        steps_per_replay=50,
        frame_every_s=0.004,
        preset="v1",
        executor="graph",
        papillary_follow=None,
        placement=None,
        aortic_attachment_refit=None,
        aortic_root_profile=None,
        aortic_geometry=None,
        aortic_prepared_definition=None,
        aortic_graph_dtype="float64",
        aortic_steps_per_replay=1,
        aortic_wall_candidates=128,
        aortic_wall_execution="reference",
        aortic_force_execution="reference",
        right_valves_directory=None,
        left_ring_refit=False,
        ring_mitral=True,
    ):
        self.device = torch.device(device)
        self.left_ring_refit = bool(left_ring_refit)
        self.ring_mitral = bool(ring_mitral) and self.left_ring_refit
        if self.left_ring_refit and (
            right_valves_directory is None
            or tuple(valves) != ("aortic", "mitral")
            or aortic_geometry is not None
            or placement
            or aortic_attachment_refit is not None
            or aortic_root_profile is not None
            or papillary_follow is not None
        ):
            raise ValueError(
                "Ring-refit AV/MV shells come from the prepared ring-valve directory (with the "
                "right shells); frozen AV geometry, placement, refit, root profile and "
                "papillary follow do not apply"
            )
        if right_valves_directory is not None and (
            tuple(valves) != ("aortic", "mitral")
            or (aortic_geometry is None and not self.left_ring_refit)
        ):
            raise ValueError("Right shells require the rounded AV and the MV shells")
        self.leak = leak_m2
        self.ramp_s = ramp_s
        self.frame_every_s = frame_every_s
        self.valves = {}
        names = (*valves, *(RIGHT_VALVES if right_valves_directory is not None else ()))
        factors = {valve: modulus_factor for valve in names}
        factors.update({k: v for k, v in (modulus_factors or {}).items() if k in names})
        self.modulus_factors = factors
        self.preset = preset
        # Execution policy only: not part of the physical configuration identity.
        self.executor = executor
        self.rounded_static = None
        rounded_prepared_identity = None
        if aortic_geometry is not None and aortic_prepared_definition is not None:
            from cardioforger.components.shell_rounded_input import (
                prepared_rounded_identity,
            )

            rounded_prepared_identity = prepared_rounded_identity(aortic_prepared_definition)
        if aortic_geometry is not None:
            if (
                "aortic" not in valves
                or aortic_attachment_refit is not None
                or aortic_root_profile is not None
            ):
                raise ValueError(
                    "Rounded aortic input requires AV and excludes old refit/root profile"
                )
            if type(aortic_steps_per_replay) is not int or aortic_steps_per_replay < 1:
                raise ValueError("Rounded aortic replay block must be positive integer")
        self.aortic_attachment_refit = None
        if aortic_attachment_refit is not None:
            from cardioforger.valves.shell_annular_refit import (
                load_annular_refit,
                positive_roll_matrix,
            )

            self.aortic_attachment_refit = load_annular_refit(aortic_attachment_refit)
            correction = (placement or {}).get("aortic", {})
            expected = positive_roll_matrix(self.aortic_attachment_refit["template_roll_deg"])
            if not np.allclose(correction.get("rotation", np.eye(3)), expected, rtol=0, atol=1e-12):
                raise ValueError("Annular refit requires its recorded positive template roll")
            if np.any(np.asarray(correction.get("translation_m", [0, 0, 0])) != 0):
                raise ValueError("Annular refit requires the native annular center")
        ring_arrays = None
        if self.left_ring_refit:
            from cardioforger.core.right_valves_prepare import load_right_valves

            ring_arrays, _ = load_right_valves(right_valves_directory)
            if not {"mitral", "aortic"} <= set(ring_arrays):
                raise ValueError("Ring-valve directory lacks the refit mitral/aortic shells")
        for valve in valves:
            args = default_args(valve, str(self.device), preset)
            args.steps_per_replay = steps_per_replay
            if valve == "aortic":
                args.aortic_attachment_refit = self.aortic_attachment_refit
                if aortic_root_profile is not None:
                    args.aortic_root_profile = str(aortic_root_profile)
            rounded = valve == "aortic" and (aortic_geometry is not None or self.left_ring_refit)
            block = aortic_steps_per_replay if rounded else steps_per_replay
            if ring_arrays is not None:
                from cardioforger.components.shell_right_valves import (
                    build_pulmonary,
                    build_ring_mitral,
                )

                if valve == "mitral" and not self.ring_mitral:
                    shell, mesh, info = build(valve, args, [factors[valve]])
                elif valve == "mitral":
                    shell, mesh, info = build_ring_mitral(
                        ring_arrays["mitral"], args, factors[valve]
                    )
                else:
                    shell, mesh, info, self.rounded_static = build_pulmonary(
                        ring_arrays["aortic"],
                        args,
                        factors[valve],
                        dtype=aortic_graph_dtype,
                        wall_candidates=aortic_wall_candidates,
                        wall_execution=aortic_wall_execution,
                        force_execution=aortic_force_execution,
                        valve="aortic",
                    )
                    info["rounded_geometry"]["root_frame_policy"] = (
                        "ring-35-bound root, cusps by root-cage mean-value coordinates"
                    )
            elif rounded:
                from cardioforger.components.shell_rounded_input import build_rounded_input

                shell, mesh, info, self.rounded_static = build_rounded_input(
                    aortic_geometry,
                    args,
                    factors[valve],
                    placement,
                    aortic_graph_dtype,
                    aortic_wall_candidates,
                    wall_execution=aortic_wall_execution,
                    force_execution=aortic_force_execution,
                )
            else:
                shell, mesh, info = build(valve, args, [factors[valve]])
            run, x, v, pressure = make_runner(shell, block, "graph" if rounded else executor)
            tail = make_runner(shell, 1, "graph") if rounded and block != 1 else None
            self.valves[valve] = {
                "shell": shell,
                "mesh": mesh,
                "info": info,
                "run": run,
                "x": x,
                "v": v,
                "pressure": pressure,
                "orifice": Orifice(shell, info.get("orifice_radius_m", args.annulus_radius_m)),
                "replay_s": args.dt_s * block,
                **(
                    {
                        "rounded": True,
                        "block_steps": block,
                        "tail": tail,
                        "wall_snapshot": shell.native_wall.state_dict(),
                    }
                    if rounded
                    else {}
                ),
                "snapshot": (x.clone(), v.clone()),
                "frames": [],
            }
        self.right_static = None
        self.right_valves_directory = None
        self._valve_streams = None
        if right_valves_directory is not None:
            if self.device.type != "cuda":
                raise ValueError("Right shells run on a CUDA side stream")
            self._valve_streams = {
                name: torch.cuda.Stream(device=self.device)
                for name in ("aortic", "mitral", *RIGHT_VALVES)
            }
            from concurrent.futures import ThreadPoolExecutor

            self._right_executor = ThreadPoolExecutor(
                max_workers=1, thread_name_prefix="cardiac-right-shells"
            )
            self._build_right_valves(
                right_valves_directory,
                preset,
                steps_per_replay,
                aortic_steps_per_replay,
                dict(
                    dtype=aortic_graph_dtype,
                    wall_candidates=aortic_wall_candidates,
                    wall_execution=aortic_wall_execution,
                    force_execution=aortic_force_execution,
                ),
            )
        # Opt-in placement correction per valve: {"rotation": (3,3), "translation_m": (3,)}
        # applied to local coordinates before the annular registration (export only;
        # local dynamics unchanged).
        self.placement = {
            name: {
                "rotation": np.asarray(c["rotation"], float).tolist(),
                "translation_m": np.asarray(c["translation_m"], float).tolist(),
            }
            for name, c in (placement or {}).items()
            if name in self.valves
        }
        self.papillary_follow = None
        if papillary_follow is not None and "mitral" in self.valves:
            self._init_papillary_follow(papillary_follow)
        self.elapsed_s = 0.0
        self.last_time_s = None
        self.resume_time_s = None
        self.resume_pressure = None
        self.resume_pressure_is_accepted = False
        self.rows = []
        self.areas = torch.full(
            (4 if self.right_static is not None else 2,),
            float("nan"),
            dtype=torch.float64,
            device=self.device,
        )
        self._measure()
        self.geometry_identities = {
            name: shell_geometry_identity(
                shell_geometry_arrays(entry["mesh"], entry["shell"].vertex_thickness.cpu().numpy())
            )
            for name, entry in self.valves.items()
        }
        self.physical_configuration = {
            "schema": "shell-heart-physical-configuration-v1",
            "geometry_identities": self.geometry_identities,
            "modulus_factors": self.modulus_factors,
            "preset": self.preset,
            "leak_m2": self.leak,
            "ramp_s": self.ramp_s,
            "contact_refresh_steps": steps_per_replay,
            **(
                {"wall_profile_force_law": "energy-gradient-v2"}
                if any(
                    entry["shell"].options.wall_profile is not None
                    for entry in self.valves.values()
                )
                else {}
            ),
            **(
                {"aortic_attachment_refit": self.aortic_attachment_refit}
                if self.aortic_attachment_refit is not None
                else {}
            ),
            **(
                {"papillary_follow": self.papillary_follow}
                if self.papillary_follow is not None
                else {}
            ),
            "valves": {
                name: {
                    "material": asdict(entry["shell"].material),
                    "options": options_identity(entry["shell"].options),
                }
                for name, entry in self.valves.items()
            },
        }

        if self.rounded_static is not None:
            self.physical_configuration["rounded_aortic"] = {
                **self.valves["aortic"]["info"]["rounded_geometry"],
                "steps_per_replay": aortic_steps_per_replay,
                "executor": "graph",
                **(
                    {"prepared_aortic": rounded_prepared_identity}
                    if rounded_prepared_identity
                    else {}
                ),
            }

        if self.left_ring_refit:
            self.physical_configuration["left_ring_refit"] = {
                "schema": "shell-left-ring-refit-v1",
                "mitral": "accepted preset MV template mapped onto ring 37 (hinge row on the ring)"
                if self.ring_mitral
                else "accepted preset MV template, native annular registration (ring refit "
                "withheld)",
                "aortic": "rounded AV construction on the ring-35 hinge, ring-bound root",
            }
        if self.right_static is not None:
            from cardioforger.core.right_valves_prepare import (
                identity as right_identity,
            )

            pulmonary = self.valves["pulmonary"]
            self.physical_configuration["right_valves"] = {
                "schema": "shell-right-valves-v1",
                "prepared": right_identity(self.right_valves_directory),
                "tricuspid": {
                    "law": "mitral (Lee-Sacks, lock, hinge bending, self-contact) of the preset",
                    "steps_per_replay": round(
                        self.valves["tricuspid"]["replay_s"]
                        / self.valves["tricuspid"]["shell"].options.dt_s
                    ),
                    "chord_marginal_ea_n": self.valves["tricuspid"][
                        "shell"
                    ].options.chord_marginal_ea_n,
                },
                "pulmonary": {
                    **pulmonary["info"]["rounded_geometry"],
                    "law": "aortic of the preset on the capped static rounded root",
                    "steps_per_replay": pulmonary["block_steps"],
                    "executor": "graph",
                },
                "pressures": "TV: RA-RV of the coupled trial; PV: RV - (pa + PulArtResist Q)",
                "hydraulics": "coupling.right_shell_hydraulics (native Borda, BE momentum)",
            }

        # Checkpoints already serialize this dictionary through JSON. Canonicalize
        # at construction as well, including tuple-valued wall profiles, so a
        # matching fast-to-full restart compares the same representation.
        self.physical_configuration = json.loads(json.dumps(self.physical_configuration))

    def _build_right_valves(self, directory, preset, steps_per_replay, pulmonary_block, rounded):
        """Tricuspid (MV machinery) and pulmonary (rounded AV machinery) shells.

        Prepared by ``core.right_valves_prepare``; local frames with fixed supports like
        the AV/MV shells (no papillary following), so the shell/EP overlap applies.
        """
        from cardioforger.components.shell_right_valves import (
            build_pulmonary,
            build_tricuspid,
        )
        from cardioforger.core.right_valves_prepare import load_right_valves

        if type(pulmonary_block) is not int or pulmonary_block < 1:
            raise ValueError("Pulmonary replay block must be a positive integer")
        arrays, _ = load_right_valves(directory)
        self.right_valves_directory = str(Path(directory).resolve())
        self.right_static = {}
        for valve in RIGHT_VALVES:
            args = default_args(
                "mitral" if valve == "tricuspid" else "aortic", str(self.device), preset
            )
            args.steps_per_replay = steps_per_replay
            factor = self.modulus_factors[valve]
            if valve == "tricuspid":
                shell, mesh, info = build_tricuspid(arrays[valve], args, factor)
                block = steps_per_replay
                run, x, v, pressure = make_runner(shell, block, self.executor)
                extra = {}
            else:
                shell, mesh, info, static = build_pulmonary(arrays[valve], args, factor, **rounded)
                self.right_static[valve] = static
                block = pulmonary_block
                run, x, v, pressure = make_runner(shell, block, "graph")
                extra = {
                    "rounded": True,
                    "block_steps": block,
                    "tail": make_runner(shell, 1, "graph") if block != 1 else None,
                    "wall_snapshot": shell.native_wall.state_dict(),
                }
            self.right_static[f"{valve}_disk_area_m2"] = float(arrays[valve]["disk_area_m2"])
            self.valves[valve] = {
                "shell": shell,
                "mesh": mesh,
                "info": info,
                "run": run,
                "x": x,
                "v": v,
                "pressure": pressure,
                "orifice": Orifice(shell, info["orifice_radius_m"]),
                "replay_s": args.dt_s * block,
                **extra,
                "snapshot": (x.clone(), v.clone()),
                "frames": [],
                "ramp_origin_s": 0.0,
            }

    @property
    def right_area_ceilings_m2(self):
        """Prepared TV/PV orifice-disk areas (hydraulic ceilings), or None."""
        if self.right_static is None:
            return None
        return tuple(self.right_static[f"{v}_disk_area_m2"] for v in RIGHT_VALVES)

    @property
    def columns(self):
        return RIGHT_COLUMNS if self.right_static is not None else LEFT_COLUMNS

    def _ramp(self, entry, elapsed_s):
        local = elapsed_s - entry.get("ramp_origin_s", 0.0)
        return 0.5 * (1 - math.cos(math.pi * min(max(local, 0.0) / self.ramp_s, 1.0)))

    # ------------------------------------------------------------- chordae
    @property
    def follows_heart_positions(self):
        return self.papillary_follow is not None

    def _init_papillary_follow(self, config):
        """Mitral chord anchors follow the mechanics papillary-tip proxies (opt-in).

        ``config``: {"valve_directory": prepared valves, "reference_roots_local_m":
        (2,3) proxy positions in the local frame at the reference (end-systolic) pose}.
        Each template papillary tip is paired with the proxy on its side of the
        commissural (x) axis; anchors move by the proxy displacement from its
        reference, so the template rest lengths are exactly taut at that pose.
        """
        from cardioforger.valves.valve_geometry import load_valve_geometry

        definition = load_valve_geometry(Path(config["valve_directory"]) / "mitral.npz")
        reference = np.asarray(config["reference_roots_local_m"], dtype=np.float64)
        if "mitral" in self.placement:
            # The reference was measured in the default registration frame.
            rotation = np.asarray(self.placement["mitral"]["rotation"])
            translation = np.asarray(self.placement["mitral"]["translation_m"])
            reference = (reference - translation) @ rotation.T
        shell = self.valves["mitral"]["shell"]
        anchors = shell.chord_anchor.detach().double().cpu().numpy()
        side = np.sign(anchors[:, 0])
        root_side = np.sign(reference[:, 0])
        if len(set(root_side.tolist())) != 2:
            raise ValueError("Papillary follow needs one proxy on each side of the x axis")
        self._chord_root = np.array([int(np.flatnonzero(root_side == s)[0]) for s in side])
        self._base_anchors = anchors
        self._root_reference = reference
        self._definition = definition
        annulus_ids = definition.annulus.source_node_ids.ravel()
        # Optional papillary proxies: mean of a node patch per tip (e.g. mid-cavity LV
        # free wall) instead of the prepared root attachments.
        patches = config.get("proxy_source_node_ids")
        self._patches = None if patches is None else [np.asarray(p, np.int64) for p in patches]
        if self._patches is not None and len(self._patches) != len(reference):
            raise ValueError("One proxy node patch per reference papillary position")
        proxy_ids = (
            definition.roots.source_node_ids.ravel()
            if self._patches is None
            else np.concatenate(self._patches)
        )
        ids = np.unique(np.concatenate([annulus_ids, proxy_ids]))
        self._follow_nodes = ids
        self.papillary_follow = {
            "valve_directory": str(config["valve_directory"]),
            "definition_fingerprint": definition.fingerprint(),
            "reference_roots_local_m": reference.tolist(),
            "reference_time_s": config.get("reference_time_s"),
            "proxy": "prepared roots" if self._patches is None else "node patches",
            **(
                {"proxy_source_node_ids": [p.tolist() for p in self._patches]}
                if self._patches is not None
                else {}
            ),
            "anchors": "template tip + proxy displacement from reference (lagged one step)",
        }
        self.anchor_displacement_m = np.zeros((len(reference), 3))

    def set_heart_positions(self, positions):
        """Move the mitral chord anchors with the accepted mechanics pose (start of step)."""
        if self.papillary_follow is None:
            return
        nodes = torch.as_tensor(self._follow_nodes, device=positions.device)
        gathered = positions.index_select(0, nodes).detach().double().cpu().numpy()
        source = np.zeros((int(self._follow_nodes.max()) + 1, 3))
        source[self._follow_nodes] = gathered
        if self._patches is None:
            roots = papillary_roots_local(self._definition, source)
        else:
            frame, center = registration_frame(self._definition, source)
            roots = np.array([(source[p] - center).mean(0) @ frame.T for p in self._patches])
        if "mitral" in self.placement:
            rotation = np.asarray(self.placement["mitral"]["rotation"])
            translation = np.asarray(self.placement["mitral"]["translation_m"])
            roots = (roots - translation) @ rotation.T
        self.anchor_displacement_m = roots - self._root_reference
        anchors = self._base_anchors + self.anchor_displacement_m[self._chord_root]
        self.valves["mitral"]["shell"].set_chord_anchors(
            torch.as_tensor(anchors, dtype=torch.float64, device=self.device)
        )

    def _measure(self):
        for valve, entry in self.valves.items():
            if torch.isfinite(entry["x"]).all():
                orifice = entry["orifice"].area(entry["x"])[0]
            else:
                orifice = torch.tensor(float("nan"), dtype=torch.float64, device=self.device)
            self.areas[AREA_INDEX[valve]] = orifice.clamp_min(self.leak)
        return self.areas

    def advance(self, leaflet_pressure_pa_mv_tv_av, dt_s, time_s):
        """Advance every shell over ``dt_s``; rewinds first when a step is retried."""
        if self.last_time_s is not None and math.isclose(time_s, self.last_time_s):
            for entry in self.valves.values():
                entry["x"].copy_(entry["snapshot"][0])
                entry["v"].copy_(entry["snapshot"][1])
                if entry.get("rounded"):
                    entry["shell"].native_wall.load_state_dict(entry["wall_snapshot"])
            self.elapsed_s = self.snapshot_elapsed_s
            self.rows = self.rows[: self.snapshot_rows]
            for entry in self.valves.values():
                entry["frames"] = entry["frames"][: self.snapshot_frames]
        else:
            for entry in self.valves.values():
                entry["snapshot"] = (entry["x"].clone(), entry["v"].clone())
                if entry.get("rounded"):
                    entry["wall_snapshot"] = entry["shell"].native_wall.state_dict()
            self.snapshot_elapsed_s = self.elapsed_s
            self.snapshot_rows = len(self.rows)
            self.snapshot_frames = len(next(iter(self.valves.values()))["frames"])
        self.last_time_s = time_s
        pressures = leaflet_pressure_pa_mv_tv_av.detach().to(self.device, torch.float64)
        if self.resume_pressure is not None and math.isclose(time_s, self.resume_time_s):
            # The resumed heart has no previous coarse-flow report: use the saved lag.
            pressures = self.resume_pressure.clone()
        expected = 4 if self.right_static is not None else 3
        if pressures.shape != (expected,):
            raise ValueError(f"Shell pressures must be a ({expected},) vector (mv, tv, av[, pv])")
        if self.right_static is None:
            for valve, entry in self.valves.items():
                self._advance_valve(valve, entry, pressures, dt_s)
        else:
            # one host read of the four loads, then every shell on its own
            # stream (independent states; same kernels and order per valve). The
            # kernel-executor shells (MV, TV) never read the host and are enqueued first;
            # the rounded shells (AV, PV) read a coverage flag after every replay, so they
            # run in two host threads once every graph they replay is captured (no
            # capture may race other work). All streams join before the areas.
            loads = pressures.tolist()
            current = torch.cuda.current_stream(self.device)
            streams = self._valve_streams
            for stream in streams.values():
                stream.wait_stream(current)

            def run(valve):
                with torch.cuda.device(self.device), torch.cuda.stream(streams[valve]):
                    self._advance_valve(valve, self.valves[valve], loads, dt_s)

            rounded = [v for v, e in self.valves.items() if e.get("rounded")]
            for valve in self.valves:
                if valve not in rounded:
                    run(valve)
            threaded = all(self._captured(self.valves[v], dt_s) for v in rounded)
            future = self._right_executor.submit(run, "pulmonary") if threaded else None
            try:
                for valve in rounded:
                    if future is None or valve != "pulmonary":
                        run(valve)
            finally:
                if future is not None:
                    future.result()
            for stream in streams.values():
                current.wait_stream(stream)
        self.elapsed_s += dt_s
        areas = self._measure().clone()
        frame_due = _frame_grid_index(time_s + dt_s, self.frame_every_s) > _frame_grid_index(
            time_s, self.frame_every_s
        )
        if frame_due:
            for entry in self.valves.values():
                entry["frames"].append(entry["x"][0].float().cpu().numpy())
        p, a = pressures.tolist(), areas.tolist()
        right = p[3:] + a[2:] if self.right_static is not None else []
        self.rows.append([time_s + dt_s, *p[:3], *a[:2], *right, 1.0 if frame_due else 0.0])
        return areas

    def export_snapshot(self, time_s):
        """Accepted local shell poses and series row at ``time_s`` for the beat record.

        Returns ``{"local": {valve: float32 (n, 3)}, "row": 7-vector or None}`` or
        ``None`` when no shell frame was recorded at that clock. Before the first
        advance of a segment (the resumed state) the live pose is returned with
        ``row=None``. Read-only: the arrays are the ones the shell archive stores.
        """
        if not self.rows:
            local = {v: e["x"][0].float().cpu().numpy() for v, e in self.valves.items()}
            return {"local": local, "row": None}
        row = self.rows[-1]
        if row[-1] != 1.0 or not math.isclose(row[0], time_s, rel_tol=0, abs_tol=1e-9):
            return None
        return {"local": {v: e["frames"][-1] for v, e in self.valves.items()}, "row": list(row)}

    def prepare_execution(self, dt_s):
        """Capture the device-resident interval graphs for steps of ``dt_s`` before the
        timed loop (compile and capture leave the step). State neutral; returns the
        prepared valves. Executors without an interval graph capture lazily as before."""
        prepared = []
        with torch.cuda.device(self.device):
            for valve, entry in self.valves.items():
                interval = self._interval_runner(entry, dt_s)
                if interval is not None and interval[0].prepare_interval(interval[1]):
                    prepared.append(valve)
        return prepared

    @staticmethod
    def _wall_certificate(entry):
        """The native-wall candidate certificate use of a device-resident rounded valve: intervals
        replayed, intervals redone with the neighbour-list rebuild, queries rebuilt, and the worst
        2 x path / margin of a block (fail above 1). Empty for the other executors."""
        owner = getattr(entry.get("run"), "__self__", None)
        report = getattr(owner, "certificate_report", None)
        return {"wall_certificate": report()} if entry.get("rounded") and report else {}

    @staticmethod
    def _interval_runner(entry, dt_s):
        """(runner, blocks) of a device-resident interval executor for this step, or None."""
        owner = getattr(entry.get("run"), "__self__", None)
        if not entry.get("rounded") or not getattr(owner, "interval", False):
            return None
        count = round(dt_s / entry["shell"].options.dt_s)
        blocks, remainder = divmod(count, entry["block_steps"])
        if remainder or not blocks:
            return None
        return owner, blocks

    @staticmethod
    def _captured(entry, dt_s):
        """Every CUDA graph this interval replays for ``entry`` is already captured."""
        interval = ShellHeartValves._interval_runner(entry, dt_s)
        if interval is not None:
            return interval[0].interval_captured(interval[1])
        if entry.get("rounded"):
            count = round(dt_s / entry["shell"].options.dt_s)
            blocks, remainder = divmod(count, entry["block_steps"])
            runners = ([entry["run"]] if blocks else []) + ([entry["tail"][0]] if remainder else [])
        else:
            runners = [entry["run"]]
        for run in runners:
            owner = getattr(run, "__self__", None)
            if owner is None or not hasattr(owner, "graph") or owner.graph is None:
                return False
        return True

    def _advance_valve(self, valve, entry, pressures, dt_s):
        if entry.get("rounded"):
            self._advance_rounded(entry, pressures[PRESSURE_INDEX[valve]], dt_s)
            return
        replays = max(1, round(dt_s / entry["replay_s"]))
        load = pressures[PRESSURE_INDEX[valve]]
        for r in range(1, replays + 1):
            weight = self._ramp(entry, self.elapsed_s + r * entry["replay_s"])
            entry["pressure"].fill_(float(load) * weight)
            entry["run"]()

    def _advance_rounded(self, entry, load, dt_s):
        from cardioforger.components.rounded_aortic_pressure_check import (
            validate_step_count,
        )

        load = float(load)
        substep = entry["shell"].options.dt_s
        count = validate_step_count(dt_s, substep, 1)
        blocks, remainder = divmod(count, entry["block_steps"])
        interval = self._interval_runner(entry, dt_s)
        if interval is not None:
            # Device-resident execution: the same per-block loads, one launch.
            size = entry["block_steps"]
            loads = [
                load * self._ramp(entry, self.elapsed_s + (k + 1) * size * substep)
                for k in range(blocks)
            ]
            interval[0].step_interval(loads)
            return
        completed = 0
        for size, repeats in ((entry["block_steps"], blocks), (1, remainder)):
            for _ in range(repeats):
                completed += size
                weight = self._ramp(entry, self.elapsed_s + completed * substep)
                if size == entry["block_steps"]:
                    entry["pressure"].fill_(load * weight)
                    entry["run"]()
                else:
                    run, x, v, pressure = entry["tail"]
                    x.copy_(entry["x"])
                    v.copy_(entry["v"])
                    pressure.fill_(load * weight)
                    run()
                    entry["x"].copy_(x)
                    entry["v"].copy_(v)

    def area_sensitivity(self, *, minimum_jump_pa=1.0, maximum_m2_per_pa=2e-6):
        """Secant dA/d(dp) per valve (av, mv) from the last two advances (opt-in).

        Each advance applies the previous accepted local pressure and measures the
        orifice, so (A_n - A_{n-1}) / (p_{n-1} - p_{n-2}) is the end-of-step area
        response to the accepted pressure jump. Forward pressure opens both valves:
        the secant is limited to [0, maximum]; jumps under ``minimum_jump_pa`` keep
        the previous estimate (zero initially, i.e. the lagged area).
        """
        previous = getattr(self, "_sensitivity", None)
        if previous is None:
            previous = torch.zeros(2, dtype=torch.float64, device=self.device)
        if len(self.rows) >= 2:
            new, old = self.rows[-1], self.rows[-2]
            values = []
            for k, (p_col, a_col) in enumerate(((3, 4), (1, 5))):
                jump = new[p_col] - old[p_col]
                if abs(jump) < minimum_jump_pa or not math.isfinite(jump):
                    values.append(float(previous[k]))
                    continue
                slope = (new[a_col] - old[a_col]) / jump
                finite = math.isfinite(slope)
                values.append(min(max(slope, 0.0), maximum_m2_per_pa) if finite else 0.0)
            previous = torch.tensor(values, dtype=torch.float64, device=self.device)
        self._sensitivity = previous
        for valve in ("aortic", "mitral"):
            if valve not in self.valves:
                previous = previous.clone()
                previous[AREA_INDEX[valve]] = 0.0
        return previous

    def configure_aortic_commissural_fusion(self, specification, *, activate=False):
        """Named physical intervention, or install the identical law before strict resume.

        A new intervention must follow a strict load of the original checkpoint.
        Coincidence projection is an explicit model change, not an ordinary resume.
        """
        from cardioforger.components.shell_commissural_fusion import prepare_fusion

        if self.rounded_static is None or "aortic" not in self.valves:
            raise ValueError("Commissural fusion requires the archive-owned rounded aortic shell")
        if self.physical_configuration["rounded_aortic"].get("commissural_fusion") is not None:
            raise ValueError("Commissural fusion is already configured")
        if activate and self.resume_time_s is None:
            raise ValueError("New fusion requires a strictly loaded original shell checkpoint")
        specification = (
            json.loads(Path(specification).read_text())
            if isinstance(specification, (str, Path))
            else specification
        )
        source_configuration = json.loads(json.dumps(self.physical_configuration))
        entry = self.valves["aortic"]
        shell = entry["shell"]
        original_x, original_v = entry["x"].clone(), entry["v"].clone()
        wall_state = shell.native_wall.state_dict()
        operator, audit = prepare_fusion(
            entry["mesh"], shell, original_x, original_v, specification, audit=activate
        )
        shell.commissural_fusion = operator
        target_x, target_v = (
            operator.project_state(original_x, original_v) if activate else (original_x, original_v)
        )
        block = entry["block_steps"]
        run, x, v, pressure = make_runner(shell, block, "graph")
        tail = make_runner(shell, 1, "graph") if block != 1 else None
        x.copy_(target_x)
        v.copy_(target_v)
        shell.native_wall.load_state_dict(wall_state)
        if activate:
            # This is explicit intervention initialization, never an extra search mid-block.
            shell.update_contact_candidates(x)
        entry.update(
            run=run,
            x=x,
            v=v,
            pressure=pressure,
            tail=tail,
            snapshot=(x.clone(), v.clone()),
            wall_snapshot=shell.native_wall.state_dict(),
        )
        self.physical_configuration["rounded_aortic"]["commissural_fusion"] = operator.identity
        nonfusion = json.loads(json.dumps(self.physical_configuration))
        del nonfusion["rounded_aortic"]["commissural_fusion"]
        if nonfusion != source_configuration:
            raise ValueError("Fusion changed an undeclared physical configuration field")
        operator.reset_diagnostics()
        audit["initial_projection_applied"] = bool(activate)
        self._measure()
        return {
            "scope": "Acute commissural nodal-fusion intervention from common checkpoint"
            if activate
            else "Same-law configuration before strict fused-state resume",
            "source_configuration": source_configuration,
            "target_configuration": self.physical_configuration,
            "native_time_s": self.resume_time_s,
            "shell_elapsed_s": self.elapsed_s,
            "fusion": audit,
        }

    def state_dict(
        self, time_s, *, accepted_pressure_pa_mv_tv_av=None, accepted_pressure_pa_pv=None
    ):
        """Shell state at the accepted time ``time_s`` (the pre-step snapshot when a
        step from ``time_s`` was attempted and not accepted)."""
        attempted = self.last_time_s is not None and math.isclose(time_s, self.last_time_s)
        right = self.right_static is not None
        last_pressure = last_pulmonary = None
        if self.rows:
            row = self.rows[self.snapshot_rows - 1] if attempted else self.rows[-1]
            if attempted and self.snapshot_rows == 0:
                row = None
            if row is not None:
                last_pressure = torch.tensor(row[1:4], dtype=torch.float64)
                if right:
                    last_pulmonary = torch.tensor(row[6], dtype=torch.float64)
        if self.resume_pressure is not None and math.isclose(time_s, self.resume_time_s):
            # A rejected first step must retain the pressure loaded at restart.
            if accepted_pressure_pa_mv_tv_av is None and self.resume_pressure_is_accepted:
                accepted_pressure_pa_mv_tv_av = self.resume_pressure
            if accepted_pressure_pa_pv is None and self.resume_pressure_is_accepted and right:
                accepted_pressure_pa_pv = self.resume_pressure[3]
            if last_pressure is None:
                last_pressure = self.resume_pressure[:3].detach().cpu().clone()
                if right:
                    last_pulmonary = self.resume_pressure[3].detach().cpu().clone()
        if accepted_pressure_pa_mv_tv_av is not None and accepted_pressure_pa_mv_tv_av.shape == (
            4,
        ):
            # The right-shell coupling reports one (mv, tv, av, pv) vector.
            accepted_pressure_pa_pv = accepted_pressure_pa_mv_tv_av[3]
            accepted_pressure_pa_mv_tv_av = accepted_pressure_pa_mv_tv_av[:3]
        data = {
            "format": 1 if accepted_pressure_pa_mv_tv_av is None else 2,
            "time_s": float(time_s),
            "valves": list(self.valves),
            "modulus_factors": dict(self.modulus_factors),
            "preset": self.preset,
            "elapsed_s": self.snapshot_elapsed_s if attempted else self.elapsed_s,
            "last_pressure_pa_mv_tv_av": last_pressure,
            "x": {
                valve: (entry["snapshot"][0] if attempted else entry["x"]).detach().cpu().clone()
                for valve, entry in self.valves.items()
            },
            "v": {
                valve: (entry["snapshot"][1] if attempted else entry["v"]).detach().cpu().clone()
                for valve, entry in self.valves.items()
            },
        }
        if getattr(self, "rounded_static", None) is not None:
            entry = self.valves["aortic"]
            state = entry["wall_snapshot"] if attempted else entry["shell"].native_wall.state_dict()
            data["rounded_wall_state"] = {
                key: value.detach().cpu().clone() for key, value in state.items()
            }
        if accepted_pressure_pa_mv_tv_av is not None:
            # The next step uses the latest accepted fluid pressure, not the
            # previous pressure that was applied to obtain these leaflet poses.
            pressure = accepted_pressure_pa_mv_tv_av.detach().cpu().clone()
            if pressure.shape != (3,) or not torch.isfinite(pressure).all():
                raise ValueError("Accepted shell pressure must contain three finite values")
            data["accepted_pressure_pa_mv_tv_av"] = pressure
        if right:
            entry = self.valves["pulmonary"]
            state = entry["wall_snapshot"] if attempted else entry["shell"].native_wall.state_dict()
            data["right_wall_state"] = {
                key: value.detach().cpu().clone() for key, value in state.items()
            }
            data["right_ramp_origin_s"] = {
                name: self.valves[name]["ramp_origin_s"] for name in RIGHT_VALVES
            }
            if self.left_ring_refit:
                data["left_ramp_origin_s"] = {
                    name: entry.get("ramp_origin_s", 0.0)
                    for name, entry in self.valves.items()
                    if name not in RIGHT_VALVES
                }
            data["last_pressure_pa_pv"] = last_pulmonary
            if data["format"] == 2:
                if accepted_pressure_pa_pv is None:
                    raise ValueError("Right shells need the accepted pulmonary pressure")
                pulmonary = torch.as_tensor(accepted_pressure_pa_pv).detach().cpu().double()
                if pulmonary.shape != () or not torch.isfinite(pulmonary):
                    raise ValueError("Accepted pulmonary shell pressure must be a finite scalar")
                data["accepted_pressure_pa_pv"] = pulmonary.clone()
        if hasattr(self, "physical_configuration"):
            data["physical_configuration"] = json.loads(json.dumps(self.physical_configuration))
            data["geometry_identities"] = dict(self.geometry_identities)
        return data

    def load_state_dict(self, data, time_s, *, right_fork=False):
        """Continue from a saved shell state; valves, factors and time must match.

        ``right_fork``: ``data`` is an AV/MV-only history whose physical configuration equals this
        model without its right shells; the AV/MV histories continue and the right shells start from
        their prepared start poses with their own load ramp from the fork clock.
        """
        if right_fork:
            if self.left_ring_refit:
                return self._load_ring_fork(data, time_s)
            return self._load_right_fork(data, time_s)
        if getattr(self, "rounded_static", None) is not None:
            if "rounded_wall_state" not in data:
                raise ValueError("Rounded shell history requires native wall state")
            if (
                data.get("physical_configuration") is None
                or data.get("geometry_identities") is None
            ):
                raise ValueError("Rounded shell history requires physical and geometry identities")
        version = data.get("format", 1)
        if version not in (1, 2):
            raise ValueError(f"Unsupported shell checkpoint format {version}")
        configuration = data.get("physical_configuration")
        if configuration is not None and configuration != self.physical_configuration:
            raise ValueError(
                "Shell physical configuration differs; an explicit new history is required"
            )
        if (
            data.get("geometry_identities") is not None
            and data["geometry_identities"] != self.geometry_identities
        ):
            raise ValueError("Shell material geometry differs; an explicit new history is required")
        if configuration is None and self.preset not in ("v1", "v2"):
            raise ValueError("Nonlegacy shell history requires its physical configuration identity")
        pressure_key = (
            "accepted_pressure_pa_mv_tv_av" if version == 2 else "last_pressure_pa_mv_tv_av"
        )
        pressure = data[pressure_key]
        if pressure is not None and (pressure.shape != (3,) or not torch.isfinite(pressure).all()):
            raise ValueError("Saved shell pressure must contain three finite values")
        if version == 2 and pressure is None:
            raise ValueError("Shell checkpoint format 2 requires accepted pressure history")
        if list(data["valves"]) != list(self.valves):
            raise ValueError(f"shell valves {data['valves']} != {list(self.valves)}")
        if data.get("preset", "v1") != self.preset:
            raise ValueError(f"shell preset {data.get('preset', 'v1')} != {self.preset}")
        if data["modulus_factors"] != self.modulus_factors:
            raise ValueError(
                f"shell modulus factors {data['modulus_factors']} != {self.modulus_factors}"
            )
        if not math.isclose(data["time_s"], time_s, abs_tol=1e-9):
            raise ValueError(f"shell state at {data['time_s']} s, heart at {time_s} s")
        right = self.right_static is not None
        if right and ("right_wall_state" not in data or "right_ramp_origin_s" not in data):
            raise ValueError("Right shell history requires its pulmonary wall state and ramps")
        if right and version == 2 and data.get("accepted_pressure_pa_pv") is None:
            raise ValueError("Right shell history requires the accepted pulmonary pressure")
        fusion = (
            getattr(self, "physical_configuration", {})
            .get("rounded_aortic", {})
            .get("commissural_fusion")
        )
        if fusion is not None:
            for key in ("x", "v"):
                value = data[key]["aortic"]
                pairs = torch.as_tensor(fusion["pairs"], dtype=torch.long, device=value.device)
                if value.dtype != torch.float64 or not torch.equal(
                    value[:, pairs[:, 0]], value[:, pairs[:, 1]]
                ):
                    raise ValueError("Fused shell checkpoint requires exact FP64 coincident x/v")
        for valve, entry in self.valves.items():
            entry["x"].copy_(data["x"][valve].to(self.device))
            entry["v"].copy_(data["v"][valve].to(self.device))
            entry["snapshot"] = (entry["x"].clone(), entry["v"].clone())
        if getattr(self, "rounded_static", None) is not None:
            wall = self.valves["aortic"]["shell"].native_wall
            wall.load_state_dict(data["rounded_wall_state"])
            self.valves["aortic"]["wall_snapshot"] = wall.state_dict()
        if right:
            wall = self.valves["pulmonary"]["shell"].native_wall
            wall.load_state_dict(data["right_wall_state"])
            self.valves["pulmonary"]["wall_snapshot"] = wall.state_dict()
            for name in RIGHT_VALVES:
                self.valves[name]["ramp_origin_s"] = float(data["right_ramp_origin_s"][name])
            for name, origin in data.get("left_ramp_origin_s", {}).items():
                self.valves[name]["ramp_origin_s"] = float(origin)
        self.elapsed_s = float(data["elapsed_s"])
        self.resume_pressure = None
        self.resume_time_s = None
        self.resume_pressure_is_accepted = version == 2
        if pressure is not None:
            if right:
                pulmonary = data[
                    "accepted_pressure_pa_pv" if version == 2 else "last_pressure_pa_pv"
                ]
                pulmonary = torch.zeros((), dtype=torch.float64) if pulmonary is None else pulmonary
                pressure = torch.cat((pressure.double(), pulmonary.double().reshape(1)))
            self.resume_pressure = pressure.to(self.device)
            self.resume_time_s = float(time_s)
        self._measure()

    def _load_ring_fork(self, data, time_s):
        """Explicit fork onto the ring-refit model: every shell starts from its prepared
        start pose with its own load ramp from the fork clock (the source AV/MV shells have
        another geometry, so their histories cannot continue)."""
        configuration = data.get("physical_configuration") or {}
        if "left_ring_refit" in configuration:
            raise ValueError("The source shell history is already ring-refit; resume it")
        if not math.isclose(data["time_s"], time_s, abs_tol=1e-9):
            raise ValueError(f"shell state at {data['time_s']} s, heart at {time_s} s")
        self.elapsed_s = float(data["elapsed_s"])
        for entry in self.valves.values():
            entry["ramp_origin_s"] = self.elapsed_s
        self.resume_pressure = None
        self.resume_time_s = None
        self.resume_pressure_is_accepted = False
        self._measure()
        self.right_fork = {
            "schema": "shell-ring-valve-fork-v1",
            "time_s": float(time_s),
            "shell_elapsed_s": self.elapsed_s,
            "source_valves": list(data["valves"]),
            "target_valves": list(self.valves),
            "start": "all shells from their prepared start poses at rest; load ramps from "
            "the fork clock; source shell histories not continued (different geometry)",
            "source_configuration_sha256": _sha256_json(configuration),
            "target_configuration_sha256": _sha256_json(self.physical_configuration),
        }
        return self.right_fork

    def _load_right_fork(self, data, time_s):
        if self.right_static is None:
            raise ValueError("A right-shell fork requires the right shells")
        if any(name in data["valves"] for name in RIGHT_VALVES):
            raise ValueError("The source shell history already has right shells; resume it")
        configuration = data.get("physical_configuration")
        if configuration is None or configuration != without_right_valves(
            self.physical_configuration
        ):
            raise ValueError("AV/MV shell configuration differs from the right-shell fork target")
        geometry = {k: v for k, v in self.geometry_identities.items() if k not in RIGHT_VALVES}
        if data.get("geometry_identities") != geometry:
            raise ValueError("AV/MV shell geometry differs from the right-shell fork target")
        left = list(self.valves)[: -len(RIGHT_VALVES)]
        right_entries = {name: self.valves.pop(name) for name in RIGHT_VALVES}
        saved = (self.areas, self.right_static, self.physical_configuration)
        saved_factors = self.modulus_factors
        all_identities = self.geometry_identities
        try:
            self.areas = self.areas[:2]
            self.right_static = None
            self.physical_configuration = configuration
            self.modulus_factors = {k: v for k, v in saved_factors.items() if k in left}
            self.geometry_identities = geometry
            self.load_state_dict(data, time_s)
        finally:
            self.valves.update(right_entries)
            self.areas, self.right_static, self.physical_configuration = saved
            self.modulus_factors = saved_factors
            self.geometry_identities = all_identities
        for name in RIGHT_VALVES:
            self.valves[name]["ramp_origin_s"] = self.elapsed_s
        if self.resume_pressure is not None:
            # No pulmonary shell load existed before the fork; the ramp starts it from 0.
            self.resume_pressure = torch.cat(
                (self.resume_pressure, self.resume_pressure.new_zeros(1))
            )
        self._measure()
        self.right_fork = {
            "schema": "shell-right-valve-fork-v1",
            "time_s": float(time_s),
            "shell_elapsed_s": self.elapsed_s,
            "source_valves": left,
            "right_valves": list(RIGHT_VALVES),
            "right_start": "prepared start poses at rest; load ramp from the fork clock",
            "source_configuration_sha256": _sha256_json(configuration),
            "target_configuration_sha256": _sha256_json(self.physical_configuration),
        }
        return self.right_fork

    def _launch_record(self, rows):
        """Report-only record of how each shell valve left its reference pose: the displacement of
        its free (unattached) vertices between the reference pose and the first recorded frame
        (a valve thrown at its first steps shows here: 395's pulmonary valve, mean 4.1 mm, max
        12.0 mm; the others 0.04 mm), and the times of the replay intervals whose wall
        certificate was redone with the exact rebuild (``redone_interval_times_s``, step times of
        ``series``)."""
        record = {}
        flags = rows[:, -1] == 1.0 if len(rows) else np.zeros(0, bool)
        if flags.any():
            first = int(np.flatnonzero(flags)[0])
            displacement, from_start = {}, {}
            for valve, entry in self.valves.items():
                if not entry.get("frames"):
                    continue
                mesh = entry["mesh"]
                free = ~np.asarray(mesh.fixed, bool)
                moved = np.linalg.norm(
                    np.asarray(entry["frames"][0], float) - np.asarray(mesh.vertices, float), axis=1
                )[free]
                displacement[valve] = {
                    "free_vertices": int(free.sum()),
                    "mean_mm": float(moved.mean() * 1e3),
                    "max_mm": float(moved.max() * 1e3),
                    "vertices_over_1mm": int((moved > 1e-3).sum()),
                }
                # the move of the first frame from where the shell started (its start pose when
                # it has one: the relaxed tricuspid, ``valve_start_pose``); judged by
                # ``valve_start_pose.FIRST_FRAME_MOVE_LIMIT_MM``
                start = mesh.vertices if mesh.start_vertices is None else mesh.start_vertices
                moved_from_start = np.linalg.norm(
                    np.asarray(entry["frames"][0], float) - np.asarray(start, float), axis=1
                )[free]
                from_start[valve] = {
                    "free_vertices": int(free.sum()),
                    "mean_mm": float(moved_from_start.mean() * 1e3),
                    "max_mm": float(moved_from_start.max() * 1e3),
                    "vertices_over_1mm": int((moved_from_start > 1e-3).sum()),
                    "start_pose": mesh.start_vertices is not None,
                }
            record["first_frame_displacement"] = {
                "time_s": float(rows[first, 0]),
                "reference_pose_to_first_recorded_frame": displacement,
                "start_pose_to_first_recorded_frame": from_start,
            }
        redone = {}
        for valve, entry in self.valves.items():
            report = self._wall_certificate(entry).get("wall_certificate")
            if report and report.get("redone_interval_indices"):
                redone[valve] = [
                    float(rows[i, 0]) for i in report["redone_interval_indices"] if i < len(rows)
                ]
        if redone:
            record["redone_interval_times_s"] = redone
        return record

    def finalize(self, output):
        output = Path(output)
        output.mkdir(parents=True, exist_ok=True)
        rows = np.array(self.rows) if self.rows else np.zeros((0, len(self.columns)))
        summary = {
            "geometry_format": 1,
            "geometry_identities": dict(self.geometry_identities),
            "physical_configuration": self.physical_configuration,
            "valves": list(self.valves),
            "modulus_factors": self.modulus_factors,
            "preset": self.preset,
            "columns": list(self.columns),
            "leak_m2": self.leak,
            **({"placement_correction": self.placement} if self.placement else {}),
            "steps": len(self.rows),
            "area_av_m2_min_max": [float(rows[:, 4].min()), float(rows[:, 4].max())]
            if len(rows)
            else None,
            "area_mv_m2_min_max": [float(rows[:, 5].min()), float(rows[:, 5].max())]
            if len(rows)
            else None,
        }
        if self.rounded_static is not None:
            summary["aortic_root_frame_policy"] = (
                "ring-35-bound-root-and-mean-value-cusps"
                if self.left_ring_refit
                else "wall-bound-root-and-mean-value-leaflets"
                if getattr(self, "aortic_root_registration", "annular") == "wall"
                else "same-local-registration-as-aortic-shell"
            )
            summary["execution_policies"] = {
                name: {
                    "executor": "graph" if entry.get("rounded") else self.executor,
                    "steps_per_replay": entry.get(
                        "block_steps", round(entry["replay_s"] / entry["shell"].options.dt_s)
                    ),
                    **self._wall_certificate(entry),
                }
                for name, entry in self.valves.items()
            }
        summary.update(self._launch_record(rows))
        (output / "shell-valves.json").write_text(json.dumps(summary, indent=1) + "\n")
        arrays = {"series": rows}
        for valve, entry in self.valves.items():
            arrays[f"{valve}_frames"] = np.array(entry["frames"])
            arrays.update(
                {
                    f"{valve}_{key}": value
                    for key, value in shell_geometry_arrays(
                        entry["mesh"], entry["shell"].vertex_thickness.detach().cpu().numpy()
                    ).items()
                }
            )
        if self.rounded_static is not None:
            arrays.update({f"aortic_{key}": value for key, value in self.rounded_static.items()})
        if self.right_static is not None:
            arrays.update(
                {f"pulmonary_{key}": value for key, value in self.right_static["pulmonary"].items()}
            )
            for k, name in enumerate(RIGHT_VALVES):
                summary[f"area_{name[:1]}v_m2_min_max"] = (
                    [float(rows[:, 7 + k].min()), float(rows[:, 7 + k].max())]
                    if len(rows)
                    else None
                )
            summary["right_valves_directory"] = self.right_valves_directory
            if getattr(self, "right_fork", None) is not None:
                summary["right_fork"] = self.right_fork
            (output / "shell-valves.json").write_text(json.dumps(summary, indent=1) + "\n")
        np.savez_compressed(output / "shell-valves.npz", **arrays)
        return summary
