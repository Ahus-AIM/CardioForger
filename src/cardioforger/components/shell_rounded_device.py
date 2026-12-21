"""Opt-in device-resident execution of the rounded (native-root) semilunar shells.

Execution only, on top of the ``hybrid_fast`` executor (``shell_rounded_fast``); same
equations, FP32/FP64 split, candidate counts, refresh cadence and coverage certificate:

- fused substep: the ~50 small Torch kernels after the core-force and wall-pair kernels
  of ``RoundedGraphRunner._substep`` run as five per-vertex kernels
  (``shell_rounded_device.cu``); results agree to FP64/FP32 roundoff (reduction order).
- interval graph: one CUDA graph advances the whole coupled step (all replay blocks).
  Each block still starts with the unchanged candidate refresh
  (``LeafletShell.update_contact_candidates``, native-root search and leaflet top-k),
  now captured in the graph; each block's coverage certificate is accumulated on the
  device; the immutable-root guard and the accumulated certificate are read once per
  step (one host synchronization instead of two per block). A failed certificate raises
  ``NativeWallCoverageError`` for the step, exactly as the per-block check does.
"""

import math
from pathlib import Path

import numpy as np
import torch

from cardioforger.components.shell_rounded_fast import RoundedFastGraphRunner
from cardioforger.components.shell_wall_contact import NativeWallCoverageError
from cardioforger.core import capture_exclusion

EXECUTIONS = ("hybrid_device", "hybrid_device_bp", "hybrid_fused", "hybrid_interval")


_MODULES = {}
_DETERMINISTIC_MODULES = {}

# Slot writes replacing the atomic adds of the rounded core-force kernel (k_forces of
# ``rounded_core_source``): triangle and hinge corners into static slots, contact pairs
# into pair slots plus a contribution flag. Every anchor must occur exactly once.
_DETERMINISTIC_FORCE_EDITS = (
    (
        'extern "C" __global__ void k_forces(',
        'extern "C" __global__ void k_forces_det(',
    ),
    (
        "    const int* chord_pairs, const float* chord_reach) {",
        "    const int* chord_pairs, const float* chord_reach, float* sf, float* pf,\n"
        "    unsigned char* pflag) {",
    ),
    (
        "__device__ __forceinline__ float3 load(const float* f, int i)",
        "__device__ __forceinline__ void put3(float* s, long long slot, float3 v) {\n"
        "    s[3 * slot] = v.x; s[3 * slot + 1] = v.y; s[3 * slot + 2] = v.z;\n"
        "}\n"
        "__device__ __forceinline__ float3 load(const float* f, int i)",
    ),
    (
        "            add(fb, i0, g0); add(fb, i1, g1); add(fb, i2, g2);",
        "            put3(sf, 3 * e, g0); put3(sf, 3 * e + 1, g1); put3(sf, 3 * e + 2, g2);",
    ),
    (
        "            add(fb, ia, -g * ta); add(fb, ib, -g * tb); "
        "add(fb, ic, -g * tc); add(fb, id, -g * td);",
        "            put3(sf, 3LL * p.t + 4 * h, -g * ta); "
        "put3(sf, 3LL * p.t + 4 * h + 1, -g * tb);\n"
        "            put3(sf, 3LL * p.t + 4 * h + 2, -g * tc); "
        "put3(sf, 3LL * p.t + 4 * h + 3, -g * td);",
    ),
    (
        "            bool first = e < o_c2;\n",
        "            bool first = e < o_c2;\n"
        "            long long pslot = first ? e - o_c1 : (long long)n * p.k1 + (e - o_c2);\n"
        "            pflag[pslot] = 0;\n",
    ),
    (
        "            add(fb, vertex, mag * c.n);\n"
        "            add(fb, c.ib, mag * gb);\n"
        "            add(fb, c.ic, mag * gc);\n"
        "            add(fb, c.ia, mag * (-1.0f * c.n - gb - gc));",
        "            put3(pf, 4 * pslot, mag * c.n);\n"
        "            put3(pf, 4 * pslot + 2, mag * gb);\n"
        "            put3(pf, 4 * pslot + 3, mag * gc);\n"
        "            put3(pf, 4 * pslot + 1, mag * (-1.0f * c.n - gb - gc));\n"
        "            pflag[pslot] = 1;",
    ),
)


def _deterministic_kernels(device_index):
    """Slot-writing core forces and the gather kernels, compiled once per device."""
    if device_index not in _DETERMINISTIC_MODULES:
        import cupy

        from cardioforger.components.shell_rounded_execution import rounded_core_source

        code = rounded_core_source()
        for old, new in _DETERMINISTIC_FORCE_EDITS:
            if code.count(old) != 1:
                raise RuntimeError("Rounded core source changed; requalify deterministic slots")
            code = code.replace(old, new)
        with cupy.cuda.Device(device_index):
            # Same compile options as the rounded k_forces it replaces.
            forces = cupy.RawModule(code=code, options=("--std=c++17",))
            gathers = cupy.RawModule(
                code=Path(__file__).with_name("shell_rounded_deterministic.cu").read_text(),
                options=("--std=c++17", "--fmad=false"),
            )
            kernels = {"k_forces_det": forces.get_function("k_forces_det")}
            for name in (
                "k_corner_count",
                "k_corner_scan",
                "k_corner_place",
                "k_corner_sort",
                "k_wall_velocity_det",
                "contact_impulses_det",
                "k_contact_apply_det",
            ):
                kernels[name] = gathers.get_function(name)
            _DETERMINISTIC_MODULES[device_index] = (forces, gathers, kernels)
    return _DETERMINISTIC_MODULES[device_index][2]


def _fused_kernels(device_index):
    """The fused substep kernels, compiled once per device and kept for the process.

    A per-runner module would be unloaded when its runner is collected; a module unload
    during another runner's graph capture (global capture mode) invalidates that capture.
    """
    if device_index not in _MODULES:
        import cupy

        with cupy.cuda.Device(device_index):
            module = cupy.RawModule(
                code=Path(__file__).with_suffix(".cu").read_text(),
                options=("--std=c++17", "--fmad=false"),
            )
            _MODULES[device_index] = {
                name: module.get_function(name)
                for name in ("k_wall_velocity", "k_contact_apply", "k_visc_root_position")
            }
    return _MODULES[device_index]


class RoundedDeviceGraphRunner(RoundedFastGraphRunner):
    """``hybrid_fast`` with a fused substep and/or a device-resident interval graph."""

    def __init__(self, shell, steps_per_replay, *, fused=True, interval=True, broad_phase="torch"):
        super().__init__(shell, steps_per_replay)
        if broad_phase not in ("torch", "device"):
            raise ValueError("Broad phase must be torch or device")
        wall = shell.native_wall
        self.fused = bool(fused) and self._fused_supported()
        self.interval = bool(interval)
        if self.interval and (
            shell.batch != 1
            or wall.execution_backend != "static_closest_cached"
            or wall._selective_refresh is not None
            or getattr(shell, "_world_operators", None) is not None
            or shell.wall_potential is not None
        ):
            raise ValueError("Interval execution requires the cached static root, batch 1")
        if self.fused:
            self._fused_kernels = _fused_kernels(shell.device.index)
            self._side_stream = torch.cuda.Stream(device=shell.device)
            self.velocity_work = torch.zeros_like(self.v)
            self.active_work = torch.zeros(self.v.shape[:2], dtype=torch.bool, device=self.v.device)
            self.delta_work = (torch.zeros_like(self.v), torch.zeros_like(self.v))
        # "device": leaflet candidates by the fused_shell_graph block kernels (MV/TV broad
        # phase, exact centroid distances, ties by lower triangle id) instead of the Torch
        # cdist/top-k; the native-root search is unchanged.
        self.broad_phase = broad_phase if self.fused and (self.k1 or self.k2) else "torch"
        if self.broad_phase == "device" and max(self.k1, self.k2) > 32:
            raise ValueError("Device broad phase supports at most 32 candidates")
        # Deterministic sums apply to the fused substep only (the unfused hybrid_interval
        # execution keeps the reference hybrid_fast substep).
        self.deterministic = self.fused and self._deterministic_supported()
        if self.deterministic:
            self._init_deterministic()
        self.interval_graphs = {}
        self._coverage = torch.ones((), dtype=torch.bool, device=shell.device)
        self._worst = torch.zeros((), dtype=torch.float64, device=shell.device)
        # Certificate bookkeeping (host side, per run): intervals replayed, intervals redone
        # exactly, queries rebuilt in them, worst 2 path / margin seen at a block end.
        self.intervals = self.exact_intervals = self.exact_rebuilt_queries = 0
        self.exact_interval_indices = []  # 0-based replay interval of each redo
        self.exact_certified = True
        self.worst_use = 0.0
        self._pressure_table = None
        self._pinned = None

    # ------------------------------------------------------------------ fused substep
    def _fused_supported(self):
        s = self.shell
        o = s.options
        wall = s.native_wall
        return (
            self._wall_pair_step is not None
            and s.commissural_fusion is None
            and getattr(wall._execution, "zero_advance_is_noop", False)
            and (s.has_contact or s.self_mask is not None)
            and bool(o.contact_friction_per_s or o.contact_normal_damping_per_s)
            and bool(o.contact_normal_damping_per_s)
            and bool(o.edge_viscosity_per_s)
            and s.batch == 1
            and max(self.k1, self.k2) <= 32
        )

    def _kernel(self, name, threads, args):
        import cupy

        stream = torch.cuda.current_stream(self.x.device)
        with cupy.cuda.Device(self.x.device.index), cupy.cuda.ExternalStream(stream.cuda_stream):
            self._fused_kernels[name](
                (max(1, min(4096, (threads + 127) // 128)),),
                (128,),
                tuple(cupy.from_dlpack(a) if isinstance(a, torch.Tensor) else a for a in args),
            )

    # ------------------------------------------------------------- deterministic sums
    def _deterministic_supported(self):
        """Batch 1 with membrane, pressure, hinge and leaflet contact terms only."""
        s, p = self.shell, self.params_dict
        return not (
            s.batch != 1
            or p["use_mc"]
            or p["chord"]
            or p["use_wall"]
            or getattr(self, "ke", 0)
            or getattr(self, "npairs", 0)
        )

    def _init_deterministic(self):
        """Static gather maps and slot buffers of the fixed-order substep sums."""
        from cardioforger.components.fused_shell import _csr

        s, p = self.shell, self.params_dict
        device = s.device
        nodes, triangles = len(s.X), len(s.tri)
        hinges = p["hinge"] if p["use_hinge"] else 0
        corners = s.tri.reshape(-1).to(torch.int64)
        # Vertex -> its static slots (triangle corners 3 t + c, then hinge corners).
        rows, cols = corners, torch.arange(3 * triangles, device=device)
        if hinges:
            rows = torch.cat((rows, s.hinge.reshape(-1).to(torch.int64)))
            cols = torch.cat((cols, 3 * triangles + torch.arange(4 * hinges, device=device)))
        self._st_ptr, self._st_slot = _csr(rows, cols, None, nodes)
        pairs = nodes * (self.k1 + self.k2)
        self._pair_split = nodes * self.k1
        self._pair_count = pairs
        f32 = dict(dtype=torch.float32, device=device)
        self._slot_forces = torch.zeros(3 * (3 * triangles + 4 * hinges), **f32)
        self._pair_forces = torch.zeros(12 * max(pairs, 1), **f32)
        self._pair_flags = torch.zeros(max(pairs, 1), dtype=torch.uint8, device=device)
        self._impulse_flags = torch.zeros(max(pairs, 1), dtype=torch.uint8, device=device)
        self._corner_reactions = torch.zeros(9 * max(pairs, 1), dtype=torch.float64, device=device)
        i32 = dict(dtype=torch.int32, device=device)
        # Per-vertex contact corner lists (rebuilt at every candidate refresh).
        self._corner_start = torch.zeros(nodes + 1, **i32)
        self._corner_count1 = torch.zeros(nodes, **i32)
        self._corner_cursor = torch.zeros(nodes, **i32)
        self._corner_unsorted = torch.zeros(3 * max(pairs, 1), **i32)
        self._corner_key = torch.zeros(3 * max(pairs, 1), **i32)
        self._corner_owner = torch.zeros(3 * max(pairs, 1), **i32)
        self._det_kernels = _deterministic_kernels(device.index)
        self.kernels["k_forces_det"] = self._det_kernels["k_forces_det"]

    def _det_launch(self, name, blocks, threads, args, shared_mem=0):
        import cupy

        stream = torch.cuda.current_stream(self.x.device)
        with cupy.cuda.Device(self.x.device.index), cupy.cuda.ExternalStream(stream.cuda_stream):
            self._det_kernels[name](
                (blocks,),
                (threads,),
                tuple(cupy.from_dlpack(a) if isinstance(a, torch.Tensor) else a for a in args),
                shared_mem=shared_mem,
            )

    def _build_buckets(self):
        """Per-vertex contact corner lists (keys ascending), once per candidate refresh."""
        nodes, triangles = len(self.shell.X), len(self.shell.tri)
        pairs = self._pair_count
        self._corner_start.zero_()
        self._corner_count1.zero_()
        candidates = (
            np.int32(self._pair_split),
            np.int32(pairs),
            np.int32(triangles),
            self.cand1,
            self.cand2,
            self.tri,
        )
        blocks = max(1, min(4096, (pairs + 255) // 256))
        self._det_launch(
            "k_corner_count", blocks, 256, (*candidates, self._corner_start, self._corner_count1)
        )
        self._det_launch(
            "k_corner_scan", 1, 1024, (np.int32(nodes), self._corner_start, self._corner_cursor)
        )
        self._det_launch(
            "k_corner_place",
            blocks,
            256,
            (*candidates, self._corner_cursor, self._corner_unsorted, self._corner_owner),
        )
        capacity = 3 * pairs
        self._det_launch(
            "k_corner_sort",
            max(1, min(4096, (capacity + 255) // 256)),
            256,
            (
                np.int32(nodes),
                np.int32(capacity),
                self._corner_start,
                self._corner_owner,
                self._corner_unsorted,
                self._corner_key,
            ),
        )

    def _refresh(self):
        super()._refresh()
        if self.deterministic:
            self._build_buckets()

    def _substep_deterministic(self, v_in, v_out):
        """``_substep`` with gathered (fixed-order) force and corner-reaction sums."""
        s = self.shell
        o = s.options
        wall = s.native_wall
        dt = o.dt_s
        current = torch.cuda.current_stream(self.x.device)
        side = self._side_stream
        side.wait_stream(current)
        with torch.cuda.stream(side):
            pairs = self._wall_pair_step.pairs(self.x)
        # Core forces into slots (k_vertex only zeroes the atomic force buffer here).
        p = self.params_dict
        batch, nodes = s.batch, len(s.X)
        total = p["t"] + (p["hinge"] if p["use_hinge"] else 0) + nodes * (p["k1"] + p["k2"])
        self._launch(
            "k_forces_det", batch * total, self.int_params, self.float_params,
            self.double_params, batch, self.x, self.force, self.lam, self.mu, self.pressure,
            self.factor, self.tri, self.dm_inv, self.volume, self.lap_i, self.lap_j,
            self.lap_w, self.hinge, self.hinge_weight, self.hinge_angle0, self.fixed,
            self.nodal_area, self.vthick, self.tthick, self.cand1, self.cand2, self.chord_v,
            self.chord_anchor, self.chord_rest, self.chord_kv, self.prof_z, self.prof_r, 0, 0,
            0, self.edges, self.ecand, self.earea, self.ethick, 0, self.chord_pairs,
            self.chord_reach, self._slot_forces, self._pair_forces, self._pair_flags,
        )  # fmt: skip
        current.wait_stream(side)
        for value in pairs:
            value.record_stream(current)
        signed, normal, faces, weights, distance_gradient = pairs
        count = batch * nodes
        velocity, active = self.velocity_work, self.active_work
        self._det_launch(
            "k_wall_velocity_det",
            max(1, min(4096, (32 * count + 127) // 128)),
            128,
            (
                np.int32(count),
                np.int32(nodes),
                np.float32(0.5 * o.wall_stiffness_pa_per_m),
                np.float64(dt),
                np.float64(1 + dt * o.damping_per_s),
                signed,
                distance_gradient,
                s.nodal_area,
                s.vertex_thickness,
                s.fixed,
                wall.start_inside,
                wall.start_distance,
                wall.half_thickness,
                wall.path_bound,
                s.mass64,
                v_in,
                velocity,
                active,
                self._st_ptr,
                self._st_slot,
                self._slot_forces,
                np.int32(self._pair_split),
                np.int32(self.k1),
                np.int32(self.k2),
                self._pair_forces,
                self._pair_flags,
                self._corner_start,
                self._corner_key,
            ),
        )
        theta_t = 1 - math.exp(-o.contact_friction_per_s * dt)
        theta_n = 1 - math.exp(-o.contact_normal_damping_per_s * dt)
        override = -1.0 if o.contact_distance_m is None else o.contact_distance_m
        sets = [
            (k, c, base, second)
            for k, c, base, second in (
                (self.k1, self.cand1, 0, 0),
                (self.k2, self.cand2, self._pair_split, 1),
            )
            if k
        ]
        for index, (size, candidates, base, second) in enumerate(sets):
            impulse = self._impulses[size]
            total = batch * nodes * size
            self._det_launch(
                "contact_impulses_det",
                min(4096, (total + 127) // 128),
                128,
                (
                    np.int32(batch),
                    np.int32(nodes),
                    np.int32(len(s.tri)),
                    np.int32(size),
                    np.int32(base),
                    np.float32(override),
                    np.float64(theta_t),
                    np.float64(theta_n),
                    self.x,
                    velocity,
                    self.tri,
                    self.mass,
                    self.vthick,
                    self.tthick,
                    candidates,
                    impulse,
                    self._corner_reactions,
                    self._impulse_flags,
                ),
            )
            self._det_launch(
                "k_contact_apply_det",
                max(1, min(4096, (32 * count + 127) // 128)),
                128,
                (
                    np.int32(count),
                    np.int32(nodes),
                    np.int32(size),
                    np.int32(index == len(sets) - 1),
                    np.int32(second),
                    s.fixed,
                    s.mass64,
                    impulse,
                    self._corner_reactions,
                    self._impulse_flags,
                    self._corner_start,
                    self._corner_count1,
                    self._corner_key,
                    velocity,
                ),
            )
        self._kernel(
            "k_visc_root_position",
            4 * count,
            (
                np.int32(count),
                np.int32(nodes),
                np.float64(dt * o.edge_viscosity_per_s),
                np.float64(1 - np.exp(-o.contact_normal_damping_per_s * dt)),
                np.float64(dt),
                self.nb_ptr,
                self.nb_col,
                s.degree64,
                s.fixed,
                velocity,
                active,
                faces,
                weights,
                normal,
                wall.triangles,
                wall.velocities,
                self.x,
                v_out,
                wall.path_bound,
            ),
        )

    def _substep(self, v_in, v_out):
        if not self.fused:
            return super()._substep(v_in, v_out)
        if self.deterministic:
            return self._substep_deterministic(v_in, v_out)
        import cupy

        s = self.shell
        o = s.options
        wall = s.native_wall
        dt = o.dt_s
        # The root closest-pair search depends only on the substep's positions: it runs on
        # a forked stream (a parallel graph branch) beside the core-force kernels.
        current = torch.cuda.current_stream(self.x.device)
        side = self._side_stream
        side.wait_stream(current)
        with torch.cuda.stream(side):
            pairs = self._wall_pair_step.pairs(self.x)
        core_force = self.core_forces()
        current.wait_stream(side)
        for value in pairs:
            value.record_stream(current)
        signed, normal, faces, weights, distance_gradient = pairs
        batch, nodes = signed.shape
        count = batch * nodes
        velocity, active = self.velocity_work, self.active_work
        delta1, delta2 = self.delta_work
        self._kernel(
            "k_wall_velocity",
            count,
            (
                np.int32(count),
                np.int32(nodes),
                np.float32(0.5 * o.wall_stiffness_pa_per_m),
                np.float64(dt),
                np.float64(1 + dt * o.damping_per_s),
                signed,
                distance_gradient,
                s.nodal_area,
                s.vertex_thickness,
                s.fixed,
                wall.start_inside,
                wall.start_distance,
                wall.half_thickness,
                wall.path_bound,
                core_force,
                s.mass64,
                v_in,
                velocity,
                active,
                delta1,
                delta2,
            ),
        )
        theta_t = 1 - math.exp(-o.contact_friction_per_s * dt)
        theta_n = 1 - math.exp(-o.contact_normal_damping_per_s * dt)
        override = -1.0 if o.contact_distance_m is None else o.contact_distance_m
        sets = [(k, c) for k, c in ((self.k1, self.cand1), (self.k2, self.cand2)) if k]
        stream = torch.cuda.current_stream(self.x.device)
        deltas = (delta1, delta2)[: len(sets)]
        for index, ((size, candidates), delta) in enumerate(zip(sets, deltas, strict=True)):
            impulse = self._impulses[size]
            total = batch * nodes * size
            args = (
                np.int32(batch),
                np.int32(nodes),
                np.int32(len(s.tri)),
                np.int32(size),
                np.float32(override),
                np.float64(theta_t),
                np.float64(theta_n),
                self.x,
                velocity,
                self.tri,
                self.mass,
                self.vthick,
                self.tthick,
                candidates,
                impulse,
                delta,
            )
            with (
                cupy.cuda.Device(self.x.device.index),
                cupy.cuda.ExternalStream(stream.cuda_stream),
            ):
                self._impulse_kernel(
                    (min(4096, (total + 127) // 128),),
                    (128,),
                    tuple(cupy.from_dlpack(a) if isinstance(a, torch.Tensor) else a for a in args),
                )
            self._kernel(
                "k_contact_apply",
                32 * count,
                (
                    np.int32(count),
                    np.int32(nodes),
                    np.int32(size),
                    np.int32(index == len(sets) - 1),
                    s.fixed,
                    s.mass64,
                    impulse,
                    delta,
                    velocity,
                ),
            )
        self._kernel(
            "k_visc_root_position",
            4 * count,
            (
                np.int32(count),
                np.int32(nodes),
                np.float64(dt * o.edge_viscosity_per_s),
                np.float64(1 - np.exp(-o.contact_normal_damping_per_s * dt)),
                np.float64(dt),
                self.nb_ptr,
                self.nb_col,
                s.degree64,
                s.fixed,
                velocity,
                active,
                faces,
                weights,
                normal,
                wall.triangles,
                wall.velocities,
                self.x,
                v_out,
                wall.path_bound,
            ),
        )
        # The cached root geometry is immutable (zero-velocity advance is a no-op).

    # -------------------------------------------------------------- interval graph
    def interval_captured(self, blocks):
        return blocks in self.interval_graphs

    def _block_body(self, *, exact=False):
        shell = self.shell
        with shell.native_wall._execution.deferred_guard():
            if self.broad_phase == "device":
                shell.native_wall.update_candidates(self.x)
                self._broad_phase()
            else:
                shell.update_contact_candidates(self.x)
                self._copy_candidates()
        if self.deterministic:
            self._build_buckets()
        left, right = self.v, self.v2
        wall = shell.native_wall
        for _ in range(self.steps):
            if exact:
                # Neighbour-list rule: a query whose certificate is spent gets its candidates
                # rebuilt at the current positions before the substep uses them.
                self.exact_rebuilt_queries += wall.rebuild_exhausted(self.x)
                self.exact_certified &= bool(wall.candidate_coverage())
            self._substep(left, right)
            left, right = right, left
        if left is not self.v:
            self.v.copy_(left)
        if not exact:
            self._coverage.logical_and_(wall.candidate_coverage())
            # Worst use of the certificate this block (fail above 1): 2 path / margin over the
            # queries that are neither inactive nor exempt (infinite margin).
            use = 2 * wall.path_bound / wall.margin.clamp_min(1e-300)
            use = torch.where(
                wall._inactive() | ~wall.active_nodes[None], torch.zeros_like(use), use
            )
            self._worst.copy_(torch.maximum(self._worst, use.max()))

    def _capture_interval(self, blocks):
        import cupy

        wall = self.shell.native_wall
        saved_wall = wall.state_dict()
        saved_x, saved_v = self.x.clone(), self.v.clone()
        saved_pressure = self.pressure.clone()
        device = self.x.device

        def restore():
            self.x.copy_(saved_x)
            self.v.copy_(saved_v)
            self.pressure.copy_(saved_pressure)
            wall.load_state_dict(saved_wall)

        with torch.cuda.device(device):
            stream = torch.cuda.Stream(device=device)
            stream.wait_stream(torch.cuda.current_stream(device))
            with torch.cuda.stream(stream), cupy.cuda.ExternalStream(stream.cuda_stream):
                # Warm-up (module load, allocator) of every captured operation.
                self.pressure.copy_(self._pressure_table[:1])
                self._block_body()
            torch.cuda.current_stream(device).wait_stream(stream)
            torch.cuda.synchronize(device)
            restore()
            capture_exclusion.quiesce("valves.shell.shell_rounded_device")
            graph = torch.cuda.CUDAGraph()
            with (
                torch.cuda.graph(graph, stream=stream),
                cupy.cuda.ExternalStream(stream.cuda_stream),
            ):
                self._coverage.fill_(True)
                self._worst.zero_()
                for block in range(blocks):
                    self.pressure.copy_(self._pressure_table[block : block + 1])
                    self._block_body()
            restore()
        self.interval_graphs[blocks] = graph

    def prepare_interval(self, blocks):
        """Compile and capture the ``blocks``-block interval graph ahead of the first step.

        State neutral: positions, velocities, load, root state and candidate sets are
        restored, so the first ``step_interval`` replays exactly as if it had captured.
        """
        if blocks in self.interval_graphs:
            return False
        if self._pressure_table is None or len(self._pressure_table) < blocks:
            device = self.x.device
            self._pressure_table = torch.zeros(blocks, dtype=torch.float64, device=device)
            self._pinned = torch.zeros(blocks, dtype=torch.float64, pin_memory=True)
        wall = self.shell.native_wall
        saved_wall = wall.state_dict()
        saved = [t.clone() for t in (self.x, self.v, self.pressure, self.cand1, self.cand2)]
        self._refresh()  # initial candidates for the warm-up substep, as in step_interval
        self._capture_interval(blocks)
        for target, value in zip(
            (self.x, self.v, self.pressure, self.cand1, self.cand2), saved, strict=True
        ):
            target.copy_(value)
        wall.load_state_dict(saved_wall)
        torch.cuda.synchronize(self.x.device)
        return True

    def step_interval(self, pressures_pa):
        """Advance ``len(pressures_pa)`` replay blocks (one per load value) in one launch."""
        import cupy

        blocks = len(pressures_pa)
        device = self.x.device
        if self._pressure_table is None or len(self._pressure_table) < blocks:
            self._pressure_table = torch.zeros(blocks, dtype=torch.float64, device=device)
            self._pinned = torch.zeros(blocks, dtype=torch.float64, pin_memory=True)
        # The previous step's host read completed every use of the pinned buffer.
        self._pinned[:blocks] = torch.tensor(pressures_pa, dtype=torch.float64)
        self._pressure_table[:blocks].copy_(self._pinned[:blocks], non_blocking=True)
        guard = self.shell.native_wall._execution.immutable_predicate()
        if blocks not in self.interval_graphs:
            self._refresh()  # initial candidates for the warm-up substep
            self._capture_interval(blocks)
        snapshot = self._snapshot()
        with torch.cuda.device(device), cupy.cuda.Device(device.index):
            self.interval_graphs[blocks].replay()
        flags = torch.stack(
            (guard.to(torch.float64), self._coverage.to(torch.float64), self._worst)
        )
        guard_ok, covered, worst = flags.tolist()
        self.intervals += 1
        self.worst_use = max(self.worst_use, worst)
        if not guard_ok:
            raise ValueError("Cached wall geometry or zero velocity changed")
        if not covered:
            # A block ran past the candidate certificate (2 path >= margin for a query near the
            # root): redo this interval from its saved start with the neighbour-list rule.
            self._replay_exact(blocks, snapshot)

    def _snapshot(self):
        wall = self.shell.native_wall
        return self.x.clone(), self.v.clone(), self.pressure.clone(), wall.state_dict()

    def _replay_exact(self, blocks, snapshot):
        """Redo ``blocks`` replay blocks from ``snapshot`` without a graph: every substep first
        rebuilds, by the exact search at the current positions, the root candidates of each
        query whose certificate is spent (``NativeShellWall.rebuild_exhausted``), so the wall
        force is that of the dense search. The leaflet candidate cadence (one refresh per block)
        and every kernel are those of the graph. ``NativeWallCoverageError`` remains when a
        query cannot be certified after its rebuild (a zero margin)."""
        x, v, pressure, wall_state = snapshot
        wall = self.shell.native_wall
        self.x.copy_(x)
        self.v.copy_(v)
        self.pressure.copy_(pressure)
        wall.load_state_dict(wall_state)
        self.exact_certified = True
        with torch.cuda.device(self.x.device), wall._execution.deferred_guard():
            for block in range(blocks):
                self.pressure.copy_(self._pressure_table[block : block + 1])
                self._block_body(exact=True)
        self.exact_intervals += 1
        self.exact_interval_indices.append(self.intervals - 1)
        if not self.exact_certified:
            raise NativeWallCoverageError(
                "Native wall candidate coverage is unqualified after the exact rebuild; "
                "reject trial or use dense mode" + self._uncovered_queries(wall)
            )

    def _uncovered_queries(self, wall):
        """What an uncertified query looks like, for the refusal message: the vertices whose
        certificate is spent right after the rebuild, with their margin, their distance at the
        last rebuild and their position (local to the world frame of the wall)."""
        spent = wall.exhausted()[0].nonzero().flatten()
        if not len(spent):
            return " (no spent query at the end of the interval)"
        shown = spent[:6].tolist()
        rows = [
            f"{v}: margin {float(wall.margin[0, v]):.3g} m, distance "
            f"{float(wall.start_distance[0, v]):.3g} m, at "
            f"{[round(float(c), 4) for c in self.x[0, v].tolist()]}"
            for v in shown
        ]
        return f"; {len(spent)} uncertified queries, first: " + "; ".join(rows)

    def certificate_report(self):
        """Use of the wall-candidate certificate by this runner since it was built."""
        return {
            "intervals": self.intervals,
            "intervals_redone_with_rebuild": self.exact_intervals,
            "queries_rebuilt": self.exact_rebuilt_queries,
            "redone_interval_indices": list(self.exact_interval_indices),
            "worst_two_path_over_margin": self.worst_use,
        }


def rounded_device_graph_runner(shell, steps_per_replay, execution="hybrid_device"):
    if execution not in EXECUTIONS:
        raise ValueError(f"Unknown device execution {execution}")
    runner = RoundedDeviceGraphRunner(
        shell,
        steps_per_replay,
        fused=execution in ("hybrid_device", "hybrid_device_bp", "hybrid_fused"),
        interval=execution in ("hybrid_device", "hybrid_device_bp", "hybrid_interval"),
        broad_phase="device" if execution == "hybrid_device_bp" else "torch",
    )
    return runner.runner()
