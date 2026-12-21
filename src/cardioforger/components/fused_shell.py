"""Fused CUDA executor of ``LeafletShell`` substeps (experimental, execution only).

``LeafletShell.graph_runner`` replays a captured CUDA graph of autograd steps:
every substep is a few hundred small kernels, so the explicit 2 us leaflet step
is launch bound. ``fused_runner`` instead advances a whole replay block inside
ONE kernel launch per batch case (one thread block each), with the same energies
(closed-form gradients of the autograd energies, FP32 forces from FP32 positions
as in the default float32 model), the same FP64 state and the same update order.
Contact candidates are refreshed between launches exactly like the graph path.

Supported: fixed supports, the bench cylinder wall, chords, opposing-leaflet and
same-leaflet contact with friction/normal damping, edge viscosity, mean-curvature
and hinge bending. Moving supports and native walls keep the graph path (ValueError).
Results agree with the graph path to FP32 round-off per step, not bitwise.
"""

import math
from pathlib import Path

import numpy as np
import torch

from cardioforger.core import capture_exclusion

_KERNEL = None
_INT_FIELDS = (
    "n t lap hinge chord edge2 k1 k2 steps use_mc use_hinge use_wall use_damp_contact n_prof"
)
_FLOAT_FIELDS = (
    "c0 c1 c2 qcap ec d1 d2 contact_k contact_distance wall_reach wall_k chord_k "
    "theta_t theta_n axis_x axis_y axis_z center_x center_y center_z lock_q lock_k"
)
_DOUBLE_FIELDS = "dt damping edge_visc"


def _kernel():
    global _KERNEL
    if _KERNEL is None:
        import cupy

        _KERNEL = cupy.RawKernel(
            Path(__file__).with_suffix(".cu").read_text(),
            "shell_substeps",
            options=("--std=c++17",),
        )
    return _KERNEL


def fused_supported(shell):
    """Reason the fused executor cannot run ``shell``, or None."""
    if getattr(shell, "commissural_fusion", None) is not None:
        return "commissural fusion requires projected graph execution"
    if shell.moving_supports:
        return "moving supports"
    if shell.native_wall is not None:
        return "native wall"
    if shell.device.type != "cuda":
        return "CUDA device required"
    if shell.dtype != torch.float32:
        return "float32 force evaluation required"
    return None


class FusedShellRunner:
    """Same contract as ``LeafletShell.graph_runner``: (run, x, v, pressure)."""

    threads = 512

    def __init__(self, shell, steps_per_replay):
        reason = fused_supported(shell)
        if reason is not None:
            raise ValueError(f"Fused shell executor unsupported: {reason}")
        if getattr(shell, "edge_contact", False) and type(self) is FusedShellRunner:
            raise ValueError("Edge-edge contact requires the kernels (graph) executor")
        self._initialize_buffers(shell, steps_per_replay)

    def _initialize_buffers(self, shell, steps_per_replay):
        """Pack force inputs only; moving execution needs its own explicit policy."""
        self.shell, self.steps = shell, int(steps_per_replay)
        # Lets LeafletShell.set_chord_anchors update this executor's float32 copy.
        shell.executor_buffers = self
        dev = shell.device
        i32 = dict(dtype=torch.int32, device=dev)
        f32 = dict(dtype=torch.float32, device=dev)
        o = shell.options
        m = shell.material

        def f(t):
            return t.detach().to(**f32).contiguous()

        def i(t):
            return t.detach().to(**i32).contiguous()

        self.tri = i(shell.tri)
        self.dm_inv = f(shell.dm_inv.reshape(-1, 4))
        self.volume = f(shell.volume)
        self.factor = f(shell.factor)
        self.mass = shell.mass64.detach().contiguous()
        self.fixed = shell.fixed.to(torch.uint8).contiguous()
        law = o.bending_law
        self.use_mc = law in ("mean_curvature", "both")
        self.use_hinge = law in ("hinge", "both") and len(shell.hinge) > 0
        self.lap_i, self.lap_j, self.lap_w = i(shell.lap_i), i(shell.lap_j), f(shell.lap_w)
        self.vertex_area = f(shell.vertex_area)
        self.curvature0 = f(shell.curvature0)
        self.curvature_mask = shell.curvature_vertex.to(torch.uint8).contiguous()
        self.rigidity = f(shell.rigidity)
        self.hinge = i(shell.hinge.reshape(-1, 4)) if len(shell.hinge) else i(torch.zeros(4))
        self.hinge_weight = f(shell.hinge_weight) if len(shell.hinge) else f(torch.zeros(1))
        self.hinge_angle0 = f(shell.hinge_angle0) if len(shell.hinge) else f(torch.zeros(1))
        self.nodal_area = f(shell.nodal_area)
        self.vthick = f(shell.vertex_thickness)
        self.tthick = f(shell.triangle_thickness)
        self.k1 = shell.candidates.shape[-1] if shell.has_contact else 0
        self.k2 = shell.self_candidates.shape[-1] if shell.self_mask is not None else 0
        batch, n = shell.batch, len(shell.X)
        self.cand1 = torch.full((batch, n, max(self.k1, 1)), -1, **i32)
        self.cand2 = torch.full((batch, n, max(self.k2, 1)), -1, **i32)
        chords = shell.chords
        self.chord_v = i(chords[:, 0]) if len(chords) else i(torch.zeros(1))
        self.chord_anchor = f(shell.chord_anchor) if len(chords) else f(torch.zeros(3))
        self.chord_rest = f(shell.chord_rest) if len(chords) else f(torch.zeros(1))
        # Per-chord stiffness (uniform chord_stiffness_n_per_m unless the axial law).
        self.chord_kv = f(shell.chord_k) if len(chords) else f(torch.zeros(1))
        profile = torch.tensor(o.wall_profile or [(0.0, 0.0)], dtype=torch.float64)
        self.prof_z, self.prof_r = f(profile[:, 0].to(dev)), f(profile[:, 1].to(dev))
        self.edge_i, self.edge_j = i(shell.edge_i), i(shell.edge_j)
        self.degree = shell.degree64.detach().contiguous()
        qcap = shell.q_cap
        finite = math.isfinite(qcap)
        ec = math.exp(m.c2 * qcap * qcap) if finite else 0.0
        dt = o.dt_s
        params = dict(
            n=n,
            t=len(shell.tri),
            lap=len(shell.lap_i),
            hinge=len(shell.hinge),
            chord=len(chords),
            edge2=len(shell.edge_i),
            k1=self.k1,
            k2=self.k2,
            steps=self.steps,
            use_mc=int(self.use_mc),
            use_hinge=int(self.use_hinge),
            use_wall=int(o.wall_radius_m is not None or o.wall_profile is not None),
            n_prof=0 if o.wall_profile is None else len(o.wall_profile),
            use_damp_contact=int(
                (shell.has_contact or shell.self_mask is not None)
                and bool(o.contact_friction_per_s or o.contact_normal_damping_per_s)
            ),
            c0=m.c0_pa,
            c1=m.c1_pa,
            c2=m.c2,
            qcap=qcap if finite else 3.4e38,
            ec=ec,
            d1=2 * m.c2 * qcap * ec if finite else 0.0,
            d2=ec * (2 * m.c2 + 4 * m.c2**2 * qcap * qcap) if finite else 0.0,
            contact_k=o.contact_stiffness_pa_per_m,
            contact_distance=o.contact_distance_m if o.contact_distance_m is not None else -1.0,
            wall_reach=(0.5 * shell.contact_distance)
            if o.wall_profile is not None
            else (o.wall_radius_m - 0.5 * shell.contact_distance)
            if o.wall_radius_m is not None
            else 0.0,
            lock_q=o.membrane_lock_q,
            lock_k=o.membrane_lock_k_pa,
            wall_k=o.wall_stiffness_pa_per_m,
            chord_k=o.chord_stiffness_n_per_m,
            theta_t=1 - math.exp(-o.contact_friction_per_s * dt),
            theta_n=1 - math.exp(-o.contact_normal_damping_per_s * dt),
            axis_x=float(shell.axis[0]),
            axis_y=float(shell.axis[1]),
            axis_z=float(shell.axis[2]),
            center_x=float(shell.center[0]),
            center_y=float(shell.center[1]),
            center_z=float(shell.center[2]),
            dt=dt,
            damping=o.damping_per_s,
            edge_visc=o.edge_viscosity_per_s,
        )
        self.params_dict = params
        self.int_params = torch.tensor([params[k] for k in _INT_FIELDS.split()], **i32)
        self.float_params = torch.tensor([params[k] for k in _FLOAT_FIELDS.split()], **f32)
        self.double_params = torch.tensor(
            [params[k] for k in _DOUBLE_FIELDS.split()], dtype=torch.float64, device=dev
        )
        stride = (n + 1) // 2 * 2
        self.shared_bytes = stride * 3 * (8 * 2 + 4 * 3)
        x, v = shell.initial_state()
        self.x, self.v = x.contiguous(), v.contiguous()
        self.pressure = torch.zeros(batch, dtype=torch.float64, device=dev)

    def _refresh(self):
        shell = self.shell
        shell.update_contact_candidates(self.x)
        self._copy_candidates()

    def _copy_candidates(self):
        shell = self.shell
        if self.k1:
            self.cand1.copy_(torch.where(shell.candidate_valid, shell.candidates, -1))
        if self.k2:
            self.cand2.copy_(torch.where(shell.self_candidate_valid, shell.self_candidates, -1))
        if getattr(self, "ke", 0):
            cand = torch.where(shell.edge_candidate_valid, shell.edge_candidates, -1)
            b, ne = cand.shape[:2]
            self.ecand.copy_(cand.view(b, ne, -1, self.edge_set).permute(2, 0, 1, 3))

    def run(self):
        import cupy

        self._refresh()
        kernel = _kernel()
        kernel.max_dynamic_shared_size_bytes = self.shared_bytes
        arrays = (
            self.int_params,
            self.float_params,
            self.double_params,
            self.x,
            self.v,
            self.pressure,
            self.factor,
            self.mass,
            self.fixed,
            self.tri,
            self.dm_inv,
            self.volume,
            self.lap_i,
            self.lap_j,
            self.lap_w,
            self.vertex_area,
            self.curvature0,
            self.curvature_mask,
            self.rigidity,
            self.hinge,
            self.hinge_weight,
            self.hinge_angle0,
            self.nodal_area,
            self.vthick,
            self.tthick,
            self.cand1,
            self.cand2,
            self.chord_v,
            self.chord_anchor,
            self.chord_rest,
            self.chord_kv,
            self.prof_z,
            self.prof_r,
            self.edge_i,
            self.edge_j,
            self.degree,
        )
        device = self.x.device
        with (
            torch.cuda.device(device),
            cupy.cuda.Device(device.index),
            cupy.cuda.ExternalStream(torch.cuda.current_stream(device).cuda_stream),
        ):
            kernel(
                (self.shell.batch,),
                (self.threads,),
                tuple(cupy.from_dlpack(a) for a in arrays),
                shared_mem=self.shared_bytes,
            )

    def runner(self):
        return self.run, self.x, self.v, self.pressure


def fused_runner(shell, steps_per_replay):
    """(run, x, v, pressure) advancing ``steps_per_replay`` substeps per launch."""
    return FusedShellRunner(shell, steps_per_replay).runner()


def _csr(rows, cols, values, n):
    order = torch.argsort(rows, stable=True)
    rows, cols = rows[order], cols[order]
    counts = torch.bincount(rows, minlength=n)
    ptr = torch.zeros(n + 1, dtype=torch.int64, device=rows.device)
    ptr[1:] = torch.cumsum(counts, 0)
    out = [ptr.to(torch.int32).contiguous(), cols.to(torch.int32).contiguous()]
    if values is not None:
        out.append(values[order].to(torch.float32).contiguous())
    return out


class GraphShellRunner(FusedShellRunner):
    """Grid-wide phase kernels (all SMs) captured as one CUDA graph per replay block.

    Same arithmetic as ``FusedShellRunner`` with vertex-owned gathers for the
    Laplacian, normals and edge viscosity; nine launches per substep at most.
    The contact broad phase (k nearest allowed triangles by centroid, as the torch
    topk of ``update_contact_candidates``) is the first node of the captured block.
    With ``prune`` the candidates farther than a conservative cutoff (2x largest
    reference circumradius + largest thickness + 1 mm, i.e. unreachable within a
    100 us block below 10 m/s) are dropped from the narrow phase.
    """

    threads = 256

    def __init__(self, shell, steps_per_replay, *, prune=True, device_broad_phase=True):
        super().__init__(shell, steps_per_replay)
        self._initialize_grid_buffers(shell, prune=prune, device_broad_phase=device_broad_phase)

    def _initialize_grid_buffers(self, shell, *, prune, device_broad_phase):
        """Pack kernel inputs/scratch without selecting a state integrator."""
        self.device_broad_phase = device_broad_phase
        X = shell.X64
        corners = X[shell.tri]
        centroid = corners.mean(1, keepdim=True)
        circumradius = float((corners - centroid).norm(dim=-1).max())
        self.cutoff = (
            2 * circumradius + float(shell.vertex_thickness.max()) + 1e-3 if prune else 3.0e38
        )
        self.mask1 = shell.contact_mask.to(torch.uint8).contiguous() if self.k1 else None
        self.mask2 = shell.self_mask.to(torch.uint8).contiguous() if self.k2 else None
        # Opposing-leaflet edge-edge contact (kernels executor only).
        self.ke = shell.edge_candidates.shape[-1] if getattr(shell, "edge_contact", False) else 0
        if self.ke:
            if shell.edge_set_size > 32:
                raise ValueError("Edge broad phase supports at most 32 candidates per set")
            self.ne = len(shell.edges)
            self.edges = shell.edges.to(torch.int32).contiguous()
            self.edge_masks = [m.to(torch.uint8).contiguous() for m in shell.edge_masks]
            self.edge_set = shell.edge_set_size
            self.edge_ip = torch.tensor([self.ne, self.ne], dtype=torch.int32, device=shell.device)
            self.mid_d = torch.zeros(
                (shell.batch, self.ne, 3), dtype=torch.float64, device=shell.device
            )
            self.mid_f = torch.zeros(
                (shell.batch, self.ne, 3), dtype=torch.float32, device=shell.device
            )
            self.earea = shell.edge_area.float().contiguous()
            self.ethick = shell.edge_thickness.float().contiguous()
            # (set, case, edge, k): the block broad phase writes one set at a time.
            self.ecand = torch.full(
                (len(self.edge_masks), shell.batch, self.ne, self.edge_set),
                -1,
                dtype=torch.int32,
                device=shell.device,
            )
        pairs = getattr(shell, "chord_pairs", None)
        self.npairs = 0 if pairs is None else len(pairs)
        self.chord_pairs = (
            pairs.to(torch.int32).contiguous()
            if self.npairs
            else torch.zeros(2, dtype=torch.int32, device=shell.device)
        )
        self.chord_reach = (
            shell.chord_reach.float().contiguous()
            if self.npairs
            else torch.zeros(1, dtype=torch.float32, device=shell.device)
        )
        if not self.ke:
            self.ne = self.edge_set = 0
            self.edge_masks = []
            self.edges = torch.zeros(2, dtype=torch.int32, device=shell.device)
            # Checkpoint restores can mutate candidates without rebinding the topology.
            self.ecand = torch.zeros_like(self.edges)
            self.earea = self.ethick = torch.zeros(1, dtype=torch.float32, device=shell.device)
        import cupy

        dev = shell.device
        n = len(shell.X)
        self.lap_ptr, self.lap_col, self.lap_wc = _csr(shell.lap_i, shell.lap_j, shell.lap_w, n)
        corners = shell.tri.flatten()
        faces = torch.arange(len(shell.tri), device=dev).repeat_interleave(3)
        self.vf_ptr, self.vf_tri = _csr(corners, faces, None, n)
        self.nb_ptr, self.nb_col = _csr(shell.edge_i, shell.edge_j, None, n)
        shape = self.x.shape
        self.force = torch.zeros(shape, dtype=torch.float32, device=dev)
        self.lam = torch.zeros_like(self.force)
        self.mu = torch.zeros_like(self.force)
        self.dv = torch.zeros_like(self.force)
        self.v2 = torch.zeros_like(self.v)
        self.centroids = torch.zeros(
            (shell.batch, len(shell.tri), 3), dtype=torch.float32, device=dev
        )
        module = cupy.RawModule(
            code=Path(__file__).with_name("fused_shell_graph.cu").read_text(),
            options=("--std=c++17",),
        )
        self.kernels = {
            name: module.get_function(name)
            for name in (
                "k_candidates",
                "k_centroids",
                "k_candidates_block",
                "k_vertex",
                "k_forces",
                "k_velocity",
                "k_damp",
                "k_damp_apply",
                "k_visc_position",
                "k_edge_mid",
            )
        }
        self.graph = None

    def _launch(self, name, count, *args):
        import cupy

        blocks = max(1, min(4096, (int(count) + self.threads - 1) // self.threads))
        converted = tuple(
            cupy.from_dlpack(a)
            if isinstance(a, torch.Tensor)
            else (a if isinstance(a, np.generic) else np.int32(a))
            for a in args
        )
        self.kernels[name]((blocks,), (self.threads,), converted)

    def _substep(self, v_in, v_out):
        s = self.shell
        b = s.batch
        n = len(s.X)
        params = (self.int_params, self.float_params, self.double_params, b)
        p = self.params_dict
        self._launch(
            "k_vertex", b * n, *params, self.x, self.force, self.lam, self.mu, self.factor,
            self.lap_ptr, self.lap_col, self.lap_wc, self.vf_ptr, self.vf_tri, self.tri,
            self.vertex_area, self.curvature0, self.curvature_mask, self.rigidity,
        )  # fmt: skip
        total = (
            p["t"]
            + (p["lap"] if p["use_mc"] else 0)
            + (p["hinge"] if p["use_hinge"] else 0)
            + p["chord"]
            + (n if p["use_wall"] else 0)
            + n * (p["k1"] + p["k2"])
            + self.ne * self.ke
            + self.npairs
        )  # ke = sets x per-set candidates
        self._launch(
            "k_forces", b * total, *params, self.x, self.force, self.lam, self.mu, self.pressure,
            self.factor, self.tri, self.dm_inv, self.volume, self.lap_i, self.lap_j, self.lap_w,
            self.hinge, self.hinge_weight, self.hinge_angle0, self.fixed, self.nodal_area,
            self.vthick, self.tthick, self.cand1, self.cand2, self.chord_v, self.chord_anchor,
            self.chord_rest, self.chord_kv, self.prof_z, self.prof_r, self.ne, self.edge_set,
            len(self.edge_masks), self.edges, self.ecand, self.earea, self.ethick, self.npairs,
            self.chord_pairs, self.chord_reach,
        )  # fmt: skip
        self._launch(
            "k_velocity", b * 3 * n, *params, v_in, self.force, self.dv, self.mass, self.fixed
        )
        if p["use_damp_contact"]:
            sets = [k for k, size in ((0, p["k1"]), (1, p["k2"])) if size]
            for index, which in enumerate(sets):
                size = p["k1"] if which == 0 else p["k2"]
                self._launch(
                    "k_damp", b * n * size, *params, which, self.x, v_in, self.dv, self.mass,
                    self.tri, self.vthick, self.tthick, self.cand1, self.cand2,
                )  # fmt: skip
                last = int(index == len(sets) - 1)
                self._launch("k_damp_apply", b * 3 * n, *params, last, v_in, self.dv, self.fixed)
        self._launch(
            "k_visc_position", b * n, *params, self.x, v_in, v_out, self.nb_ptr, self.nb_col,
            self.degree, self.fixed,
        )  # fmt: skip

    def _broad_phase(self):
        import cupy

        b, n = self.shell.batch, len(self.shell.X)
        if self.ke:
            self._launch("k_edge_mid", b * self.ne, n, self.ne, b, self.x, self.edges,
                         self.mid_d, self.mid_f)  # fmt: skip
            for k, mask in enumerate(self.edge_masks):
                args = (self.edge_ip, np.int32(b), np.int32(self.edge_set), np.float32(self.cutoff),
                        self.mid_d, self.mid_f, mask, self.ecand[k])  # fmt: skip
                converted = tuple(
                    cupy.from_dlpack(a) if isinstance(a, torch.Tensor) else a for a in args
                )
                self.kernels["k_candidates_block"]((min(b * self.ne, 65535),), (128,), converted)
        if not (self.k1 or self.k2):
            return
        self._launch("k_centroids", b * len(self.shell.tri), self.int_params, b, self.x, self.tri,
                     self.centroids)  # fmt: skip
        for k, mask, out in ((self.k1, self.mask1, self.cand1), (self.k2, self.mask2, self.cand2)):
            if k:
                if k > 32:
                    raise ValueError("Device broad phase supports at most 32 candidates")
                args = (self.int_params, np.int32(b), np.int32(k), np.float32(self.cutoff),
                        self.x, self.centroids, mask, out)  # fmt: skip
                converted = tuple(
                    cupy.from_dlpack(a) if isinstance(a, torch.Tensor) else a for a in args
                )
                self.kernels["k_candidates_block"]((min(b * n, 65535),), (128,), converted)

    def _capture(self):
        import cupy

        device = self.x.device
        with torch.cuda.device(device):
            stream = torch.cuda.Stream(device=device)
            capture_exclusion.quiesce("valves.shell.fused_shell")
            graph = torch.cuda.CUDAGraph()
            saved = (self.x.clone(), self.v.clone())
            # Warm-up launch on the side stream (module load) before capture.
            stream.wait_stream(torch.cuda.current_stream(device))
            with torch.cuda.stream(stream), cupy.cuda.ExternalStream(stream.cuda_stream):
                self._substep(self.v, self.v2)
            torch.cuda.current_stream(device).wait_stream(stream)
            torch.cuda.synchronize(device)
            with torch.cuda.graph(graph, stream=stream):
                with cupy.cuda.ExternalStream(stream.cuda_stream):
                    if self.device_broad_phase:
                        self._broad_phase()
                    a, b = self.v, self.v2
                    for _ in range(self.steps):
                        self._substep(a, b)
                        a, b = b, a
                if a is not self.v:
                    self.v.copy_(a)
            self.x.copy_(saved[0])
            self.v.copy_(saved[1])
        self.graph = graph

    def run(self):
        import cupy

        if not self.device_broad_phase:
            self._refresh()  # torch topk, no pruning (reference broad phase)
        elif self.graph is None:
            self._refresh()  # initial candidates for the warm-up substep
        if self.graph is None:
            self._capture()
        device = self.x.device
        with torch.cuda.device(device), cupy.cuda.Device(device.index):
            self.graph.replay()


def graph_kernel_runner(shell, steps_per_replay):
    """(run, x, v, pressure) replaying a captured multi-kernel block per call."""
    return GraphShellRunner(shell, steps_per_replay).runner()
