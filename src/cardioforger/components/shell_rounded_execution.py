"""Opt-in hybrid shell execution with the existing native-wall and fusion laws."""

import copy
from pathlib import Path

import torch

from cardioforger.components.fused_shell import GraphShellRunner
from cardioforger.components.shell_wall_contact import NativeWallCoverageError
from cardioforger.core import capture_exclusion


def rounded_core_source():
    """``fused_shell_graph.cu`` with the two exact AD branch conventions of this executor.

    Kept local to this experimental executor; never alters the default mitral grid kernels.
    """
    code = Path(__file__).with_name("fused_shell_graph.cu").read_text()
    old_det = "float det = fmaxf(C00 * C11 - C01 * C01, 1e-12f);"
    old_inv = "float inv = (det > 1e-12f) ? 1.0f / (det * det) : 0.0f;"
    old_exp = "else dw = 0.5f * p.c0 + p.c1 * p.c2 * q * expf(p.c2 * q * q);"
    for anchor in (old_det, old_inv, old_exp):
        if code.count(anchor) != 1:
            raise RuntimeError("Hybrid core source changed; requalify AD boundary conventions")
    code = code.replace(
        old_det, "float rawdet = C00 * C11 - C01 * C01; float det = fmaxf(rawdet, 1e-12f);"
    )
    code = code.replace(old_inv, "float inv = (rawdet >= 1e-12f) ? 1.0f / (det * det) : 0.0f;")
    return code.replace(
        old_exp,
        "else dw = 0.5f * p.c0 + "
        "(q == p.qcap ? 0.5f : 1.0f) * p.c1 * p.c2 * q * "
        "expf(p.c2 * q * q);",
    )


class RoundedGraphRunner(GraphShellRunner):
    """Grid-kernel core forces, reference integration, static native root only."""

    def __init__(self, shell, steps_per_replay):
        if shell.device.type != "cuda" or shell.dtype != torch.float32:
            raise ValueError("Rounded hybrid execution requires CUDA FP32 force evaluation")
        if shell.native_wall is None or shell.moving_supports:
            raise ValueError("Rounded hybrid execution requires a static native wall and supports")
        if bool((shell.native_wall.velocities != 0).any()):
            raise ValueError("Rounded hybrid execution requires zero prescribed wall velocity")
        if shell.options.wall_radius_m is not None or shell.options.wall_profile is not None:
            raise ValueError("Rounded hybrid execution excludes cylindrical or profile walls")
        if shell.options.contact_distance_m is not None and shell.options.contact_distance_m <= 0:
            raise ValueError("Rounded hybrid execution requires a positive contact override")
        if not isinstance(steps_per_replay, int) or steps_per_replay < 1:
            raise ValueError("Positive integer replay steps required")
        if getattr(shell, "edge_contact", False):
            raise ValueError("Rounded hybrid execution has no edge-edge or chord contact")
        # This view constructs buffers for the supported core force kernels only.
        # It never advances, edits or temporarily detaches the original model.
        core = copy.copy(shell)
        core.native_wall = None
        core.commissural_fusion = None
        super().__init__(core, steps_per_replay, prune=False, device_broad_phase=False)
        # Keep two exact AD branch conventions local to this experimental
        # executor; never alter the existing default mitral grid kernels.
        import cupy

        module = cupy.RawModule(code=rounded_core_source(), options=("--std=c++17",))
        self.kernels["k_forces"] = module.get_function("k_forces")
        self.shell = shell
        shell.executor_buffers = self
        self._wall_pair_step = None
        if shell.native_wall.execution_backend == "static_closest_cached":
            from cardioforger.components.shell_rounded_wall import StaticWallPairStep

            self._wall_pair_step = StaticWallPairStep(shell)

    def core_forces(self):
        """Evaluate the existing grid kernels, without a cylindrical/native wall."""
        s = self.shell
        batch, nodes = s.batch, len(s.X)
        params = (self.int_params, self.float_params, self.double_params, batch)
        p = self.params_dict
        self._launch(
            "k_vertex", batch * nodes, *params, self.x, self.force, self.lam, self.mu,
            self.factor, self.lap_ptr, self.lap_col, self.lap_wc, self.vf_ptr, self.vf_tri,
            self.tri, self.vertex_area, self.curvature0, self.curvature_mask, self.rigidity,
        )  # fmt: skip
        total = (
            p["t"]
            + (p["lap"] if p["use_mc"] else 0)
            + (p["hinge"] if p["use_hinge"] else 0)
            + p["chord"]
            + (nodes if p["use_wall"] else 0)
            + nodes * (p["k1"] + p["k2"])
        )
        # Rounded shells carry no edge-edge or chord contact: empty sets.
        self._launch(
            "k_forces", batch * total, *params, self.x, self.force, self.lam, self.mu,
            self.pressure, self.factor, self.tri, self.dm_inv, self.volume, self.lap_i,
            self.lap_j, self.lap_w, self.hinge, self.hinge_weight, self.hinge_angle0,
            self.fixed, self.nodal_area, self.vthick, self.tthick, self.cand1, self.cand2,
            self.chord_v, self.chord_anchor, self.chord_rest, self.chord_kv,
            self.prof_z, self.prof_r, 0, 0, 0, self.edges, self.ecand, self.earea, self.ethick,
            0, self.chord_pairs, self.chord_reach,
        )  # fmt: skip
        return self.force

    def _contact_velocity(self, x, velocity):
        return self.shell.contact_damping(x, velocity)

    def _substep(self, v_in, v_out):
        s = self.shell
        dt = s.options.dt_s
        core_force = self.core_forces()
        # Native wall AD uses precisely the original force dtype, geometry cache,
        # candidate identities and inactive-query mask. No normal-law rewrite here.
        wall_pairs = wall_active = None
        if self._wall_pair_step is None:
            with torch.enable_grad():
                query = self.x.detach().to(s.dtype).requires_grad_(True)
                wall_gradient = torch.autograd.grad(s.wall_energy(query), query)[0]
        else:
            wall_pairs = self._wall_pair_step.pairs(self.x)
            wall_gradient, wall_active = self._wall_pair_step.gradient_and_active(wall_pairs)
        force = core_force - wall_gradient
        velocity = (v_in + dt * (force.to(self.x.dtype) / s.mass64[None, :, None])) / (
            1 + dt * s.options.damping_per_s
        )
        velocity = torch.where(s.fixed_mask, torch.zeros_like(velocity), velocity)
        if (s.has_contact or s.self_mask is not None) and (
            s.options.contact_friction_per_s or s.options.contact_normal_damping_per_s
        ):
            velocity = self._contact_velocity(self.x, velocity)
            velocity = torch.where(s.fixed_mask, torch.zeros_like(velocity), velocity)
        if s.options.edge_viscosity_per_s:
            gathered = velocity.index_select(1, s.edge_j)
            neighbour = torch.zeros_like(velocity).index_add_(1, s.edge_i, gathered)
            mean = neighbour / s.degree64[None, :, None]
            velocity = velocity + dt * s.options.edge_viscosity_per_s * (mean - velocity)
            velocity = torch.where(s.fixed_mask, torch.zeros_like(velocity), velocity)
        if s.options.contact_normal_damping_per_s:
            if wall_pairs is None:
                velocity = s.native_wall.damp(
                    self.x,
                    velocity,
                    s.vertex_thickness,
                    s.fixed,
                    s.options.contact_normal_damping_per_s,
                    dt,
                )
            else:
                velocity = self._wall_pair_step.damp(
                    wall_pairs,
                    velocity,
                    s.options.contact_normal_damping_per_s,
                    dt,
                    active=wall_active,
                )
            velocity = torch.where(s.fixed_mask, torch.zeros_like(velocity), velocity)
        if s.commissural_fusion is not None:
            velocity = s.commissural_fusion.project_velocities(velocity)
        position = self.x + dt * velocity
        s.native_wall.advance(self.x, position, dt)
        self.x.copy_(position)
        v_out.copy_(velocity)

    def _capture(self):
        import cupy

        wall = self.shell.native_wall
        saved_wall = wall.state_dict()
        saved_x, saved_v = self.x.clone(), self.v.clone()
        fusion = self.shell.commissural_fusion
        saved_fusion = (
            None
            if fusion is None
            else (fusion.last_impulse.clone(), fusion.last_kinetic_work.clone())
        )

        def restore():
            self.x.copy_(saved_x)
            self.v.copy_(saved_v)
            wall.load_state_dict(saved_wall)
            if fusion is not None:
                fusion.last_impulse.copy_(saved_fusion[0])
                fusion.last_kinetic_work.copy_(saved_fusion[1])

        with torch.cuda.device(self.x.device):
            stream = torch.cuda.Stream(device=self.x.device)
            stream.wait_stream(torch.cuda.current_stream(self.x.device))
            with torch.cuda.stream(stream), cupy.cuda.ExternalStream(stream.cuda_stream):
                self._substep(self.v, self.v2)
            torch.cuda.current_stream(self.x.device).wait_stream(stream)
            torch.cuda.synchronize(self.x.device)
            restore()
            capture_exclusion.quiesce("valves.shell.shell_rounded_execution")
            graph = torch.cuda.CUDAGraph()
            with (
                torch.cuda.graph(graph, stream=stream),
                cupy.cuda.ExternalStream(stream.cuda_stream),
            ):
                left, right = self.v, self.v2
                for _ in range(self.steps):
                    self._substep(left, right)
                    left, right = right, left
                if left is not self.v:
                    self.v.copy_(left)
            restore()
        self.graph = graph

    def run(self):
        import cupy

        wall = self.shell.native_wall
        if self.shell.moving_supports or (
            wall.execution_backend != "static_closest_cached" and bool((wall.velocities != 0).any())
        ):
            raise ValueError("Rounded hybrid execution requires static native wall and supports")
        # Cached execution's original-boundary refresh checks exact immutable
        # zero velocity before any query; no duplicate host read is needed.
        self._refresh()
        if self.graph is None:
            self._capture()
        with torch.cuda.device(self.x.device), cupy.cuda.Device(self.x.device.index):
            self.graph.replay()
        if not bool(self.shell.native_wall.candidate_coverage()):
            raise NativeWallCoverageError(
                "Native wall candidate coverage is unqualified; reject trial or use dense mode"
            )


def rounded_graph_runner(shell, steps_per_replay):
    """Return the reference runner contract, without changing physical identities."""
    return RoundedGraphRunner(shell, steps_per_replay).runner()
