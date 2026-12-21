"""Complete opt-in WORLD shell transactions around the existing integrator.

Geometry is saved once; nodal and P1 query histories remain independent. No
accepted-heart clock, pressure protocol, coordinate map or new integrator lives
here. The cohort coordinator owns those policies.
"""

import copy
import hashlib
import json
from dataclasses import asdict

import torch

from cardioforger.components.shell_wall_contact import NativeWallCoverageError
from cardioforger.core import capture_exclusion


class ShellWorldState:
    POLICY = "world-shell-complete-reference-state-v1"
    NODAL_POLICY = "world-shell-complete-nodal-reference-state-v1"
    CACHE_NAMES = (
        "center",
        "chord_anchor",
        "candidates",
        "candidate_valid",
        "self_candidates",
        "self_candidate_valid",
        "edge_candidates",
        "edge_candidate_valid",
        "chord_pairs",
        "chord_reach",
    )

    def __init__(self, shell):
        if shell.native_wall is None:
            raise ValueError("Complete WORLD state requires a native geometry owner")
        if not shell._world_reference_enabled or not shell._world_source_identity:
            raise ValueError("Explicit enable_world_reference/source identity required")
        if shell.wall_potential is not None:
            if shell.wall_potential.geometry_owner is not shell.native_wall:
                raise ValueError("WORLD P1 and nodal geometry owners differ")
            shell.wall_potential.validate()
        self.shell = shell
        self.potential = shell.wall_potential
        self.geometry_owner = shell.native_wall
        self._source_token = shell._world_source_identity
        self.fusion = shell.commissural_fusion
        self.diagnostics = shell.work_diagnostics
        self.operators = getattr(shell, "_world_operators", None)
        self.moving = shell.moving_supports
        self._options, self._material = shell.options, shell.material
        self.cache_names = tuple(
            n for n in self.CACHE_NAMES if isinstance(getattr(shell, n, None), torch.Tensor)
        )
        self.reference_identity = {
            "policy": self.POLICY if self.potential is not None else self.NODAL_POLICY,
            "potential": None
            if self.potential is None
            else copy.deepcopy(self.potential.reference_identity),
            "options": asdict(shell.options),
            "material": asdict(shell.material),
            "fusion": None if self.fusion is None else copy.deepcopy(self.fusion.identity),
            "diagnostics": None
            if self.diagnostics is None
            else copy.deepcopy(self.diagnostics.reference_identity),
            "moving_supports": self.moving,
            "scope": "Stable prepared/configuration identity; no derived CUDA realization hash",
        }
        if self.potential is None:
            self.reference_identity["wall"] = copy.deepcopy(shell.native_wall.reference_identity)
            self.reference_identity["source"] = copy.deepcopy(shell._world_source_identity)
        if self.operators is not None:
            self.reference_identity["world_operators"] = copy.deepcopy(
                self.operators.reference_identity
            )
        self.identity = hashlib.sha256(
            json.dumps(self.reference_identity, sort_keys=True).encode()
        ).hexdigest()

        owners = [(shell, self.cache_names)]
        if self.moving:
            owners.append((shell, shell._support_state_names))
        query_owners = (
            (shell.native_wall,)
            if self.potential is None
            else (shell.native_wall, self.potential.wall)
        )
        owners.extend((owner, owner._state_names) for owner in query_owners)
        if self.fusion is not None:
            owners.append((self.fusion, ("last_impulse", "last_kinetic_work")))
        if self.diagnostics is not None:
            owners.append((self.diagnostics, self.diagnostics._state_names))
        if self.operators is not None:
            owners.append((self.operators, self.operators._state_names))
        self._buffers = tuple((o, n, getattr(o, n)) for o, names in owners for n in names)

    def validate(self):
        s = self.shell
        if (
            not s._world_reference_enabled
            or s._world_source_identity is not self._source_token
            or s.wall_potential is not self.potential
            or s.native_wall is not self.geometry_owner
            or (self.potential is not None and self.potential.geometry_owner is not s.native_wall)
            or s.commissural_fusion is not self.fusion
            or s.work_diagnostics is not self.diagnostics
            or getattr(s, "_world_operators", None) is not self.operators
            or s.moving_supports != self.moving
            or s.options is not self._options
            or s.material is not self._material
        ):
            raise ValueError("WORLD state owner/policy changed")
        if self.potential is not None:
            self.potential.validate()
        if self.operators is not None:
            self.operators.validate()
        if (
            self.geometry_owner.execution_backend != "reference"
            or self.geometry_owner.refresh_policy != "full"
        ):
            raise ValueError("WORLD reference state excludes optimized wall execution")
        if any(getattr(o, n) is not value for o, n, value in self._buffers):
            raise ValueError("WORLD mutable buffer address changed")

    def snapshot(self, x, v, pressure):
        self.validate()
        result = {
            "identity": self.identity,
            "x": x.clone(),
            "v": v.clone(),
            "pressure": pressure.clone(),
            "shell": {n: getattr(self.shell, n).clone() for n in self.cache_names},
            "support": self.shell.support_motion_state(),
            "geometry_and_nodal_queries": self.shell.native_wall.state_dict(),
            "p1_queries": None if self.potential is None else self.potential.query_state_dict(),
            "fusion": None
            if self.fusion is None
            else {
                n: getattr(self.fusion, n).clone() for n in ("last_impulse", "last_kinetic_work")
            },
            "diagnostics": None if self.diagnostics is None else self.diagnostics.state_dict(),
        }
        if self.operators is not None:
            result["world_operators"] = self.operators.state_dict()
        return result

    @staticmethod
    def _stage(values, targets):
        if not isinstance(values, dict) or set(values) != set(targets):
            raise ValueError("WORLD transaction fields differ")
        staged = {}
        for name, target in targets.items():
            raw = values[name]
            if (
                not isinstance(raw, torch.Tensor)
                or raw.shape != target.shape
                or raw.dtype != target.dtype
            ):
                raise ValueError("WORLD transaction tensor shape/dtype differs")
            value = raw.detach().to(target.device).clone()
            if not bool(torch.isfinite(value).all()):
                raise ValueError("Nonfinite WORLD transaction state")
            staged[name] = value
        return staged

    def _restore(self, state, x, v, pressure):
        if (
            not isinstance(state, dict)
            or set(state)
            != (
                {
                    "identity",
                    "x",
                    "v",
                    "pressure",
                    "shell",
                    "support",
                    "geometry_and_nodal_queries",
                    "p1_queries",
                    "fusion",
                    "diagnostics",
                }
                | ({"world_operators"} if self.operators is not None else set())
            )
            or state["identity"] != self.identity
        ):
            raise ValueError("WORLD checkpoint configuration identity/fields differ")
        s = self.shell
        if self.operators is not None:
            self.operators.load_state_dict(state["world_operators"])
        fields = self._stage(
            {n: state[n] for n in ("x", "v", "pressure")}, {"x": x, "v": v, "pressure": pressure}
        )
        caches = self._stage(state["shell"], {n: getattr(s, n) for n in self.cache_names})
        for name in ("candidates", "self_candidates", "edge_candidates"):
            if name in caches:
                limit = len(s.edges) if name == "edge_candidates" else len(s.tri)
                if bool(((caches[name] < 0) | (caches[name] >= limit)).any()):
                    raise ValueError("Invalid WORLD candidate index")
        if "chord_pairs" in caches and caches["chord_pairs"].numel():
            pairs = caches["chord_pairs"]
            if (
                bool((pairs < 0).any())
                or bool((pairs[:, 0] >= len(s.chords)).any())
                or bool((pairs[:, 1] >= len(s.edges)).any())
            ):
                raise ValueError("Invalid WORLD chord-contact pair")
        if "chord_reach" in caches and bool((caches["chord_reach"] < 0).any()):
            raise ValueError("Invalid WORLD chord-contact reach")
        if (state["fusion"] is None) != (self.fusion is None) or (state["diagnostics"] is None) != (
            self.diagnostics is None
        ):
            raise ValueError("WORLD work/fusion policy differs")
        fusion = (
            None
            if self.fusion is None
            else self._stage(
                state["fusion"],
                {n: getattr(self.fusion, n) for n in ("last_impulse", "last_kinetic_work")},
            )
        )
        diagnostics = (
            None
            if self.diagnostics is None
            else self._stage(
                state["diagnostics"],
                {n: getattr(self.diagnostics, n) for n in self.diagnostics._state_names},
            )
        )
        if self.moving:
            if state["support"] is None:
                raise ValueError("Missing WORLD support state")
            s.load_support_motion_state(state["support"])
        elif state["support"] is not None:
            raise ValueError("Unexpected WORLD support state")
        s.native_wall.load_state_dict(state["geometry_and_nodal_queries"])
        if self.potential is None:
            if state["p1_queries"] is not None:
                raise ValueError("Unexpected P1 history for original nodal wall law")
        else:
            self.potential.load_query_state_dict(state["p1_queries"])
        for name, value in caches.items():
            getattr(s, name).copy_(value)
        for name, value in fields.items():
            {"x": x, "v": v, "pressure": pressure}[name].copy_(value)
        for owner, values in ((self.fusion, fusion), (self.diagnostics, diagnostics)):
            if values is not None:
                for name, value in values.items():
                    getattr(owner, name).copy_(value)

    def restore(self, state, x, v, pressure):
        """Validate/restore in place; malformed snapshots atomically leave state intact."""
        self.validate()
        before = self.snapshot(x, v, pressure)
        try:
            self._restore(state, x, v, pressure)
        except Exception:
            self._restore(before, x, v, pressure)
            raise


def world_reference_graph_runner(shell, steps_per_replay):
    """Explicit ORIGINAL WORLD step, complete nodal and optional P1 transactions."""
    if (
        shell.device.type != "cuda"
        or isinstance(steps_per_replay, bool)
        or not isinstance(steps_per_replay, int)
        or steps_per_replay < 1
    ):
        raise ValueError("CUDA and a positive integer WORLD reference block required")
    state = ShellWorldState(shell)
    x, v = shell.initial_state()
    pressure = torch.zeros(shell.batch, device=shell.device, dtype=torch.float64)
    shell.update_contact_candidates(x)
    saved = state.snapshot(x, v, pressure)
    shell._world_reference_captured = True
    with torch.cuda.device(shell.device):
        stream = torch.cuda.Stream(device=shell.device)
        stream.wait_stream(torch.cuda.current_stream(shell.device))
        try:
            with torch.cuda.stream(stream):
                ox, ov = x, v
                for _ in range(steps_per_replay):
                    ox, ov = shell.step(ox, ov, pressure, refresh=False)
            torch.cuda.current_stream(shell.device).wait_stream(stream)
            torch.cuda.synchronize(shell.device)
            state.restore(saved, x, v, pressure)
            capture_exclusion.quiesce("valves.shell.shell_world_state")
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=stream):
                ox, ov = x, v
                for _ in range(steps_per_replay):
                    ox, ov = shell.step(ox, ov, pressure, refresh=False)
        finally:
            torch.cuda.current_stream(shell.device).wait_stream(stream)
            torch.cuda.synchronize(shell.device)
            state.restore(saved, x, v, pressure)

    def run():
        state.validate()
        saved = state.snapshot(x, v, pressure)
        try:
            shell.update_contact_candidates(x)
            with torch.cuda.device(shell.device):
                graph.replay()
            x.copy_(ox)
            v.copy_(ov)
            if not bool(torch.isfinite(x).all() & torch.isfinite(v).all()):
                raise FloatingPointError("Nonfinite WORLD reference replay")
            if not bool(shell.native_wall.candidate_coverage()):
                raise NativeWallCoverageError("WORLD nodal coverage failed")
            if shell.wall_potential is not None and not bool(
                shell.wall_potential.wall.candidate_coverage()
            ):
                raise NativeWallCoverageError("WORLD P1 coverage failed")
            state.validate()
        except Exception as physical_failure:
            try:
                if run.failure_observer is not None:
                    run.failure_observer(state.snapshot(x, v, pressure))
            except BaseException as observer_failure:
                # Witness I/O must not replace the physical rejection/cause.
                physical_failure.add_note(f"Failure observer raised: {observer_failure!r}")
            finally:
                state.restore(saved, x, v, pressure)
            raise

    run.failure_observer = None
    run.world_state = state
    return run, x, v, pressure
