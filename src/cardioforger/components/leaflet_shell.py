"""Batched nodal thin-shell leaflets for a pressure-driven valve bench (experimental).

Each node carries a position; the leaflet energy is a nonlinear membrane on
constant-strain triangles plus a discrete-hinge bending energy, and forces are
its exact autograd gradient. Opposing leaflets touch through a face contact
penalty that keeps vertices at least one tissue thickness from triangles of
other leaflets, so a closed valve forms a finite coaptation band rather than a
seam. Optional tension-only chords and a cylindrical tube wall complete the
bench. Pressure is a follower load on the current triangle areas.

Time integration is explicit (semi-implicit Euler) with mass that includes an
explicit blood added-mass layer, and every case of a batch (for example several
stiffness factors) advances together. A block of steps can be replayed as one
CUDA graph. This is a screening model: no resolved fluid traction, no fiber
anisotropy and no validated tissue law; the parameters are inputs, not results.
"""

import math
from dataclasses import asdict, dataclass, field

import numpy as np
import torch

from cardioforger.components.shell_wall_contact import (
    NativeWallCoverageError,
    setup_index_add_,
)
from cardioforger.core import capture_exclusion


@dataclass(frozen=True)
class ShellMaterial:
    """Isotropic incompressible exponential membrane (Lee-Sacks form) plus bending.

    W = c0/2 (I1 - 3) + c1/2 (exp(c2 (I1 - 3)^2) - 1) per reference volume, with
    the through-thickness stretch from incompressibility. Bending uses the
    small-strain plate rigidity of ``bending_modulus_pa`` (leaflets bend far more
    easily than their tensile tangent suggests).
    """

    c0_pa: float = 10.0e3
    c1_pa: float = 0.2e3
    c2: float = 30.0
    bending_modulus_pa: float = 30.0e3
    poisson_ratio: float = 0.45
    density_kg_m3: float = 1100.0
    # Fitted exponentials extrapolate to unphysical stiffness beyond their test range
    # and limit the explicit step; beyond this tangent the exponential is continued
    # by its second-order Taylor expansion (constant tangent).
    tangent_cap_pa: float = 20.0e6

    def exponential_cap(self):
        """Invariant q at which 4 W''(q) reaches the tangent cap (inf if never)."""
        if self.c1_pa == 0:
            return math.inf

        def tangent(q):
            return (
                4
                * 0.5
                * self.c1_pa
                * math.exp(self.c2 * q * q)
                * (2 * self.c2 + 4 * self.c2**2 * q * q)
            )

        if tangent(0.0) >= self.tangent_cap_pa:
            return 0.0
        lo, hi = 0.0, 1.0
        while tangent(hi) < self.tangent_cap_pa and hi < 1e3:
            hi *= 2
        for _ in range(80):
            mid = 0.5 * (lo + hi)
            lo, hi = (mid, hi) if tangent(mid) < self.tangent_cap_pa else (lo, mid)
        return lo


@dataclass(frozen=True)
class BenchOptions:
    thickness_m: float = 0.65e-3
    added_blood_layer_m: float = 4.0e-3
    blood_density_kg_m3: float = 1059.9
    damping_per_s: float = 400.0
    contact_stiffness_pa_per_m: float = 2.0e9
    contact_distance_m: float | None = None
    chord_stiffness_n_per_m: float = 200.0
    wall_radius_m: float | None = None
    wall_stiffness_pa_per_m: float = 2.0e9
    dt_s: float = 2.0e-6
    contact_candidates: int = 12
    # Tissue viscosity as relaxation of each node's velocity toward its neighbors'
    # mean: damps grid-scale chatter, barely touches smooth leaflet motion.
    edge_viscosity_per_s: float = 5.0e4
    # Viscous friction and normal damping between touching leaflets: each active
    # vertex-triangle contact pair relaxes its tangential (normal) relative velocity
    # at this rate, momentum-conserving and dissipative only. Zero keeps the
    # frictionless penalty contact.
    contact_friction_per_s: float = 0.0
    contact_normal_damping_per_s: float = 0.0
    # --- opt-in extensions (defaults reproduce the original model exactly and
    # are omitted from configuration identities by ``options_identity``).
    # Bending law: "mean_curvature" (original vertex cotangent-Laplacian energy),
    # "hinge" (Grinspun discrete-shell dihedral energy on every interior same-leaflet
    # edge, same rigidity D) or "both" (sum; each with the full D).
    bending_law: str = "mean_curvature"
    # Effective bending thickness h_eff = factor * h: D scales with factor**3. Mass,
    # membrane and contact keep the tissue thickness h.
    bending_thickness_factor: float = 1.0
    # Same-leaflet self-contact: vertex-triangle penalty against triangles of the
    # SAME leaflet whose corners are all more than ``self_contact_rings`` edge hops
    # from the vertex in the reference mesh (opposing-leaflet contact is unchanged).
    self_contact: bool = False
    self_contact_rings: int = 2
    self_contact_candidates: int = 24
    # Axial chord law: when > 0, each marginal (strut) chord gets the linear tension-
    # only stiffness EA / rest length with this EA in newtons, instead of the uniform
    # ``chord_stiffness_n_per_m``. Struts are labeled by ``ShellMesh.chord_strut``.
    chord_marginal_ea_n: float = 0.0
    chord_strut_ea_n: float = 0.0
    # Bending rest state: "reference" (stress-free closed template curvature, original)
    # or "flat" (zero rest curvature/dihedral: bending no longer pulls an open leaflet
    # back toward the closed curl; membrane rest state unchanged).
    bending_rest: str = "reference"
    # Membrane locking (strain-stiffening) term added to the Lee-Sacks energy:
    # W += 0.5 k (I1 - 3 - q_lock)_+^2 (Pa, per reference volume). k = 0: original law.
    membrane_lock_q: float = 0.0
    membrane_lock_k_pa: float = 0.0
    # One-sided wall r(z): ((z, r), ...) in metres along the shell axis from its center,
    # piecewise linear, replacing the constant ``wall_radius_m`` cylinder. None: original.
    wall_profile: tuple | None = None
    # Edge-edge contact: segment-segment penalty between free edges (closest points,
    # same reach and stiffness as the vertex-triangle contact) of different leaflets
    # and, with ``edge_self_contact`` (requires ``self_contact``), of the same leaflet
    # with no endpoint within ``self_contact_rings`` of the other's.
    # Vertex-triangle contact acts only where a vertex projects inside a triangle, so
    # two coarse surfaces (edges ~3x the reach) can pass through each other edge-first
    # (scissoring free margins, a crease folding flat); this closes that gap.
    # ``edge_contact_candidates`` nearest edges by midpoint per edge and per set.
    edge_contact: bool = False
    edge_self_contact: bool = False
    # None retains the vertex-self-contact neighborhood. An explicit value only
    # changes edge-pair coverage; shared endpoints and reference/start touching
    # pairs remain excluded. Zero includes separated edges one mesh hop apart.
    edge_self_contact_rings: int | None = None
    edge_contact_candidates: int = 8
    # Chord-leaflet contact (requires ``edge_contact``): each chord segment (leaflet
    # vertex to anchor) against every leaflet edge not incident to its vertex, same
    # penalty; without it a chord is a line the leaflets pass through.
    chord_contact: bool = False


OPTION_DEFAULTS_OMITTED_FROM_IDENTITY = {
    "bending_law": "mean_curvature",
    "bending_thickness_factor": 1.0,
    "self_contact": False,
    "self_contact_rings": 2,
    "self_contact_candidates": 24,
    "chord_marginal_ea_n": 0.0,
    "chord_strut_ea_n": 0.0,
    "bending_rest": "reference",
    "membrane_lock_q": 0.0,
    "membrane_lock_k_pa": 0.0,
    "wall_profile": None,
    "edge_contact": False,
    "edge_self_contact": False,
    "edge_self_contact_rings": None,
    "edge_contact_candidates": 8,
    "chord_contact": False,
}


def options_identity(options):
    """``asdict(options)`` without extension fields left at their defaults, so the
    configuration identities of existing shell histories are unchanged."""
    values = asdict(options)
    for key, default in OPTION_DEFAULTS_OMITTED_FROM_IDENTITY.items():
        if values.get(key) == default:
            values.pop(key, None)
    return values


@dataclass
class ShellMesh:
    """Triangle mesh of one valve: all leaflets in one vertex array."""

    vertices: np.ndarray  # (N, 3) reference positions, metres
    triangles: np.ndarray  # (T, 3) oriented so normals point downstream
    leaflet_of_triangle: np.ndarray  # (T,)
    fixed: np.ndarray  # (N,) bool, attached to annulus/wall
    chords: np.ndarray = field(default_factory=lambda: np.zeros((0, 2), np.int64))
    chord_anchors: np.ndarray = field(default_factory=lambda: np.zeros((0, 3)))
    chord_rest_m: np.ndarray = field(default_factory=lambda: np.zeros(0))
    axis: np.ndarray = field(default_factory=lambda: np.array([0.0, 0.0, 1.0]))
    center: np.ndarray = field(default_factory=lambda: np.zeros(3))
    thickness_scale: np.ndarray | None = None  # (N,) relative to options.thickness_m
    # (C,) bool, strut (secondary) chords; None: all chords marginal.
    chord_strut: np.ndarray | None = None
    # Start positions when they differ from the stress-free reference ``vertices``
    # (for example a reference that overlaps its neighbors, held apart by contact).
    start_vertices: np.ndarray | None = None


def _interp_clamped(s, z, r):
    """Piecewise-linear r(s) through (z, r), constant beyond the ends (capturable)."""
    s_c = s.clamp(float(z[0]), float(z[-1]))
    index = torch.searchsorted(z.contiguous(), s_c.detach().contiguous()).clamp(1, len(z) - 1)
    z0, z1 = z[index - 1], z[index]
    r0, r1 = r[index - 1], r[index]
    return r0 + (r1 - r0) * (s_c - z0) / (z1 - z0)


def _cross(a, b):
    """Explicit cross product: torch.cross on large broadcast tensors breaks CUDA graph capture."""
    a0, a1, a2 = a.unbind(-1)
    b0, b1, b2 = b.unbind(-1)
    return torch.stack((a1 * b2 - a2 * b1, a2 * b0 - a0 * b2, a0 * b1 - a1 * b0), dim=-1)


def _segment_closest(p0, p1, q0, q1):
    """Closest-point parameters (s, t) in [0, 1] of segments p0p1 and q0q1 (Ericson)."""
    d1, d2, r = p1 - p0, q1 - q0, p0 - q0
    a = d1.square().sum(-1).clamp_min(1e-30)
    e = d2.square().sum(-1).clamp_min(1e-30)
    b = (d1 * d2).sum(-1)
    c = (d1 * r).sum(-1)
    f = (d2 * r).sum(-1)
    denom = a * e - b * b
    s = torch.where(denom > 1e-12 * a * e, ((b * f - c * e) / denom).clamp(0, 1), 0 * a)
    t = (b * s + f) / e
    s = torch.where(t < 0, (-c / a).clamp(0, 1), torch.where(t > 1, ((b - c) / a).clamp(0, 1), s))
    return s, t.clamp(0, 1)


class LeafletShell:
    _support_state_names = (
        "_support_positions",
        "_support_velocities",
        "_anchor_positions",
        "_anchor_velocities",
        "_support_frame_velocity",
        "_support_center",
    )

    def __init__(
        self,
        mesh,
        material=None,
        options=None,
        *,
        device="cuda:0",
        batch=1,
        modulus_factors=None,
        dtype=torch.float32,
        moving_supports=False,
    ):
        self.mesh, self.material = mesh, material or ShellMaterial()
        self.options, self.device = options or BenchOptions(), torch.device(device)
        f64 = dict(dtype=torch.float64, device=self.device)
        self.X = torch.tensor(mesh.vertices, **f64)
        self.X_start64 = (
            self.X if mesh.start_vertices is None else torch.tensor(mesh.start_vertices, **f64)
        )
        self.tri = torch.tensor(mesh.triangles, dtype=torch.long, device=self.device)
        self.tri_flat = self.tri.flatten().contiguous()
        self.leaflet = torch.tensor(mesh.leaflet_of_triangle, dtype=torch.long, device=self.device)
        self.fixed = torch.tensor(mesh.fixed, dtype=torch.bool, device=self.device)
        self.batch = batch
        factors = (
            torch.ones(batch, **f64)
            if modulus_factors is None
            else torch.tensor(modulus_factors, **f64)
        )
        if factors.shape != (batch,):
            raise ValueError("One modulus factor per batch case")
        self.factor = factors
        # Reference in-plane frames of each triangle (CST).
        x0, x1, x2 = (self.X[self.tri[:, i]] for i in range(3))
        e1, e2 = x1 - x0, x2 - x0
        normal = _cross(e1, e2)
        self.ref_area = 0.5 * normal.norm(dim=1)
        if bool((self.ref_area <= 0).any()):
            raise ValueError("Degenerate reference triangle")
        u = e1 / e1.norm(dim=1, keepdim=True)
        w = torch.cross(normal / normal.norm(dim=1, keepdim=True), u, dim=1)
        dm = torch.stack(
            (
                torch.stack(((e1 * u).sum(1), (e2 * u).sum(1)), 1),
                torch.stack(((e1 * w).sum(1), (e2 * w).sum(1)), 1),
            ),
            1,
        )
        self.dm_inv = torch.linalg.inv(dm)  # (T, 2, 2)
        h = self.options.thickness_m
        scale = (
            np.ones(len(mesh.vertices))
            if mesh.thickness_scale is None
            else np.asarray(mesh.thickness_scale, float)
        )
        self.vertex_thickness = torch.tensor(h * scale, **f64)
        tri_h = self.vertex_thickness[self.tri].mean(1)
        self.triangle_thickness = tri_h
        self.volume = self.ref_area * tri_h
        # Lumped nodal mass: tissue plus an explicit blood added-mass layer.
        areal = self.material.density_kg_m3 * tri_h + (
            self.options.blood_density_kg_m3 * self.options.added_blood_layer_m
        )
        mass = setup_index_add_(
            torch.zeros(len(self.X), **f64),
            0,
            self.tri.flatten(),
            (self.ref_area * areal / 3).repeat_interleave(3),
        )
        self.mass = mass
        # Bending: cotangent-Laplacian mean-curvature energy about the reference
        # curvature (Bergou et al. 2006 form, with curved rest states). Weights are
        # fixed in the reference, valid for the near-isometric bending of leaflets.
        self._prepare_curvature()
        self.q_cap = self.material.exponential_cap()
        edges = torch.cat([self.tri[:, [0, 1]], self.tri[:, [1, 2]], self.tri[:, [2, 0]]])
        edges = torch.unique(edges.sort(1).values, dim=0)
        self.edge_i = torch.cat((edges[:, 0], edges[:, 1]))
        self.edge_j = torch.cat((edges[:, 1], edges[:, 0]))
        self.degree = (
            torch.zeros(len(self.X), **f64)
            .index_add_(0, self.edge_i, torch.ones(len(self.edge_i), **f64))
            .clamp_min(1)
        )
        nu = self.material.poisson_ratio
        if self.options.bending_law not in ("mean_curvature", "hinge", "both"):
            raise ValueError("bending_law must be mean_curvature, hinge or both")
        if not self.options.bending_thickness_factor > 0:
            raise ValueError("bending_thickness_factor must be positive")
        bending_h = self.vertex_thickness * self.options.bending_thickness_factor
        self.rigidity = self.material.bending_modulus_pa * bending_h**3 / (12 * (1 - nu * nu))
        self._prepare_hinges(bending_h)
        # Contact: every vertex against every triangle of a different leaflet.
        vertex_leaflet = torch.full((len(self.X),), -1, dtype=torch.long, device=self.device)
        vertex_leaflet.scatter_(0, self.tri.flatten(), self.leaflet.repeat_interleave(3))
        self.vertex_leaflet = vertex_leaflet
        self.contact_mask = vertex_leaflet[:, None] != self.leaflet[None, :]
        self.contact_mask &= ~self.fixed[:, None]
        # Triangles touching an attachment (annulus, commissure post) are part of the
        # attached tissue; neighboring leaflets meet there by construction.
        self.contact_mask &= ~self.fixed[self.tri].any(1)[None, :]
        self.has_contact = bool(self.contact_mask.any())
        self.self_mask = None
        if self.options.self_contact:
            # Separate candidate set: own-leaflet neighbors would otherwise crowd
            # the nearest-triangle list of the opposing-leaflet contact.
            # Attached triangles stay targets and attached vertices stay sources
            # (their reaction lands on the free triangle corners only): the folds
            # that self-contact must stop form over the attached first row.
            # Adjacency is excluded topologically by ``self_contact_rings``.
            self.self_mask = self._self_contact_mask(vertex_leaflet)
        self.contact_distance = self.options.contact_distance_m or h
        self.edge_contact = bool(self.options.edge_contact) and self.has_contact
        if self.edge_contact:
            self._prepare_edge_contact(vertex_leaflet)
        nodal_area = setup_index_add_(
            torch.zeros(len(self.X), **f64),
            0,
            self.tri.flatten(),
            (self.ref_area / 3).repeat_interleave(3),
        )
        self.nodal_area = nodal_area
        self.chords = torch.tensor(mesh.chords, dtype=torch.long, device=self.device)
        self.chord_anchor = torch.tensor(mesh.chord_anchors, **f64).reshape(-1, 3)
        self.chord_rest = torch.tensor(mesh.chord_rest_m, **f64)
        # Per-chord tension stiffness (N/m); uniform unless the axial law is chosen.
        self.chord_axial = self.options.chord_marginal_ea_n > 0
        if self.chord_axial:
            strut = (
                np.zeros(len(mesh.chords), bool)
                if mesh.chord_strut is None
                else np.asarray(mesh.chord_strut, bool)
            )
            ea = np.where(
                strut,
                self.options.chord_strut_ea_n or self.options.chord_marginal_ea_n,
                self.options.chord_marginal_ea_n,
            )
            self.chord_k = torch.tensor(ea, **f64) / self.chord_rest.clamp_min(1e-6)
        else:
            self.chord_k = torch.full(
                (len(mesh.chords),), float(self.options.chord_stiffness_n_per_m), **f64
            )
        self.chord_pairs = None
        if self.options.chord_contact:
            if not self.edge_contact:
                raise ValueError("chord_contact requires edge_contact")
            self._prepare_chord_contact()
        self.axis = torch.tensor(mesh.axis, **f64)
        self.center = torch.tensor(mesh.center, **f64)
        # Reference geometry is prepared in float64; dynamics run in ``dtype``
        # (consumer GPUs execute float64 at a small fraction of float32 speed).
        self.dtype = dtype
        self.X64, self.mass64, self.degree64 = self.X, self.mass, self.degree
        self.fixed_mask = self.fixed[None, :, None]
        for name, value in list(vars(self).items()):
            floating = isinstance(value, torch.Tensor) and value.is_floating_point()
            if floating and not name.endswith("64"):
                setattr(self, name, value.to(dtype))
        k = min(self.options.contact_candidates, len(self.tri))
        self.candidates = torch.zeros((batch, len(self.X), k), dtype=torch.long, device=self.device)
        self.candidate_valid = torch.zeros(
            (batch, len(self.X), k), dtype=torch.bool, device=self.device
        )
        self.batch_offset = (torch.arange(batch, device=self.device) * len(self.X))[:, None, None]
        self.self_candidates = self.self_candidate_valid = None
        if self.self_mask is not None:
            ks = min(self.options.self_contact_candidates, len(self.tri))
            self.self_candidates = torch.zeros(
                (batch, len(self.X), ks), dtype=torch.long, device=self.device
            )
            self.self_candidate_valid = torch.zeros(
                (batch, len(self.X), ks), dtype=torch.bool, device=self.device
            )
        self.edge_candidates = self.edge_candidate_valid = None
        if self.edge_contact:
            ke = min(int(self.options.edge_contact_candidates), len(self.edges))
            self.edge_set_size = ke
            shape = (batch, len(self.edges), ke * len(self.edge_masks))
            self.edge_candidates = torch.zeros(shape, dtype=torch.long, device=self.device)
            self.edge_candidate_valid = torch.zeros(shape, dtype=torch.bool, device=self.device)
        self.moving_supports = False
        self.native_wall = None
        self.wall_potential = None
        self.work_diagnostics = None
        self._world_reference_enabled = False
        self._world_source_identity = None
        self.commissural_fusion = None
        if moving_supports:
            self.enable_moving_supports()

    def set_commissural_fusion(self, operator):
        """Install explicit nodal-identification constraints before graph capture."""
        if operator is not None and (
            operator.device != self.device
            or operator.node_count != len(self.X)
            or bool(self.fixed[operator.pairs].any())
        ):
            raise ValueError("Fusion must preserve this shell's free-node/device identity")
        self.commissural_fusion = operator

    def set_native_wall(self, wall):
        """Attach a prescribed physical wall before graph capture; bypass cylinder."""
        if self.wall_potential is not None and self.wall_potential.geometry_owner is not wall:
            raise ValueError("WORLD P1 requires the same explicit native geometry owner")
        if wall.device != self.device or wall.dtype != self.dtype:
            raise ValueError("Native wall device/dtype must match the shell")
        if wall.candidates.shape[:2] != (self.batch, len(self.X)):
            raise ValueError("Native wall cache must match shell batch and node count")
        self.native_wall = wall
        wall.active_nodes.copy_(~self.fixed)
        wall.half_thickness.copy_(0.5 * self.vertex_thickness)
        wall.update_candidates(self.X_start64[None].expand(self.batch, -1, -1))

    def set_wall_potential(self, potential, *, diagnostics=None):
        """Opt into physical WORLD P1 conservative energy; damping stays nodal."""
        from cardioforger.components.world_p1_wall import WorldP1WallPotential

        if getattr(self, "_world_reference_captured", False):
            raise ValueError("Select WORLD potential/diagnostics before graph capture")
        if not isinstance(potential, WorldP1WallPotential):
            raise ValueError("An explicit moving-capable WORLD P1 potential is required")
        if getattr(self, "rounded_force_execution", "reference") != "reference":
            raise ValueError("WORLD P1 hook requires original reference shell execution")
        potential.bind_shell(self)
        if diagnostics is not None and diagnostics.shell is not self:
            raise ValueError("Work diagnostics must belong to this shell")
        self.enable_world_reference(
            source_identity=potential.reference_identity["source"], diagnostics=diagnostics
        )
        self.wall_potential = potential

    def enable_world_reference(self, *, source_identity, diagnostics=None):
        """Explicit complete reference transactions, with original nodal or P1 law.

        Default nodal callers keep the older graph path until this is selected.
        Physical WORLD coordinates/native motion are required; no map is applied.
        """
        import copy

        if getattr(self, "_world_reference_captured", False):
            raise ValueError("Select WORLD reference policy before graph capture")
        if not source_identity or self.native_wall is None:
            raise ValueError("Authenticated WORLD source identity and native wall required")
        if (
            self.native_wall.execution_backend != "reference"
            or self.native_wall.refresh_policy != "full"
            or getattr(self, "rounded_force_execution", "reference") != "reference"
        ):
            raise ValueError("WORLD transactions require original reference/FULL execution")
        if diagnostics is not None and diagnostics.shell is not self:
            raise ValueError("Work diagnostics must belong to this shell")
        self._world_source_identity = copy.deepcopy(source_identity)
        self.work_diagnostics = diagnostics
        self._world_reference_enabled = True

    def enable_moving_supports(self):
        """Enable prescribed one-way supports before capturing a dynamics graph.

        Prescriptions are shared by the material-comparison batch. Positions and
        velocities are world coordinates; free nodes retain their physical state.
        Mass damping follows the supplied translating frame, and the cylindrical
        wall translates with its center. Frame rotation is not advanced here.
        No support reaction is applied to the heart by this component.
        """
        if self.moving_supports:
            return
        self._support_positions = self.X_start64.clone()
        self._support_velocities = torch.zeros_like(self._support_positions)
        self._anchor_positions = self.chord_anchor.to(torch.float64).clone()
        self._anchor_velocities = torch.zeros_like(self._anchor_positions)
        self._support_frame_velocity = self.X_start64.new_zeros(3)
        self._support_center = self.center.to(torch.float64).clone()
        self.moving_supports = True

    def set_support_motion(
        self,
        *,
        fixed_positions,
        fixed_velocities,
        chord_anchors,
        chord_velocities,
        frame_velocity,
        center=None,
    ):
        """Set the start of a linear prescribed segment without moving free nodes.

        Full-node position/velocity arrays have shape (N,3); only fixed entries
        constrain dynamics. Chord arrays have shape (C,3), frame velocity (3,).
        Updating graph-owned buffers preserves CUDA graph addresses. The caller
        must restore these buffers as well as x/v when rejecting a trial.
        """
        if not self.moving_supports:
            raise RuntimeError("Enable moving supports before setting their motion")
        values = {
            "_support_positions": fixed_positions,
            "_support_velocities": fixed_velocities,
            "_anchor_positions": chord_anchors,
            "_anchor_velocities": chord_velocities,
            "_support_frame_velocity": frame_velocity,
        }
        if center is not None:
            values["_support_center"] = center
        values = self._validate_support_values(values)
        for name, value in values.items():
            getattr(self, name).copy_(value)
        self.chord_anchor.copy_(self._anchor_positions)
        self.center.copy_(self._support_center)

    def _validate_support_values(self, values):
        """Stage the entire update before mutation; called outside CUDA capture.

        Clones also protect updates whose inputs alias another support buffer.
        One host-visible finite check is intentional at this API boundary;
        captured mechanical substeps retain no validation synchronization.
        """
        staged = {}
        for name, value in values.items():
            target = getattr(self, name)
            value = torch.as_tensor(value, device=self.device, dtype=target.dtype)
            if value.shape != target.shape:
                raise ValueError(f"{name} requires shape {tuple(target.shape)}")
            staged[name] = value.detach().clone()
        finite = torch.stack(
            [torch.isfinite(value.to(self.dtype)).all() for value in staged.values()]
        ).all()
        if not bool(finite):
            raise ValueError("Support motion values must be finite in the dynamics dtype")
        return staged

    def support_motion_state(self):
        """Clone all graph-mutated support state for retry/checkpoint ownership."""
        if not self.moving_supports:
            return None
        return {name: getattr(self, name).clone() for name in self._support_state_names}

    def load_support_motion_state(self, state):
        """Restore a snapshot in place; graph pointers remain unchanged."""
        if state is None or not self.moving_supports:
            raise ValueError("Moving support state and enabled model are required")
        if set(state) != set(self._support_state_names):
            raise ValueError("Support motion state has incompatible fields")
        staged = self._validate_support_values(state)
        for name, value in staged.items():
            getattr(self, name).copy_(value)
        self.chord_anchor.copy_(self._anchor_positions)
        self.center.copy_(self._support_center)

    # ------------------------------------------------------------------ energy
    def _corners(self, x):
        """Triangle corner positions via index_select (CUDA-graph capturable backward)."""
        corners = x.index_select(1, self.tri_flat).unflatten(1, (-1, 3))
        return corners[:, :, 0], corners[:, :, 1], corners[:, :, 2]

    def _prepare_curvature(self):
        tri, X = self.tri, self.X
        rows, cols, weights = [], [], []
        for i in range(3):
            a, b, c = tri[:, i], tri[:, (i + 1) % 3], tri[:, (i + 2) % 3]
            u, w = X[b] - X[a], X[c] - X[a]
            cot = (u * w).sum(1) / _cross(u, w).norm(dim=1)
            rows += [b, c]
            cols += [c, b]
            weights += [0.5 * cot, 0.5 * cot]
        self.lap_i, self.lap_j = torch.cat(rows), torch.cat(cols)
        self.lap_w = torch.cat(weights)
        n = len(X)
        boundary = torch.zeros(n, dtype=torch.bool, device=self.device)
        edges = torch.cat([torch.stack((tri[:, i], tri[:, (i + 1) % 3]), 1) for i in range(3)])
        key = torch.minimum(edges[:, 0], edges[:, 1]) * n + torch.maximum(edges[:, 0], edges[:, 1])
        unique, counts = torch.unique(key, return_counts=True)
        single = unique[counts == 1]
        boundary[single // n] = True
        boundary[single % n] = True
        self.curvature_vertex = ~boundary
        self.vertex_area = setup_index_add_(
            torch.zeros(n, dtype=X.dtype, device=self.device),
            0,
            tri.flatten(),
            (self.ref_area / 3).repeat_interleave(3),
        )
        self.curvature0 = self._mean_curvature(X[None])[0].detach()
        if self.options.bending_rest == "flat":
            self.curvature0 = torch.zeros_like(self.curvature0)
        elif self.options.bending_rest != "reference":
            raise ValueError("bending_rest must be reference or flat")

    def _prepare_hinges(self, bending_h):
        """Interior same-leaflet edges with their two faces (consistent orientation)."""
        tri = self.mesh.triangles
        leaflet = self.mesh.leaflet_of_triangle
        incidence = {}
        for face, t in enumerate(tri):
            for a, b in ((t[0], t[1]), (t[1], t[2]), (t[2], t[0])):
                incidence.setdefault((min(a, b), max(a, b)), []).append((face, int(a), int(b)))
        rows = []
        for records in incidence.values():
            if len(records) != 2:
                continue
            (left, a, b), (right, _, _) = records
            if leaflet[left] != leaflet[right]:
                continue
            # Opposite vertices of each face.
            opp_l = int(sum(tri[left]) - a - b)
            opp_r = int(sum(tri[right]) - a - b)
            rows.append((a, b, opp_l, opp_r, left, right))
        f64 = dict(dtype=torch.float64, device=self.device)
        if not rows:
            self.hinge = torch.zeros((0, 4), dtype=torch.long, device=self.device)
            self.hinge_weight = torch.zeros(0, **f64)
            self.hinge_angle0 = torch.zeros(0, **f64)
            return
        rows = torch.tensor(rows, dtype=torch.long, device=self.device)
        self.hinge = rows[:, :4].contiguous()  # edge a->b in the LEFT face, opposite l, r
        X = self.X
        length = (X[rows[:, 1]] - X[rows[:, 0]]).norm(dim=1)
        area = self.ref_area[rows[:, 4]] + self.ref_area[rows[:, 5]]
        d_edge = 0.5 * (
            self.material.bending_modulus_pa
            * (0.5 * (bending_h[rows[:, 0]] + bending_h[rows[:, 1]])) ** 3
            / (12 * (1 - self.material.poisson_ratio**2))
        )
        # Discrete-shell hinge (Grinspun et al. 2003 form) normalized so that a
        # cylinder of radius R stores D/2 R^-2 per area on near-equilateral meshes
        # (checked to 1 % in tests): E = sum D/2 |e|^2 / (A1 + A2) (theta - theta0)^2.
        # The "3 |e|^2 / (A1 + A2)" weight of the original paper (as used in
        # valves/leaflet_bending.py) stores 3x that energy for the same D.
        self.hinge_weight = d_edge * length.square() / area
        self.hinge_angle0 = self._hinge_angles(X[None])[0].detach()
        if self.options.bending_rest == "flat":
            self.hinge_angle0 = torch.zeros_like(self.hinge_angle0)

    def _hinge_angles(self, x):
        h = self.hinge
        a, b = x.index_select(1, h[:, 0]), x.index_select(1, h[:, 1])
        c, d = x.index_select(1, h[:, 2]), x.index_select(1, h[:, 3])
        e = b - a
        n1 = _cross(e, c - a)  # left face (a, b, c)
        n2 = _cross(d - a, e)  # right face (b, a, d)
        e_hat = e / e.norm(dim=-1, keepdim=True).clamp_min(1e-30)
        sine = (_cross(n1, n2) * e_hat).sum(-1)
        cosine = (n1 * n2).sum(-1)
        return torch.atan2(sine, cosine)

    def _prepare_edge_contact(self, vertex_leaflet):
        """Unique mesh edges, their leaflet and the opposing-edge allowed mask."""
        n = len(self.X)
        pairs = torch.cat((self.tri[:, [0, 1]], self.tri[:, [1, 2]], self.tri[:, [2, 0]]))
        pairs = pairs.sort(1).values
        unique, inverse = torch.unique(pairs[:, 0] * n + pairs[:, 1], return_inverse=True)
        edges = torch.stack((unique // n, unique % n), 1)
        tri_leaflet = self.leaflet.repeat(3)
        lo = torch.full((len(edges),), 1 << 30, dtype=torch.long, device=self.device)
        hi = torch.full((len(edges),), -1, dtype=torch.long, device=self.device)
        lo = lo.scatter_reduce(0, inverse, tri_leaflet, "amin")
        hi = hi.scatter_reduce(0, inverse, tri_leaflet, "amax")
        # Every edge with a free endpoint takes part (attached edges are targets, as
        # attached triangles are for self-contact); edges meeting at one vertex, or at
        # reference-coincident vertices (commissure posts welded across leaflets),
        # touch by construction and are excluded.
        free = ~self.fixed[edges].all(1)
        both_free = free[:, None] & free[None, :]
        weld = torch.arange(n, device=self.device)
        gap = torch.cdist(self.X, self.X)
        coincident = gap <= 1e-9
        weld = torch.where(coincident, weld[None, :], n).min(1).values
        welded = weld[edges]
        opposing = (hi[:, None] < lo[None, :]) | (lo[:, None] > hi[None, :])
        opposing &= both_free
        opposing &= ~(welded[:, None, :, None] == welded[None, :, None, :]).any(-1).any(-1)
        self.edges = edges
        self.edge_masks = [opposing]
        if self.options.edge_self_contact:
            if self.self_mask is None:
                raise ValueError("edge_self_contact requires self_contact")
            # Same leaflet, no endpoint within the self-contact rings of the other's.
            adjacency = torch.zeros((n, n), dtype=torch.bool, device=self.device)
            adjacency[pairs[:, 0], pairs[:, 1]] = True
            adjacency[pairs[:, 1], pairs[:, 0]] = True
            adjacency |= torch.eye(n, dtype=torch.bool, device=self.device)
            near = torch.eye(n, dtype=torch.bool, device=self.device)
            rings = self.options.edge_self_contact_rings
            if rings is None:
                rings = int(self.options.self_contact_rings)  # preserve older coercion
            elif not isinstance(rings, int) or isinstance(rings, bool) or rings < 0:
                raise ValueError("edge_self_contact_rings must be a nonnegative integer or None")
            for _ in range(rings):
                near = (near.to(torch.float32) @ adjacency.to(torch.float32)) > 0
            close = near[edges[:, 0]][:, edges].any(-1) | near[edges[:, 1]][:, edges].any(-1)
            same = (lo[:, None] == lo[None, :]) & (hi[:, None] == hi[None, :])
            self.edge_masks.append(same & both_free & ~close)
        # Pairs already within reach in the stress-free reference or the start pose
        # (attached rows meeting at a commissure post) touch by construction.
        reach = 0.5 * (self.vertex_thickness[edges].sum(1) * 0.5)
        reach = reach[:, None] + reach[None, :]
        if self.options.contact_distance_m is not None:
            reach = torch.full_like(reach, self.options.contact_distance_m)
        for pose in (self.X, self.X_start64):
            p0, p1 = pose[edges[:, 0]], pose[edges[:, 1]]
            touching = torch.zeros_like(opposing)
            for rows in torch.split(torch.arange(len(edges), device=self.device), 512):
                a0, a1 = p0[rows][:, None], p1[rows][:, None]
                b0, b1 = p0[None].expand(len(rows), -1, -1), p1[None].expand(len(rows), -1, -1)
                sp, tq = _segment_closest(a0, a1, b0, b1)
                d = (a0 + sp[..., None] * (a1 - a0)) - (b0 + tq[..., None] * (b1 - b0))
                touching[rows] = d.norm(dim=-1) < reach[rows]
            self.edge_masks = [m & ~touching for m in self.edge_masks]
        # Directed pairs: each touching pair is usually listed from both sides, so
        # each side carries a quarter of its two nodal areas (about one nodal area
        # per touching pair, as one vertex-triangle pair).
        nodal = setup_index_add_(
            torch.zeros(n, dtype=torch.float64, device=self.device),
            0,
            self.tri.flatten(),
            (self.ref_area / 3).repeat_interleave(3),
        )
        self.edge_area = 0.25 * nodal[edges].sum(1)
        self.edge_thickness = 0.5 * self.vertex_thickness[edges].sum(1)

    def _prepare_chord_contact(self):
        """Static (chord, edge) pair list and per-pair reach: edges with a free endpoint,
        not incident to the chord vertex. A pair already closer than the
        reach in the reference or start pose (a chord lying along its leaflet) keeps
        90 % of that distance as its reach (no force at rest, no crossing); pairs
        closer than 0.05 mm there are left out."""
        edges = self.edges
        if len(self.chords) == 0:
            self.chord_pairs = torch.zeros((0, 2), dtype=torch.long, device=self.device)
            return
        v = self.chords[:, 0]
        mask = ~(edges[None, :, :] == v[:, None, None]).any(-1)
        mask &= ~self.fixed[edges].all(1)[None, :]
        reach = 0.5 * (self.vertex_thickness[v][:, None] + self.edge_thickness[None, :])
        if self.options.contact_distance_m is not None:
            reach = torch.full_like(reach, self.options.contact_distance_m)
        anchor = self.chord_anchor[:, None]  # anchors as prepared
        rest = torch.full_like(reach, float("inf"))
        for pose in (self.X, self.X_start64):
            p0 = pose[v][:, None]
            q0, q1 = pose[edges[:, 0]][None], pose[edges[:, 1]][None]
            sp, tq = _segment_closest(p0, anchor, q0, q1)
            d = (p0 + sp[..., None] * (anchor - p0)) - (q0 + tq[..., None] * (q1 - q0))
            rest = torch.minimum(rest, d.norm(dim=-1))
        mask &= rest >= 5e-5
        self.chord_pairs = mask.nonzero()
        c, e = self.chord_pairs[:, 0], self.chord_pairs[:, 1]
        self.chord_reach = torch.minimum(reach[c, e], 0.9 * rest[c, e])

    def _chord_pairs(self, x):
        """Active chord-edge pairs: (active, gap, s on the chord, t on the edge, ids)."""
        c, e = self.chord_pairs[:, 0], self.chord_pairs[:, 1]
        batch = x.shape[0]
        p0 = x[:, self.chords[c, 0]]
        p1 = self.chord_anchor[c][None].to(x.dtype).expand_as(p0)
        q0, q1 = x[:, self.edges[e, 0]], x[:, self.edges[e, 1]]
        with torch.no_grad():
            s, t = _segment_closest(p0, p1, q0, q1)
        d = (p0 + s[..., None] * (p1 - p0)) - (q0 + t[..., None] * (q1 - q0))
        dist = (d.square().sum(-1) + 1e-30).sqrt()
        gap = (self.chord_reach[None] - dist).clamp_min(0)
        return gap > 0, gap, s, t, batch

    def _edge_pairs(self, x):
        """Active opposing edge-edge pairs: (active, gap, unit normal p-q, s, t, ids)
        with closest points p = p0 + s (p1 - p0) on the edge and q = q0 + t (q1 - q0)
        on the candidate; ids = flat (p0, p1, q0, q1) indices, all (B, E, K, ...)."""
        batch, count, k = self.edge_candidates.shape
        other = self.edges.index_select(0, self.edge_candidates.flatten()).view(batch, count, k, 2)
        own = self.edges[None, :, None, :].expand(batch, count, k, 2)
        ids = torch.cat((own, other), -1) + self.batch_offset[..., None]
        corners = x.reshape(-1, 3).index_select(0, ids.flatten()).view(batch, count, k, 4, 3)
        p0, p1, q0, q1 = corners.unbind(-2)
        with torch.no_grad():
            s, t = _segment_closest(p0, p1, q0, q1)
        d = (p0 + s[..., None] * (p1 - p0)) - (q0 + t[..., None] * (q1 - q0))
        dist = (d.square().sum(-1) + 1e-30).sqrt()
        reach = 0.5 * (
            self.edge_thickness[None, :, None]
            + self.edge_thickness.index_select(0, self.edge_candidates.flatten()).view(
                batch, count, k
            )
        )
        if self.options.contact_distance_m is not None:
            reach = torch.full_like(reach, self.options.contact_distance_m)
        gap = (reach - dist).clamp_min(0)
        active = self.edge_candidate_valid & (gap > 0)
        return active, gap, d / dist[..., None], s, t, ids

    def edge_contact_energy(self, x):
        if not self.edge_contact:
            return x.new_zeros(())
        active, gap, _, _, _, _ = self._edge_pairs(x)
        k_pen = self.options.contact_stiffness_pa_per_m * self.edge_area[None, :, None]
        energy = 0.5 * (k_pen * torch.where(active, gap, torch.zeros_like(gap)).square()).sum()
        if self.chord_pairs is not None and len(self.chord_pairs):
            # One direction per pair: the edge's two nodal-area halves.
            _, gap, _, _, _ = self._chord_pairs(x)
            area = self.edge_area[self.chord_pairs[:, 1]]
            k_pen = 2 * self.options.contact_stiffness_pa_per_m * area
            energy = energy + 0.5 * (k_pen[None] * gap.square()).sum()
        return energy

    def _self_contact_mask(self, vertex_leaflet):
        """(N, T) same-leaflet pairs beyond ``self_contact_rings`` reference edge hops."""
        n = len(self.X)
        tri = self.tri
        edges = torch.cat([tri[:, [0, 1]], tri[:, [1, 2]], tri[:, [2, 0]]])
        adjacency = torch.zeros((n, n), dtype=torch.bool, device=self.device)
        adjacency[edges[:, 0], edges[:, 1]] = True
        adjacency[edges[:, 1], edges[:, 0]] = True
        adjacency |= torch.eye(n, dtype=torch.bool, device=self.device)
        reach = torch.eye(n, dtype=torch.bool, device=self.device)
        hop = adjacency.to(torch.float32)
        for _ in range(int(self.options.self_contact_rings)):
            reach = (reach.to(torch.float32) @ hop) > 0
        near = reach[:, tri].any(-1)  # (N, T) any corner within the rings
        same = vertex_leaflet[:, None] == self.leaflet[None, :]
        return same & ~near

    def _mean_curvature(self, x):
        """Signed (k1 + k2) at each vertex along the area-weighted vertex normal."""
        diff = x.index_select(1, self.lap_j) - x.index_select(1, self.lap_i)
        lap = torch.zeros_like(x).index_add_(1, self.lap_i, self.lap_w[None, :, None] * diff)
        x0, x1, x2 = self._corners(x)
        face = _cross(x1 - x0, x2 - x0).repeat_interleave(3, dim=1)
        normal = torch.zeros_like(x).index_add_(1, self.tri.flatten(), face)
        normal = normal / normal.norm(dim=-1, keepdim=True).clamp_min(1e-30)
        return (lap * normal).sum(-1) / self.vertex_area

    def membrane_energy(self, x):
        x0, x1, x2 = self._corners(x)
        ds = torch.stack((x1 - x0, x2 - x0), dim=-1)  # (B, T, 3, 2)
        F = ds @ self.dm_inv  # (B, T, 3, 2)
        C = F.transpose(-1, -2) @ F  # (B, T, 2, 2)
        det = (C[..., 0, 0] * C[..., 1, 1] - C[..., 0, 1] * C[..., 1, 0]).clamp_min(1e-12)
        i1 = C[..., 0, 0] + C[..., 1, 1] + 1 / det
        m = self.material
        q = i1 - 3
        qc = self.q_cap
        safe = torch.minimum(q, torch.full_like(q, qc)) if math.isfinite(qc) else q
        expo = torch.exp(m.c2 * safe.square())
        if math.isfinite(qc):
            ec = math.exp(m.c2 * qc * qc)
            d1, d2 = 2 * m.c2 * qc * ec, ec * (2 * m.c2 + 4 * m.c2**2 * qc * qc)
            over = (q - qc).clamp_min(0)
            expo = torch.where(q > qc, ec + d1 * over + 0.5 * d2 * over.square(), expo)
        w = 0.5 * m.c0_pa * q + 0.5 * m.c1_pa * (expo - 1)
        if self.options.membrane_lock_k_pa > 0:
            locked = (q - self.options.membrane_lock_q).clamp_min(0)
            w = w + 0.5 * self.options.membrane_lock_k_pa * locked.square()
        return (w * self.volume * self.factor[:, None]).sum()

    def bending_energy(self, x):
        law = self.options.bending_law
        energy = x.new_zeros(())
        if law in ("mean_curvature", "both"):
            diff = (self._mean_curvature(x) - self.curvature0) * self.curvature_vertex
            energy = (
                energy
                + 0.5
                * (self.rigidity * self.factor[:, None] * self.vertex_area * diff.square()).sum()
            )
        if law in ("hinge", "both") and len(self.hinge):
            delta = self._hinge_angles(x) - self.hinge_angle0
            wrapped = torch.atan2(delta.sin(), delta.cos())
            energy = energy + (self.hinge_weight * self.factor[:, None] * wrapped.square()).sum()
        return energy

    @torch.no_grad()
    def update_contact_candidates(self, x):
        """Nearest other-leaflet triangles (by centroid) for every vertex, outside graphs."""
        if self.native_wall is not None:
            self.native_wall.update_candidates(x)
        if self.wall_potential is not None:
            self.wall_potential.update_candidates(x)
        if not self.has_contact and self.self_mask is None:
            return
        if self.edge_contact:
            mid = 0.5 * (x[:, self.edges[:, 0]] + x[:, self.edges[:, 1]])
            all_distance = torch.cdist(mid, mid)
            ke = self.edge_set_size
            for k, mask in enumerate(self.edge_masks):
                distance = all_distance.masked_fill(~mask[None], float("inf"))
                value, index = distance.topk(ke, dim=-1, largest=False)
                self.edge_candidates[..., k * ke : (k + 1) * ke].copy_(index)
                self.edge_candidate_valid[..., k * ke : (k + 1) * ke].copy_(torch.isfinite(value))
        a, b, c = self._corners(x)
        centroid = (a + b + c) / 3
        all_distance = torch.cdist(x, centroid)
        if self.has_contact:
            distance = all_distance.masked_fill(~self.contact_mask[None], float("inf"))
            value, index = distance.topk(self.candidates.shape[-1], dim=-1, largest=False)
            self.candidates.copy_(index)
            self.candidate_valid.copy_(torch.isfinite(value))
        if self.self_mask is not None:
            distance = all_distance.masked_fill(~self.self_mask[None], float("inf"))
            value, index = distance.topk(self.self_candidates.shape[-1], dim=-1, largest=False)
            self.self_candidates.copy_(index)
            self.self_candidate_valid.copy_(torch.isfinite(value))
        operators = getattr(self, "_world_operators", None)
        if operators is not None:
            operators.copy_candidates()

    def _contact_sets(self):
        """(candidates, valid) of every active vertex-triangle contact set."""
        sets = []
        if self.has_contact:
            sets.append((self.candidates, self.candidate_valid))
        if self.self_mask is not None:
            sets.append((self.self_candidates, self.self_candidate_valid))
        return sets

    def _contact_pairs(self, x, candidates=None, candidate_valid=None):
        """Active vertex-triangle pairs: (active, signed gap, normal, barycentric
        weights, flat corner indices), all (B, N, K, ...)."""
        if candidates is None:
            candidates, candidate_valid = self.candidates, self.candidate_valid
        batch, count, k = candidates.shape
        corner_ids = self.tri.index_select(0, candidates.flatten()).view(batch, count, k, 3)
        flat_ids = (corner_ids + self.batch_offset[..., None]).flatten()
        corners = x.reshape(-1, 3).index_select(0, flat_ids).view(batch, count, k, 3, 3)
        a, b, c = corners[..., 0, :], corners[..., 1, :], corners[..., 2, :]
        p = x[:, :, None, :]  # (B, N, 1, 3)
        n = _cross(b - a, c - a)
        n = n / n.norm(dim=-1, keepdim=True).clamp_min(1e-30)
        dist = ((p - a) * n).sum(-1)  # signed (B, N, K)
        proj = p - dist[..., None] * n
        # Barycentric inside test of the projection.
        c0 = (_cross(b - proj, c - proj) * n).sum(-1)
        c1 = (_cross(c - proj, a - proj) * n).sum(-1)
        c2 = (_cross(a - proj, b - proj) * n).sum(-1)
        inside = (c0 >= 0) & (c1 >= 0) & (c2 >= 0)
        # Mid-surfaces touch at the mean of the two local half-thicknesses.
        reach = 0.5 * (
            self.vertex_thickness[None, :, None]
            + self.triangle_thickness.index_select(0, candidates.flatten()).view(batch, count, k)
        )
        if self.options.contact_distance_m is not None:
            reach = torch.full_like(reach, self.options.contact_distance_m)
        gap = (reach - dist.abs()).clamp_min(0)
        active = inside & candidate_valid & (gap > 0)
        weights = torch.stack((c0, c1, c2), -1)
        weights = weights / weights.sum(-1, keepdim=True).clamp_min(1e-30)
        return active, gap, n, weights, flat_ids

    def contact_energy(self, x):
        """Vertex-to-triangle penalty within one contact distance (projection inside)."""
        energy = x.new_zeros(())
        k_pen = self.options.contact_stiffness_pa_per_m * self.nodal_area[None, :, None]
        for candidates, valid in self._contact_sets():
            active, gap, _, _, _ = self._contact_pairs(x, candidates, valid)
            energy = (
                energy
                + 0.5 * (k_pen * torch.where(active, gap, torch.zeros_like(gap)).square()).sum()
            )
        return energy

    def contact_damping(self, x, v):
        """Relax the relative velocity of every active contact pair (friction along the
        surface, damping along the normal); equal and opposite impulses on the vertex
        and the triangle corners (barycentric), so momentum is conserved."""
        operators = getattr(self, "_world_operators", None)
        if operators is not None:
            return operators.damping(x, v)
        dt = self.options.dt_s
        theta_t = 1 - math.exp(-self.options.contact_friction_per_s * dt)
        theta_n = 1 - math.exp(-self.options.contact_normal_damping_per_s * dt)
        for candidates, valid in self._contact_sets():
            v = self._contact_damping_set(x, v, candidates, valid, theta_t, theta_n)
        return v

    def _contact_damping_set(self, x, v, candidates, valid, theta_t, theta_n):
        active, _, n, w, flat_ids = self._contact_pairs(x.to(self.dtype), candidates, valid)
        n, w = n.to(v.dtype), w.to(v.dtype)
        batch, count, k = active.shape
        corner_v = v.reshape(-1, 3).index_select(0, flat_ids).view(batch, count, k, 3, 3)
        corner_m = self.mass64.index_select(0, flat_ids % len(self.X)).view(batch, count, k, 3)
        surface_v = (w[..., None] * corner_v).sum(-2)
        surface_m = 1 / (w.square() / corner_m).sum(-1)  # mass seen at the contact point
        mass = self.mass64[None, :, None]
        relative = surface_v - v[:, :, None, :]
        normal = (relative * n).sum(-1, keepdim=True) * n
        impulse = (mass * surface_m / (mass + surface_m))[..., None] * (
            theta_n * normal + theta_t * (relative - normal)
        )
        impulse = torch.where(active[..., None], impulse, torch.zeros_like(impulse))
        v = v + impulse.sum(2) / self.mass64[None, :, None]
        corner_impulse = -(w[..., None] * impulse[..., None, :]).reshape(-1, 3)
        delta = torch.zeros_like(v).reshape(-1, 3).index_add_(0, flat_ids, corner_impulse)
        return v + delta.view_as(v) / self.mass64[None, :, None]

    def wall_energy(self, x):
        if self.wall_potential is not None:
            return self.wall_potential.world_energy(x, self.options.wall_stiffness_pa_per_m)
        if self.native_wall is not None:
            return self.native_wall.energy(
                x,
                self.nodal_area,
                self.vertex_thickness,
                self.fixed,
                self.options.wall_stiffness_pa_per_m,
            )
        profile = self.options.wall_profile
        if self.options.wall_radius_m is None and profile is None:
            return x.new_zeros(())
        r = x - self.center
        along = r @ self.axis
        radial = r - along[..., None] * self.axis
        if profile is not None:
            table = torch.tensor(profile, dtype=x.dtype, device=x.device)
            reach = _interp_clamped(along, table[:, 0], table[:, 1]) - 0.5 * self.contact_distance
        else:
            reach = self.options.wall_radius_m - 0.5 * self.contact_distance
        over = (radial.norm(dim=-1) - reach).clamp_min(0)
        free = ~self.fixed
        return (
            0.5
            * self.options.wall_stiffness_pa_per_m
            * (self.nodal_area * over.square() * free).sum()
        )

    def set_chord_anchors(self, anchors):
        """Move the chord anchors in place (C,3), between replays (papillary follow).

        Updates the graph-owned tensor and the float32 copy of a fused/kernels
        executor, preserving CUDA graph addresses. Not for moving-support runs.
        """
        if self.moving_supports:
            raise RuntimeError("Moving-support runs prescribe anchors through support motion")
        anchors = torch.as_tensor(anchors, device=self.device).reshape(self.chord_anchor.shape)
        self.chord_anchor.copy_(anchors.to(self.chord_anchor.dtype))
        executor = getattr(self, "executor_buffers", None)
        if executor is not None and len(self.chords):
            executor.chord_anchor.copy_(
                anchors.reshape(executor.chord_anchor.shape).to(executor.chord_anchor.dtype)
            )

    def chord_energy(self, x):
        if len(self.chords) == 0:
            return x.new_zeros(())
        length = (x.index_select(1, self.chords[:, 0]) - self.chord_anchor).norm(dim=-1)
        stretch = (length - self.chord_rest).clamp_min(0)
        if self.chord_axial:
            return 0.5 * (self.chord_k * stretch.square()).sum()
        return 0.5 * self.options.chord_stiffness_n_per_m * stretch.square().sum()

    def energy(self, x):
        x = x.to(self.dtype)
        return (
            self.membrane_energy(x)
            + self.bending_energy(x)
            + self.contact_energy(x)
            + self.edge_contact_energy(x)
            + self.wall_energy(x)
            + self.chord_energy(x)
        )

    def pressure_forces(self, x, pressure_pa):
        """Follower load: pressure (B,) on current triangle areas, along the normals."""
        x0, x1, x2 = self._corners(x)
        area_vector = 0.5 * _cross(x1 - x0, x2 - x0)  # (B, T, 3)
        nodal = (pressure_pa[:, None, None] * area_vector / 3).repeat_interleave(3, dim=1)
        return torch.zeros_like(x).index_add_(1, self.tri.flatten(), nodal)

    def forces(self, x, pressure_pa):
        """Forces in the compute dtype from (possibly float64) state positions."""
        operators = getattr(self, "_world_operators", None)
        if operators is not None:
            return operators.forces(x, pressure_pa)
        if self.work_diagnostics is not None:
            return self.work_diagnostics.forces(x, pressure_pa)
        with torch.enable_grad():
            y = x.detach().to(self.dtype).requires_grad_(True)
            grad = torch.autograd.grad(self.energy(y), y)[0]
        return self.pressure_forces(y.detach(), pressure_pa.to(self.dtype)) - grad

    # ------------------------------------------------------------------ dynamics
    def initial_state(self):
        x = self.X_start64[None].repeat(self.batch, 1, 1)
        return x, torch.zeros_like(x)

    def step(self, x, v, pressure_pa, *, refresh=True):
        """Semi-implicit Euler with mass-proportional damping; fixed nodes held."""
        dt = self.options.dt_s
        if self.moving_supports:
            x = torch.where(self.fixed_mask, self._support_positions[None], x)
        if refresh:
            self.update_contact_candidates(x)
        acc = self.forces(x, pressure_pa).to(x.dtype) / self.mass64[None, :, None]
        if self.moving_supports:
            frame_v = self._support_frame_velocity[None, None]
            v = frame_v + (v - frame_v + dt * acc) / (1 + dt * self.options.damping_per_s)
            prescribed_v = self._support_velocities[None]
        else:
            v = (v + dt * acc) / (1 + dt * self.options.damping_per_s)
            prescribed_v = torch.zeros_like(v)
        before_projection = v if self.work_diagnostics is not None else None
        v = torch.where(self.fixed_mask, prescribed_v, v)
        if self.work_diagnostics is not None:
            self.work_diagnostics.projection("mass", before_projection, v, prescribed_v)
        if (self.has_contact or self.self_mask is not None) and (
            self.options.contact_friction_per_s or self.options.contact_normal_damping_per_s
        ):
            v = self.contact_damping(x, v)
            before_projection = v if self.work_diagnostics is not None else None
            v = torch.where(self.fixed_mask, prescribed_v, v)
            if self.work_diagnostics is not None:
                self.work_diagnostics.projection("contact", before_projection, v, prescribed_v)
        if self.options.edge_viscosity_per_s:
            gathered = v.index_select(1, self.edge_j)
            neighbour = torch.zeros_like(v).index_add_(1, self.edge_i, gathered)
            mean = neighbour / self.degree64[None, :, None]
            v = v + dt * self.options.edge_viscosity_per_s * (mean - v)
            before_projection = v if self.work_diagnostics is not None else None
            v = torch.where(self.fixed_mask, prescribed_v, v)
            if self.work_diagnostics is not None:
                self.work_diagnostics.projection("viscosity", before_projection, v, prescribed_v)
        if self.native_wall is not None and self.options.contact_normal_damping_per_s:
            v = self.native_wall.damp(
                x,
                v,
                self.vertex_thickness,
                self.fixed,
                self.options.contact_normal_damping_per_s,
                dt,
            )
            before_projection = v if self.work_diagnostics is not None else None
            v = torch.where(self.fixed_mask, prescribed_v, v)
            if self.work_diagnostics is not None:
                self.work_diagnostics.projection("wall", before_projection, v, prescribed_v)
        if self.commissural_fusion is not None:
            v = self.commissural_fusion.project_velocities(v)
            if self.work_diagnostics is not None:
                self.work_diagnostics.fusion()
        old_x = x
        x = x + dt * v
        if self.moving_supports:
            self._support_positions.add_(dt * self._support_velocities)
            self._anchor_positions.add_(dt * self._anchor_velocities)
            self._support_center.add_(dt * self._support_frame_velocity)
            self.chord_anchor.copy_(self._anchor_positions)
            self.center.copy_(self._support_center)
            x = torch.where(self.fixed_mask, self._support_positions[None], x)
        if self.wall_potential is not None:
            self.wall_potential.accumulate_motion(old_x, x, dt)
        if self.native_wall is not None:
            self.native_wall.advance(old_x, x, dt)
        return x, v

    def graph_runner(self, steps_per_replay):
        """Capture ``steps_per_replay`` steps as one CUDA graph on this model's device.

        Returns (run, x, v, pressure): set ``pressure`` (B,) in place, call run()
        to advance x and v in place by the captured block of steps.
        """
        if self._world_reference_enabled:
            from cardioforger.components.shell_world_state import (
                world_reference_graph_runner,
            )

            return world_reference_graph_runner(self, steps_per_replay)
        execution = getattr(self, "rounded_force_execution", "reference")
        if execution in ("hybrid_device", "hybrid_device_bp", "hybrid_fused", "hybrid_interval"):
            from cardioforger.components.shell_rounded_device import (
                rounded_device_graph_runner,
            )

            return rounded_device_graph_runner(self, steps_per_replay, execution)
        if getattr(self, "rounded_force_execution", "reference") == "hybrid_fast":
            from cardioforger.components.shell_rounded_fast import rounded_fast_graph_runner

            return rounded_fast_graph_runner(self, steps_per_replay)
        if getattr(self, "rounded_force_execution", "reference") == "hybrid":
            from cardioforger.components.shell_rounded_execution import rounded_graph_runner

            return rounded_graph_runner(self, steps_per_replay)
        x, v = self.initial_state()
        support_state = self.support_motion_state()
        pressure = torch.zeros(self.batch, dtype=torch.float64, device=self.device)
        self.update_contact_candidates(x)
        wall_state = self.native_wall.state_dict() if self.native_wall is not None else None
        # Capture runs on the current device's stream: select this model's device for
        # the capture only, never as a process-wide side effect.
        with torch.cuda.device(self.device):
            stream = torch.cuda.Stream(device=self.device)
            stream.wait_stream(torch.cuda.current_stream(self.device))
            with torch.cuda.stream(stream):
                ox, ov = x, v
                for _ in range(steps_per_replay):
                    ox, ov = self.step(ox, ov, pressure, refresh=False)
            torch.cuda.current_stream(self.device).wait_stream(stream)
            if self.moving_supports:
                self.load_support_motion_state(support_state)
            if self.native_wall is not None:
                self.native_wall.load_state_dict(wall_state)
            capture_exclusion.quiesce("valves.shell.leaflet_shell")
            graph = torch.cuda.CUDAGraph()
            # PyTorch caches one default capture stream for the process. Reuse the
            # warm-up stream explicitly so a prior capture on another GPU cannot
            # redirect this model's graph to that GPU.
            with torch.cuda.graph(graph, stream=stream):
                ox, ov = x, v
                for _ in range(steps_per_replay):
                    ox, ov = self.step(ox, ov, pressure, refresh=False)
        x0, v0 = self.initial_state()
        x.copy_(x0)
        v.copy_(v0)
        if self.moving_supports:
            self.load_support_motion_state(support_state)
        if self.native_wall is not None:
            self.native_wall.load_state_dict(wall_state)

        def run():
            self.update_contact_candidates(x)
            with torch.cuda.device(self.device):
                graph.replay()
            x.copy_(ox)
            v.copy_(ov)
            if self.native_wall is not None and not bool(self.native_wall.candidate_coverage()):
                raise NativeWallCoverageError(
                    "Native wall candidate coverage is unqualified; reject trial or use dense mode"
                )

        return run, x, v, pressure

    def kinetic_energy(self, v):
        return 0.5 * (self.mass64[None, :, None] * v.square()).sum((1, 2))


def disc_mesh(radius_m, rings=8, sectors=24, *, z=0.0):
    """Flat clamped disc (single leaflet) for unit checks: rim fixed, normals +z."""
    vertices = [(0.0, 0.0, z)]
    for r in range(1, rings + 1):
        rho = radius_m * r / rings
        for s in range(sectors):
            phi = 2 * math.pi * s / sectors
            vertices.append((rho * math.cos(phi), rho * math.sin(phi), z))
    vertices = np.array(vertices)
    triangles = [(0, 1 + s, 1 + (s + 1) % sectors) for s in range(sectors)]
    for r in range(1, rings):
        base, nxt = 1 + (r - 1) * sectors, 1 + r * sectors
        for s in range(sectors):
            a, b = base + s, base + (s + 1) % sectors
            c, d = nxt + s, nxt + (s + 1) % sectors
            triangles += [(a, c, d), (a, d, b)]
    triangles = np.array(triangles)
    fixed = np.zeros(len(vertices), bool)
    fixed[1 + (rings - 1) * sectors :] = True
    return ShellMesh(vertices, triangles, np.zeros(len(triangles), np.int64), fixed)
