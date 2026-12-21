"""Small passive leaflet mechanics with prescribed annular/papillary supports.

This is a separate mechanical subsystem, not an opening-state animation. Each
leaflet has a hinge and billow coordinate, inertial history and passive elastic,
chordal and proximity energies. Pressure is a *reference-area dead traction*;
there is no fluid solve or muscle contraction. Prescribed support motion has no
reaction on the source heart. Existing heart pressure caps therefore remain an
explicit coupling approximation, not a consistent two-way valve/heart model.

The discrete-gradient midpoint update accounts for pressure work and damping in
the reduced coordinates. Its kinetic energy excludes prescribed-frame motion
and convective inertia. Proximity samples do not certify triangle coaptation or
exclude every crossing. Geometry, material parameters and reduction require
independent validation before physiological predictions.
"""

import hashlib
import math
from dataclasses import asdict, dataclass, replace

import numpy as np
import torch

# Energy-tie band of the equilibrium preparation, in units of eps times the SUM of the magnitudes of
# the elastic energy and the load work. The potential is their difference, and its evaluation noise
# scales with the sum: on the real aortic valves (closed at -74 mmHg, |E_net| 2-4 mJ, sum 7 mJ) the
# trial energies fluctuate with std 7.7e-17 J = 216 eps |E_net| = 48 eps (|E_elastic| + |W_load|)
# (408 samples where the true change is below 1e-20 J), which put the former band of
# 64 eps |E_net| (0.3 sigma) below the noise. Near convergence the true energy decrease of the full
# Newton step, f^2 / 2k, falls under that noise at f of order 1e-10 N m, the acceptance check, and
# the step was rejected: a fixed point with the force stuck at 1-3e-10 N m (see docs/physics.md,
# passive-valve equilibrium preparation). 256 is about 5 sigma. Ties are decided by the unchanged
# force merit; far from convergence the energy decreases exceed the band.
ENERGY_TIE_BAND = 256


@dataclass(frozen=True)
class PassiveValveOptions:
    kinematics: str = "hinge_billow"
    density_kg_m3: float = 1100.0
    young_modulus_pa: float = 1.0e6
    poisson_ratio: float = 0.45
    damping_ratio: float = 0.3
    chord_stiffness_n_m: float | None = None
    chord_young_modulus_pa: float = 20.0e6
    chord_cross_section_m2: float = 0.2e-6
    chord_bundle_multiplicity: float = 1.0
    chord_slack_fraction: float = 0.02
    proximity_stiffness_n_m: float | None = None
    contact_penalty_scale: float = 1.0
    maximum_contact_penetration_fraction: float = 0.1
    angle_limit_rad: float = 1.5
    stop_stiffness_nm: float = 0.1
    max_internal_dt_s: float = 0.001
    newton_iterations: int = 8
    relative_tolerance: float = 1.0e-6
    absolute_tolerance_nm: float = 1.0e-10
    minimum_projected_jacobian: float = 0.02
    jacobian_barrier_scale: float = 0.05

    def __post_init__(self):
        if self.kinematics not in (
            "hinge_billow",
            "unilateral_columns",
            "unilateral_rotated_columns",
            "unilateral_rotated_columns_circumferential",
            "unilateral_rotated_columns_enriched",
            "unilateral_rotated_columns_reference",
            "unilateral_rotated_columns_reference6",
            "unilateral_rotated_columns_enriched8",
            "unilateral_rotated_columns_reference10",
            "unilateral_rotated_columns_nodal_reference",
            "unilateral_rotated_columns_flexible_reference",
            "unilateral_rotated_columns_shell_reference",
            "unilateral_rotated_columns_reduced",
            "unilateral_rotated_columns_circumferential_shared_seam",
            "unilateral_rotated_columns_enriched_shared_seam",
            "unilateral_rotated_columns_reference6_shared_seam",
        ):
            raise ValueError("Unknown passive valve kinematics")
        positive = (
            self.density_kg_m3,
            self.young_modulus_pa,
            self.chord_young_modulus_pa,
            self.chord_cross_section_m2,
            self.chord_bundle_multiplicity,
            self.contact_penalty_scale,
            self.angle_limit_rad,
            self.stop_stiffness_nm,
            self.max_internal_dt_s,
            self.relative_tolerance,
            self.absolute_tolerance_nm,
            self.jacobian_barrier_scale,
        )
        if any(not math.isfinite(x) or x <= 0 for x in positive):
            raise ValueError("Passive valve parameters must be finite and positive")
        if self.chord_stiffness_n_m is not None or self.proximity_stiffness_n_m is not None:
            raise ValueError(
                "The explicit chord and contact stiffness overrides were removed; both fields "
                "stay None as part of the recorded option identity"
            )
        if not 0 <= self.poisson_ratio < 0.5 or not 0 <= self.damping_ratio <= 5:
            raise ValueError("Invalid passive material or damping parameters")
        if not 0 <= self.chord_slack_fraction < 1:
            raise ValueError("Invalid chordal slack fraction")
        if not 0 < self.minimum_projected_jacobian < 0.1:
            raise ValueError("Projected Jacobian floor must be between zero and 0.1")
        if not 0 < self.maximum_contact_penetration_fraction < 1:
            raise ValueError("Contact penetration budget must be a fraction of leaflet thickness")
        if not 0 < self.max_internal_dt_s <= 0.001:
            raise ValueError("Internal valve timestep must be at most 1 ms")
        if not isinstance(self.newton_iterations, int) or not 1 <= self.newton_iterations <= 32:
            raise ValueError("Bounded positive Newton iteration count required")

    @property
    def unilateral(self):
        return self.kinematics != "hinge_billow"

    @property
    def rotated_columns(self):
        return self.base_kinematics in (
            "unilateral_rotated_columns",
            "unilateral_rotated_columns_circumferential",
            "unilateral_rotated_columns_enriched",
            "unilateral_rotated_columns_reference",
            "unilateral_rotated_columns_reference6",
            "unilateral_rotated_columns_enriched8",
            "unilateral_rotated_columns_reference10",
            "unilateral_rotated_columns_nodal_reference",
            "unilateral_rotated_columns_flexible_reference",
            "unilateral_rotated_columns_shell_reference",
            "unilateral_rotated_columns_reduced",
        )

    @property
    def coordinates_per_leaflet(self):
        if self.normal_reference:
            raise ValueError("Nodal reference dimension requires the identified geometry")
        if self.base_kinematics == "unilateral_rotated_columns_reference10":
            return 10
        if self.base_kinematics == "unilateral_rotated_columns_enriched8":
            return 8
        if self.base_kinematics == "unilateral_rotated_columns_reference6":
            return 6
        if self.base_kinematics == "unilateral_rotated_columns_enriched":
            return 5
        if self.base_kinematics == "unilateral_rotated_columns_reference":
            return 4
        return 3 if self.base_kinematics == "unilateral_rotated_columns_circumferential" else 2

    @property
    def base_kinematics(self):
        return self.kinematics.removesuffix("_shared_seam")

    @property
    def shared_seam_motion(self):
        return self.kinematics.endswith("_shared_seam")

    @property
    def nodal_reference(self):
        return self.kinematics == "unilateral_rotated_columns_nodal_reference"

    @property
    def columnwise_opening(self):
        return self.kinematics in (
            "unilateral_rotated_columns_flexible_reference",
            "unilateral_rotated_columns_shell_reference",
            "unilateral_rotated_columns_reduced",
        )

    @property
    def shell_reference(self):
        return self.kinematics in (
            "unilateral_rotated_columns_shell_reference",
            "unilateral_rotated_columns_reduced",
        )

    @property
    def reduced_reference(self):
        return self.kinematics == "unilateral_rotated_columns_reduced"

    @property
    def normal_reference(self):
        return self.nodal_reference or self.columnwise_opening


@dataclass(frozen=True)
class PassiveValveState:
    """Accepted reduced state, optionally with an identified local ENDPOINT load.

    The generic advance does not invent pressure history. A configured forcing
    owner must commit the actual local endpoint pressure, never the midpoint
    quadrature pressure or a trial cache. Without history only q and velocity are stored.
    """

    q: torch.Tensor
    velocity: torch.Tensor
    accepted_local_pressure_pa: torch.Tensor | None = None

    def state_dict(self):
        values = {"q": self.q.detach().clone(), "velocity": self.velocity.detach().clone()}
        if self.accepted_local_pressure_pa is not None:
            pressure = self.accepted_local_pressure_pa
            if (
                not isinstance(pressure, torch.Tensor)
                or pressure.dtype != torch.float64
                or pressure.shape != ()
                or pressure.device != self.q.device
                or not bool(torch.isfinite(pressure))
            ):
                raise ValueError("Accepted local pressure history must be a finite scalar FP64 Pa")
            values.update(
                schema="passive-valve-history-pressure-v1",
                accepted_local_pressure_pa=pressure.detach().clone(),
            )
        return values

    @classmethod
    def from_state_dict(cls, value, *, device=None):
        plain = set(value) == {"q", "velocity"}
        pressure_history = (
            set(value) == {"q", "velocity", "schema", "accepted_local_pressure_pa"}
            and value["schema"] == "passive-valve-history-pressure-v1"
        )
        if not plain and not pressure_history:
            raise ValueError(
                "Passive valve state requires q and velocity or identified pressure history"
            )
        if any(
            not isinstance(value[k], torch.Tensor) or value[k].dtype != torch.float64
            for k in ("q", "velocity")
        ):
            raise ValueError("Passive valve checkpoint histories must already be float64 tensors")
        q, velocity = (value[k].to(device=device).clone() for k in ("q", "velocity"))
        if q.ndim != 1 or velocity.shape != q.shape:
            raise ValueError("Incompatible passive valve state dimensions")
        pressure = None
        if pressure_history:
            pressure = value["accepted_local_pressure_pa"]
            if (
                not isinstance(pressure, torch.Tensor)
                or pressure.dtype != torch.float64
                or pressure.shape != ()
                or not bool(torch.isfinite(pressure))
            ):
                raise ValueError("Accepted local pressure history must be a finite scalar FP64 Pa")
            pressure = pressure.to(device=q.device).clone()
        return cls(q, velocity, pressure)


class PassiveValveModel:
    """Two dimensionless passive coordinates per distinct anatomical leaflet.

    Preparation may use NumPy/CPU. Evolution, loads, Newton solves and diagnostics
    use float64 tensors on the selected device; advance makes no data-dependent
    host decisions. The caller must inspect device ``converged``/``finite`` at its
    existing outer acceptance boundary and reject failures rather than publish.
    """

    def __init__(
        self,
        geometry,
        *,
        device="cpu",
        dtype=torch.float64,
        options=None,
        gradient_backend="reference",
        wall_search_backend="reference",
        wall_pair_capacity=16,
    ):
        if dtype != torch.float64:
            raise ValueError("Passive valve mechanics requires float64")
        if gradient_backend not in ("reference", "reuse"):
            raise ValueError("Unknown passive valve gradient backend")
        if wall_search_backend not in ("reference", "cuda"):
            raise ValueError("Unknown wall-search execution backend")
        # Execution-only choice: physical options/checkpoint identity are unchanged.
        self.gradient_backend = gradient_backend
        self.options = options or PassiveValveOptions()
        self.definition = geometry
        self.device, self.dtype = torch.device(device), dtype

        def tensor(a, *, integer=False):
            return torch.tensor(
                np.array(a, copy=True), device=device, dtype=torch.long if integer else dtype
            )

        self.reference = tensor(geometry.vertices_m)
        self.line_search_fractions = tensor([1.0, 0.5, 0.25, 0.125, 0.0625, 0.015625, 0.0])
        self.triangles = tensor(geometry.triangles, integer=True)
        self.reference_source = tensor(geometry.reference_source_nodes_m)
        self.annulus_ids = tensor(geometry.annulus.vertex_ids, integer=True)
        self.annulus_source_ids = tensor(geometry.annulus.source_node_ids, integer=True)
        self.annulus_source_weights = tensor(geometry.annulus.weights)
        self.leaflet_count = len(geometry.leaflet_names)
        self.opening_count = 1
        if self.options.normal_reference:
            interiors = []
            for leaflet in range(self.leaflet_count):
                ids = np.unique(geometry.triangles[geometry.triangle_leaflet_ids == leaflet])
                radial = geometry.radial_coordinates[ids]
                interiors.append(ids[(radial > 0) & (radial < 1)])
            counts = [len(ids) for ids in interiors]
            if not counts or not counts[0] or len(set(counts)) != 1:
                raise ValueError(
                    "Nodal reference requires equally sized nonempty leaflet interiors"
                )
            if self.options.columnwise_opening:
                opening_counts = [
                    int(np.count_nonzero(geometry.radial_coordinates[free] > 0))
                    for free in geometry.free_edges
                ]
                if not opening_counts or min(opening_counts) < 1 or len(set(opening_counts)) != 1:
                    raise ValueError("Column opening requires equally sized moving free edges")
                self.opening_count = opening_counts[0]
            self.interior_components = 3 if self.options.shell_reference else 1
            if self.options.reduced_reference:
                from cardioforger.valves.leaflet_reduction import (
                    validated_reduced_shapes,
                )

                shapes, rank = validated_reduced_shapes(geometry)
                self.reduced_shapes = tensor(shapes)
                self.reduced_rank = rank
                self.coordinates_per_leaflet = self.opening_count + rank
            else:
                self.coordinates_per_leaflet = (
                    self.opening_count + counts[0] * self.interior_components
                )
            nodal_ids = np.zeros(len(geometry.vertices_m), dtype=np.int64)
            nodal_mask = np.zeros(len(geometry.vertices_m), dtype=np.float64)
            for ids in interiors:
                nodal_ids[ids] = self.opening_count + np.arange(len(ids)) * self.interior_components
                nodal_mask[ids] = 1
            self.nodal_coordinate_ids = tensor(nodal_ids, integer=True)
            if self.options.shell_reference and not self.options.reduced_reference:
                self.nodal_vector_ids = tensor(nodal_ids[:, None] + np.arange(3), integer=True)
            self.nodal_interior_mask = tensor(nodal_mask)
        else:
            self.coordinates_per_leaflet = self.options.coordinates_per_leaflet
        self.leaflet_dofs = self.coordinates_per_leaflet * self.leaflet_count
        self.dofs = self.leaflet_dofs + int(self.options.shared_seam_motion)
        if self.options.shared_seam_motion and geometry.name == "tricuspid":
            raise ValueError("Shared-seam hypothesis is restricted to AV/MV")
        self.radial = tensor(geometry.radial_coordinates)
        self.normal = tensor(geometry.pressure_normal)
        self.normal = self.normal / self.normal.norm()
        self.chords = tensor(geometry.chord_edges, integer=True).reshape(-1, 2)
        self.attachment_ids = tensor(
            getattr(geometry, "chord_attachment_vertex_ids", []), integer=True
        )
        self.attachment_parents = tensor(
            getattr(geometry, "chord_attachment_shell_vertex_ids", []), integer=True
        )
        self.attachment_offsets = tensor(getattr(geometry, "chord_attachment_offsets_m", []))
        if geometry.name in ("aortic", "pulmonary") and len(self.chords):
            raise ValueError("Semilunar leaflets must not have chordal supports")
        self.root_ids = tensor([], integer=True)
        self.root_source_ids = tensor(np.empty((0, 1), dtype=int), integer=True)
        self.root_source_weights = tensor(np.empty((0, 1)))
        if geometry.roots is not None:
            self.root_ids = tensor(geometry.roots.vertex_ids, integer=True)
            self.root_source_ids = tensor(geometry.roots.source_node_ids, integer=True)
            self.root_source_weights = tensor(geometry.roots.weights)
        if len(self.chords) and not len(self.root_ids):
            raise ValueError("Chordae require explicit moving root attachments")
        supported = np.union1d(
            np.unique(geometry.triangles),
            [] if geometry.roots is None else geometry.roots.vertex_ids,
        )
        supported = np.union1d(supported, getattr(geometry, "chord_attachment_vertex_ids", []))
        if np.setdiff1d(np.unique(geometry.chord_edges), supported).size:
            raise ValueError(
                "Branched structural chord dynamics are unsupported: non-shell "
                "internal chord vertices require an explicit branch reduction"
            )
        self.fixed_ids = torch.cat((self.annulus_ids, self.root_ids))
        self.reference_annulus = self.reference[self.annulus_ids]
        self.reference_center = self.reference_annulus.mean(0)
        points = np.asarray(geometry.vertices_m)
        faces = np.asarray(geometry.triangles)
        labels = np.asarray(geometry.triangle_leaflet_ids)
        annulus = np.asarray(geometry.annulus.vertex_ids)
        vertex_leaflet = np.zeros(len(points), dtype=int)
        hinge_ids, signs, spans, boundary_pairs = [], [], [], []
        for leaflet in range(self.leaflet_count):
            leaflet_faces = faces[labels == leaflet]
            ids = np.unique(leaflet_faces)
            edges = np.sort(leaflet_faces[:, [[0, 1], [1, 2], [2, 0]]].reshape(-1, 2), axis=1)
            edges, counts = np.unique(edges, axis=0, return_counts=True)
            boundary = edges[counts == 1]
            # The planar injectivity certificate requires a connected disk,
            # not an arbitrary shell with holes or nonmanifold attachments.
            if (
                (counts > 2).any()
                or len(ids) - len(edges) + len(leaflet_faces) != 1
                or not len(boundary)
            ):
                raise ValueError("Reduced leaflet projection requires a manifold disk")
            boundary_ids, degrees = np.unique(boundary, return_counts=True)
            if not np.all(degrees == 2):
                raise ValueError("Reduced leaflet boundary must be one simple cycle")
            graph = {int(i): set() for i in ids}
            for a, b in edges:
                graph[int(a)].add(int(b))
                graph[int(b)].add(int(a))
            reached, pending = set(), [int(ids[0])]
            while pending:
                value = pending.pop()
                if value not in reached:
                    reached.add(value)
                    pending.extend(graph[value] - reached)
            if len(reached) != len(ids):
                raise ValueError("Reduced leaflet mesh must be connected")
            # Check each vertex link: a manifold interior fan is a cycle, and
            # a boundary fan is a path. Edge counts/Euler alone miss pinches.
            boundary_set = set(boundary_ids.tolist())
            for vertex in ids:
                incident = leaflet_faces[(leaflet_faces == vertex).any(1)]
                opposite = [tuple(int(x) for x in face if x != vertex) for face in incident]
                link = {}
                for a, b in opposite:
                    link.setdefault(a, set()).add(b)
                    link.setdefault(b, set()).add(a)
                todo, seen = [next(iter(link))], set()
                while todo:
                    item = todo.pop()
                    if item not in seen:
                        seen.add(item)
                        todo.extend(link[item] - seen)
                degree = sorted(len(values) for values in link.values())
                valid = (
                    degree.count(1) == 2 and all(d in (1, 2) for d in degree)
                    if int(vertex) in boundary_set
                    else all(d == 2 for d in degree)
                )
                if len(seen) != len(link) or not valid:
                    raise ValueError("Reduced leaflet vertex fans must be manifold")
            for i, (a, b) in enumerate(boundary):
                boundary_pairs.extend(
                    (int(a), int(b), int(c), int(d))
                    for c, d in boundary[i + 1 :]
                    if len({a, b, c, d}) == 4
                )
            vertex_leaflet[ids] = leaflet
            edge = np.intersect1d(ids, annulus)
            if len(edge) < 2:
                raise ValueError("Each leaflet requires two or more annular attachments")
            distances = ((points[edge, None] - points[None, edge]) ** 2).sum(-1)
            a, b = np.unravel_index(np.argmax(distances), distances.shape)
            hinge_ids.append([edge[a], edge[b]])
            axis = points[edge[b]] - points[edge[a]]
            axis /= np.linalg.norm(axis)
            origin = (points[edge[a]] + points[edge[b]]) / 2
            derivative = np.cross(axis, points[ids] - origin)
            sign = np.sum(derivative * np.asarray(geometry.pressure_normal))
            signs.append(1.0 if sign >= 0 else -1.0)
            spans.append(max(np.linalg.norm(points[ids] - origin, axis=1).max(), 1e-5))
        # Material columns are an explicit generated-template reduction. Do not
        # infer this parameterization for arbitrary imported donor meshes.
        columns = np.arange(len(points), dtype=int)
        if self.options.unilateral:
            if geometry.provenance.get("geometry_origin") != "generated" or "coaptable" not in str(
                geometry.provenance.get("template", "")
            ):
                raise ValueError("Unilateral columns require a coaptable generated template")
            mapping = geometry.provenance.get("material_column_hinge_vertex_ids")
            mapping_identity = geometry.provenance.get("material_column_mapping")
            if mapping is not None or mapping_identity is not None:
                if mapping_identity != "generated-reference-column-feet-v1":
                    raise ValueError("Unsupported generated material-column mapping identity")
                explicit = np.asarray(mapping)
                if explicit.dtype.kind not in "iu" or explicit.shape != (len(points),):
                    raise ValueError("Material-column mapping must be one integer per vertex")
                if (explicit < 0).any() or (explicit >= len(points)).any():
                    raise ValueError("Material-column mapping index is outside reference vertices")
                if not np.array_equal(explicit[annulus], annulus):
                    raise ValueError("Material-column annular vertices must bind to themselves")
                columns = explicit.astype(np.int64, copy=True)
                for leaflet in range(self.leaflet_count):
                    ids = np.unique(faces[labels == leaflet])
                    moving = np.setdiff1d(ids, annulus)
                    own_annulus = np.intersect1d(ids, annulus)
                    radial = np.asarray(geometry.radial_coordinates)[moving]
                    if (
                        not np.all((radial > 0) & (radial <= 1))
                        or not np.isin(columns[moving], own_annulus).all()
                    ):
                        raise ValueError(
                            "Material-column shell feet must be on their own leaflet annulus "
                            "with positive radial coordinates"
                        )
                if not np.all(np.asarray(geometry.radial_coordinates)[annulus] == 0):
                    raise ValueError("Material-column annular radial coordinates must be zero")
                parents = np.asarray(
                    getattr(geometry, "chord_attachment_shell_vertex_ids", []), dtype=int
                )
                attachments = np.asarray(
                    getattr(geometry, "chord_attachment_vertex_ids", []), dtype=int
                )
                if not np.array_equal(columns[attachments], columns[parents]):
                    raise ValueError(
                        "Derived chord endpoints must inherit their parent material-column feet"
                    )
            else:
                normal_np = np.asarray(geometry.pressure_normal)
                for leaflet in range(self.leaflet_count):
                    free = np.asarray(geometry.free_edges[leaflet])
                    hinge = (int(geometry.commissure_ids[leaflet]) + np.arange(len(free))) % len(
                        annulus
                    )
                    ids = np.unique(faces[labels == leaflet])
                    for vertex in ids:
                        radial = geometry.radial_coordinates[vertex]
                        if radial == 0:
                            continue
                        candidates = (1 - radial) * points[hinge] + radial * points[free]
                        difference = candidates - points[vertex]
                        difference -= np.outer(difference @ normal_np, normal_np)
                        error = (difference * difference).sum(1)
                        if error.min() > 1e-16:
                            raise ValueError("Template does not have admissible material columns")
                        columns[vertex] = hinge[error.argmin()]
        self.column_hinge_ids = tensor(columns, integer=True)
        if self.options.columnwise_opening:
            angle_ids = np.zeros(len(points), dtype=np.int64)
            mobile_feet = []
            for leaflet, free in enumerate(geometry.free_edges):
                free = np.asarray(free)
                feet = np.unique(columns[free[np.asarray(geometry.radial_coordinates)[free] > 0]])
                if len(feet) != self.opening_count:
                    raise ValueError(
                        "Moving free-edge vertices must have distinct material columns"
                    )
                mobile_feet.append(feet)
                ids = np.unique(faces[labels == leaflet])
                for index, foot in enumerate(feet):
                    angle_ids[ids[columns[ids] == foot]] = index
            self.column_angle_ids = tensor(angle_ids, integer=True)
        if self.coordinates_per_leaflet >= 3 and not self.options.normal_reference:
            parameter = np.zeros(len(points))
            for leaflet, free in enumerate(geometry.free_edges):
                hinge = (int(geometry.commissure_ids[leaflet]) + np.arange(len(free))) % len(
                    annulus
                )
                lookup = dict(zip(hinge, np.linspace(0, 1, len(free)), strict=True))
                ids = np.unique(faces[labels == leaflet])
                parameter[ids] = [lookup[int(columns[vertex])] for vertex in ids]
            self.circumferential_shape = tensor(np.sin(2 * np.pi * parameter))
            if self.coordinates_per_leaflet >= 8:
                self.symmetric_circumferential_shape = tensor(np.sin(np.pi * parameter))
        self.opening_coordinates = tensor(
            (np.arange(self.dofs) < self.leaflet_dofs)
            & (np.arange(self.dofs) % self.coordinates_per_leaflet < self.opening_count),
            integer=True,
        ).bool()
        if self.options.columnwise_opening:
            self.opening_ids = tensor(
                [
                    leaf * self.coordinates_per_leaflet + index
                    for leaf in range(self.leaflet_count)
                    for index in range(self.opening_count)
                ],
                integer=True,
            )
        self.vertex_leaflet = tensor(vertex_leaflet, integer=True)
        self.hinge_ids = tensor(hinge_ids, integer=True)
        self.hinge_sign = tensor(signs)
        self.spans = tensor(spans)
        self.boundary_pairs = tensor(boundary_pairs, integer=True).reshape(-1, 4)
        # Smooth displacement lift of the non-rigid annular residual. Rigid
        # motion is transported separately, so it is exactly objective.
        distance = ((self.reference[:, None] - self.reference_annulus[None]) ** 2).sum(-1)
        inverse = 1 / distance.clamp_min(1e-12)
        self.lift = inverse / inverse.sum(1, keepdim=True)
        tri = self.reference[self.triangles]
        area = torch.linalg.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]).norm(dim=1) / 2
        if bool((area <= 1e-14).any()):
            raise ValueError("Passive valve reference has degenerate triangles")
        self.reference_area = area
        chord_face_pairs = [
            (chord_id, face_id)
            for chord_id, chord in enumerate(np.asarray(geometry.chord_edges))
            for face_id, face in enumerate(faces)
            if not np.isin(chord, face).any()
        ]
        self.chord_face_pairs = tensor(chord_face_pairs, integer=True).reshape(-1, 2)
        self.reference_projected_area = (
            torch.linalg.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]) @ self.normal / 2
        )
        if bool((self.reference_projected_area <= area * 1e-8).any()):
            raise ValueError(
                "Leaflet reference projection is not admissible; supply a disk "
                "with strictly positive pressure-normal projected triangles"
            )
        self.edge_ids = self.triangles[:, [[0, 1], [1, 2], [2, 0]]]
        self.reference_edge_length = (
            self.reference[self.edge_ids[:, :, 1]] - self.reference[self.edge_ids[:, :, 0]]
        ).norm(dim=2)
        self.thickness = float(geometry.thickness_m)
        self.wall_contact = None
        if "leaflet_wall_contact" in geometry.provenance:
            from cardioforger.valves.leaflet_wall_contact import LeafletWallContact

            self.wall_contact = LeafletWallContact(
                geometry,
                young_modulus_pa=self.options.young_modulus_pa,
                device=self.device,
                dtype=self.dtype,
                search_backend=wall_search_backend,
                pair_capacity=wall_pair_capacity,
            )
        self.membrane_weight = area * self.thickness * self.options.young_modulus_pa / 6
        leaflet_area = area.new_zeros(self.leaflet_count)
        leaflet_area.index_add_(0, tensor(labels, integer=True), area)
        flexural = (
            self.options.young_modulus_pa
            * self.thickness**3
            / (12 * (1 - self.options.poisson_ratio**2))
        )
        self.stiffness = (flexural * leaflet_area / self.spans.square())[:, None]
        self.stiffness = (
            self.stiffness.expand(-1, self.coordinates_per_leaflet).flatten().contiguous()
        )
        if self.options.shared_seam_motion:
            seam_stiffness = self.stiffness.reshape(
                self.leaflet_count, self.coordinates_per_leaflet
            )[:, 1].sum()
            self.stiffness = torch.cat((self.stiffness, seam_stiffness.reshape(1)))
        self.bending = None
        if "leaflet_bending" in geometry.provenance:
            from cardioforger.valves.leaflet_bending import LeafletBending

            self.bending = LeafletBending(
                geometry,
                young_modulus_pa=self.options.young_modulus_pa,
                poisson_ratio=self.options.poisson_ratio,
                device=self.device,
                dtype=self.dtype,
            )
            hinges = tensor(
                [
                    index < self.leaflet_dofs and index % self.coordinates_per_leaflet == 0
                    for index in range(self.dofs)
                ]
            )
            self.bending_hinge_stiffness = self.stiffness * hinges
            if self.options.columnwise_opening:
                nodal_area = area.new_zeros(len(points)).index_add(
                    0, self.triangles.flatten(), (area / 3).repeat_interleave(3)
                )
                weights = torch.zeros_like(self.stiffness)
                for leaflet, feet in enumerate(mobile_feet):
                    contributions = []
                    for foot in feet:
                        selected = (vertex_leaflet == leaflet) & (columns == foot)
                        selected &= np.asarray(geometry.radial_coordinates) > 0
                        selection = tensor(np.flatnonzero(selected), integer=True)
                        contributions.append(nodal_area[selection].sum())
                    contribution = torch.stack(contributions)
                    if not bool((contribution > 0).all()):
                        raise ValueError("Opening columns require positive tributary material area")
                    begin = leaflet * self.coordinates_per_leaflet
                    weights[begin : begin + self.opening_count] = contribution / contribution.sum()
                self.opening_weights = weights[self.opening_ids]
                self.bending_hinge_stiffness = self.stiffness * weights
        if (
            self.coordinates_per_leaflet >= 8 or self.options.normal_reference
        ) and self.bending is None:
            raise ValueError("Extended reference bases require identified geometric bending")
        lumped_mass = self.reference.new_zeros(len(self.reference))
        lumped_mass.index_add_(
            0,
            self.triangles.flatten(),
            (area * self.thickness * self.options.density_kg_m3 / 3).repeat_interleave(3),
        )
        zero = self.reference.new_zeros(self.dofs)
        context = self._context(self.reference_source)
        if (
            self.wall_contact is not None
            and self.wall_contact.is_barrier
            and not bool(self.wall_contact.barrier_domain(self.reference, context[5]))
        ):
            raise ValueError(
                "Reference outside sampled wall-barrier domain or active-pair capacity"
            )
        admissible, _, _ = self._domain(self.reference, context)
        if not bool(admissible):
            raise ValueError("Leaflet reference projection has an intersecting boundary")
        if self.wall_contact is not None and bool(
            (self.wall_contact.clearance(self.reference, context[5]) < 0).any()
        ):
            raise ValueError("Leaflet reference samples penetrate the declared source wall")
        jacobian = torch.func.jacrev(lambda q: self._vertices(q, context))(zero).reshape(
            -1, self.dofs
        )
        self.mass = jacobian.T @ (lumped_mass.repeat_interleave(3)[:, None] * jacobian)
        if bool((torch.linalg.eigvalsh(self.mass) <= 0).any()):
            raise ValueError("Degenerate reduced leaflet inertia")
        self.inverse_mass = torch.linalg.inv(self.mass)
        self.chord_rest = (
            self.reference[self.chords[:, 1]] - self.reference[self.chords[:, 0]]
        ).norm(dim=1) * (1 + self.options.chord_slack_fraction)
        explicit_rest = geometry.provenance.get("chord_reference_lengths_m")
        rest_design = geometry.provenance.get("chord_reference_length_design")
        if (
            isinstance(rest_design, dict)
            and rest_design.get("identity") == "fixed-material-chord-rest-v1"
        ):
            values = np.asarray(explicit_rest)
            reference_lengths = np.linalg.norm(
                points[np.asarray(geometry.chord_edges)[:, 1]]
                - points[np.asarray(geometry.chord_edges)[:, 0]],
                axis=1,
            )
            original = np.asarray(rest_design.get("source_rest_lengths_m", []))
            factors = np.asarray(rest_design.get("rest_length_scale_factors", []))
            recorded = np.asarray(rest_design.get("reference_chord_lengths_m", []))
            if (
                geometry.name != "mitral"
                or geometry.provenance.get("geometry_origin") != "generated"
                or values.shape != reference_lengths.shape
                or original.shape != reference_lengths.shape
                or factors.shape != reference_lengths.shape
                or recorded.shape != reference_lengths.shape
                or not np.isfinite(values).all()
                or not np.isfinite(original).all()
                or not np.isfinite(factors).all()
                or (values <= 0).any()
                or (original <= 0).any()
                or (factors <= 0).any()
                or not np.array_equal(rest_design.get("source_chord_edges"), geometry.chord_edges)
                or not np.allclose(recorded, reference_lengths, rtol=1e-12, atol=1e-14)
                or not np.allclose(values, original * factors, rtol=1e-12, atol=1e-14)
                or not isinstance(rest_design.get("rationale"), str)
                or not rest_design["rationale"].strip()
            ):
                raise ValueError("Invalid fixed material chord rest-length design")
            self.chord_rest = tensor(values)
        elif explicit_rest is not None or rest_design is not None:
            if (
                geometry.provenance.get("geometry_origin") != "generated"
                or not isinstance(rest_design, dict)
                or rest_design.get("identity") != "closed-support-envelope-v1"
            ):
                raise ValueError("Unsupported generated chord reference-length design")
            values = np.asarray(explicit_rest)
            if (
                values.shape != (len(self.chords),)
                or values.dtype.kind not in "fi"
                or not np.isfinite(values).all()
                or (values <= 0).any()
            ):
                raise ValueError(
                    "Explicit chord rest lengths must be finite positive metres per cable"
                )
            reference_lengths = np.linalg.norm(
                points[np.asarray(geometry.chord_edges)[:, 1]]
                - points[np.asarray(geometry.chord_edges)[:, 0]],
                axis=1,
            )
            recorded = np.asarray(rest_design.get("reference_chord_lengths_m", []))
            if recorded.shape != reference_lengths.shape or not np.allclose(
                recorded, reference_lengths, rtol=1e-12, atol=1e-14
            ):
                raise ValueError("Chord reference design does not match the ordered cable geometry")
            if rest_design.get("slack_fraction") != self.options.chord_slack_fraction or np.any(
                values < reference_lengths * (1 + self.options.chord_slack_fraction) - 1e-14
            ):
                raise ValueError(
                    "Chord design slack differs from options or shortens a reference cable"
                )
            envelope = np.asarray(rest_design.get("maximum_closed_support_lengths_m", []))
            original = np.asarray(rest_design.get("original_rest_lengths_m", []))
            if (
                envelope.shape != values.shape
                or original.shape != values.shape
                or not np.isfinite(envelope).all()
                or not np.isfinite(original).all()
                or np.any(envelope < reference_lengths - 1e-14)
                or not np.allclose(
                    original,
                    reference_lengths * (1 + self.options.chord_slack_fraction),
                    rtol=1e-12,
                    atol=1e-14,
                )
                or not np.allclose(
                    values,
                    np.maximum(original, envelope * (1 + self.options.chord_slack_fraction)),
                    rtol=1e-12,
                    atol=1e-14,
                )
            ):
                raise ValueError(
                    "Chord rest lengths differ from the declared fixed support-envelope design"
                )
            self.chord_rest = tensor(values)
        self.chord_stiffness = (
            self.options.chord_young_modulus_pa
            * self.options.chord_cross_section_m2
            * self.options.chord_bundle_multiplicity
            / self.chord_rest.clamp_min(1e-12)
        )
        pairs = []
        edges = [
            np.asarray(ids)[:: max(1, math.ceil(len(ids) / 12))] for ids in geometry.free_edges
        ]
        for i in range(self.leaflet_count):
            for j in range(i + 1, self.leaflet_count):
                pairs.extend((a, b) for a in edges[i] for b in edges[j] if a != b)
        self.proximity_pairs = tensor(pairs, integer=True).reshape(-1, 2)
        contact_pairs, contact_normals = [], []
        for i in range(self.leaflet_count):
            for j in range(i + 1, self.leaflet_count):
                left, right = np.asarray(geometry.free_edges[i]), np.asarray(geometry.free_edges[j])
                direction = points[np.unique(faces[labels == j])].mean(0) - points[
                    np.unique(faces[labels == i])
                ].mean(0)
                direction -= (direction @ np.asarray(geometry.pressure_normal)) * np.asarray(
                    geometry.pressure_normal
                )
                direction /= np.linalg.norm(direction)
                for a in left:
                    for b in right:
                        if a != b and np.linalg.norm(points[a] - points[b]) <= 1e-8:
                            contact_pairs.append((int(a), int(b)))
                            contact_normals.append(direction.copy())
        self.contact_pairs = tensor(contact_pairs, integer=True).reshape(-1, 2)
        self.contact_normals = tensor(contact_normals).reshape(-1, 3)
        nodal_area = lumped_mass / (self.thickness * self.options.density_kg_m3)
        pair_area = torch.minimum(
            nodal_area[self.contact_pairs[:, 0]], nodal_area[self.contact_pairs[:, 1]]
        )
        # Divide a shared tributary patch between multiple seam contacts.
        degree = np.bincount(
            np.asarray(contact_pairs, dtype=int).reshape(-1), minlength=len(points)
        )
        count = tensor(np.maximum(degree[np.asarray(contact_pairs, dtype=int).reshape(-1, 2)], 1))
        self.contact_stiffness = (
            self.options.contact_penalty_scale
            * self.options.young_modulus_pa
            / self.thickness
            * pair_area
            / count.max(1).values
        )
        # Modal damping uses the complete reference tangent, including membrane
        # stiffness. Using only hinge stiffness severely underdamps membrane modes.
        tangent = torch.func.hessian(lambda q: self._elastic(q, context, include_wall=False))(zero)
        factor = torch.linalg.cholesky(self.mass)
        inverse = torch.linalg.inv(factor)
        frequencies2, modes = torch.linalg.eigh(inverse @ tangent @ inverse.T)
        root = (modes * frequencies2.clamp_min(0).sqrt()[None]) @ modes.T
        self.damping = (2 * self.options.damping_ratio * factor @ root @ factor.T).detach()

    @property
    def configuration_metadata(self):
        metadata = {
            "model": (
                "passive-reduced-leaflet-v8-shared-seam"
                if self.options.shared_seam_motion
                else "passive-reduced-leaflet-v6-reference"
                if self.options.kinematics == "unilateral_rotated_columns_reference6"
                else "passive-reduced-leaflet-v6-enriched"
                if self.options.kinematics == "unilateral_rotated_columns_enriched"
                else "passive-reduced-leaflet-v5-reference"
                if self.options.kinematics == "unilateral_rotated_columns_reference"
                else "passive-reduced-leaflet-v5-circumferential"
                if self.options.kinematics == "unilateral_rotated_columns_circumferential"
                else "passive-reduced-leaflet-v4"
                if self.options.kinematics == "unilateral_rotated_columns"
                else "passive-reduced-leaflet-v3"
                if self.options.unilateral
                else "passive-reduced-leaflet-v2"
            ),
            "name": self.definition.name,
            "dofs": self.dofs,
            "options": asdict(self.options),
            "pressure_load": "reference-area dead traction; no fluid or 0D opening driver",
            "kinematics": self.options.kinematics,
            "integration": "constrained backward Euler with discrete-gradient forces; "
            "inelastic closure and explicit kinetic numerical loss"
            if self.options.unilateral
            else "discrete-gradient midpoint",
            "material_column_binding": "Generated-template feet: explicit versioned provenance "
            "mapping validated for annular identity, own-leaflet shell membership, "
            "radial coordinates and derived endpoints; otherwise strict straight-column "
            "inference. No arbitrary donor-column inference.",
            "column_limitations": "Generated material columns retract with cos(opening) "
            "toward their annular foot and extend downstream with sin(opening). "
            "Opening is unilateral; billow vanishes at annulus/free edge. "
            "No independent free-edge flutter or calibrated impact restitution.",
            "coupling": "one-way prescribed supports/pressure; no wall reaction; source pressure "
            "caps remain, so pressure work is not a consistent whole-heart balance",
            "limitations": "Uncalibrated reduced geometry/materials; relative-frame inertia; "
            "sampled proximity is not certified coaptation or triangle contact; "
            "no local fluid loads, FSI, muscle contraction or stress prediction",
            "geometry_provenance": dict(self.definition.provenance),
            "geometry_fingerprint": self.definition.fingerprint(),
            "self_injectivity": "Manifold disk, strictly positive corotated projected triangle "
            "Jacobians and simple projected boundary; each leaflet separately. "
            "Does not certify inter-leaflet/wall/chord contact.",
            "coaptation_contact": "Unilateral signed in-plane separation of explicitly "
            "corresponding coincident reference free-edge points; "
            "zero gap denotes zero-thickness mid-surface contact. "
            "No unsigned distance repulsion or full triangle contact.",
            "contact_stiffness": "scale * E_leaflet/thickness * tributary contact patch area; "
            "shared patches split across their seam pairs. "
            "proximity_stiffness_n_m is an explicit legacy override only.",
            "chord_stiffness": "E*A*bundle_multiplicity/rest_length; declared illustrative "
            "passive tissue parameters, not measured patient calibration. "
            "chord_stiffness_n_m is an explicit legacy override only.",
            "chord_collision_gate": "Exact segment/triangle proper interior intersections; "
            "exclude only triangles sharing a physical chord endpoint. "
            "Dimensionless barycentric/segment endpoint tolerance1e-9; "
            "near-parallel relative determinant tolerance64*float64eps.",
            "chord_attachments": "Declared underside endpoints follow the shell parent plus "
            "offset times its deformed area-weighted unit vertex normal. "
            "Normals are differentiated in chord forces; no extra DOFs.",
            "equilibrium_initializer": "passive-quasistatic-insertion-v1; relax moving-support "
            "strain at zero pressure, continue pressure to the actual "
            "accepted load, solve the same passive potential, then "
            "set velocity0. Only for new histories; not a time course.",
        }
        if (
            self.definition.provenance.get("chord_reference_length_design", {}).get("identity")
            == "closed-support-envelope-v1"
        ):
            metadata["chord_rest_design"] = (
                "Fixed generated closed-support-envelope-v1 reference lengths. "
                "Healthy-competence design assumption, not measured chord anatomy "
                "or time-dependent opening."
            )
        if (
            self.definition.provenance.get("chord_reference_length_design", {}).get("identity")
            == "fixed-material-chord-rest-v1"
        ):
            metadata["chord_rest_design"] = (
                "Declared fixed per-cable material lengths, allowing reference prestrain/slack; "
                "recorded source length/scale and ordered cable identity. No time-dependent "
                "retuning or measured disease-severity claim."
            )
        parameters = getattr(self, "physical_parameters", None)
        if parameters is not None:
            metadata["physical_parameters"] = parameters.metadata
            metadata["physical_parameters_sha256"] = parameters.fingerprint
        if self.options.rotated_columns:
            metadata["column_limitations"] = (
                "Complete reference column vectors rotate in their radial-normal plane, "
                "including reference height; zero-billow distance to the foot is preserved. "
                "Unilateral opening and seam-vanishing billow; same projected injectivity "
                "and contact gates. No independent circumferential deformation or flutter."
            )
        if self.coordinates_per_leaflet in (4, 6):
            metadata["bounded_reference"] = (
                "Four coordinates per leaflet: opening, original radial billow, "
                "a radial-cubic interior billow and an antisymmetric circumferential "
                "interior billow. Extra modes vanish at hinge/free edge. Same membrane, "
                "pressure, cable/contact laws and per-coordinate flexural regularization. "
                "Reference subspace only; not an independently validated full shell solve."
            )
            if self.coordinates_per_leaflet == 6:
                metadata["bounded_reference"] += (
                    " Six-coordinate offline reference adds radial-quartic and "
                    "radial-cubic circumferential interior billow modes."
                )
        if self.coordinates_per_leaflet == 5:
            metadata["additional_interior_modes"] = (
                "Five coordinates per leaflet: opening, original radial billow, "
                "radial-cubic, circumferential and radial-quartic interior billow. "
                "Same membrane/contact/cable energies and per-coordinate flexural "
                "regularization; extra modes vanish at the hinge and free edge."
            )
        if self.coordinates_per_leaflet == 3:
            metadata["additional_interior_mode"] = (
                "Antisymmetric circumferential billow sin(2*pi*s)*r^2*(1-r), "
                "where s follows the declared generated material column feet and "
                "r is the radial material coordinate. Vanishes at hinge/free edge. "
                "One extra coordinate per leaflet, with the same membrane/contact/cable "
                "energies and per-coordinate flexural regularization."
            )
        if self.wall_contact is not None:
            metadata["leaflet_wall_contact"] = {
                key: value
                for key, value in self.definition.provenance["leaflet_wall_contact"].items()
                if key != "source_wall_triangles"
            }
        if self.options.shared_seam_motion:
            metadata["shared_seam_motion"] = (
                "One global dimensionless normal-displacement coordinate: "
                "0.25*mean(leaflet spans)*r^2*q_shared along the corotated pressure normal. "
                "Opposing reference seams move together; annular/root supports stay fixed. "
                "Pressure, membrane and existing material chordae determine the motion; "
                "no prescribed seam waveform, papillary activation or source reaction. "
                "Flexural regularization sums the existing per-leaflet billow coefficients."
            )
        if self.bending is not None:
            metadata["model"] = "passive-reduced-leaflet-v9-geometric-bending"
            metadata["leaflet_bending"] = dict(self.definition.provenance["leaflet_bending"])
            if self.options.normal_reference:
                metadata["bounded_reference_coordinates_per_leaflet"] = self.coordinates_per_leaflet
                metadata["bounded_reference"] = (
                    "One opening coordinate and one independent annulus-normal displacement "
                    "per existing interior tissue vertex; topology derives the coordinate count. "
                    "Annulus/free edge and source roots remain fixed by the same column model. "
                    "The same geometric bending/membrane/contact/cable energy applies. "
                    "Complete interior normal-displacement space on this fixed tissue mesh; "
                    "no tangential shell deformation, seam enrichment or spatial mesh reference."
                )
                if self.options.columnwise_opening:
                    metadata["bounded_reference"] = (
                        "Pressure-driven rotation per existing moving material column plus "
                        "independent annulus-normal interior tissue displacement. Annular spring "
                        "and angular stops are weighted by normalized reference lumped material "
                        "area per moving column; constant angles preserve original total energy. "
                        "Fixed roots/chords and the same membrane, geometric bending, wall and "
                        "coaptation laws. No prescribed waveform, tangential interior deformation "
                        "or spatial mesh-refinement certificate."
                    )
                    metadata["opening_coordinates_per_leaflet"] = self.opening_count
                    if self.options.shell_reference:
                        metadata["bounded_reference"] = (
                            "Pressure-driven rotation per existing moving material column plus "
                            "independent three-component interior displacement in the corotated "
                            "annulus-normal/hinge-tangent/cross-tangent frame. Annular spring and "
                            "angular stops use normalized reference lumped material-area weights; "
                            "constant angles recover the original energy. Same membrane, geometric "
                            "bending, wall/coaptation and chord laws, fixed roots and projected "
                            "injectivity gates. Generated boundary/free-edge kinematics remain. "
                            "No prescribed waveform or spatial mesh-refinement certificate."
                        )
            elif self.coordinates_per_leaflet >= 8:
                metadata["bounded_reference"] = (
                    "Nested eight-coordinate basis adds radial-quartic times sin(2*pi*s) "
                    "and symmetric sin(pi*s) to the six-coordinate reference. "
                    "Ten-coordinate reference additionally includes radial-cubic and "
                    "radial-quartic times sin(pi*s). All interior modes share the factor "
                    "0.25*span*r^2*(1-r), vanish at annulus/free edge and use the same "
                    "geometric bending/membrane/contact/cable laws. Full shell convergence "
                    "and physiological calibration remain unestablished."
                )
            if self.options.reduced_reference:
                metadata["model"] = "passive-reduced-leaflet-v10-vector-subspace"
                metadata["leaflet_reduced_basis"] = {
                    key: value
                    for key, value in self.definition.provenance["leaflet_reduced_basis"].items()
                    if key not in ("coefficients", "interior_vertex_ids")
                }
                metadata["bounded_reference"] = (
                    "Geometry-specific variational vector-interior basis with independent "
                    "material-column opening angles; same physical energy and objective frame "
                    "as the full-vector reference. No centering, prescribed waveform or history "
                    "remapping. Full-reference, temporal and held-out parameter qualification "
                    "remain required; this is not a full-shell convergence certificate."
                )
            for key in (
                "bounded_reference",
                "additional_interior_modes",
                "additional_interior_mode",
            ):
                if key in metadata:
                    metadata[key] = metadata[key].replace(
                        "per-coordinate flexural regularization", "geometric interior-edge bending"
                    )
            if "shared_seam_motion" in metadata:
                metadata["shared_seam_motion"] = metadata["shared_seam_motion"].replace(
                    "Flexural regularization sums the existing per-leaflet billow coefficients.",
                    "The deformed tissue uses geometric interior-edge bending.",
                )
        return metadata

    def initial_state(self):
        return PassiveValveState(
            self.reference.new_zeros(self.dofs), self.reference.new_zeros(self.dofs)
        )

    def _context(self, source):
        target_source = (
            source[self.annulus_source_ids] * self.annulus_source_weights[..., None]
        ).sum(1)
        ref_target = (
            self.reference_source[self.annulus_source_ids] * self.annulus_source_weights[..., None]
        ).sum(1)
        # Fit the SOURCE annulus first, then corotate donor/template offsets.
        # Adding reference offsets in world coordinates violates objectivity.
        source_center, center = ref_target.mean(0), target_source.mean(0)
        a, b = ref_target - source_center, target_source - center
        if a.is_cuda:
            # Sync-free device rotation: torch.linalg.svd's host info check would drain
            # the stream in every interface evaluation (rounding-level difference).
            from cardioforger.core.kabsch_device import kabsch_rotation

            rotation = kabsch_rotation(a.T @ b)
        else:
            u, _, vh = torch.linalg.svd(a.T @ b)
            correction = torch.diag(
                torch.stack((source.new_ones(()), source.new_ones(()), torch.linalg.det(u @ vh)))
            )
            rotation = u @ correction @ vh
        target = target_source + (self.reference_annulus - ref_target) @ rotation
        rigid = (self.reference - source_center) @ rotation + center
        annular_residual = target - rigid[self.annulus_ids]
        base = rigid + self.lift @ annular_residual
        base = base.index_copy(0, self.annulus_ids, target)
        if len(self.root_ids):
            root = (source[self.root_source_ids] * self.root_source_weights[..., None]).sum(1)
            ref_root = (
                self.reference_source[self.root_source_ids] * self.root_source_weights[..., None]
            ).sum(1)
            root = root + (self.reference[self.root_ids] - ref_root) @ rotation
            base = base.index_copy(0, self.root_ids, root)
        axis = base[self.hinge_ids[:, 1]] - base[self.hinge_ids[:, 0]]
        axis = axis / axis.norm(dim=1, keepdim=True).clamp_min(1e-12)
        axis = axis * self.hinge_sign[:, None]
        origin = base[self.hinge_ids].mean(1)
        normal = self.normal @ rotation
        result = (base, axis, origin, normal, rotation)
        return (*result, source) if self.wall_contact is not None else result

    @staticmethod
    def _rotate(vector, axis, angle):
        cosine, sine = angle.cos()[..., None], angle.sin()[..., None]
        return (
            vector * cosine
            + torch.linalg.cross(axis, vector) * sine
            + axis * (axis * vector).sum(-1, keepdim=True) * (1 - cosine)
        )

    def _vertices(self, q, context):
        base, axes, origins, normal, _ = context[:5]
        coordinate = q[: self.leaflet_dofs].reshape(
            self.leaflet_count, self.coordinates_per_leaflet
        )[self.vertex_leaflet]
        if self.options.unilateral:
            hinge = base[self.column_hinge_ids]
            offset = base - hinge
            height = offset @ normal
            planar = offset - height[:, None] * normal
            angle = (
                torch.gather(coordinate, 1, self.column_angle_ids[:, None]).squeeze(1)
                if self.options.columnwise_opening
                else coordinate[:, 0]
            )
            if self.options.rotated_columns:
                length = planar.norm(dim=1)
                direction = planar / length.clamp_min(1e-12)[:, None]
                moved = hinge + angle.cos()[:, None] * planar
                moved = moved - (angle.sin() * height)[:, None] * direction
                moved = moved + (angle.cos() * height + angle.sin() * length)[:, None] * normal
            else:
                moved = hinge + angle.cos()[:, None] * planar
                moved = moved + (height + angle.sin() * planar.norm(dim=1))[:, None] * normal
            if self.options.normal_reference:
                if self.options.shell_reference:
                    components = (
                        torch.einsum(
                            "vcr,vr->vc", self.reduced_shapes, coordinate[:, self.opening_count :]
                        )
                        if self.options.reduced_reference
                        else torch.gather(coordinate, 1, self.nodal_vector_ids)
                    )
                    coefficient = components[:, 0]
                    tangent = axes[self.vertex_leaflet]
                    tangent = tangent - (tangent * normal).sum(1)[:, None] * normal
                    tangent = tangent / tangent.norm(dim=1, keepdim=True).clamp_min(1e-12)
                    cross_tangent = torch.linalg.cross(normal.expand_as(tangent), tangent)
                    scale = self.nodal_interior_mask * self.spans[self.vertex_leaflet] * 0.25
                    scale = scale * self.radial.square() * (1 - self.radial)
                    displacement = components[:, 1, None] * tangent
                    displacement = displacement + components[:, 2, None] * cross_tangent
                    moved = moved + scale[:, None] * displacement
                else:
                    coefficient = torch.gather(
                        coordinate, 1, self.nodal_coordinate_ids[:, None]
                    ).squeeze(1)
                billow = coefficient * self.nodal_interior_mask
                billow = billow * self.spans[self.vertex_leaflet] * 0.25
                billow = billow * self.radial.square() * (1 - self.radial)
            else:
                billow = coordinate[:, 1] * self.spans[self.vertex_leaflet] * 0.25
                billow = billow * self.radial.square() * (1 - self.radial)
                if self.coordinates_per_leaflet >= 3:
                    scale = self.spans[self.vertex_leaflet] * 0.25
                    interior = self.radial.square() * (1 - self.radial)
                    extra = (
                        coordinate[:, 2] * self.radial
                        + coordinate[:, 3] * self.circumferential_shape
                        if self.coordinates_per_leaflet >= 4
                        else coordinate[:, 2] * self.circumferential_shape
                    )
                    if self.coordinates_per_leaflet >= 5:
                        extra = extra + coordinate[:, 4] * self.radial.square()
                    if self.coordinates_per_leaflet >= 6:
                        extra = extra + coordinate[:, 5] * self.radial * self.circumferential_shape
                    if self.coordinates_per_leaflet >= 8:
                        symmetric = self.symmetric_circumferential_shape
                        extra = (
                            extra
                            + coordinate[:, 6] * self.radial.square() * self.circumferential_shape
                        )
                        extra = extra + coordinate[:, 7] * symmetric
                        if self.coordinates_per_leaflet == 10:
                            extra = extra + coordinate[:, 8] * self.radial * symmetric
                            extra = extra + coordinate[:, 9] * self.radial.square() * symmetric
                    billow = billow + scale * interior * extra
            moved = moved + normal * billow[:, None]
        else:
            axis, origin = axes[self.vertex_leaflet], origins[self.vertex_leaflet]
            angle = coordinate[:, 0] * self.radial
            displacement = base - origin
            moved = origin + self._rotate(displacement, axis, angle)
            direction = self._rotate(normal.expand_as(base), axis, angle)
            billow = (
                coordinate[:, 1] * self.spans[self.vertex_leaflet] * 0.25 * self.radial.square()
            )
            moved = moved + direction * billow[:, None]
        if self.options.shared_seam_motion:
            seam = q[-1] * 0.25 * self.spans.mean() * self.radial.square()
            moved = moved + normal * seam[:, None]
        moved = moved.index_copy(0, self.fixed_ids, base[self.fixed_ids])
        if len(self.attachment_ids):
            triangles = moved[self.triangles]
            face_normal = torch.linalg.cross(
                triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0]
            )
            vertex_normal = torch.zeros_like(moved).index_add(
                0, self.triangles.flatten(), face_normal.repeat_interleave(3, dim=0)
            )
            normal = torch.nn.functional.normalize(
                vertex_normal[self.attachment_parents], dim=1, eps=1e-15
            )
            endpoints = moved[self.attachment_parents] + self.attachment_offsets[:, None] * normal
            moved = moved.index_copy(0, self.attachment_ids, endpoints)
        return moved

    def vertices(self, state, source_position):
        self._validate_inputs(state, source_position)
        return self._vertices(state.q, self._context(source_position))

    geometry = vertices

    def _validate_inputs(self, state, source):
        if state.q.shape != (self.dofs,) or state.velocity.shape != state.q.shape:
            raise ValueError("Passive valve state shape differs from model")
        for value in (state.q, state.velocity, source):
            if value.dtype != self.dtype or value.device != self.device:
                raise ValueError("Passive valve state/supports must share float64 model device")
        if source.shape != self.reference_source.shape:
            raise ValueError("Source positions must preserve prepared source node identity")

    def _elastic(self, q, context, *, include_wall=True):
        vertices = self._vertices(q, context)
        lengths = (vertices[self.edge_ids[:, :, 1]] - vertices[self.edge_ids[:, :, 0]]).norm(dim=2)
        strain = (lengths - self.reference_edge_length) / self.reference_edge_length
        energy = (self.membrane_weight * strain.square().sum(1)).sum()
        ratio = self._projected_jacobians(vertices, context)
        # C2 quadratic continuation keeps every vmap/AD trial finite even
        # outside the hard domain. Admissibility is checked separately; the
        # continuation must never be mistaken for permission to invert.
        cutoff = 0.1
        safe = ratio.clamp_min(cutoff)
        log_barrier = safe - 1 - safe.log()
        delta = ratio - cutoff
        continued = (
            cutoff
            - 1
            - math.log(cutoff)
            + (1 - 1 / cutoff) * delta
            + delta.square() / (2 * cutoff**2)
        )
        barrier = torch.where(ratio >= cutoff, log_barrier, continued)
        energy = (
            energy + self.options.jacobian_barrier_scale * (self.membrane_weight * barrier).sum()
        )
        if self.bending is None:
            energy = energy + 0.5 * (self.stiffness * q.square()).sum()
        else:
            # Keep the existing annular opening resistance, while all interior
            # deformation shares one physical bending law across modal bases.
            energy = energy + 0.5 * (self.bending_hinge_stiffness * q.square()).sum()
            energy = energy + self.bending.energy(vertices)
        angles = (
            q[self.opening_ids]
            if self.options.columnwise_opening
            else q[: self.leaflet_dofs].reshape(-1, self.coordinates_per_leaflet)[:, 0]
        )
        stop = (angles.abs() - self.options.angle_limit_rad).clamp_min(0)
        stop_power = stop.pow(4)
        if self.options.columnwise_opening:
            stop_power = stop_power * self.opening_weights
        energy = energy + self.options.stop_stiffness_nm * stop_power.sum() / 4
        if len(self.chords):
            lengths = (vertices[self.chords[:, 1]] - vertices[self.chords[:, 0]]).norm(dim=1)
            stretch = (lengths - self.chord_rest).clamp_min(0)
            energy = energy + 0.5 * (self.chord_stiffness * stretch.square()).sum()
        if len(self.contact_pairs):
            overlap = (-self._coaptation_gaps(vertices, context)).clamp_min(0)
            energy = energy + 0.5 * (self.contact_stiffness * overlap.square()).sum()
        if self.wall_contact is not None and include_wall:
            energy = energy + self.wall_contact.energy(vertices, context[5])
        return energy

    def _coaptation_gaps(self, vertices, context):
        difference = vertices[self.contact_pairs[:, 1]] - vertices[self.contact_pairs[:, 0]]
        return (difference * (self.contact_normals @ context[4])).sum(1)

    def _chord_collision_diagnostics(self, vertices):
        """Strict interior crossings of every chord against all nonincident faces."""
        if not len(self.chord_face_pairs):
            return {
                "chord_crossing_count": vertices.new_zeros((), dtype=torch.long),
                "first_chord_crossing_chord_id": torch.full(
                    (), -1, device=self.device, dtype=torch.long
                ),
                "first_chord_crossing_triangle_id": torch.full(
                    (), -1, device=self.device, dtype=torch.long
                ),
                "maximum_chord_crossing_face_interior_distance_m": vertices.new_zeros(()),
                "minimum_chord_crossing_endpoint_distance_m": torch.full(
                    (), torch.inf, device=self.device, dtype=self.dtype
                ),
            }
        chord_ids, face_ids = self.chord_face_pairs.unbind(1)
        segment = vertices[self.chords[chord_ids]]
        tri = vertices[self.triangles[face_ids]]
        direction = segment[:, 1] - segment[:, 0]
        edge1, edge2 = tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]
        p = torch.linalg.cross(direction, edge2)
        determinant = (edge1 * p).sum(1)
        relative_scale = direction.norm(dim=1) * edge1.norm(dim=1) * edge2.norm(dim=1)
        parallel = determinant.abs() <= 64 * torch.finfo(self.dtype).eps * relative_scale
        safe_det = torch.where(parallel, torch.ones_like(determinant), determinant)
        offset = segment[:, 0] - tri[:, 0]
        u = (offset * p).sum(1) / safe_det
        cross = torch.linalg.cross(offset, edge1)
        v = (direction * cross).sum(1) / safe_det
        parameter = (edge2 * cross).sum(1) / safe_det
        tolerance = 1e-9
        hit = (
            ~parallel
            & (u > tolerance)
            & (v > tolerance)
            & (u + v < 1 - tolerance)
            & (parameter > tolerance)
            & (parameter < 1 - tolerance)
        )
        count = hit.sum()
        first = torch.index_select(
            self.chord_face_pairs, 0, hit.to(torch.long).argmax().reshape(1)
        )[0]
        normal_area = torch.linalg.cross(edge1, edge2).norm(dim=1)
        barycentric = torch.stack((1 - u - v, u, v), dim=1)
        opposite_lengths = torch.stack(
            ((tri[:, 2] - tri[:, 1]).norm(dim=1), edge2.norm(dim=1), edge1.norm(dim=1)), dim=1
        )
        interior_distance = (
            (barycentric * normal_area[:, None] / opposite_lengths.clamp_min(1e-15)).min(1).values
        )
        endpoint_distance = torch.minimum(parameter, 1 - parameter) * direction.norm(dim=1)
        return {
            "chord_crossing_count": count,
            "first_chord_crossing_chord_id": torch.where(count > 0, first[0], -1),
            "first_chord_crossing_triangle_id": torch.where(count > 0, first[1], -1),
            "maximum_chord_crossing_face_interior_distance_m": interior_distance.masked_fill(
                ~hit, 0
            ).max(),
            "minimum_chord_crossing_endpoint_distance_m": endpoint_distance.masked_fill(
                ~hit, torch.inf
            ).min(),
        }

    def _projected_jacobians(self, vertices, context):
        tri = vertices[self.triangles]
        signed = torch.linalg.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]) @ context[3]
        return signed / (2 * self.reference_projected_area)

    def _domain(self, vertices, context):
        """Device certificate for self-injectivity of each prepared disk mesh.

        A consistently oriented piecewise-linear map of a manifold disk with
        positive triangle Jacobians and simple boundary is injective in its
        projection; its lifted 3D graph therefore cannot intersect itself.
        This is not an inter-leaflet, wall or chord collision certificate.
        An explicitly identified wall barrier additionally restricts its sampled
        positive-clearance/complete-pair domain; that is not a swept certificate.
        """
        ratio = self._projected_jacobians(vertices, context)
        normal = context[3]
        axis = context[1][0] - (context[1][0] * normal).sum() * normal
        axis = axis / axis.norm().clamp_min(1e-12)
        second = torch.linalg.cross(normal, axis)
        projected = torch.stack((vertices @ axis, vertices @ second), dim=1)
        segments = projected[self.boundary_pairs]
        a, b, c, d = segments.unbind(1)

        def orientation(a, b, c):
            x, y = b - a, c - a
            return x[:, 0] * y[:, 1] - x[:, 1] * y[:, 0]

        o1, o2 = orientation(a, b, c), orientation(a, b, d)
        o3, o4 = orientation(c, d, a), orientation(c, d, b)
        bounds = (
            (torch.maximum(a, b) >= torch.minimum(c, d))
            & (torch.maximum(c, d) >= torch.minimum(a, b))
        ).all(1)
        crossing = bounds & (o1 * o2 <= 0) & (o3 * o4 <= 0)
        intersections = crossing.sum()
        admissible = (
            (ratio > self.options.minimum_projected_jacobian).all()
            & (intersections == 0)
            & torch.isfinite(ratio).all()
        )
        if self.wall_contact is not None and self.wall_contact.is_barrier:
            admissible = admissible & self.wall_contact.barrier_domain(vertices, context[5])
        return admissible, ratio.min(), intersections

    def _pressure_displacement(self, q, context):
        # A force potential for reduced dead traction, NOT cavity volume. Hinge
        # virtual work vanishes as its displacement aligns perpendicular to the
        # applied traction. No invented effective-area/flow relationship is used.
        vertices = self._vertices(q, context)
        displacement = (vertices - context[0])[self.triangles].mean(1)
        return (self.reference_area * (displacement * context[3]).sum(1)).sum()

    def elastic_energy(self, state, source_position):
        return self._elastic(state.q, self._context(source_position))

    def kinetic_energy(self, state):
        return 0.5 * (state.velocity @ self.mass @ state.velocity)

    def _constraint_residual(self, q, force, scale):
        if not self.options.unilateral:
            return force
        return torch.where(self.opening_coordinates, torch.minimum(q * scale, force), force)

    def _solver_trials(self, q, correction, *, fractions=None):
        fractions = self.line_search_fractions if fractions is None else fractions
        trials = q[None] - fractions[:, None] * correction[None]
        if self.options.unilateral:
            # Project SEARCH points onto the constraint set. The accepted
            # history is never projected: it must solve the original KKT
            # equation, including reaction and its exact discrete work.
            trials = torch.where(self.opening_coordinates[None], trials.clamp_min(0), trials)
        return trials

    def _opening_admissible(self, q):
        return (
            ((q >= -1e-12) | ~self.opening_coordinates).all()
            if self.options.unilateral
            else q.new_ones((), dtype=torch.bool)
        )

    def _equilibrium_limit_correction(self, correction, search_metric):
        if search_metric == "coordinates":
            return correction * (0.3 / correction.norm().clamp_min(0.3))
        # Reference-mass displacement, independent of canceling coefficients.
        mass_scale = (
            self.reference_area.sum()
            * self.thickness
            * self.options.density_kg_m3
            * self.spans.square().mean()
        )
        displacement = ((correction @ self.mass @ correction).clamp_min(0) / mass_scale).sqrt()
        opening = torch.where(self.opening_coordinates, correction.abs(), 0).max()
        return correction / torch.maximum(displacement / 0.1, opening / 0.3).clamp_min(1)

    def _equilibrium_iteration(
        self,
        q,
        linear_ok,
        context,
        potential,
        gradient,
        eye,
        *,
        energy_magnitude,
        prepared_derivatives=None,
        search_metric="coordinates",
        return_search_diagnostics=False,
        line_search_fractions=None,
        search_directions="newton",
    ):
        if prepared_derivatives is None:
            force = gradient(q)
        else:
            force, tangent, minimum_eigenvalue = prepared_derivatives
        constrained_force = self._constraint_residual(q, force, q.new_ones(self.dofs))
        done = constrained_force.norm() <= self.options.absolute_tolerance_nm
        if prepared_derivatives is None:
            tangent = torch.func.hessian(potential)(q)
            minimum_eigenvalue = self._equilibrium_search_minimum_eigenvalue(q, force, tangent)
        # The search shift does not change the physical force acceptance check.
        shift = (-minimum_eigenvalue).clamp_min(0) + 1e-9
        search_tangent = tangent + eye * shift
        active = (
            self.opening_coordinates & (q - force < 0)
            if self.options.unilateral
            else torch.zeros_like(q, dtype=torch.bool)
        )
        search_tangent = torch.where(active[:, None], eye, search_tangent)
        rhs = torch.where(active, q, force)
        correction, info = torch.linalg.solve_ex(search_tangent, rhs, check_errors=False)
        correction = torch.where(active, q, correction)
        linear_ok = linear_ok & (info == 0)
        correction = self._equilibrium_limit_correction(correction, search_metric)
        trials = self._solver_trials(q, correction, fractions=line_search_fractions)
        if search_directions == "newton_cauchy":
            free_force = torch.where(active, 0, force)
            numerator = free_force @ free_force
            curvature = free_force @ tangent @ free_force
            factor = torch.where(
                curvature > 0, numerator / curvature.clamp_min(1e-30), torch.ones_like(numerator)
            )
            cauchy = torch.where(active, q, factor * free_force)
            cauchy = self._equilibrium_limit_correction(cauchy, search_metric)
            cauchy_trials = self._solver_trials(q, cauchy, fractions=line_search_fractions)
            # Keep every original Newton trial and just one unchanged-q trial.
            trials = torch.cat((trials, cauchy_trials[:-1]))
        energies = torch.vmap(potential)(trials)
        valid = torch.vmap(lambda trial: self._domain(self._vertices(trial, context), context)[0])(
            trials
        )
        valid = valid & torch.vmap(self._opening_admissible)(trials)
        energies = energies.masked_fill(~valid, torch.inf)
        # Energy-tie/KKT rule over all trials: trials within the evaluation noise of the lowest
        # energy are tied and the force merit below decides. The noise belongs to the SUM of the
        # elastic and the load work, not to their small difference (see ENERGY_TIE_BAND).
        energy_resolution = (
            ENERGY_TIE_BAND * torch.finfo(self.dtype).eps * energy_magnitude(q).clamp_min(1e-12)
        )
        tied = energies <= energies.min() + energy_resolution
        trial_forces = torch.vmap(gradient)(trials)
        merits = torch.vmap(
            lambda value, force: (
                self._constraint_residual(value, force, torch.ones_like(value)).square().sum()
            )
        )(trials, trial_forces)
        merits = merits.masked_fill(~tied, torch.inf)
        candidate = torch.index_select(trials, 0, merits.argmin().reshape(1))[0]
        next_q = torch.where(done, q, candidate).detach()
        if return_search_diagnostics:
            return (
                next_q,
                linear_ok,
                {
                    "converged_before_search": done,
                    "correction": correction,
                    "trials": trials,
                    "energies": energies,
                    "valid": valid,
                    "trial_forces": trial_forces,
                    "energy_resolution": energy_resolution,
                    "tied": tied,
                },
            )
        return next_q, linear_ok

    def _equilibrium_search_minimum_eigenvalue(self, q, force, tangent):
        """Reference spectral shift; subclasses may use another search.

        This changes search preparation only, never physical forces or acceptance.
        CUDA graph preparation invokes it outside capture, like the retained
        eigensolver. Keep this base implementation identical to the reference.
        """
        return torch.linalg.eigvalsh((tangent + tangent.T) / 2).min()

    def initialize_equilibrium(
        self,
        source_position,
        delta_pressure_pa,
        *,
        continuation_steps=16,
        iterations_per_stage=16,
        execution_backend="reference",
        record_continuation=False,
        search_metric="coordinates",
        line_search="reference",
        search_directions="newton",
        stop_when_converged=False,
    ):
        """GPU-resident preparation of a NEW pressure-equilibrated history.

        This does not advance an existing valve or overwrite its history. Solver
        iterates are not physical timepoints. The first zero-pressure stage
        relaxes prescribed support strain; subsequent stages continue the load.
        Every static force comes from the same potential as dynamic advance.
        Return diagnostics must be accepted explicitly, exactly as for advance.
        Optional early exit completes the first already-converged search
        iteration before stopping. Subsequent reference iterations hold q fixed;
        no tolerance, physical step or accepted history is changed.
        """
        if (
            not isinstance(continuation_steps, int)
            or not 1 <= continuation_steps <= 64
            or not isinstance(iterations_per_stage, int)
            or not 1 <= iterations_per_stage <= 64
        ):
            raise ValueError("Equilibrium preparation requires bounded positive iteration counts")
        if execution_backend not in ("reference", "cuda_graph") or (
            execution_backend == "cuda_graph" and self.device.type != "cuda"
        ):
            raise ValueError("Preparation requires reference execution or explicit CUDA graph")
        if not isinstance(stop_when_converged, bool):
            raise ValueError("Static early exit requires an explicit boolean")
        if search_metric not in ("coordinates", "material"):
            raise ValueError("Unknown explicit preparation search metric")
        if line_search not in ("reference", "extended"):
            raise ValueError("Unknown explicit preparation backtracking grid")
        if search_directions not in ("newton", "newton_cauchy"):
            raise ValueError("Unknown explicit preparation search directions")
        rest = self.initial_state()
        self._validate_inputs(rest, source_position)
        pressure = torch.as_tensor(delta_pressure_pa, device=self.device, dtype=self.dtype)
        if pressure.shape != ():
            raise ValueError("A scalar transvalvular pressure in Pa is required")
        context = self._context(source_position)
        q = rest.q
        all_stages = torch.ones((), device=self.device, dtype=torch.bool)
        linear_ok = all_stages.clone()
        eye = torch.eye(self.dofs, dtype=self.dtype, device=self.device)
        initial_potential = self._elastic(q, context)
        stage_residuals = []
        stage_coordinates = []
        stage_iteration_counts = []
        preparation_fractions = (
            None
            if line_search == "reference"
            else q.new_tensor(
                [
                    1.0,
                    0.5,
                    0.25,
                    0.125,
                    0.0625,
                    0.015625,
                    1 / 256,
                    1 / 1024,
                    1 / 4096,
                    1 / 16384,
                    1 / 65536,
                    0.0,
                ]
            )
        )
        graph = None
        if execution_backend == "cuda_graph":
            load_buffer = pressure.new_zeros(())
            q_buffer, linear_buffer = q.clone(), linear_ok.clone()
            converged_buffer = (
                pressure.new_zeros((), dtype=torch.bool) if stop_when_converged else None
            )

            def graph_potential(value):
                return self._elastic(value, context) - load_buffer * self._pressure_displacement(
                    value, context
                )

            def graph_magnitude(value):
                return (
                    self._elastic(value, context).abs()
                    + (load_buffer * self._pressure_displacement(value, context)).abs()
                )

            graph_gradient = torch.func.grad(graph_potential)
            with torch.cuda.device(self.device):
                stream = torch.cuda.Stream(device=self.device)
                stream.wait_stream(torch.cuda.current_stream(self.device))
                with torch.cuda.stream(stream):
                    for _ in range(2):
                        graph_gradient(q_buffer)
                        torch.func.hessian(graph_potential)(q_buffer)
                torch.cuda.current_stream(self.device).wait_stream(stream)
                torch.cuda.synchronize(self.device)
                derivative_graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(derivative_graph, stream=stream):
                    force_buffer = graph_gradient(q_buffer)
                    tangent_buffer = torch.func.hessian(graph_potential)(q_buffer)
                torch.cuda.current_stream(self.device).wait_stream(stream)
                derivative_graph.replay()
                minimum_eigenvalue_buffer = pressure.new_zeros(())

                def update_search_shift():
                    # This exact reference eigensolver is not capture-safe on
                    # the retained CUDA stack. Keep it on CUDA outside capture.
                    minimum_eigenvalue_buffer.copy_(
                        self._equilibrium_search_minimum_eigenvalue(
                            q_buffer, force_buffer, tangent_buffer
                        )
                    )

                def graph_iteration():
                    result = self._equilibrium_iteration(
                        q_buffer,
                        linear_buffer,
                        context,
                        graph_potential,
                        graph_gradient,
                        eye,
                        energy_magnitude=graph_magnitude,
                        prepared_derivatives=(
                            force_buffer,
                            tangent_buffer,
                            minimum_eigenvalue_buffer,
                        ),
                        search_metric=search_metric,
                        line_search_fractions=preparation_fractions,
                        search_directions=search_directions,
                        return_search_diagnostics=stop_when_converged,
                    )
                    next_q, next_linear = result[:2]
                    q_buffer.copy_(next_q)
                    linear_buffer.copy_(next_linear)
                    if stop_when_converged:
                        converged_buffer.copy_(result[2]["converged_before_search"])

                stream.wait_stream(torch.cuda.current_stream(self.device))
                with torch.cuda.stream(stream):
                    for _ in range(2):
                        derivative_graph.replay()
                        update_search_shift()
                        graph_iteration()
                    derivative_graph.replay()
                    update_search_shift()
                torch.cuda.current_stream(self.device).wait_stream(stream)
                torch.cuda.synchronize(self.device)
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph, stream=stream):
                    graph_iteration()
                torch.cuda.current_stream(self.device).wait_stream(stream)
                torch.cuda.synchronize(self.device)
                # Warmup/capture iterates are never insertion or physical history.
                q_buffer.copy_(rest.q)
                linear_buffer.fill_(True)
        for stage in range(continuation_steps + 1):
            load = pressure * (stage / continuation_steps)

            def potential(value, load=load):
                return self._elastic(value, context) - load * self._pressure_displacement(
                    value, context
                )

            def magnitude(value, load=load):
                return (
                    self._elastic(value, context).abs()
                    + (load * self._pressure_displacement(value, context)).abs()
                )

            gradient = torch.func.grad(potential)
            if graph is not None:
                load_buffer.copy_(load)
            for _iteration in range(iterations_per_stage):
                if graph is None:
                    result = self._equilibrium_iteration(
                        q,
                        linear_ok,
                        context,
                        potential,
                        gradient,
                        eye,
                        energy_magnitude=magnitude,
                        search_metric=search_metric,
                        line_search_fractions=preparation_fractions,
                        search_directions=search_directions,
                        return_search_diagnostics=stop_when_converged,
                    )
                    q, linear_ok = result[:2]
                    if stop_when_converged and bool(
                        result[2]["converged_before_search"] & linear_ok
                    ):
                        break
                else:
                    derivative_graph.replay()
                    update_search_shift()
                    graph.replay()
                    # Only the stop decision synchronizes; the complete
                    # nonlinear/search calculation stays on CUDA. The buffer
                    # is freshly overwritten on every graph replay.
                    if stop_when_converged and bool(converged_buffer & linear_buffer):
                        break
            stage_iteration_counts.append(_iteration + 1)
            if graph is not None:
                q, linear_ok = q_buffer, linear_buffer
            stage_residual = self._constraint_residual(q, gradient(q), q.new_ones(self.dofs)).norm()
            all_stages = all_stages & (stage_residual <= self.options.absolute_tolerance_nm)
            if record_continuation:
                stage_residuals.append(stage_residual.detach())
                stage_coordinates.append(q.detach().clone())
        state = PassiveValveState(q.detach().clone(), torch.zeros_like(q))
        vertices = self._vertices(q, context)
        self_admissible, jacobian, boundary = self._domain(vertices, context)
        route_report = self._chord_collision_diagnostics(vertices)
        route_ok = route_report["chord_crossing_count"] == 0
        gaps = self._coaptation_gaps(vertices, context)
        penetration = (-gaps).clamp_min(0)
        maximum_penetration = penetration.max() if len(gaps) else q.new_zeros(())
        contact_ok = maximum_penetration <= (
            self.options.maximum_contact_penetration_fraction * self.thickness
        )
        raw_force = gradient(q)
        force = self._constraint_residual(q, raw_force, q.new_ones(self.dofs))
        pressure_force = torch.func.grad(
            lambda value: pressure * self._pressure_displacement(value, context)
        )(q)
        force_scale = pressure_force.norm().clamp_min(self.options.absolute_tolerance_nm)
        tri = vertices[self.triangles]
        area = torch.linalg.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]).norm(dim=1) / 2
        elastic = self._elastic(q, context)
        finite = (
            torch.isfinite(q).all()
            & torch.isfinite(pressure)
            & torch.isfinite(vertices).all()
            & torch.isfinite(elastic)
            & linear_ok
        )
        admissible = self_admissible & route_ok & contact_ok
        if self.wall_contact is not None:
            wall_ok = (
                self.wall_contact.barrier_domain(vertices, context[5])
                if self.wall_contact.is_barrier
                else (self.wall_contact.clearance(vertices, context[5]) >= 0).all()
            )
            admissible = admissible & wall_ok
        report = {
            "residual": (force.norm() / force_scale).detach(),
            "absolute_force_residual_nm": force.norm().detach(),
            "converged": (
                all_stages
                & (force.norm() <= self.options.absolute_tolerance_nm)
                & finite
                & admissible
            ).detach(),
            "all_continuation_stages_converged": all_stages.detach(),
            "linear_solve_ok": linear_ok.detach(),
            "finite": finite.detach(),
            "admissible": admissible.detach(),
            "self_injective": self_admissible.detach(),
            "chord_route_admissible": route_ok.detach(),
            "coaptation_penetration_acceptable": contact_ok.detach(),
            "minimum_signed_projected_jacobian": jacobian.detach(),
            "projected_boundary_intersections": boundary.detach(),
            "minimum_triangle_area_m2": area.min().detach(),
            "maximum_coaptation_penetration_m": maximum_penetration.detach(),
            "maximum_coaptation_penetration_mm": maximum_penetration.detach() * 1000,
            "maximum_coaptation_force_n": (self.contact_stiffness * penetration).max().detach()
            if len(gaps)
            else q.new_zeros(()),
            "elastic_energy_j": elastic.detach(),
            "relaxation_potential_drop_j": (initial_potential - potential(q)).detach(),
            "closure_reaction_nm": torch.where(
                self.opening_coordinates & (q <= 1e-12), raw_force.clamp_min(0), 0
            ).detach()
            if self.options.unilateral
            else torch.zeros_like(q),
            "pressure_pa": pressure.detach(),
            "continuation_steps": q.new_ones((), dtype=torch.long) * continuation_steps,
            "iterations_per_stage": q.new_ones((), dtype=torch.long) * iterations_per_stage,
        }
        report.update({name: value.detach() for name, value in route_report.items()})
        if record_continuation:
            report["continuation_force_residuals_nm"] = torch.stack(stage_residuals)
            report["continuation_q"] = torch.stack(stage_coordinates)
        if stop_when_converged:
            report["static_early_exit"] = q.new_ones((), dtype=torch.bool)
            report["continuation_iteration_counts"] = torch.tensor(
                stage_iteration_counts, device=self.device, dtype=torch.long
            )
        if self.wall_contact is not None:
            report["wall_contact_admissible"] = wall_ok.detach()
            report["wall_contact_minimum_clearance_m"] = (
                self.wall_contact.clearance(vertices, context[5]).min().detach()
            )
            report["wall_contact_energy_j"] = self.wall_contact.energy(
                vertices, context[5]
            ).detach()
        return state, report

    def advance(self, old, dt_s, source_position, delta_pressure_pa, *, _prepared_context=None):
        context, pressure, carry = self._advance_begin(
            old, dt_s, source_position, delta_pressure_pa, _prepared_context=_prepared_context
        )
        count = math.ceil(dt_s / self.options.max_internal_dt_s)
        h = dt_s / count
        for _ in range(count):
            carry = self._advance_internal_step(carry, context, pressure, h)
        return self._advance_end(carry, context, pressure, count)

    # The phases of ``advance`` (begin, ``count`` internal steps of ``h``, end) are
    # separate methods so a CUDA graph can be captured for ONE internal step and
    # replayed ``count`` times (finer-step retries); ``advance`` composes them.
    _CARRY = (
        "q",
        "velocity",
        "pressure_work",
        "damping_loss",
        "kinetic_numerical_loss",
        "closure_loss",
        "reaction",
        "residual_max",
        "converged",
        "linear_solve_ok",
        "domain_ok",
        "initial_energy",
    )

    def _advance_begin(
        self, old, dt_s, source_position, delta_pressure_pa, *, _prepared_context=None
    ):
        self._validate_inputs(old, source_position)
        if not math.isfinite(dt_s) or not 0 < dt_s <= 0.001:
            raise ValueError("Passive valve timestep must be finite, positive and <=1 ms")
        pressure = torch.as_tensor(delta_pressure_pa, dtype=self.dtype, device=self.device)
        if pressure.shape != ():
            raise ValueError("A scalar transvalvular pressure in Pa is required")
        context = self._context(source_position) if _prepared_context is None else _prepared_context
        q, velocity = old.q.detach().clone(), old.velocity.detach().clone()
        converged = torch.ones((), device=self.device, dtype=torch.bool)
        carry = {
            "q": q,
            "velocity": velocity,
            "pressure_work": q.new_zeros(()),
            "damping_loss": q.new_zeros(()),
            "kinetic_numerical_loss": q.new_zeros(()),
            "closure_loss": q.new_zeros(()),
            "reaction": torch.zeros_like(q),
            "residual_max": q.new_zeros(()),
            "converged": converged,
            "linear_solve_ok": converged.clone(),
            "domain_ok": self._domain(self._vertices(q, context), context)[0]
            & self._opening_admissible(q),
            "initial_energy": self._elastic(q, context) + self.kinetic_energy(old),
        }
        return context, pressure, carry

    def _advance_internal_step(self, carry, context, pressure, h):
        work = self._internal_step_begin(carry, context, pressure, h)
        for _iteration in range(self.options.newton_iterations):
            work = self._newton_iteration(work, context, pressure, h)
        return self._internal_step_end(work, context, pressure, h)

    def _step_functions(self, work, context, pressure, h):
        """Potential, gradient and residuals of one internal step from ``work``."""
        constrained = self.options.unilateral
        inertia_factor = 1 if constrained else 2
        constraint_scale = self.mass.diag() / h**2
        previous_q, previous_velocity = work["previous_q"], work["previous_velocity"]
        old_potential = work.get("old_potential")

        def potential(value):
            return self._elastic(value, context) - pressure * self._pressure_displacement(
                value, context
            )

        gradient = torch.func.grad(potential)

        def discrete_gradient(value, previous_q=previous_q, old_potential=old_potential):
            increment = value - previous_q
            midpoint_gradient = gradient((value + previous_q) / 2)
            correction = potential(value) - old_potential - (midpoint_gradient * increment).sum()
            return midpoint_gradient + correction * increment / increment.square().sum().clamp_min(
                1e-24
            )

        def physical_residual(
            value,
            previous_q=previous_q,
            previous_velocity=previous_velocity,
            discrete_gradient=discrete_gradient,
        ):
            increment = value - previous_q
            return (
                inertia_factor * self.mass @ (increment - h * previous_velocity) / h**2
                + self.damping @ increment / h
                + discrete_gradient(value)
            )

        def residual(value):
            return self._constraint_residual(value, physical_residual(value), constraint_scale)

        return potential, gradient, physical_residual, residual, constraint_scale

    def _internal_step_begin(self, carry, context, pressure, h):
        """Predictor of one internal step; ``work`` carries the step's fixed inputs."""
        work = dict(carry)
        work["previous_q"], work["previous_velocity"] = carry["q"], carry["velocity"]
        potential, gradient, _, _, _ = self._step_functions(work, context, pressure, h)
        constrained = self.options.unilateral
        previous_q, previous_velocity = work["previous_q"], work["previous_velocity"]
        # One forward/backward pass yields the old potential and its gradient.
        previous_gradient, work["old_potential"] = torch.func.grad_and_value(potential)(previous_q)
        work["scale"] = (
            (self.mass @ previous_velocity / h).norm() + previous_gradient.norm()
        ).clamp_min(self.options.absolute_tolerance_nm)
        if self.gradient_backend == "reuse" and constrained:
            # The constrained predictor is the old history; its unused
            # increment need not evaluate the same gradient a second time.
            predictor = previous_q
        else:
            predictor_gradient = (
                previous_gradient if self.gradient_backend == "reuse" else gradient(previous_q)
            )
            increment = h * previous_velocity - 0.5 * h**2 * (
                self.inverse_mass @ predictor_gradient
            )
            increment = increment * (0.1 / increment.norm().clamp_min(0.1))
            predictor = previous_q if constrained else previous_q + increment
        predictor_ok = self._domain(self._vertices(predictor, context), context)[0]
        work["q"] = torch.where(predictor_ok, predictor, previous_q)
        return work

    def _newton_iteration(self, work, context, pressure, h):
        """One damped Newton iteration with the fixed device line search."""
        _, _, physical_residual, residual, constraint_scale = self._step_functions(
            work, context, pressure, h
        )
        q = work["q"]

        # The Jacobian's own forward pass supplies the residual and the physical
        # residual of the active set (same operations, evaluated once).
        def residual_with_aux(value):
            physical = physical_residual(value)
            constrained_value = self._constraint_residual(value, physical, constraint_scale)
            return constrained_value, (constrained_value, physical)

        tangent, (value, physical) = torch.func.jacrev(residual_with_aux, has_aux=True)(q)
        correction, info = torch.linalg.solve_ex(tangent, value, check_errors=False)
        linear_solve_ok = work["linear_solve_ok"] & (info == 0)
        if self.options.unilateral:
            active = self.opening_coordinates & (q * constraint_scale - physical < 0)
            correction = torch.where(active, q, correction)
        correction = correction * (0.3 / correction.norm().clamp_min(0.3))
        # Fixed device line search includes no-op; no rejected state is
        # accepted on the host or hidden behind a scalar convergence read.
        trials = self._solver_trials(q, correction)
        norms = torch.vmap(residual)(trials).square().sum(1)
        trial_ok = torch.vmap(
            lambda trial: self._domain(self._vertices(trial, context), context)[0]
        )(trials)
        trial_ok = trial_ok & torch.vmap(self._opening_admissible)(trials)
        norms = norms.masked_fill(~trial_ok, torch.inf)
        q = torch.index_select(trials, 0, norms.argmin().reshape(1))[0].detach()
        return {**work, "q": q, "linear_solve_ok": linear_solve_ok}

    def _internal_step_end(self, work, context, pressure, h):
        """Acceptance diagnostics and work accounting of one internal step."""
        _, _, physical_residual, _, constraint_scale = self._step_functions(
            work, context, pressure, h
        )
        constrained = self.options.unilateral
        q, previous_q = work["q"], work["previous_q"]
        previous_velocity = work["previous_velocity"]
        pressure_work, damping_loss = work["pressure_work"], work["damping_loss"]
        kinetic_numerical_loss = work["kinetic_numerical_loss"]
        closure_loss, reaction = work["closure_loss"], work["reaction"]
        residual_max, converged = work["residual_max"], work["converged"]
        linear_solve_ok, domain_ok = work["linear_solve_ok"], work["domain_ok"]
        scale = work["scale"]
        # The physical residual serves the convergence check and the closure reaction.
        physical = physical_residual(q)
        final_residual = self._constraint_residual(q, physical, constraint_scale).norm()
        threshold = self.options.absolute_tolerance_nm + self.options.relative_tolerance * scale
        converged = converged & (final_residual <= threshold)
        domain_ok = (
            domain_ok
            & self._domain(self._vertices(q, context), context)[0]
            & self._opening_admissible(q)
        )
        residual_max = torch.maximum(residual_max, final_residual / scale)
        if constrained:
            velocity = ((q - previous_q) / h).detach()
            reaction = torch.where(
                self.opening_coordinates & (q <= 1e-12), physical.clamp_min(0), 0
            )
            closure_loss = closure_loss - reaction @ (q - previous_q)
            change = velocity - previous_velocity
            kinetic_numerical_loss = kinetic_numerical_loss + 0.5 * (change @ self.mass @ change)
            midpoint_velocity = velocity
        else:
            velocity = (2 * (q - previous_q) / h - previous_velocity).detach()
            midpoint_velocity = (velocity + previous_velocity) / 2
        damping_loss = damping_loss + h * (midpoint_velocity @ self.damping @ midpoint_velocity)
        pressure_work = pressure_work + pressure * (
            self._pressure_displacement(q, context)
            - self._pressure_displacement(previous_q, context)
        )
        return {
            "q": q,
            "velocity": velocity,
            "pressure_work": pressure_work,
            "damping_loss": damping_loss,
            "kinetic_numerical_loss": kinetic_numerical_loss,
            "closure_loss": closure_loss,
            "reaction": reaction,
            "residual_max": residual_max,
            "converged": converged,
            "linear_solve_ok": linear_solve_ok,
            "domain_ok": domain_ok,
            "initial_energy": work["initial_energy"],
        }

    def _advance_end(self, carry, context, pressure, count):
        q, velocity = carry["q"], carry["velocity"]
        pressure_work, damping_loss = carry["pressure_work"], carry["damping_loss"]
        kinetic_numerical_loss = carry["kinetic_numerical_loss"]
        closure_loss, reaction = carry["closure_loss"], carry["reaction"]
        residual_max, converged = carry["residual_max"], carry["converged"]
        linear_solve_ok, domain_ok = carry["linear_solve_ok"], carry["domain_ok"]
        initial_energy = carry["initial_energy"]
        state = PassiveValveState(q.detach(), velocity.detach())
        vertices = self._vertices(q, context)
        admissible, minimum_jacobian, boundary_intersections = self._domain(vertices, context)
        self_admissible = admissible
        if self.wall_contact is not None:
            wall_ok = (
                self.wall_contact.barrier_domain(vertices, context[5])
                if self.wall_contact.is_barrier
                else (self.wall_contact.clearance(vertices, context[5]) >= 0).all()
            )
            admissible = admissible & wall_ok
        chord_report = self._chord_collision_diagnostics(vertices)
        chord_route_acceptable = chord_report["chord_crossing_count"] == 0
        tri = vertices[self.triangles]
        area = torch.linalg.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]).norm(dim=1) / 2
        final_energy = self._elastic(q, context) + self.kinetic_energy(state)
        chord_lengths = (vertices[self.chords[:, 1]] - vertices[self.chords[:, 0]]).norm(dim=1)
        pair_distances = (
            vertices[self.proximity_pairs[:, 0]] - vertices[self.proximity_pairs[:, 1]]
        ).norm(dim=1)
        contact_gaps = self._coaptation_gaps(vertices, context)
        contact_penetration = (-contact_gaps).clamp_min(0)
        maximum_contact_penetration = (
            contact_penetration.max() if len(contact_gaps) else q.new_zeros(())
        )
        contact_acceptable = maximum_contact_penetration <= (
            self.options.maximum_contact_penetration_fraction * self.thickness
        )
        finite = torch.isfinite(q).all() & torch.isfinite(velocity).all() & torch.isfinite(pressure)
        finite = (
            finite & torch.isfinite(vertices).all() & torch.isfinite(final_energy) & linear_solve_ok
        )
        diagnostics = {
            "residual": residual_max.detach(),
            "converged": (
                converged
                & linear_solve_ok
                & domain_ok
                & admissible
                & contact_acceptable
                & chord_route_acceptable
            ).detach(),
            "linear_solve_ok": linear_solve_ok.detach(),
            "admissible": (
                domain_ok & admissible & contact_acceptable & chord_route_acceptable
            ).detach(),
            "chord_route_admissible": chord_route_acceptable.detach(),
            "self_injective": (domain_ok & self_admissible).detach(),
            "coaptation_penetration_acceptable": contact_acceptable.detach(),
            "minimum_signed_projected_jacobian": minimum_jacobian.detach(),
            "projected_boundary_intersections": boundary_intersections.detach(),
            "finite": finite.detach(),
            "minimum_triangle_area_m2": area.min().detach(),
            "pressure_work_j": pressure_work.detach(),
            "damping_loss_j": damping_loss.detach(),
            "kinetic_numerical_loss_j": kinetic_numerical_loss.detach(),
            "closure_impact_loss_j": closure_loss.detach(),
            "closure_reaction_nm": reaction.detach(),
            "initial_energy_j": initial_energy.detach(),
            "final_energy_j": final_energy.detach(),
            "energy_balance_error_j": (
                final_energy
                - initial_energy
                - pressure_work
                + damping_loss
                + kinetic_numerical_loss
                + closure_loss
            ).detach(),
            "minimum_proximity_distance_m": pair_distances.min().detach()
            if len(pair_distances)
            else torch.full((), torch.inf, device=self.device, dtype=self.dtype),
            "minimum_coaptation_gap_m": contact_gaps.min().detach()
            if len(contact_gaps)
            else torch.full((), torch.inf, device=self.device, dtype=self.dtype),
            "maximum_coaptation_penetration_mm": contact_penetration.max().detach() * 1000
            if len(contact_gaps)
            else q.new_zeros(()),
            "maximum_coaptation_penetration_m": maximum_contact_penetration.detach(),
            "maximum_coaptation_force_n": (self.contact_stiffness * contact_penetration)
            .max()
            .detach()
            if len(contact_gaps)
            else q.new_zeros(()),
            "maximum_chord_extension_m": (chord_lengths - self.chord_rest)
            .clamp_min(0)
            .max()
            .detach()
            if len(chord_lengths)
            else q.new_zeros(()),
            "maximum_chord_tension_n": (
                self.chord_stiffness * (chord_lengths - self.chord_rest).clamp_min(0)
            )
            .max()
            .detach()
            if len(chord_lengths)
            else q.new_zeros(()),
            "internal_steps": q.new_ones((), dtype=torch.long) * count,
        }
        diagnostics.update({name: value.detach() for name, value in chord_report.items()})
        if self.wall_contact is not None:
            diagnostics["wall_contact_admissible"] = wall_ok.detach()
            diagnostics["wall_contact_minimum_clearance_m"] = (
                self.wall_contact.clearance(vertices, context[5]).min().detach()
            )
            diagnostics["wall_contact_energy_j"] = self.wall_contact.energy(
                vertices, context[5]
            ).detach()
        return state, diagnostics


def prepare_reference_compatible_chords(geometry, support_samples, *, options=None, rationale):
    """Return a NEW generated geometry with fixed closure-compatible cable lengths.

    ``support_samples`` yields ``(float64_positions_m, provenance_dict)``. Only
    source support positions enter this preparation: no pressure, valve history,
    target opening or q trajectory is used. Every q0 geometry must pass the same
    self/chord checks. Source samples and their position hashes are recorded.
    This is an unmeasured healthy-competence design assumption for synthetic
    chordae, not recovery of patient anatomy or stress-free tissue properties.
    The lengths remain constant throughout subsequent passive dynamics.
    """
    if geometry.provenance.get("geometry_origin") != "generated" or not len(geometry.chord_edges):
        raise ValueError("Reference compatibility requires generated chordal geometry")
    if "chord_reference_length_design" in geometry.provenance:
        raise ValueError("Prepare a new chord reference from an unmodified generated geometry")
    if not isinstance(rationale, str) or not rationale.strip():
        raise ValueError("An explicit generated-design rationale is required")
    model = PassiveValveModel(geometry, device="cpu", options=options)
    baseline = model.chord_rest.clone()
    reference_lengths = baseline / (1 + model.options.chord_slack_fraction)
    envelope = reference_lengths.clone()
    records = []
    rest = model.initial_state()
    for positions, provenance in support_samples:
        array = np.asarray(positions)
        if (
            array.dtype != np.float64
            or array.shape != tuple(model.reference_source.shape)
            or not np.isfinite(array).all()
        ):
            raise ValueError("Support design samples must preserve finite float64 source identity")
        if not isinstance(provenance, dict):
            raise ValueError("Each support sample requires explicit provenance")
        source = torch.tensor(array, dtype=torch.float64)
        context = model._context(source)
        vertices = model._vertices(rest.q, context)
        valid, _, _ = model._domain(vertices, context)
        route = model._chord_collision_diagnostics(vertices)
        if not bool(valid) or int(route["chord_crossing_count"]) != 0:
            raise ValueError("Closed support-envelope sample violates shell/chord geometry gates")
        lengths = (vertices[model.chords[:, 1]] - vertices[model.chords[:, 0]]).norm(dim=1)
        envelope = torch.maximum(envelope, lengths)
        canonical = np.ascontiguousarray(array)
        records.append(
            {
                "source_position_sha256": hashlib.sha256(
                    str(canonical.shape).encode() + canonical.tobytes()
                ).hexdigest(),
                "provenance": dict(provenance),
            }
        )
        if len(records) > 256:
            raise ValueError("Support-envelope preparation is bounded to256 declared samples")
    if not records:
        raise ValueError("At least one declared support sample is required")
    designed = torch.maximum(baseline, envelope * (1 + model.options.chord_slack_fraction))
    provenance = dict(geometry.provenance)
    provenance.update(
        chord_reference_lengths_m=designed.tolist(),
        chord_reference_length_design={
            "identity": "closed-support-envelope-v1",
            "original_geometry_fingerprint": geometry.fingerprint(),
            "reference_chord_lengths_m": reference_lengths.tolist(),
            "original_rest_lengths_m": baseline.tolist(),
            "maximum_closed_support_lengths_m": envelope.tolist(),
            "rest_length_change_percent": ((designed / baseline - 1) * 100).tolist(),
            "slack_fraction": model.options.chord_slack_fraction,
            "support_samples": records,
            "rationale": rationale,
            "assumption": "Generated healthy-competence geometry only; no measured chord rest "
            "lengths. Fixed in time; no pressure or valve-state targets used.",
            "retained": "Leaflet geometry, support bindings, cable E and area, passive "
            "dynamics and acceptance gates.",
            "required_validation": "Independent held-out supports and pressure-driven "
            "recruitment; numerical closure does not establish normal valve function.",
        },
    )
    return replace(geometry, provenance=provenance)
