"""World registration of the tricuspid and pulmonary shells.

The right shells run in their own local frames (fixed hinge, static contact root), like the
AV/MV shells. Their world placement, which the beat record, the flow replay and imaging read,
is bound to the moving mesh:

Everything is linear in the mesh node positions; nothing feeds back on the shell mechanics.
"""

import json
from dataclasses import dataclass

import numpy as np
from scipy.spatial import cKDTree

from cardioforger.valves.right_valve_templates import annulus_cells, embed_in_cells

FADE_M = 6e-3
FADE_NEIGHBOURS = 4
# Tricuspid: only the hinge row is ring-bound (the commissure posts are carried by the fade, not by
# extrapolated barycentrics), with a wider, smoother fade. The 4-point 6 mm fade of every fixed
# vertex sheared near-post triangles to aspect 14 (world) in the 800-step run while the local shell
# stayed below 2.9; hinge-only, 8 points over 8 mm: 4.3.
TRICUSPID_FADE_M = 8e-3
TRICUSPID_FADE_NEIGHBOURS = 8
HINGE_TOLERANCE_M = 5e-5


def _smoothstep(q):
    q = np.clip(q, 0.0, 1.0)
    return q * q * (3 - 2 * q)


@dataclass(frozen=True)
class AffineFade:
    """``world(p) = [p, 1] @ M(x) + C @ (fixed(x) - [p_f, 1] @ M(x))`` (world metres)."""

    affine_node_ids: np.ndarray  # (K,)
    affine_pinv: np.ndarray  # (4, K): M = pinv @ x[ids]
    fixed_reference_m: np.ndarray  # (F, 3) world reference of the fixed points
    fixed_cell_nodes: np.ndarray  # (F, 4)
    fixed_weights: np.ndarray  # (F, 4)
    fade_ids: np.ndarray  # (P, FADE_NEIGHBOURS) fixed point ids per carried point
    fade_weights: np.ndarray  # (P, FADE_NEIGHBOURS)

    def affine(self, positions):
        return self.affine_pinv @ np.asarray(positions, float)[self.affine_node_ids]

    def fixed(self, positions):
        positions = np.asarray(positions, float)
        return np.einsum("fk,fkc->fc", self.fixed_weights, positions[self.fixed_cell_nodes])

    def deviation(self, positions, matrix=None):
        matrix = self.affine(positions) if matrix is None else matrix
        reference = np.column_stack((self.fixed_reference_m, np.ones(len(self.fixed_reference_m))))
        return self.fixed(positions) - reference @ matrix

    def carry(self, points_reference, positions):
        """World points of reference-state points (rows of the fade table, in order)."""
        matrix = self.affine(positions)
        points = np.column_stack((points_reference, np.ones(len(points_reference))))
        delta = self.deviation(positions, matrix)
        return points @ matrix + np.einsum("pk,pkc->pc", self.fade_weights, delta[self.fade_ids])

    def arrays(self, prefix):
        return {f"{prefix}{k}": np.asarray(v) for k, v in self.__dict__.items()}

    @classmethod
    def from_arrays(cls, arrays, prefix):
        return cls(**{name: np.asarray(arrays[prefix + name]) for name in cls.__annotations__})


def _affine_pinv(reference, node_ids):
    phi = np.column_stack((reference[node_ids], np.ones(len(node_ids))))
    singular = np.linalg.svd(phi, compute_uv=False)
    if singular[-1] / singular[0] < 1e-6:
        raise ValueError("Degenerate regional affine landmarks")
    return np.linalg.pinv(phi)


def build_affine_fade(
    case,
    name,
    fixed_points_m,
    carried_points_m,
    fixed_rows=None,
    *,
    neighbours=FADE_NEIGHBOURS,
    fade_m=FADE_M,
):
    """Affine-plus-fade binding of ``carried_points_m`` (world reference) to the annulus.

    ``fixed_points_m`` are embedded in annulus tetrahedra; ``fixed_rows`` (optional) gives,
    for carried points that ARE fixed points, their fixed index (they get weight 1 on it).
    """
    x = np.asarray(case["initial_position"], float)
    cells = np.asarray(case["cells"])
    candidates = annulus_cells(case, name)
    node_ids = np.unique(cells[candidates])
    pinv = _affine_pinv(x, node_ids)
    fixed_points_m = np.asarray(fixed_points_m, float)
    ids, weights, _ = embed_in_cells(fixed_points_m, x, cells, candidates)
    carried = np.asarray(carried_points_m, float)
    k = min(neighbours, len(fixed_points_m))
    distance, near = cKDTree(fixed_points_m).query(carried, k=k)
    distance, near = distance.reshape(len(carried), k), near.reshape(len(carried), k)
    inverse = 1.0 / np.maximum(distance, 1e-9) ** 2
    weights_fade = inverse / inverse.sum(1, keepdims=True)
    weights_fade *= 1 - _smoothstep(distance[:, :1] / fade_m)
    if fixed_rows is not None:
        for row, fixed in fixed_rows.items():
            near[row] = fixed
            weights_fade[row] = 0.0
            weights_fade[row, 0] = 1.0
    binding = AffineFade(
        affine_node_ids=node_ids,
        affine_pinv=pinv,
        fixed_reference_m=fixed_points_m,
        fixed_cell_nodes=ids,
        fixed_weights=weights,
        fade_ids=near.astype(np.int64),
        fade_weights=weights_fade,
    )
    error = np.abs(binding.carry(carried, x) - carried).max()
    if error > 1e-10:
        raise ValueError(f"Affine-fade binding does not reproduce the reference ({error} m)")
    return binding


class TricuspidRegistration:
    """Local tricuspid (or ring-refit mitral) pose -> world: affine of the annulus plus the
    exact hinge-row fade."""

    def __init__(self, arrays, name="tricuspid"):
        self.name = name
        self.centre = np.asarray(arrays["frame_centre_m"], float)
        self.basis = np.asarray(arrays["frame_basis"], float)
        self.fixed_vertex_ids = np.flatnonzero(arrays["fixed_mask"])
        self.reference_local = np.asarray(arrays["reference_vertices_m"], float).copy()
        self.binding = AffineFade.from_arrays(arrays, "binding_")
        self.anchors_local = np.asarray(arrays["chord_anchors_m"], float)

    def world_reference(self, local):
        return np.asarray(local, float) @ self.basis.T + self.centre

    def register(self, local, positions):
        """``(vertices (N,3), anchors (C,3))`` in world metres for one local pose."""
        local = np.asarray(local, float)
        reference = self.world_reference(local)
        vertices = self.binding.carry(reference, positions)
        matrix = self.binding.affine(positions)
        anchors = self.world_reference(self.anchors_local)
        anchors = np.column_stack((anchors, np.ones(len(anchors)))) @ matrix
        return vertices, anchors

    def summary(self):
        return {
            "registration": f"{self.name}-affine-annulus-plus-hinge-fade-v2",
            "affine_nodes": len(self.binding.affine_node_ids),
            "fixed_points": len(self.binding.fixed_reference_m),
            "fade_m": TRICUSPID_FADE_M,
            "fade_neighbours": TRICUSPID_FADE_NEIGHBOURS,
            "ring_bound": "hinge row only; commissure posts carried by the fade",
        }


class PulmonaryRegistration:
    """Local pulmonary (or ring-refit aortic) pose -> world: ring-bound contact root, cusps
    by root-cage mean-value coordinates."""

    def __init__(self, arrays, device="cpu", name="pulmonary"):
        self.name = name
        from cardioforger.valves.root_binding import _ordered_ring, _ring_fan

        self.centre = np.asarray(arrays["frame_centre_m"], float)
        self.basis = np.asarray(arrays["frame_basis"], float)
        self.root_local = np.asarray(arrays["root_vertices_m"], float)
        self.root_triangles = np.asarray(arrays["root_triangles"], np.int64)
        self.binding = AffineFade.from_arrays(arrays, "binding_")
        self.wall = (
            (np.asarray(arrays["wall_lumen_nodes"]), np.asarray(arrays["wall_barycentric"]))
            if "wall_lumen_nodes" in arrays
            else None
        )
        self.native_hinge = None
        native_fields = any(key.startswith("native_hinge_") for key in arrays)
        if native_fields:
            if name != "aortic" or str(arrays.get("native_hinge_policy", "")) != (
                "aortic-connected-native-face-hinge-v3"
            ):
                raise ValueError("Native P1 hinge registration requires the explicit aortic policy")
            metadata = json.loads(str(arrays.get("aortic_connected_lumen_provenance_json", "{}")))
            if (
                metadata.get("policy") != "aortic-connected-native-face-hinge-v3"
                or not metadata.get("case_identity")
                or metadata.get("source_pose")
                != {"kind": "case_reference", "field": "initial_position"}
                or metadata.get("runtime_scope") != "case-reference-held-component-only"
                or not np.array_equal(metadata.get("frame_centre_m"), self.centre)
                or not np.array_equal(metadata.get("frame_basis"), self.basis)
            ):
                raise ValueError(
                    "Native P1 hinge registration identity/frame/reference scope mismatch"
                )
            required = (
                "native_hinge_vertex_ids",
                "native_hinge_source_nodes",
                "native_hinge_barycentric",
            )
            if any(key not in arrays for key in required):
                raise ValueError("Native P1 hinge registration is missing declared support arrays")
            ids, nodes, bary = (np.asarray(arrays[key]) for key in required)
            source_count = metadata.get("source_node_count")
            fixed = np.asarray(arrays["fixed_mask"], bool)
            if (
                not isinstance(source_count, int)
                or source_count < 1
                or ids.ndim != 1
                or ids.dtype.kind not in "iu"
                or not np.array_equal(ids, np.flatnonzero(fixed))
                or nodes.shape != (len(ids), 3)
                or nodes.dtype.kind not in "iu"
                or nodes.min(initial=0) < 0
                or nodes.max(initial=-1) >= source_count
                or bary.shape != nodes.shape
                or not np.isfinite(bary).all()
                or bary.min(initial=0) < -1e-10
                or not np.allclose(bary.sum(1), 1, atol=1e-10, rtol=0)
            ):
                raise ValueError("Invalid native P1 hinge registration arrays")
            self.native_hinge = (ids.copy(), nodes.copy(), bary.copy(), source_count, len(fixed))
        self.device = device
        inlet = _ordered_ring(arrays["root_inlet_vertex_ids"], self.root_triangles)
        outlet = _ordered_ring(arrays["root_outlet_vertex_ids"], self.root_triangles)
        n = len(self.root_local)
        cage = np.vstack(
            (self.root_triangles, _ring_fan(inlet, n, True), _ring_fan(outlet, n + 1, True))
        )
        self.inlet, self.outlet = inlet, outlet
        reference_root = self.world_reference(self.root_local)
        self.reference_cage = self._cage(reference_root)
        volume = np.einsum(
            "ij,ij->i",
            self.reference_cage[cage[:, 0]],
            np.cross(self.reference_cage[cage[:, 1]], self.reference_cage[cage[:, 2]]),
        ).sum()
        if volume < 0:
            cage = cage[:, [1, 0, 2]]
        self.cage_triangles = cage

    def world_reference(self, local):
        return np.asarray(local, float) @ self.basis.T + self.centre

    def _cage(self, root):
        return np.vstack((root, root[self.inlet].mean(0), root[self.outlet].mean(0)))

    def root(self, positions):
        if self.wall is not None:
            nodes, barycentric = self.wall
            return np.einsum("rk,rkc->rc", barycentric, np.asarray(positions, float)[nodes])
        return self.binding.carry(self.world_reference(self.root_local), positions)

    def register(self, local, positions):
        """``(cusp vertices (N,3), contact root (R,3))`` in world metres."""
        from cardioforger.valves.root_binding import mean_value_weights

        root = self.root(positions)
        weights = mean_value_weights(
            self.world_reference(local), self.reference_cage, self.cage_triangles, self.device
        )
        registered = weights @ self._cage(root)
        if self.native_hinge is not None:
            ids, _, _, _, count = self.native_hinge
            if len(registered) != count:
                raise ValueError("Native P1 hinge registration requires its complete material mesh")
            registered[ids] = self.native_hinge_positions(positions)
        return registered, root

    def native_hinge_positions(self, positions):
        """Declared P1 world positions; this is geometry, not moving-support mechanics."""
        if self.native_hinge is None:
            raise ValueError("No explicit native P1 hinge is declared")
        _, nodes, barycentric, count, _ = self.native_hinge
        x = np.asarray(positions, dtype=float)
        if x.shape != (count, 3) or not np.isfinite(x).all():
            raise ValueError("Native P1 hinge source positions have the wrong shape or values")
        return np.einsum("vk,vkc->vc", barycentric, x[nodes])

    def native_hinge_velocities(self, velocities):
        """The same linear P1 map applied to source velocities, without a mechanics claim."""
        return self.native_hinge_positions(velocities)

    def summary(self):
        result = {
            "registration": "pulmonary-lumen-178-root-plus-mean-value-cusps-v1"
            if self.name == "pulmonary" and self.wall is not None
            else "pulmonary-ring34-root-plus-mean-value-cusps-v1"
            if self.name == "pulmonary"
            else f"{self.name}-lumen-175-root-plus-mean-value-cusps-v1"
            if self.wall is not None
            else f"{self.name}-ring-root-plus-mean-value-cusps-v1",
            "affine_nodes": len(self.binding.affine_node_ids),
            "root_vertices": len(self.root_local),
            "inlet_points_on_ring": len(self.binding.fixed_reference_m),
            "cage_triangles": len(self.cage_triangles),
            "fade_m": FADE_M,
        }
        if self.native_hinge is not None:
            result.update(
                registration="aortic-native-P1-hinge-plus-rounded-MVC-body-v3",
                native_hinge_points=len(self.native_hinge[0]),
                root_role="Free-body registration scaffold; native wall owns physical contact",
                scope="Case-reference held component; moving-support mechanics unqualified",
            )
        return result


def tricuspid_hinge_vertices(case, shell_arrays, name="tricuspid"):
    """Fixed shell vertices on the hinge curve, located by sampling the recorded construction."""
    from cardioforger.valves.right_valve_templates import ring_hinge

    dense = ring_hinge(case, name, np.linspace(-np.pi, np.pi, 20000, endpoint=False))
    fixed = np.flatnonzero(shell_arrays["fixed_mask"])
    local = np.asarray(shell_arrays["reference_vertices_m"])[fixed]
    distance = cKDTree(dense["local_m"]).query(local)[0]
    return fixed[distance < HINGE_TOLERANCE_M]


def tricuspid_binding_arrays(case, frame, shell_arrays, name="tricuspid"):
    """Binding arrays (prefixed ``binding_``) for the tricuspid (or mitral) shell arrays."""
    centre, basis = frame
    reference = np.asarray(shell_arrays["reference_vertices_m"]) @ basis.T + centre
    hinge = tricuspid_hinge_vertices(case, shell_arrays, name)
    binding = build_affine_fade(
        case,
        name,
        reference[hinge],
        reference,
        fixed_rows={int(v): i for i, v in enumerate(hinge)},
        neighbours=TRICUSPID_FADE_NEIGHBOURS,
        fade_m=TRICUSPID_FADE_M,
    )
    return binding.arrays("binding_")


AORTIC_LUMEN_SURFACE = 175


CUSP_AREA_RATIO_MIN = 0.2  # a cusp triangle may shrink to 20 % of its design area at most


class CuspDistortionError(ValueError):
    """The wall fit crushes the cusps: the lumen intrudes so far into the design root that the
    cage collapses and a leaflet triangle keeps under ``CUSP_AREA_RATIO_MIN`` of its design area.
    ``gate`` names it, ``numbers`` carries the measurements of ``cusp_distortion``."""

    def __init__(self, lumen_surface, numbers):
        super().__init__(
            f"valve_shell_cusp_distortion: the wall fit to lumen {lumen_surface} shrinks a cusp "
            f"triangle to {numbers['triangle_area_ratio_min']:.3f} of its design area "
            f"(limit {CUSP_AREA_RATIO_MIN}); the root moves up to "
            f"{numbers['root_offset_mm_max']:.1f} mm"
        )
        self.gate = "valve_shell_cusp_distortion"
        self.numbers = {"lumen_surface": lumen_surface, **numbers}


def _triangle_areas(vertices, triangles):
    corner = np.asarray(vertices, float)[np.asarray(triangles)]
    return 0.5 * np.linalg.norm(
        np.cross(corner[:, 1] - corner[:, 0], corner[:, 2] - corner[:, 0]), axis=1
    )


def cusp_distortion(design, fitted):
    """How far the wall fit crushed the cusps: the design (``design``) and fitted (``fitted``)
    shell arrays compared by the area ratio of every cusp triangle and of every root-cage
    triangle, the spread of the free-edge heights (a flat free edge at the design height becomes a
    crumpled one) and the largest shift of a root vertex."""
    leaflet = _triangle_areas(
        fitted["reference_vertices_m"], design["triangles"]
    ) / _triangle_areas(design["reference_vertices_m"], design["triangles"])
    cage = _triangle_areas(fitted["root_vertices_m"], design["root_triangles"]) / _triangle_areas(
        design["root_vertices_m"], design["root_triangles"]
    )
    free = np.setdiff1d(
        np.unique(design["free_edge_vertex_ids"]), np.flatnonzero(design["fixed_mask"])
    )

    def spread(arrays):
        z = np.asarray(arrays["reference_vertices_m"])[free, 2]
        return float((z.max() - z.min()) * 1e3)

    shift = np.linalg.norm(
        np.asarray(fitted["root_vertices_m"]) - np.asarray(design["root_vertices_m"]), axis=1
    )
    return {
        "triangle_area_ratio_min": float(leaflet.min()),
        "triangle_area_ratio_p1": float(np.percentile(leaflet, 1)),
        "cage_area_ratio_min": float(cage.min()),
        "cage_area_ratio_p1": float(np.percentile(cage, 1)),
        "free_edge_height_spread_mm_design": spread(design),
        "free_edge_height_spread_mm_fitted": spread(fitted),
        "root_offset_mm_max": float(shift.max() * 1e3),
        "limit_triangle_area_ratio_min": CUSP_AREA_RATIO_MIN,
    }


def fit_root_to_lumen(
    case, frame, shell_arrays, lumen_surface=AORTIC_LUMEN_SURFACE, relax_iterations=40
):
    """Design-time wall fit of a ring-refit rounded root.

    The contact root is projected onto the lumen surface (closest point at the case
    reference state; ``root_binding.embed_on_surface``) and the cusp poses (reference,
    start, open) follow the root cage by mean-value coordinates, so the sinus and the STJ
    come from the meshed wall while the hinge row stays at the ring. Returns the updated
    local arrays (plus ``wall_lumen_nodes``/``wall_barycentric`` for the runtime binding)
    and a report.
    """
    from cardioforger.valves.root_binding import (
        _ordered_ring,
        _ring_fan,
        embed_on_surface,
        mean_value_weights,
    )

    centre, basis = frame
    x = np.asarray(case["initial_position"], float)
    lumen = np.asarray(case["triangles"])[np.asarray(case["surface_ids"]) == lumen_surface]
    if not len(lumen):
        raise ValueError(f"Wall fit needs the lumen surface {lumen_surface}")
    to_world = lambda local: np.asarray(local, float) @ basis.T + centre  # noqa: E731
    to_local = lambda world: (np.asarray(world, float) - centre) @ basis  # noqa: E731
    root = to_world(shell_arrays["root_vertices_m"])
    triangles = np.asarray(shell_arrays["root_triangles"], np.int64)
    inlet = _ordered_ring(shell_arrays["root_inlet_vertex_ids"], triangles)
    outlet = _ordered_ring(shell_arrays["root_outlet_vertex_ids"], triangles)
    tri, bary, offset = embed_on_surface(root, x, lumen)
    fitted = np.einsum("rk,rkc->rc", bary, x[lumen[tri]])
    # Closest-point projection onto the coarse lumen collapses neighboring root vertices on
    # its edges; relax tangentially (umbrella step, rings along themselves) and re-project.
    neighbours = [set() for _ in range(len(root))]
    for a, b, c in triangles:
        neighbours[a] |= {b, c}
        neighbours[b] |= {a, c}
        neighbours[c] |= {a, b}
    for ring in (inlet, outlet):
        for k, v in enumerate(ring):
            neighbours[v] = {ring[k - 1], ring[(k + 1) % len(ring)]}
    neighbours = [np.fromiter(n, np.int64) for n in neighbours]
    # The hinge row (inlet ring) keeps its first projection (on the ring-35 rim).
    hinge_tri, hinge_bary = tri[inlet].copy(), bary[inlet].copy()
    for _ in range(relax_iterations):
        mean = np.array([fitted[n].mean(0) for n in neighbours])
        tri, bary, _ = embed_on_surface(fitted + 0.5 * (mean - fitted), x, lumen)
        tri[inlet], bary[inlet] = hinge_tri, hinge_bary
        fitted = np.einsum("rk,rkc->rc", bary, x[lumen[tri]])
    nodes = lumen[tri]
    area = 0.5 * np.linalg.norm(
        np.cross(
            fitted[triangles[:, 1]] - fitted[triangles[:, 0]],
            fitted[triangles[:, 2]] - fitted[triangles[:, 0]],
        ),
        axis=1,
    )
    n = len(root)
    cage_triangles = np.vstack(
        (triangles, _ring_fan(inlet, n, True), _ring_fan(outlet, n + 1, True))
    )

    def cage(points):
        return np.vstack((points, points[inlet].mean(0), points[outlet].mean(0)))

    design = cage(root)
    volume = np.einsum(
        "ij,ij->i",
        design[cage_triangles[:, 0]],
        np.cross(design[cage_triangles[:, 1]], design[cage_triangles[:, 2]]),
    ).sum()
    if volume < 0:
        cage_triangles = cage_triangles[:, [1, 0, 2]]
    target = cage(fitted)
    out = dict(shell_arrays)
    moved = {}
    for key in ("reference_vertices_m", "start_vertices_m", "open_vertices_m"):
        if key not in shell_arrays:
            continue
        world = to_world(shell_arrays[key])
        weights = mean_value_weights(world, design, cage_triangles)
        mapped = weights @ target
        moved[key] = float(np.linalg.norm(mapped - world, axis=1).max() * 1e3)
        out[key] = to_local(mapped)
    out["root_vertices_m"] = to_local(fitted)
    distortion = cusp_distortion(shell_arrays, out)
    if distortion["triangle_area_ratio_min"] < CUSP_AREA_RATIO_MIN:
        raise CuspDistortionError(lumen_surface, distortion)
    out["wall_lumen_nodes"] = nodes.astype(np.int64)
    out["wall_barycentric"] = bary
    report = {
        "lumen_surface": lumen_surface,
        "root_to_lumen_design_offset_mm_median_max": [
            float(np.median(offset) * 1e3),
            float(offset.max() * 1e3),
        ],
        "relax_iterations": relax_iterations,
        "root_min_triangle_area_mm2": float(area.min() * 1e6),
        "inlet_shift_mm_max": float(
            np.linalg.norm(fitted[inlet] - root[inlet], axis=1).max() * 1e3
        ),
        "cusp_shift_mm_max": moved,
        "cusp_distortion": distortion,
        "method": "contact root projected onto the lumen at the reference state; cusps by "
        "mean-value coordinates of the root cage",
    }
    return out, report


def clear_of_native_wall(case, frame, shell_arrays, name):
    """The wall-fitted shell with its leaflets clear of the native wall at the reference pose
    (``semilunar_clearance.enforce_clearance``: a vertex whose clearance ``s - thickness / 2`` to
    the wall is under ``CLEARANCE_GAP_M`` is lifted off it, the others do not move), and the report.
    The mean-value fit carries the cusps with the root cage, whose chords can leave the lumen where
    it is concave: heart 395's pulmonary leaflets then started 1.7 mm outside the wall."""
    from cardioforger.valves.semilunar_clearance import enforce_clearance

    centre, basis = frame
    framed = {**shell_arrays, "frame_centre_m": centre, "frame_basis": basis}
    out, report = enforce_clearance(case, framed, name)
    if out is framed:
        return shell_arrays, report
    return {k: v for k, v in out.items() if k not in ("frame_centre_m", "frame_basis")}, report


def pulmonary_binding_arrays(case, frame, shell_arrays, name="pulmonary"):
    """Binding arrays (prefixed ``binding_``) for the pulmonary (or aortic) contact root."""
    centre, basis = frame
    root = np.asarray(shell_arrays["root_vertices_m"]) @ basis.T + centre
    inlet = np.asarray(shell_arrays["root_inlet_vertex_ids"])
    binding = build_affine_fade(
        case,
        name,
        root[inlet],
        root,
        fixed_rows={int(v): i for i, v in enumerate(inlet)},
    )
    return binding.arrays("binding_")
