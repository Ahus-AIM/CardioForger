"""Opt-in vascular template fitted to the existing native epicardium and stubs.

This adapter reuses the imaging anatomy builders, but does not register a scene
layer or modify their defaults. Coronary branches are spatially joined edges,
not independent decorative tubes. Great veins are reversed into flow order.
"""

import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import dijkstra
from scipy.spatial import cKDTree

from cardioforger.anatomy.vascular import Junction, Segment, VascularNetwork
from cardioforger.imaging.scene import coronaries, vessels

DEFAULT_SPEC = Path(__file__).with_name("configs") / "vascular_template_v1.json"
LABELS = {
    "aorta": "Aortic native root and outlet cut",
    "pulmonary_trunk": "Pulmonary trunk",
    "right_pulmonary_artery": "Right pulmonary artery",
    "left_pulmonary_artery": "Left pulmonary artery",
    "superior_vena_cava": "Superior vena cava",
    "inferior_vena_cava": "Inferior vena cava",
    "right_superior_pulmonary_vein": "Right superior pulmonary vein",
    "right_inferior_pulmonary_vein": "Right inferior pulmonary vein",
    "left_superior_pulmonary_vein": "Left superior pulmonary vein",
    "left_inferior_pulmonary_vein": "Left inferior pulmonary vein",
    "left_main": "Left main coronary artery",
    "lad": "Left anterior descending artery (LAD)",
    "circumflex": "Left circumflex artery (LCx)",
    "rca": "Right coronary artery (RCA)",
    "pda": "Posterior descending / inferior interventricular artery",
    "diagonal_1": "First diagonal branch (D1)",
    "diagonal_2": "Second diagonal branch (D2)",
    "obtuse_marginal_1": "First obtuse marginal branch (OM1)",
    "acute_marginal": "Acute marginal branch",
    "posterolateral": "Posterolateral ventricular branch",
}
TERRITORIES = {
    "lad": ("LV anterior wall and anterior septum; septal perforators unresolved",),
    "diagonal_1": ("LV basal/mid anterolateral wall; variable overlap with LCx",),
    "diagonal_2": ("LV mid/apical anterolateral wall; variable extent",),
    "circumflex": ("LV lateral wall and left atrial branches; branch coverage incomplete",),
    "obtuse_marginal_1": ("LV lateral free wall; variable extent",),
    "rca": ("RV free wall and right atrial branches; branch coverage incomplete",),
    "acute_marginal": ("RV free wall",),
    "pda": ("Inferior interventricular septum and adjacent inferior ventricular walls",),
    "posterolateral": ("LV inferolateral wall; variable overlap with LCx",),
}


def load_spec(path=None, *, dominance=None):
    path = DEFAULT_SPEC if path is None else Path(path)
    raw = path.read_bytes()
    spec = json.loads(raw)
    if spec.get("schema") != 1 or set(spec) != set(json.loads(DEFAULT_SPEC.read_text())):
        raise ValueError("Unsupported vascular template schema or keys")
    if dominance is not None:
        spec["dominance"] = dominance
    if spec["dominance"] not in ("right", "left"):
        raise ValueError("This template supports explicit right or left dominance only")
    if not spec["provenance"] or not spec["references"]:
        raise ValueError("Vascular provenance and references are required")
    if not np.isfinite(spec["fat_centre_fraction"]) or not 0 <= spec["fat_centre_fraction"] <= 1:
        raise ValueError("fat_centre_fraction must be in [0, 1]")
    if not 0 < spec["posterolateral_length_fraction"] < 1:
        raise ValueError("Posterolateral modelled extent must be a fraction in (0, 1)")
    if not 0.5 <= spec["nondominant_rca_length_fraction"] < 1:
        raise ValueError("Nondominant RCA length fraction must be in [0.5, 1)")
    if set(spec["left_dominant_radii_m"]) != {"rca", "circumflex"}:
        raise ValueError("Left-dominant radii must specify RCA and LCx")
    if spec["dominance"] == "left":
        spec["radii_m"].update(spec["left_dominant_radii_m"])
    for key in (
        "control_step_m",
        "epicardial_clearance_m",
        "wall_m",
        "left_main_candidate_radius_m",
        "left_main_max_length_m",
    ):
        if (
            not isinstance(spec[key], int | float)
            or not np.isfinite(spec[key])
            or not 0 < spec[key] < 0.1
        ):
            raise ValueError(f"Invalid positive metric parameter: {key}")
    if set(spec["radii_m"]) != set(TERRITORIES) | {"left_main"}:
        raise ValueError("Missing or unknown coronary radius profiles")
    for name, radius in spec["radii_m"].items():
        r = np.asarray(radius)
        if r.shape != (2,) or not np.isfinite(r).all() or not 0 < r[1] <= r[0] <= 0.005:
            raise ValueError(f"Invalid coronary lumen radius profile: {name}")
    if spec["dominance"] == "left":
        # The continuation supplying PDA/PL must not be narrower than either
        # declared daughter. Record this resolved radius in the prepared spec.
        spec["radii_m"]["circumflex"][1] = max(
            spec["radii_m"]["circumflex"][1],
            spec["radii_m"]["pda"][0],
            spec["radii_m"]["posterolateral"][0],
        )
    spec["source_sha256"] = hashlib.sha256(raw).hexdigest()
    return spec


def stations(points):
    return np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(points, axis=0), axis=1))]


def interpolate(points, distance_m):
    s = stations(points)
    return np.array([np.interp(distance_m, s, points[:, i]) for i in range(3)])


def _native_stubs(parts, reference):
    """Actual source stub surfaces and explicitly approximate port scaffolds."""
    from cardioforger.diagnostics.anatomy import exterior_faces

    spec = vessels.load_vessel_spec()
    anchors, axes, summary = vessels.find_anchors(parts, reference, spec.face_depth_m)
    cells = parts.cells.cpu().numpy()[parts.labels.cpu().numpy() == 39]
    count, component = vessels._components(cells, parts.node_count)
    vertices = [np.unique(cells[component == i]) for i in range(count)]
    x = reference.cpu().numpy()
    stubs, used = {}, set()
    for name, anchor in anchors.items():
        overlap = [np.isin(anchor.nodes, ids).sum() for ids in vertices]
        index = int(np.argmax(overlap))
        if overlap[index] == 0 or index in used:
            raise ValueError("Native vessel ports do not identify distinct source stubs")
        used.add(index)
        points = x[vertices[index]]
        along = points @ anchor.direction
        proximal = points[along <= along.min() + spec.face_depth_m].mean(0)
        vessel = {"aortic_outlet": "aorta", "pulmonary_outlet": "pulmonary_trunk"}.get(name, name)
        stubs[vessel] = {
            "proximal_m": proximal,
            "cut_m": anchor.centre,
            "triangles": exterior_faces(cells[component == index]),
            "outer_radius_m": anchor.radius_m,
            "source_component": index,
        }
    return SimpleNamespace(anchors=anchors, axes=axes, summary=summary, spec=spec, stubs=stubs)


def split_polyline(points, radii, fractions):
    """Split at exact arclength fractions; shared endpoints/radii are bitwise equal."""
    points, radii = np.asarray(points), np.asarray(radii)
    s = stations(points)
    fractions = np.asarray([0.0, *fractions, 1.0])
    if (np.diff(fractions) <= 0).any() or not np.isfinite(fractions).all():
        raise ValueError("Split fractions must be finite, unique and strictly between zero and one")
    rows = []
    for low, high in zip(fractions[:-1] * s[-1], fractions[1:] * s[-1], strict=True):
        samples = np.r_[low, s[(s > low + 1e-12) & (s < high - 1e-12)], high]
        p = np.column_stack([np.interp(samples, s, points[:, i]) for i in range(3)])
        r = np.interp(samples, s, radii)
        rows.append((p, r, float(low)))
    return rows


class _SurfaceRoutes:
    def __init__(self, parts, reference, coronary_scene, vessel_scene, spec, forbidden=None):
        self.parts, self.reference, self.spec = parts, reference, spec
        self.forbidden = forbidden
        self.scene, self.vessels = coronary_scene, vessel_scene
        self.surface = coronary_scene.pericardium.surface
        self.epi = self.surface.vertex_ids.cpu().numpy()
        self.xyz = reference.cpu().numpy()
        self.ventricular_centre = np.mean(
            [
                self.xyz[np.unique(parts.cavity_triangles[name].cpu().numpy())].mean(0)
                for name in ("LV", "RV")
            ],
            axis=0,
        )
        self.x = self.xyz[self.epi]
        self.tree = cKDTree(self.x)
        self.axes = vessel_scene.axes
        self.superior, self.posterior = (
            self.x @ self.axes["superior"],
            self.x @ self.axes["posterior"],
        )
        self.side = coronary_scene.pericardium.grooves.side.cpu().numpy()[self.epi]
        radial = self.x - self.ventricular_centre
        radial /= np.linalg.norm(radial, axis=1, keepdims=True).clip(min=1e-30)
        normal = self.surface.normals.cpu().numpy()[self.epi]
        self.exposure = (normal * radial).sum(1)
        self.permitted = (
            np.ones(len(self.x), dtype=bool)
            if forbidden is None
            else ~forbidden(self.x + 0.002 * normal)
        )
        tri = self.surface.triangles.cpu().numpy()
        lookup = np.full(len(self.xyz), -1, dtype=np.int64)
        lookup[self.epi] = np.arange(len(self.epi))
        # Unique edges avoid making graph weights depend on triangle multiplicity.
        edge = np.concatenate((tri[:, [0, 1]], tri[:, [1, 2]], tri[:, [2, 0]]))
        self.edge = lookup[np.unique(np.sort(edge, axis=1), axis=0)]
        self.length = np.linalg.norm(self.x[self.edge[:, 1]] - self.x[self.edge[:, 0]], axis=1)
        labels, cells = parts.labels.cpu().numpy(), parts.cells.cpu().numpy()
        self.myocardium_cells = cells[np.isin(labels, (30, 31, 32, 33))]
        from cardioforger.anatomy.vascular_audit import CellMembership, SurfaceDistance

        self.distance = SurfaceDistance(self.xyz, tri)
        self.membership = CellMembership(self.xyz, self.myocardium_cells)
        self.cavities = []
        for triangles in parts.cavity_triangles.values():
            triangles = triangles.cpu().numpy()
            points = self.xyz[np.unique(triangles)]
            self.cavities.append((triangles, points.min(0), points.max(0)))
        self.clearance_notes = []
        myo = np.zeros(len(self.xyz), dtype=bool)
        myo[cells[np.isin(labels, (30, 31, 32, 33))].ravel()] = True
        self.costs = {"iv": coronary_scene.pericardium.grooves.iv_m.cpu().numpy()[self.epi]}
        for name, key in (("left", "left_av_ring_label"), ("right", "right_av_ring_label")):
            distance = coronaries._ring_distance(
                self.xyz, self.epi, labels, cells, coronary_scene.summary[key], myo
            )
            self.costs[name] = np.maximum(
                distance - coronary_scene.pericardium.spec.av_locus_offset_m, 0
            )

    def route(self, start, end, groove=None, *, anterior=False, max_radius=None, side=None):
        permitted = self.permitted.copy()
        if side is not None:
            junction = (np.linalg.norm(self.x - start, axis=1) < 0.008) | (
                np.linalg.norm(self.x - end, axis=1) < 0.008
            )
            preferred = (self.side == side) | junction
        available = np.flatnonzero(permitted)
        if not len(available):
            raise ValueError("No epicardial route outside surrounding protected organs")
        first, last = available[cKDTree(self.x[available]).query(np.asarray([start, end]))[1]]
        weights = self.length.copy()
        if side is not None:
            weights *= np.where(preferred[self.edge].all(1), 1.0, 100.0)
        if groove is not None:
            sigma = 0.004 if groove == "iv" else 0.006
            d = self.costs[groove][self.edge].mean(1)
            weights *= 1 + 8 * np.minimum((d / sigma) ** 2, 9)
        # Coronaries lie in epicardial fat above a groove, rather than inside
        # reentrant folds of the coarse myocardial boundary. A soft exposure
        # cost avoids those buried detours without breaking surface connectivity.
        exposure = self.exposure[self.edge].mean(1)
        weights *= 1 + 80 * np.maximum(0.25 - exposure, 0) ** 2
        if anterior:
            # The two IV grooves join near the apex. Prevent a posterior shortcut
            # for LAD, without disconnecting an irregular native surface.
            boundary = 0.5 * (self.posterior.min() + self.posterior.max())
            behind = np.maximum(self.posterior[self.edge].mean(1) - boundary, 0)
            weights *= 1 + 40 * np.minimum((behind / 0.005) ** 2, 20)
        if max_radius is not None:
            far = np.linalg.norm(self.x - start, axis=1) > max_radius
            weights[far[self.edge].any(1)] = np.inf
        weights[~permitted[self.edge].all(1)] = np.inf
        a, b = self.edge.T
        graph = coo_matrix(
            (np.r_[weights, weights], (np.r_[a, b], np.r_[b, a])), shape=(len(self.x), len(self.x))
        ).tocsr()
        distance, predecessor = dijkstra(graph, indices=int(first), return_predecessors=True)
        if not np.isfinite(distance[last]):
            raise ValueError("No safe epicardial route between vascular landmarks")
        path = [int(last)]
        while path[-1] != first:
            path.append(int(predecessor[path[-1]]))
        return self.x[path[::-1]]

    def lift(self, polyline, radii, *, fixed_start=None):
        controls = coronaries._smooth_resample(polyline, 0.004, self.spec["control_step_m"])
        query = torch.as_tensor(controls, dtype=torch.float64, device=self.reference.device)
        face, bary, _ = coronaries.project_to_surface(query, self.surface.triangles, self.reference)
        corners = self.surface.triangles[face]
        base = (self.reference[corners] * bary[..., None]).sum(1)
        normal = (self.surface.normals[corners] * bary[..., None]).sum(1)
        normal /= normal.norm(dim=1, keepdim=True).clamp(min=1e-30)
        s = stations(controls)
        radius = np.interp(s / s[-1], (0, 1), radii)
        lift = radius + self.spec["wall_m"] + self.spec["epicardial_clearance_m"]
        fat = (self.scene.pericardium.fat_m[corners] * bary).sum(1).cpu().numpy()
        lift = np.maximum(lift, self.spec["fat_centre_fraction"] * fat)
        points = base.cpu().numpy() + lift[:, None] * normal.cpu().numpy()
        if fixed_start is not None:
            points[0] = fixed_start
        # Projection can collapse adjacent controls on coarse triangles.
        keep = np.r_[True, np.linalg.norm(np.diff(points, axis=0), axis=1) > 1e-9]
        points, radius = points[keep], radius[keep]
        if len(points) < 2:
            raise ValueError("Vascular route collapsed after epicardial projection")
        return self.clearance(points, radius, fixed_start=fixed_start)

    def inside_heart(self, points):
        from cardioforger.anatomy.vascular_audit import inside_closed_surface

        inside = self.membership.contains(points)
        for triangles, low, high in self.cavities:
            candidate = np.flatnonzero(~inside & ((points >= low) & (points <= high)).all(1))
            if len(candidate):
                inside[candidate] |= inside_closed_surface(points[candidate], self.xyz, triangles)
        return inside

    def clearance(self, points, radius, *, fixed_start, refine=True):
        """Bounded exterior correction with exact myocardial/surface queries.

        Cheap normal projection handles ordinary faces. When a narrow furrow
        traps that projection, examine a fixed spherical stencil within 8 mm
        of the original controls. Never accumulate unbounded normal pushes.
        """
        reference_controls = np.array(points, copy=True)
        s = stations(points)
        samples = np.linspace(0, s[-1], max(2, int(np.ceil(s[-1] / 0.0005)) + 1))
        points = np.column_stack([np.interp(samples, s, points[:, i]) for i in range(3)])
        radius = np.interp(samples, s, radius)
        required = radius + self.spec["wall_m"] + self.spec["epicardial_clearance_m"]
        original = points.copy()
        for _ in range(6):
            base, normal, gap = self.distance.query(points)
            inside = self.inside_heart(points)
            direction = (points - base) / gap[:, None].clip(min=1e-30)
            direction[inside] *= -1
            direction[gap < 1e-12] = normal[gap < 1e-12]
            missing = np.where(inside, required + gap, np.maximum(required - gap, 0))
            points += np.minimum(missing, 0.002)[:, None] * direction
            if fixed_start is not None:
                points[0] = fixed_start
            if missing[1 if fixed_start is not None else 0 :].max() < 1e-8:
                break
        _, _, gap = self.distance.query(points)
        pending = (gap < required - 1e-8) | self.inside_heart(points)
        pending |= np.linalg.norm(points - original, axis=1) > 0.008
        if self.forbidden is not None:
            pending |= self.forbidden(points)
        if fixed_start is not None:
            pending[0] = False
        pending = np.flatnonzero(pending)
        repaired = len(pending)
        i = np.arange(64)
        z = 1 - 2 * (i + 0.5) / 64
        angle = i * np.pi * (3 - np.sqrt(5))
        sphere = np.column_stack(
            [np.sqrt(1 - z * z) * np.cos(angle), np.sqrt(1 - z * z) * np.sin(angle), z]
        )
        directions = np.vstack([sphere, np.eye(3), -np.eye(3)])
        for shift in np.arange(0.0005, 0.00801, 0.0005):
            if not len(pending):
                break
            candidates = original[pending, None] + shift * directions[None]
            flat = candidates.reshape(-1, 3)
            _, _, distance = self.distance.query(flat)
            valid = distance.reshape(len(pending), -1) >= required[pending, None]
            valid &= ~self.inside_heart(flat).reshape(len(pending), -1)
            if self.forbidden is not None:
                valid &= ~self.forbidden(flat).reshape(len(pending), -1)
            good = valid.any(1)
            midpoint = 0.5 * (
                points[np.maximum(pending - 1, 0)]
                + points[np.minimum(pending + 1, len(points) - 1)]
            )
            score = ((candidates - midpoint[:, None]) ** 2).sum(2)
            score[~valid] = np.inf
            best = score.argmin(1)
            points[pending[good]] = candidates[np.flatnonzero(good), best[good]]
            pending = pending[~good]
        if len(pending):
            raise ValueError("No exterior vascular route within 8 mm; anatomical review required")
        correction = np.linalg.norm(points - original, axis=1)
        note = {
            "controls": len(points),
            "bounded_search_controls": repaired,
            "max_correction_m": float(correction.max()),
        }
        self.clearance_notes.append(note)
        if refine:
            # Moving controls can lengthen their connecting chords. Resample
            # those chords once, rather than certifying only their endpoints.
            points, radius = self.clearance(points, radius, fixed_start=fixed_start, refine=False)
            distance = cKDTree(reference_controls).query(points)[0]
            note["max_reference_control_distance_m"] = float(distance.max())
            if distance.max() > 0.008:
                raise ValueError("Refined vascular route exceeds original 8 mm repair bound")
        return points, radius

    def artery(self, start, targets, name, groove=None, anterior=False):
        points, here = [np.asarray(start)], np.asarray(start)
        for target in targets:
            side = (
                1
                if name in ("rca", "acute_marginal")
                else 0
                if name
                in ("circumflex", "diagonal_1", "diagonal_2", "obtuse_marginal_1", "posterolateral")
                else None
            )
            route = self.route(here, target, groove, anterior=anterior, side=side)
            points.extend(route)
            here = np.asarray(target)
        return self.lift(np.asarray(points), self.spec["radii_m"][name], fixed_start=start)

    def left_main(self, ostium, target):
        """Short extramyocardial takeoff; an ostium need not be on epicardium.

        Projecting its start onto an atrial appendage and routing along that
        surface creates an artificial long detour. Start with the direct local
        course, then displace only controls lacking external wall clearance.
        """
        count = max(
            3, int(np.ceil(np.linalg.norm(target - ostium) / self.spec["control_step_m"])) + 1
        )
        points = np.linspace(ostium, target, count)
        radius = np.linspace(*self.spec["radii_m"]["left_main"], count)
        required = radius + self.spec["wall_m"] + self.spec["epicardial_clearance_m"]
        for _ in range(4):
            query = torch.as_tensor(points, dtype=torch.float64, device=self.reference.device)
            face, bary, _ = coronaries.project_to_surface(
                query, self.surface.triangles, self.reference
            )
            corners = self.surface.triangles[face]
            base = (self.reference[corners] * bary[..., None]).sum(1).cpu().numpy()
            normal = (self.surface.normals[corners] * bary[..., None]).sum(1).cpu().numpy()
            normal /= np.linalg.norm(normal, axis=1, keepdims=True).clip(min=1e-30)
            gap = ((points - base) * normal).sum(1)
            points += np.maximum(required - gap, 0)[:, None] * normal
            points[0] = ostium
        return self.clearance(points, radius, fixed_start=ostium)

    def free_wall(self, side, height_fraction, *, posterior=False, lateral=False):
        apex = np.asarray(self.scene.summary["landmarks_m"]["apex"])
        base = np.asarray(self.scene.summary["landmarks_m"]["bifurcation"])
        target = (1 - height_fraction) * (base @ self.axes["superior"]) + height_fraction * (
            apex @ self.axes["superior"]
        )
        candidate = (self.side == side) & (abs(self.superior - target) < 0.009) & self.permitted
        middle = 0.5 * (self.posterior.min() + self.posterior.max())
        candidate &= (self.posterior > middle) if posterior else (self.posterior < middle)
        ids = np.flatnonzero(candidate)
        if not len(ids):
            raise ValueError("No native free-wall target for a coronary branch")
        # Prefer lateral LV/RV free wall, away from the inferred IV groove.
        away = np.minimum(self.costs["iv"][ids], 0.025)
        if lateral:
            score = (1 if side == 0 else -1) * (self.x[ids] @ self.axes["left"])
        elif posterior:
            score = self.posterior[ids] - abs(self.superior[ids] - target)
        else:
            score = away - abs(self.superior[ids] - target)
        return self.x[ids[np.argmax(score)]]


def build_network(parts, reference_positions, *, spec=None, coronary_only=False, forbidden=None):
    """Prepare one-way anatomy; does not attach anything to a solver or frame."""
    spec = load_spec() if spec is None else spec
    reference = torch.as_tensor(reference_positions, dtype=torch.float64, device=parts.cells.device)
    if coronary_only:
        vessel_spec = vessels.load_vessel_spec()
        anchors, axes, summary = vessels.find_anchors(parts, reference, vessel_spec.face_depth_m)
        great = SimpleNamespace(
            anchors=anchors, axes=axes, summary=summary, spec=vessel_spec, stubs={}
        )
    else:
        great = _native_stubs(parts, reference)
    legacy = coronaries.build_coronaries(parts, reference, coronaries.load_coronary_spec())
    routing = _SurfaceRoutes(parts, reference, legacy, great, spec, forbidden)
    nodes, segments = {}, {}

    def node(key, point, label=None, boundary=None):
        point = np.asarray(point, dtype=np.float64)
        if key in nodes:
            if np.linalg.norm(nodes[key].position_m - point) > 1e-9:
                raise ValueError(f"Vascular junction positions disagree: {key}")
        else:
            nodes[key] = Junction(key, point.copy(), label or key.replace("_", " "), boundary)
        return key

    def add(
        name,
        points,
        radii,
        upstream,
        downstream,
        *,
        cuts=(),
        kind="coronary_artery",
        source="epicardial_template",
        wall=None,
    ):
        keys = [upstream, *[key for _, key in cuts], downstream]
        rows = split_polyline(points, radii, [fraction for fraction, _ in cuts])
        for i, (p, r, start) in enumerate(rows):
            edge_id = name if len(rows) == 1 else f"{name}.{i + 1}"
            node(keys[i], p[0])
            node(keys[i + 1], p[-1])
            segments[edge_id] = Segment(
                edge_id,
                name,
                LABELS.get(name, name.replace("_", " ")),
                kind,
                keys[i],
                keys[i + 1],
                p,
                r,
                spec["wall_m"] if wall is None else wall,
                source,
                TERRITORIES.get(name, ()),
                start,
            )

    # Aortic ostia are on the native aortic wall. Retain their coordinates
    # exactly, rather than the old normal-only projection onto epicardium.
    ostia = {k: np.asarray(v) for k, v in legacy.summary["ostia_m"].items()}
    left = ostia["left_ostium"]
    distance = np.linalg.norm(routing.x - left, axis=1)
    front = (routing.x - left) @ great.axes["posterior"] < -0.002
    candidates = np.flatnonzero(
        (routing.side == 0)
        & front
        & (distance < spec["left_main_candidate_radius_m"])
        & (distance > 0.007)
    )
    if not len(candidates):
        raise ValueError("No local left-main bifurcation candidate; source anatomy is insufficient")
    score = (routing.costs["iv"][candidates] / 0.006) ** 2 + (
        (distance[candidates] - 0.012) / 0.012
    ) ** 2
    bifurcation = routing.x[candidates[np.argmin(score)]]
    lm, lm_r = routing.left_main(left, bifurcation)
    if stations(lm)[-1] > spec["left_main_max_length_m"]:
        raise ValueError("Left-main route exceeds declared anatomical plausibility screen")
    add(
        "left_main",
        lm,
        lm_r,
        "left_ostium",
        "left_bifurcation",
        source="local_extramyocardial_ostial_template",
    )

    landmarks = legacy.summary["landmarks_m"]
    lad, lad_r = routing.artery(lm[-1], [landmarks["apex"]], "lad", "iv", anterior=True)
    add(
        "lad",
        lad,
        lad_r,
        "left_bifurcation",
        "lad_terminal",
        cuts=((0.28, "lad_d1"), (0.55, "lad_d2")),
    )
    lcx_targets = [landmarks["left_av_posterior"]]
    if spec["dominance"] == "left":
        lcx_targets.append(landmarks["crux"])
    lcx, lcx_r = routing.artery(lm[-1], lcx_targets, "circumflex", "left")
    add("circumflex", lcx, lcx_r, "left_bifurcation", "lcx_terminal", cuts=((0.60, "lcx_om1"),))
    rca_targets = [landmarks["right_av_anterior"], landmarks["crux"]]
    rca, rca_r = routing.artery(ostia["right_ostium"], rca_targets, "rca", "right")
    if spec["dominance"] == "left":
        # A nondominant RCA ends before the crux instead of making an
        # unrepresented connection to the dominant LCx/PDA junction.
        rca, rca_r, _ = split_polyline(rca, rca_r, (spec["nondominant_rca_length_fraction"],))[0]
    add("rca", rca, rca_r, "right_ostium", "rca_terminal", cuts=((0.45, "rca_am"),))
    for name, inlet, side, height, lateral in (
        ("diagonal_1", "lad_d1", 0, 0.45, False),
        ("diagonal_2", "lad_d2", 0, 0.73, False),
        ("obtuse_marginal_1", "lcx_om1", 0, 0.62, True),
        ("acute_marginal", "rca_am", 1, 0.80, True),
    ):
        target = routing.free_wall(
            side, height, posterior=name == "obtuse_marginal_1", lateral=lateral
        )
        points, radii = routing.artery(nodes[inlet].position_m, [target], name)
        add(name, points, radii, inlet, f"{name}_terminal")
    dominant = "rca_terminal" if spec["dominance"] == "right" else "lcx_terminal"
    points, radii = routing.artery(nodes[dominant].position_m, [landmarks["pda_end"]], "pda", "iv")
    add("pda", points, radii, dominant, "pda_terminal")
    target = routing.free_wall(0, 0.82, posterior=True, lateral=True)
    points, radii = routing.artery(nodes[dominant].position_m, [target], "posterolateral")
    # End the modeled PL on the inferolateral wall rather than carrying the
    # surface-route surrogate to the diaphragmatic/apical boundary.
    points, _, _ = split_polyline(points, radii, (spec["posterolateral_length_fraction"],))[0]
    radii = np.interp(
        stations(points) / stations(points)[-1], (0, 1), spec["radii_m"]["posterolateral"]
    )
    add("posterolateral", points, radii, dominant, "posterolateral_terminal")

    if not coronary_only:
        aorta = great.anchors["aortic_outlet"]
        root = great.stubs["aorta"]["proximal_m"]
        centre = root + 0.35 * (aorta.centre - root)
        x = np.asarray([root, centre, aorta.centre])
        wall = great.spec.vessels["aorta"]["wall_m"]
        radius = np.full(3, aorta.radius_m - wall)
        fraction = np.linalg.norm(centre - root) / stations(x)[-1]
        add(
            "aorta",
            x,
            radius,
            "aortic_root",
            "aortic_native_cut",
            cuts=((fraction, "aortic_ostial_level"),),
            kind="great_artery",
            source="native_solid_stub_port_scaffold; true lumen unresolved",
            wall=wall,
        )
        nodes["aortic_root"] = Junction(
            "aortic_root",
            root,
            "Aortic native proximal-stub port",
            "LV through native aortic valve; valve and true lumen unresolved",
        )
        nodes["aortic_native_cut"] = Junction(
            "aortic_native_cut",
            aorta.centre,
            "Aortic native outlet cut",
            "Thoracic arterial tree unresolved beyond native cut",
        )
        for side in ("left", "right"):
            name = "left_main" if side == "left" else "rca"
            r = spec["radii_m"][name][0]
            add(
                f"{side}_ostial_takeoff",
                np.asarray([centre, ostia[f"{side}_ostium"]]),
                np.full(2, r),
                "aortic_ostial_level",
                f"{side}_ostium",
                source="native_root_port_to_declared_wall_ostium; sinus lumen unresolved",
            )
        for name, stub in great.stubs.items():
            if name == "aorta":
                continue
            wall = great.spec.vessels[name]["wall_m"]
            p = np.asarray([stub["proximal_m"], stub["cut_m"]])
            r = np.full(2, stub["outer_radius_m"] - wall)
            venous = "vein" in name or "vena_cava" in name
            if venous:
                p, r = p[::-1].copy(), r[::-1].copy()
                upstream, downstream = f"{name}_native_cut", f"{name}_native_port"
            else:
                upstream, downstream = f"{name}_native_port", f"{name}_native_cut"
            add(
                name,
                p,
                r,
                upstream,
                downstream,
                kind="great_vein" if venous else "great_artery",
                source="native_solid_stub_port_scaffold; true lumen unresolved",
                wall=wall,
            )
            if venous:
                chamber = "RA" if "vena_cava" in name else "LA"
                nodes[downstream] = Junction(
                    downstream,
                    p[-1],
                    LABELS[name] + " native atrial port",
                    f"Native proxy joins {chamber}; true lumen unresolved",
                )
                nodes[upstream] = Junction(
                    upstream,
                    p[0],
                    LABELS[name] + " native cut end",
                    "Peripheral venous bed unresolved beyond native cut",
                )
            else:
                nodes[upstream] = Junction(
                    upstream,
                    p[0],
                    "Pulmonary native proximal-stub port",
                    "RV through native pulmonary valve; true lumen unresolved",
                )
                nodes[downstream] = Junction(
                    downstream,
                    p[-1],
                    "Pulmonary native outlet cut",
                    "Pulmonary arteries unresolved beyond native cut",
                )
    metadata = {
        "status": "experimental_anatomical_template",
        "model_effect": "prepared imaging attachment"
        if coronary_only
        else "none; offline anatomy only",
        "mesh_identity": parts.mesh_identity,
        "configuration": spec,
        "dominance": spec["dominance"],
        "directions": "arteries away from heart, veins toward heart; geometry stored in flow order",
        "anatomical_basis": (
            "Native cavity/stub anchors, epicardial triangle routes, AV/IV groove surrogates; "
            "no segmented coronary centreline input"
        ),
        "clearance_preparation": routing.clearance_notes,
        "native_vessel_ports": {
            name: {
                "source_component": stub["source_component"],
                "outer_radius_m": stub["outer_radius_m"],
            }
            for name, stub in great.stubs.items()
        },
        "native_radius_policy": (
            "Native equivalent outer radius minus declared proxy wall; "
            "not segmented lumen measurements"
        ),
        "thoracic_extensions": (
            "withheld: generic arch/pulmonary/venous extrapolations intersect; "
            "not exported or rendered"
        ),
        "left_main_length_m": stations(lm)[-1],
        "left_main_legacy_length_m": legacy.summary["vessels"]["left_main"]["length_m"],
        "landmarks_m": landmarks,
        "ostia_m": {k: v.tolist() for k, v in ostia.items()},
        "axes": {k: v.tolist() for k, v in great.axes.items()},
        "coverage": {
            "coronary_arteries": (
                "LM, LAD, LCx, RCA, two diagonals, one OM, acute marginal, PDA, posterolateral; "
                "small atrial/septal branches unresolved"
            ),
            "great_vessels": (
                "Native aortic/pulmonary stubs, two cavae and four pulmonary-vein stubs; "
                "all thoracic and peripheral continuations unresolved"
            ),
            "coronary_veins": (
                "unresolved; great veins are represented, "
                "no coronary venous or capillary connection is invented"
            ),
            "territories": (
                "qualitative branch associations, not a measured or voxelwise supply map"
            ),
            "collaterals": "not represented; no collateral-flow or ischemic-extent claim",
        },
        "limitations": [
            "Registered template; no patient-specific segmentation or clinical anatomy validation",
            "Geometric groove surrogates; exact coronary sinus/ostial histology unavailable",
            "Right/left dominance is declared, not inferred from this unsegmented heart",
            "PDA and peripheral vessels terminate at explicitly incomplete template cuts",
            "Overlapping tube junctions; no watertight lumen union or fluid mesh supplied",
            "Static native initial pose only; no vessel mechanics, flow, perfusion or ischemia",
        ],
    }
    network = VascularNetwork(nodes, segments, metadata).validate()
    context = {
        "positions_m": reference.cpu().numpy(),
        "epicardial_triangles": routing.surface.triangles.cpu().numpy(),
    }
    labels = parts.labels.cpu().numpy()
    context["myocardium_cells"] = parts.cells.cpu().numpy()[np.isin(labels, (30, 31, 32, 33))]
    from cardioforger.diagnostics.anatomy import exterior_faces

    # The extension ports lie at the distal ends of native solid stubs. Include
    # those exact source surfaces so the viewer does not show floating inlets.
    context["native_vessel_triangles"] = exterior_faces(parts.cells.cpu().numpy()[labels == 39])
    for name, stub in great.stubs.items():
        context[f"stub_{name}_triangles"] = stub["triangles"]
    network.metadata["display_context"] = (
        "Native myocardium and solid vessel-stub proxies; "
        "stub surfaces are not resolved lumen walls"
    )
    for name, tri in parts.cavity_triangles.items():
        context[f"cavity_{name}"] = tri.cpu().numpy()
    return network, context


def prepare_vessels(case_directory, output, *, config=None, dominance=None):
    from cardioforger.anatomy.vascular_audit import audit_network
    from cardioforger.core.case import load_case
    from cardioforger.imaging.parts import MeshParts

    case_directory, output = Path(case_directory), Path(output)
    if output.exists():
        raise FileExistsError(output)
    case = load_case(case_directory, device="cpu")
    parts = MeshParts.from_case(case, {})
    network, context = build_network(
        parts, case.initial_position, spec=load_spec(config, dominance=dominance)
    )
    network.metadata["input"] = {
        "case_directory": str(case_directory.resolve()),
        "case_sha256": hashlib.sha256((case_directory / "case.npz").read_bytes()).hexdigest(),
        "metadata_sha256": hashlib.sha256((case_directory / "case.json").read_bytes()).hexdigest(),
        "position": "case.npz initial_position (metres), no synthetic deformation",
    }
    report = audit_network(network, context)
    network.metadata["geometry_screen"] = report
    network.save(output, context=context)
    (output / "geometry-audit.json").write_text(json.dumps(report, indent=2) + "\n")
    if report["status"] == "rejected":
        raise ValueError(f"Vascular geometry screen rejected; evidence preserved in {output}")
    return network
