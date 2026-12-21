"""Great vessels continuing the truncated vessel stubs of the mesh (imaging only, added anatomy).

The Karlsruhe mesh ends its great vessels at short solid stubs (label 39, one connected piece per
vessel) next to the valve blocks (34-37) and the closure region (38). This layer continues them
with tubes (``tubes``): the ascending aorta with its arch and descending part, the pulmonary
trunk with the two pulmonary arteries, the superior and inferior venae cavae and four pulmonary
veins. Nothing is fed back to the solver and nothing here is patient specific.

Anchors are found from geometry, never from label dictionaries (``find_anchors``):

- Surface 159 (the distal outlets of the arterial stubs) is split into connected pieces. Each is a
  planar disc; its stub (the 39 piece sharing its vertices) is nearest to the LV cavity (the
  aortic outlet) or to the RV cavity (the pulmonary outlet). The anchor is the disc centroid, the
  direction its normal pointing away from the stub, the outer radius the equivalent disc radius
  (area / pi; every face of the surface is listed four times in the source and is counted once).
- Each connected piece of the closure region 38 belongs to the atrium whose cavity surface is
  nearest to it (RA or LA). The 39 stub sharing vertices with the piece is the vein's native
  segment; the anchor is the distal end of that stub: the principal axis of the stub vertices
  pointing from the closure piece to the stub centroid, the vertices within ``face_depth_m`` of the
  far end, their centroid as the anchor, the direction from the closure piece centroid to the
  anchor, and ``sqrt(2 mean(perp^2))`` of the far 40 % of the stub vertices as the outer radius
  (these vertices also drive the motion).
  (Deviation from "anchor at the 38 faces": 38 sits at the atrial wall and the stub continues
  10-20 mm beyond it, so the mesh's real vein end is the stub end.)
- Names come from the anatomy of the heart axes: of the two caval stubs at the RA the one higher
  along the cavae axis is the superior vena cava; of the four LA stubs the two with the larger
  left coordinate are the left veins and the higher of each pair the superior vein. The axes are
  ``superior`` = SVC minus IVC (the first sense from the atria minus ventricle centroids),
  ``left`` = LV minus RA centroid made orthogonal to it, ``posterior`` = superior x left.

Tube paths (``spec["vessels"]``) start at the anchor, run along the anchor direction and follow
declared straight and arc segments bending toward weighted anatomical axes; radii are declared by
arclength with ``"native"`` for the outer radius of the stub minus the wall. A vessel with a
``parent`` starts at the end of its parent (pulmonary arteries from the trunk). The tube starts
``start_overlap_m`` inside the stub so that it connects to it.

Motion: control point ``k`` moves with ``d_anchor * exp(-s_k / L)`` where ``d_anchor`` is the mean
displacement of the anchor face nodes and ``s_k`` the arclength from the anchor, so the roots
follow the heart and the far ends are nearly static (declared simplification: no rotation, no
flow, the blood scatterers are static relative to the tube).
"""

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

from cardioforger.imaging import native_vein_roots
from cardioforger.imaging import parts as mesh_parts
from cardioforger.imaging.scene import tubes
from cardioforger.imaging.scene.epicardium import device_positions
from cardioforger.imaging.scene.pericardium import default_scene_config_path

SCHEMA = 1
LUMEN_PARTS = tuple(n for n in mesh_parts.VESSEL_PART_NAMES if n != "scene:vessel_wall")
WALL_PART = "scene:vessel_wall"
ANCHOR_NAMES = (
    "aortic_outlet",
    "pulmonary_outlet",
    "superior_vena_cava",
    "inferior_vena_cava",
    "right_superior_pulmonary_vein",
    "right_inferior_pulmonary_vein",
    "left_superior_pulmonary_vein",
    "left_inferior_pulmonary_vein",
)
AXES = ("posterior", "left", "superior")
SPEC_KEYS = {
    "schema",
    "provenance",
    "control_step_m",
    "start_overlap_m",
    "paint_step_m",
    "interface_step_m",
    "ring_points",
    "face_depth_m",
    "vessels",
}
VESSEL_KEYS = {
    "anchor",
    "parent",
    "lumen_part",
    "wall_m",
    "decay_length_m",
    "bend_toward",
    "anatomical_layout",
}
VESSEL_REQUIRED = {"lumen_part", "wall_m", "decay_length_m", "path", "radius_m"}


def default_vessels_config_path():
    return default_scene_config_path("scene_vessels_default.json")


@dataclass(frozen=True)
class VesselSpec:
    provenance: str
    control_step_m: float
    start_overlap_m: float
    paint_step_m: float
    interface_step_m: float
    ring_points: int
    face_depth_m: float
    vessels: dict
    schema: int = SCHEMA
    sha256: str = ""

    def __post_init__(self):
        if self.schema != SCHEMA:
            raise ValueError("Unsupported vessel spec schema")
        if not isinstance(self.provenance, str) or not self.provenance.strip():
            raise ValueError("provenance: non-empty text required")
        for name in (
            "control_step_m",
            "start_overlap_m",
            "paint_step_m",
            "interface_step_m",
            "face_depth_m",
        ):
            value = getattr(self, name)
            if not isinstance(value, int | float) or not 0 < value <= 0.05:
                raise ValueError(f"{name}: metres in (0, 0.05] required")
        if not isinstance(self.ring_points, int) or not 6 <= self.ring_points <= 64:
            raise ValueError("ring_points: integer in [6, 64] required")
        if not isinstance(self.vessels, dict) or not self.vessels:
            raise ValueError("vessels: non-empty object required")
        seen = set()
        for name, vessel in self.vessels.items():
            keys = set(vessel)
            if not keys >= VESSEL_REQUIRED or not keys <= VESSEL_KEYS | VESSEL_REQUIRED:
                raise ValueError(f"vessel {name!r}: missing or unknown keys")
            if ("anchor" in vessel) == ("parent" in vessel):
                raise ValueError(f"vessel {name!r}: exactly one of anchor and parent")
            if "anchor" in vessel and vessel["anchor"] not in ANCHOR_NAMES:
                raise ValueError(f"vessel {name!r}: unknown anchor {vessel['anchor']!r}")
            if "parent" in vessel and vessel["parent"] not in seen:
                raise ValueError(f"vessel {name!r}: parent must be declared before it")
            if vessel["lumen_part"] not in LUMEN_PARTS:
                raise ValueError(f"vessel {name!r}: lumen_part must be one of {LUMEN_PARTS}")
            for key in ("wall_m", "decay_length_m"):
                if not isinstance(vessel[key], int | float) or not 0 < vessel[key] <= 1.0:
                    raise ValueError(f"vessel {name!r}: {key} positive metres required")
            if set(vessel.get("bend_toward", {})) - set(AXES):
                raise ValueError(f"vessel {name!r}: bend_toward axes are {AXES}")
            if not vessel["path"] or not vessel["radius_m"]:
                raise ValueError(f"vessel {name!r}: path and radius_m are required")
            if "anatomical_layout" in vessel:
                layout = vessel["anatomical_layout"]
                fields = {
                    "mode",
                    "posterior_gap_m",
                    "left_offset_m",
                    "arch_clearance_m",
                    "inferior_margin_m",
                }
                if (
                    name != "aorta"
                    or not isinstance(layout, dict)
                    or set(layout) != fields
                    or layout["mode"] != "posterior_la"
                ):
                    raise ValueError(
                        "anatomical_layout requires aorta/posterior_la and all dimensions"
                    )
                for key in fields - {"mode"}:
                    value = layout[key]
                    if (
                        isinstance(value, bool)
                        or not isinstance(value, int | float)
                        or not np.isfinite(value)
                        or not 0 <= value <= 0.10
                        or (key != "left_offset_m" and value == 0)
                    ):
                        raise ValueError(f"aortic anatomical layout {key}: invalid metres")
            seen.add(name)

    def to_dict(self):
        out = {"schema": self.schema, "provenance": self.provenance}
        out.update({k: getattr(self, k) for k in sorted(SPEC_KEYS - {"schema", "provenance"})})
        return out

    @classmethod
    def from_dict(cls, values, sha256=""):
        if not isinstance(values, dict) or set(values) != SPEC_KEYS:
            got = sorted(set(values) ^ SPEC_KEYS) if isinstance(values, dict) else values
            raise ValueError(f"vessel spec: missing or unknown keys {got}")
        fields = {k: values[k] for k in SPEC_KEYS - {"schema", "provenance"}}
        return cls(values["provenance"], **fields, schema=values["schema"], sha256=sha256)


def load_vessel_spec(path=None):
    path = default_vessels_config_path() if path is None else Path(path)
    data = path.read_bytes()
    return VesselSpec.from_dict(json.loads(data), hashlib.sha256(data).hexdigest())


# ---------------------------------------------------------------- geometry of the mesh


@dataclass
class Anchor:
    name: str
    centre: np.ndarray  # (3,) reference position of the tube start
    direction: np.ndarray  # (3,) unit, away from the heart
    radius_m: float  # outer radius of the native stub at the anchor
    nodes: np.ndarray  # (n,) mesh nodes whose displacement drives the tube
    source: str
    stub_points: np.ndarray | None = None  # (m, 3) reference vertices of the native stub piece
    radius_is_lumen: bool = False


def native_arterial_anchors(parts, reference_positions):
    """Continue beyond physical176/177; never reconstruct the native roots."""
    anchors = {}
    x = np.asarray(reference_positions)
    for name, root in parts.native_arterial_lumens.items():
        faces = root.distal_triangles.cpu().numpy()
        triangles = x[faces]
        cross = np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0])
        area = np.linalg.norm(cross, axis=1) / 2
        direction = _unit(cross.sum(0))
        center = (area[:, None] * triangles.mean(1)).sum(0) / area.sum()
        sid = root.summary["surface_ids"]["distal"]
        anchors[root.chamber] = Anchor(
            f"{name}_outlet",
            center,
            direction,
            float(np.sqrt(area.sum() / np.pi)),
            np.unique(faces),
            f"native {name} lumen port surface {sid}",
            stub_points=x[np.unique(root.lateral_triangles.cpu().numpy())],
            radius_is_lumen=True,
        )
    return anchors


def _components(vertex_sets, n):
    """Connected-component label per row of ``vertex_sets`` (rows sharing a mesh vertex join)."""
    rows = np.repeat(np.arange(len(vertex_sets)), vertex_sets.shape[1])
    graph = coo_matrix(
        (np.ones(len(rows)), (rows, vertex_sets.reshape(-1))), shape=(len(vertex_sets), n)
    ).tocsr()
    found, label = connected_components(graph @ graph.T)
    return found, label


def _unit(v):
    return v / np.linalg.norm(v)


def _principal_axis(points):
    centred = points - points.mean(0)
    _, vectors = np.linalg.eigh(centred.T @ centred)
    return vectors[:, -1]


def _distal_face(points, axis, depth, fraction=0.4):
    """Centroid of the points within ``depth`` of the far end along ``axis`` (the anchor), the
    outer radius ``sqrt(2 mean perp^2)`` of the far ``fraction`` of the points about their axis
    (uniform points in a solid cylinder have ``mean perp^2 = R^2 / 2``) and those far points."""
    proj = points @ axis
    face = points[proj >= proj.max() - depth].mean(0)
    far = np.nonzero(proj >= np.quantile(proj, 1 - fraction))[0]
    rel = points[far] - points[far].mean(0)
    perp = rel - np.outer(rel @ axis, axis)
    return far, face, float(np.sqrt(2 * (perp**2).sum(1).mean()))


def find_anchors(parts, reference_positions, face_depth_m):
    """Anchors of the eight vessels by geometry; see the module docstring.

    Returns ``(anchors by name, axes by name, summary)``; axes are unit (3,) arrays.
    """
    cells = parts.cells.cpu().numpy()
    labels = parts.labels.cpu().numpy()
    x = reference_positions.cpu().numpy()
    n = parts.node_count
    cavity = {k: np.unique(v.cpu().numpy()) for k, v in parts.cavity_triangles.items()}
    centroid = {k: x[v].mean(0) for k, v in cavity.items()}

    trees = {c: cKDTree(x[v]) for c, v in cavity.items()}

    def nearest_chamber(points, among):
        dist = {c: float(trees[c].query(points)[0].min()) for c in among}
        return min(dist, key=dist.get)

    stub_cells = cells[labels == 39]
    found, label = _components(stub_cells, n)
    stub_vertices = [np.unique(stub_cells[label == k]) for k in range(found)]

    def stub_of(vertices):
        share = [int(np.isin(vertices, s).sum()) for s in stub_vertices]
        if max(share) == 0:
            raise ValueError("A vessel face shares no vertex with a stub piece (label 39)")
        return int(np.argmax(share))

    anchors, used = {}, set()
    if getattr(parts, "native_arterial_lumens", None):
        arterial = native_arterial_anchors(parts, x)
    else:
        # Historical159/label39 path, with its original geometry and ordering.
        outlet = parts.outlet_triangles
        if outlet is None:
            raise ValueError("The mesh has no distal outlet surface")
        triangles = np.unique(np.sort(outlet.cpu().numpy(), axis=1), axis=0)
        pieces, piece = _components(triangles, n)
        arterial = {}
        for k in range(pieces):
            tri = triangles[piece == k]
            a, b, c = (x[tri[:, i]] for i in range(3))
            cross = np.cross(b - a, c - a)
            area = 0.5 * np.linalg.norm(cross, axis=1)
            disc_centre = (area[:, None] * (a + b + c) / 3).sum(0) / area.sum()
            vertices = np.unique(tri)
            s = stub_of(vertices)
            away = disc_centre - x[stub_vertices[s]].mean(0)
            normal = _unit(cross.sum(0))
            normal = normal if normal @ away > 0 else -normal
            chamber = nearest_chamber(x[stub_vertices[s]], ("LV", "RV"))
            arterial[chamber] = Anchor(
                "aortic_outlet" if chamber == "LV" else "pulmonary_outlet",
                disc_centre,
                normal,
                float(np.sqrt(area.sum() / np.pi)),
                vertices,
                f"surface {mesh_parts.DISTAL_OUTLET_SURFACE} piece {k}, stub piece {s}",
                x[stub_vertices[s]],
            )
            used.add(s)
        if set(arterial) != {"LV", "RV"} or pieces != 2:
            raise ValueError(
                "Expected two distal outlet pieces, one near the LV and one near the RV"
            )
    anchors["aortic_outlet"], anchors["pulmonary_outlet"] = arterial["LV"], arterial["RV"]
    roots = native_vein_roots.roots_of(parts, reference_positions)
    found_stub = {}
    if roots is not None:
        # native vein roots: the vein's anchor is the port of its root (the free distal faces of
        # the lumen piece: center, area-vector normal, equivalent radius), not a stub's end
        for k, r in enumerate(roots):
            provenance = (
                f"native atrial ostium, cap {r.lid}"
                if r.is_atrial_ostium
                else f"native vein root, lid {r.lid}"
            )
            found_stub[(r.chamber, k)] = Anchor(
                "", r.port_centre, r.port_normal, float(np.sqrt(r.port_area / np.pi)),
                r.rim_nodes, provenance, x[r.nodes],
            )  # fmt: skip
            used.add(k)
    else:
        # veins: pieces of the closure region and the stubs they touch
        closure_cells = cells[labels == 38]
        count, piece = _components(closure_cells, n)
        veins = {"RA": [], "LA": []}
        for k in range(count):
            cap = np.unique(closure_cells[piece == k])
            chamber = nearest_chamber(x[cap], ("RA", "LA"))
            s = stub_of(cap)
            veins[chamber].append((cap, s))
        if len(veins["RA"]) != 2 or len(veins["LA"]) != 4:
            raise ValueError(
                "Expected 2 closure pieces at the RA and 4 at the LA, got "
                f"{len(veins['RA'])} and {len(veins['LA'])}"
            )
        for chamber, items in veins.items():
            for cap, s in items:
                points = x[stub_vertices[s]]
                axis = _principal_axis(points)
                if axis @ (points.mean(0) - x[cap].mean(0)) < 0:
                    axis = -axis
                keep, centre, radius = _distal_face(points, axis, face_depth_m)
                chord = _unit(centre - x[cap].mean(0))  # local flow direction: cap to stub end
                found_stub[(chamber, s)] = Anchor(
                    "",
                    centre,
                    chord,
                    radius,
                    stub_vertices[s][keep],
                    f"closure piece, stub piece {s}",
                )
                used.add(s)

    # axes: first sense from the heart chambers, refined by the caval axis
    atria = 0.5 * (centroid["RA"] + centroid["LA"])
    ventricles = 0.5 * (centroid["LV"] + centroid["RV"])
    sup0 = _unit(atria - ventricles)
    right_atrial = sorted(
        ((c, s) for (c, s) in found_stub if c == "RA"),
        key=lambda key: found_stub[key].centre @ sup0,
    )
    superior_key, inferior_key = right_atrial[-1], right_atrial[0]
    superior = _unit(found_stub[superior_key].centre - found_stub[inferior_key].centre)
    left = centroid["LV"] - centroid["RA"]
    left = _unit(left - (left @ superior) * superior)
    posterior = np.cross(superior, left)
    axes = {"posterior": posterior, "left": left, "superior": superior}
    anchors["superior_vena_cava"] = found_stub[superior_key]
    anchors["inferior_vena_cava"] = found_stub[inferior_key]
    pulmonary = sorted(
        (found_stub[key] for key in found_stub if key[0] == "LA"), key=lambda a: a.centre @ left
    )
    right_pair, left_pair = pulmonary[:2], pulmonary[2:]
    for pair, side in ((right_pair, "right"), (left_pair, "left")):
        low, high = sorted(pair, key=lambda a: a.centre @ superior)
        anchors[f"{side}_superior_pulmonary_vein"] = high
        anchors[f"{side}_inferior_pulmonary_vein"] = low
    for name, anchor in anchors.items():
        anchor.name = name
    summary = {
        "stub_pieces": int(found),
        "stub_pieces_anchored": len(used),
        "axes": {k: v.tolist() for k, v in axes.items()},
        "anchors": {
            name: {
                "centre_m": a.centre.tolist(),
                "direction": a.direction.tolist(),
                "outer_radius_m": a.radius_m,
                "nodes": len(a.nodes),
                "source": a.source,
            }
            for name, a in anchors.items()
        },
    }
    return anchors, axes, summary


# ---------------------------------------------------------------- the layer


@dataclass
class VesselScene:
    spec: VesselSpec
    anchors: dict
    axes: dict
    tubes: list
    anchor_names: list  # per tube: the anchor whose nodes drive it
    decay_m: list  # per tube: length scale L
    nodes: dict  # anchor name -> (n,) int64 tensor of mesh nodes
    reference: torch.Tensor  # (N, 3) float64 reference positions
    summary: dict


def _resolve_radius(profile, native):
    return [[float(s), native if r == "native" else float(r)] for s, r in profile]


def build_vessels(parts, reference_positions, spec):
    """Anchors and tubes of every declared vessel in the reference configuration."""
    device = parts.cells.device
    ref = device_positions(reference_positions, device)
    anchors, axes, summary = find_anchors(parts, ref, spec.face_depth_m)
    built, anchor_of, decay, nodes = {}, [], [], {}
    for name, anchor in anchors.items():
        nodes[name] = torch.as_tensor(anchor.nodes, dtype=torch.long, device=device)
    for name, vessel in spec.vessels.items():
        weights = vessel.get("bend_toward", {})
        bend = sum(float(w) * axes[a] for a, w in weights.items()) if weights else None
        wall = float(vessel["wall_m"])
        if "anchor" in vessel:
            anchor = anchors[vessel["anchor"]]
            origin, direction = anchor.centre, anchor.direction
            native = anchor.radius_m if anchor.radius_is_lumen else anchor.radius_m - wall
            overlap = 0.0 if anchor.radius_is_lumen else spec.start_overlap_m
            offset, anchor_key = 0.0, vessel["anchor"]
        else:
            parent = built[vessel["parent"]]
            origin, direction = parent["end"], parent["end_tangent"]
            native, overlap, offset = parent["end_radius"], 0.0, parent["end_s"]
            anchor_key = parent["anchor"]
        if bend is None:
            bend = np.cross(direction, axes["left"])
        segments = []
        for segment in vessel["path"]:
            segment = dict(segment)
            if "bend_toward" in segment:
                weights = segment.pop("bend_toward")
                segment["bend_vec"] = sum(float(w) * axes[a] for a, w in weights.items())
            segments.append(segment)
        if "anatomical_layout" in vessel:
            from cardioforger.imaging.scene.aortic_path import posterior_la_path

            la_ids = torch.unique(parts.cavity_triangles["LA"])
            resolved_radius = _resolve_radius(vessel["radius_m"], native)
            points, s, layout_summary = posterior_la_path(
                origin,
                direction,
                axes,
                ref[la_ids].cpu().numpy(),
                max(r for _, r in resolved_radius) + wall,
                vessel["anatomical_layout"],
                spec.control_step_m,
                overlap,
            )
            summary["aortic_layout"] = layout_summary
        else:
            points, s = tubes.build_path(
                origin, direction, bend, segments, spec.control_step_m, overlap
            )
        if native <= 0:
            raise ValueError(f"vessel {name!r}: native radius is not positive")
        radius = tubes.radius_at(s, _resolve_radius(vessel["radius_m"], native))
        end_tangent = _unit(points[-1] - points[-2])
        built[name] = {
            "end": points[-1],
            "end_tangent": end_tangent,
            "end_radius": float(radius[-1]),
            "end_s": float(s[-1] + offset),
            "anchor": anchor_key,
        }
        tube = tubes.Tube(
            name,
            vessel["lumen_part"],
            WALL_PART,
            torch.as_tensor(points, dtype=torch.float64, device=device),
            torch.as_tensor(s + offset, dtype=torch.float64, device=device),
            torch.as_tensor(radius, dtype=torch.float64, device=device),
            wall,
            live_from_s=offset,
        )
        built[name]["tube"] = tube
        anchor_of.append(anchor_key)
        decay.append(float(vessel["decay_length_m"]))
    summary["tubes"] = {
        name: {
            "length_m": float(
                (b["tube"].control_ref[1:] - b["tube"].control_ref[:-1]).norm(dim=1).sum()
            ),
            "end_m": b["end"].tolist(),
        }
        for name, b in built.items()
    }
    if getattr(parts, "native_arterial_lumens", None):
        summary["native_arterial_ports"] = {
            "sources": [root.summary for root in parts.native_arterial_lumens.values()],
            "upstream_control_overlap_m": 0.0,
            "limits": (
                "Equivalent circular ports; existing mean-displacement tube motion and capsule "
                "painting. No exact noncircular moving weld or tangent-continuity qualification."
            ),
        }
    return VesselScene(
        spec,
        anchors,
        axes,
        [b["tube"] for b in built.values()],
        anchor_of,
        decay,
        nodes,
        ref,
        summary,
    )


class VesselLayer(tubes.TubeSceneLayer):
    """Great vessels as a scene layer (``SceneLayer`` protocol of ``imaging.scene.layer``)."""

    name = "great_vessels"
    part_names = mesh_parts.VESSEL_PART_NAMES

    def __init__(self, scene: VesselScene, mesh_identity, node_count):
        self.scene = scene
        self.tubes = scene.tubes
        self.mesh_identity = mesh_identity
        self.node_count = int(node_count)
        self.paint_step_m = scene.spec.paint_step_m
        self.interface_step_m = scene.spec.interface_step_m
        self.ring_points = scene.spec.ring_points
        self.spec = scene.spec.to_dict()
        self.material_policy = "lumen_first"
        self.writable_lumen = self.writable_wall = (
            "background",
            "60",
            "61",
            *mesh_parts.SCENE_PART_NAMES,
        )
        self.identity = tubes.digest(
            {
                "layer": self.name,
                "spec": self.spec,
                "mesh": self.mesh_identity,
                "material_policy": self.material_policy,
            }
        )

    @classmethod
    def build(cls, parts, reference_positions, spec_path=None):
        spec = load_vessel_spec(spec_path)
        scene = build_vessels(parts, reference_positions, spec)
        return cls(scene, parts.mesh_identity, parts.node_count)

    def anchor_displacement(self, frame):
        """Mean displacement (3,) of the face nodes of every anchor, by anchor name."""
        positions = device_positions(frame.positions_m, self.device)
        ref = self.scene.reference
        return {
            name: (positions[nodes] - ref[nodes]).mean(0)
            for name, nodes in self.scene.nodes.items()
        }

    def controls(self, frame):
        displacement = self.anchor_displacement(frame)
        return [
            tube.control_ref + tubes.transmitted_displacement(displacement[anchor], tube.s, length)
            for tube, anchor, length in zip(
                self.tubes, self.scene.anchor_names, self.scene.decay_m, strict=True
            )
        ]

    def metadata(self):
        return {
            "name": self.name,
            "identity": self.identity,
            "spec": self.spec,
            "spec_sha256": self.scene.spec.sha256,
            "parts": list(self.part_names),
            "epicardial_outside_role": self.epicardial_outside_role,
            "summary": self.scene.summary,
            "tubes": self.tube_summary(),
            "motion": (
                "control points follow d_anchor * exp(-s / L); no flow, blood scatterers are "
                "static relative to the tube"
            ),
            "writable": list(self.writable_lumen),
            "material_policy": self.material_policy,
        }
