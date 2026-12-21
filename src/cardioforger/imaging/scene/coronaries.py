"""Epicardial coronary arteries as imaging-only tubes riding the epicardium (added anatomy).

Left main, left anterior descending (LAD), circumflex and right coronary artery (RCA) follow
routes on the epicardial surface of ``epicardium`` (the surface the pericardial layer uses):

1. Landmarks are epicardial vertices found from geometry in the reference configuration
   (heart axes and the aortic root come from ``vessels.find_anchors``, the interventricular locus
   and fat thickness from the pericardial scene): ``bifurcation`` (the most superior anterior
   interventricular-locus vertex), ``apex`` (the most inferior anterior one), ``left_av_posterior``
   (the most posterior vertex of the left AV groove), ``right_av_anterior`` (right AV groove vertex
   nearest to the right ostium), ``crux`` (posterior vertex with the least AV-right plus
   interventricular distance) and ``pda_end`` (the posterior interventricular vertex halfway
   along the superior axis from the crux to the apex). The left AV ring is the one of the two
   AV blocks (labels 36, 37) nearer to the LV cavity, never read from a label name.
2. Each leg is a shortest path on the epicardial triangle graph with edge cost
   ``length * (1 + w * min((d / sigma)^2, cap))`` where ``d`` is the distance of the edge's end
   points to the groove named by the leg (``iv`` interventricular locus, ``av_left`` or ``av_right``
   AV ring minus the pericardial layer's ``av_locus_offset_m``), so the route settles in the groove.
3. The vertex route is smoothed (moving average) and resampled to control points; each control point
   is attached to its closest epicardial triangle by barycentric weights and lifted along the
   interpolated outward normal by ``max(min_offset_m, offset_fraction * fat thickness)`` so the
   artery sits in the epicardial fat. The ostia are points on the outer surface of the aortic stub
   at a declared height and side (3D points attached the same way with their measured normal
   offset); ``ostium_gap_m`` in the metadata is their distance to the epicardium.
4. Radius falls linearly with arclength from the declared proximal to the distal radius.

Per frame the control points are recomputed from the deformed triangle corners and normals, so the
arteries ride the heart exactly (a translated mesh translates them). Painting overwrites only
background, surround, epicardial fat and pericardial fluid; myocardium, blocks, lumens, the fibrous
pericardium and the connective layer are never overwritten. Optional plaque (calcification, part
``scene:coronary_plaque``) replaces an inner shell of the lumen of a vessel between declared
arclengths; the default is none. Declared limits: the epicardial vertex route is as coarse as the
mesh (about 2 mm), the pericardial fat is thinner than a 2 mm vessel on the free wall (the artery
protrudes into the fluid and fibrous layers there, where it is clipped by the protected shell), and
the routes are anatomical approximations, not patient specific.
"""

import hashlib
import json
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import dijkstra
from scipy.spatial import cKDTree

from cardioforger.imaging import parts as mesh_parts
from cardioforger.imaging.scene import tubes, vessels
from cardioforger.imaging.scene.epicardium import device_positions, vertex_normals
from cardioforger.imaging.scene.layer import native_radius_and_origin
from cardioforger.imaging.scene.paint import closest_point_barycentric
from cardioforger.imaging.scene.pericardium import (
    build_pericardium,
    default_scene_config_path,
)

SCHEMA = 1
LANDMARKS = ("bifurcation", "apex", "left_av_posterior", "right_av_anterior", "crux", "pda_end")
COSTS = ("iv", "av_left", "av_right")
OSTIA = ("left_ostium", "right_ostium")
SPEC_KEYS = {
    "schema",
    "provenance",
    "control_step_m",
    "paint_step_m",
    "interface_step_m",
    "ring_points",
    "smoothing_window_m",
    "offset_fraction",
    "min_offset_m",
    "groove_cost",
    "landmark_band_m",
    "ostia",
    "vessels",
    "plaque",
}
VESSEL_KEYS = {"origin", "legs", "radius_m", "wall_m"}


def default_coronaries_config_path():
    return default_scene_config_path("scene_coronaries_default.json")


@dataclass(frozen=True)
class CoronarySpec:
    provenance: str
    control_step_m: float
    paint_step_m: float
    interface_step_m: float
    ring_points: int
    smoothing_window_m: float
    offset_fraction: float
    min_offset_m: float
    groove_cost: dict
    landmark_band_m: float
    ostia: dict
    vessels: dict
    plaque: list
    av_ring_offset_m: float | None = None
    schema: int = SCHEMA
    sha256: str = ""

    def __post_init__(self):
        if self.av_ring_offset_m is not None and (
            isinstance(self.av_ring_offset_m, bool)
            or not isinstance(self.av_ring_offset_m, (int, float))
            or not math.isfinite(self.av_ring_offset_m)
            or not 0 <= self.av_ring_offset_m <= 0.05
        ):
            raise ValueError("av_ring_offset_m: finite metres in [0, 0.05] required")
        if self.schema != SCHEMA:
            raise ValueError("Unsupported coronary spec schema")
        if not isinstance(self.provenance, str) or not self.provenance.strip():
            raise ValueError("provenance: non-empty text required")
        for name in (
            "control_step_m",
            "paint_step_m",
            "interface_step_m",
            "smoothing_window_m",
            "landmark_band_m",
        ):
            if not 0 < getattr(self, name) <= 0.05:
                raise ValueError(f"{name}: metres in (0, 0.05] required")
        if not 0 <= self.offset_fraction <= 2 or not 0 <= self.min_offset_m <= 0.01:
            raise ValueError("offset_fraction in [0, 2] and min_offset_m in [0, 0.01] required")
        if not isinstance(self.ring_points, int) or not 6 <= self.ring_points <= 64:
            raise ValueError("ring_points: integer in [6, 64] required")
        if set(self.groove_cost) != {"weight", "iv_sigma_m", "av_sigma_m", "cap"}:
            raise ValueError("groove_cost needs weight, iv_sigma_m, av_sigma_m, cap")
        if set(self.ostia) != {"left", "right"}:
            raise ValueError("ostia needs left and right")
        seen = set()
        for name, vessel in self.vessels.items():
            if set(vessel) != VESSEL_KEYS:
                raise ValueError(f"coronary {name!r}: keys must be {sorted(VESSEL_KEYS)}")
            if vessel["origin"] not in OSTIA and vessel["origin"] not in seen:
                raise ValueError(
                    f"coronary {name!r}: origin must be an ostium or an earlier vessel"
                )
            for landmark, cost in vessel["legs"]:
                if landmark not in LANDMARKS or cost not in COSTS:
                    raise ValueError(f"coronary {name!r}: bad leg {landmark!r}, {cost!r}")
            r0, r1 = vessel["radius_m"]
            if not 0 < r1 <= r0 <= 0.01 or not 0 < vessel["wall_m"] <= 0.005:
                raise ValueError(f"coronary {name!r}: radius_m [proximal >= distal > 0], wall_m")
            seen.add(name)
        for entry in self.plaque:
            if set(entry) != {"vessel", "s_m", "length_m", "thickness_m"}:
                raise ValueError("plaque entries need vessel, s_m, length_m, thickness_m")
            if entry["vessel"] not in self.vessels:
                raise ValueError(f"plaque on unknown vessel {entry['vessel']!r}")

    def to_dict(self):
        out = {"schema": self.schema, "provenance": self.provenance}
        out.update({k: getattr(self, k) for k in sorted(SPEC_KEYS - {"schema", "provenance"})})
        if self.av_ring_offset_m is not None:
            out["av_ring_offset_m"] = self.av_ring_offset_m
        return out

    @classmethod
    def from_dict(cls, values, sha256=""):
        if (
            not isinstance(values, dict)
            or not set(values) >= SPEC_KEYS
            or set(values) - SPEC_KEYS - {"av_ring_offset_m"}
        ):
            got = sorted(set(values) ^ SPEC_KEYS) if isinstance(values, dict) else values
            raise ValueError(f"coronary spec: missing or unknown keys {got}")
        fields = {k: values[k] for k in SPEC_KEYS - {"schema", "provenance"}}
        return cls(
            values["provenance"],
            **fields,
            schema=values["schema"],
            sha256=sha256,
            av_ring_offset_m=values.get("av_ring_offset_m"),
        )


def load_coronary_spec(path=None):
    path = default_coronaries_config_path() if path is None else Path(path)
    data = path.read_bytes()
    return CoronarySpec.from_dict(json.loads(data), hashlib.sha256(data).hexdigest())


# ---------------------------------------------------------------- routing on the epicardium


def project_to_surface(points, triangles, positions, k=12):
    """Closest epicardial triangle and barycentric weights of ``points`` (P, 3) (torch)."""
    tri_xyz = positions[triangles]
    centroid = tri_xyz.mean(1)
    near = torch.cdist(points, centroid).topk(min(k, len(centroid)), largest=False).indices
    a, b, c = (tri_xyz[near][:, :, i] for i in range(3))
    bary = closest_point_barycentric(points[:, None], a, b, c)
    q = bary[..., 0:1] * a + bary[..., 1:2] * b + bary[..., 2:3] * c
    d2 = ((points[:, None] - q) ** 2).sum(-1)
    best = d2.argmin(1)
    rows = torch.arange(len(points), device=points.device)
    return near[rows, best], bary[rows, best], d2[rows, best].sqrt()


def _ring_distance(x, epi_vertices, labels, cells, block_label, myo_vertex):
    block = np.zeros(len(x), bool)
    block[cells[labels == block_label].reshape(-1)] = True
    ring = np.nonzero(block & myo_vertex)[0]
    return cKDTree(x[ring]).query(x[epi_vertices])[0]


def _smooth_resample(points, window_m, step_m):
    """Moving average (ends fixed) of a polyline at 1 mm spacing, then resampled at ``step_m``."""
    seg = np.linalg.norm(np.diff(points, axis=0), axis=1)
    s = np.concatenate([[0], np.cumsum(seg)])
    fine = np.arange(0, s[-1], 0.001)
    fine = np.append(fine, s[-1])
    dense = np.stack([np.interp(fine, s, points[:, i]) for i in range(3)], 1)
    half = max(1, round(window_m / 0.002))
    padded = np.concatenate([np.repeat(dense[:1], half, 0), dense, np.repeat(dense[-1:], half, 0)])
    kernel = np.ones(2 * half + 1) / (2 * half + 1)
    smooth = np.stack([np.convolve(padded[:, i], kernel, mode="valid") for i in range(3)], 1)
    smooth[0], smooth[-1] = dense[0], dense[-1]
    seg = np.linalg.norm(np.diff(smooth, axis=0), axis=1)
    s = np.concatenate([[0], np.cumsum(seg)])
    count = max(2, int(np.ceil(s[-1] / step_m)) + 1)
    out_s = np.linspace(0, s[-1], count)
    return np.stack([np.interp(out_s, s, smooth[:, i]) for i in range(3)], 1)


@dataclass
class CoronaryScene:
    spec: CoronarySpec
    pericardium: object
    tubes: list
    attach: list  # per tube: (triangle (K,), barycentric (K, 3), offset_m (K,)) tensors
    landmarks: dict
    summary: dict


def build_coronaries(parts, reference_positions, spec, pericardium=None):
    """Routes, attachments and tubes in the reference configuration."""
    device = parts.cells.device
    ref = device_positions(reference_positions, device)
    if pericardium is None:
        from cardioforger.anatomy.pericardium import fat_prior_spec

        pericardium = build_pericardium(parts, ref, fat_prior_spec())
    surface, grooves = pericardium.surface, pericardium.grooves
    x = ref.cpu().numpy()
    epi = surface.vertex_ids.cpu().numpy()
    tri = surface.triangles.cpu().numpy()
    labels, cells = parts.labels.cpu().numpy(), parts.cells.cpu().numpy()
    anchors, axes, _ = vessels.find_anchors(parts, ref, 0.0025)
    aorta = anchors["aortic_outlet"]
    superior, posterior = axes["superior"], axes["posterior"]
    # distances (m) from epicardial vertices to the grooves
    iv = grooves.iv_m.cpu().numpy()[epi]
    myo_vertex = np.zeros(len(x), bool)
    myo_vertex[cells[np.isin(labels, mesh_parts.MYOCARDIUM_LABELS)].reshape(-1)] = True
    cavity = {k: np.unique(v.cpu().numpy()) for k, v in parts.cavity_triangles.items()}
    trees = {k: cKDTree(x[v]) for k, v in cavity.items()}
    near = {}
    for label in (36, 37):
        verts = np.unique(cells[labels == label])
        near[label] = {k: trees[k].query(x[verts])[0].min() for k in ("LV", "RV")}
    left_label = min(near, key=lambda lab: near[lab]["LV"] - near[lab]["RV"])
    right_label = 36 if left_label == 37 else 37
    offset = (
        pericardium.spec.av_locus_offset_m
        if spec.av_ring_offset_m is None
        else spec.av_ring_offset_m
    )
    av = {
        "av_left": np.maximum(
            _ring_distance(x, epi, labels, cells, left_label, myo_vertex) - offset, 0
        ),
        "av_right": np.maximum(
            _ring_distance(x, epi, labels, cells, right_label, myo_vertex) - offset, 0
        ),
    }
    dist = {"iv": iv, **av}
    sigma = {
        "iv": spec.groove_cost["iv_sigma_m"],
        "av_left": spec.groove_cost["av_sigma_m"],
        "av_right": spec.groove_cost["av_sigma_m"],
    }
    # landmarks (compact epicardial indices)
    xe = x[epi]
    sup, post = xe @ superior, xe @ posterior
    anterior = post < post.mean()
    band = spec.landmark_band_m

    def pick(mask, score, name):
        index = np.nonzero(mask)[0]
        if len(index) == 0:
            raise ValueError(f"No epicardial vertex qualifies for landmark {name!r}")
        return int(index[np.argmax(score[index])])

    iv_anterior = (iv < band) & anterior
    landmarks = {
        "bifurcation": pick(iv_anterior, sup, "bifurcation"),
        "apex": pick(iv_anterior, -sup, "apex"),
        "left_av_posterior": pick(av["av_left"] < band, post, "left_av_posterior"),
    }
    # ostia: points on the outer surface of the aortic stub
    stub = aorta.stub_points
    axis = aorta.direction
    root_centre, root_radius, root_record = aorta.centre, aorta.radius_m, None
    long_root = None
    if getattr(parts, "native_arterial_lumens", None):  # a lumen that runs on beyond the root
        from cardioforger.anatomy.aortic_root import long_root_frame

        long_root = long_root_frame(x, parts.native_arterial_lumens["aortic"])
    if long_root is not None:
        stub, axis = long_root["stub_points"], long_root["axis"]
        root_centre, root_radius = long_root["centre"], long_root["radius_m"]
        root_record = long_root["record"]
    proj = stub @ axis
    proximal = stub[proj <= proj.min() + 0.0025].mean(0)
    ostia = {}
    for side, spec_o in spec.ostia.items():
        centre = proximal + spec_o["height_fraction"] * (root_centre - proximal)
        toward = sum(float(w) * axes[a] for a, w in spec_o["toward"].items())
        toward = tubes.orthogonal_unit(toward, axis)
        ostia[f"{side}_ostium"] = centre + root_radius * toward
    tree = cKDTree(xe)
    right_start = int(tree.query(ostia["right_ostium"])[1])
    posterior_side = post > post.mean()
    landmarks["right_av_anterior"] = pick(
        (av["av_right"] < band) & ~posterior_side,
        -np.linalg.norm(xe - xe[right_start], axis=1),
        "right_av_anterior",
    )
    crux_score = -(av["av_right"] + iv)
    landmarks["crux"] = pick(posterior_side, crux_score, "crux")
    mid = 0.5 * (sup[landmarks["crux"]] + sup[landmarks["apex"]])
    landmarks["pda_end"] = pick((iv < band) & posterior_side, -np.abs(sup - mid), "pda_end")
    # graph and routes
    edges = np.concatenate([tri[:, [0, 1]], tri[:, [1, 2]], tri[:, [2, 0]]])
    lookup = np.full(len(x), -1)
    lookup[epi] = np.arange(len(epi))
    ei = lookup[edges]
    length = np.linalg.norm(xe[ei[:, 0]] - xe[ei[:, 1]], axis=1)
    weight = spec.groove_cost["weight"]
    cap = spec.groove_cost["cap"]

    def route(source, target, cost):
        d = 0.5 * (dist[cost][ei[:, 0]] + dist[cost][ei[:, 1]])
        w = length * (1 + weight * np.minimum((d / sigma[cost]) ** 2, cap))
        graph = coo_matrix((w, (ei[:, 0], ei[:, 1])), shape=(len(epi), len(epi))).tocsr()
        _, pred = dijkstra(graph, directed=False, indices=source, return_predecessors=True)
        if pred[target] < 0 and source != target:
            raise ValueError("The epicardial surface has no route between two landmarks")
        path = [target]
        while path[-1] != source:
            path.append(int(pred[path[-1]]))
        return path[::-1]

    positions_t = ref
    triangles_t = surface.triangles
    fat_t = pericardium.fat_m
    tube_list, attach, built, notes = [], [], {}, {}
    for name, vessel in spec.vessels.items():
        origin = vessel["origin"]
        if origin in OSTIA:
            start_point = ostia[origin]
            current = int(tree.query(start_point)[1])
            prefix = [start_point]
            notes[name] = {"ostium_gap_m": float(np.linalg.norm(start_point - xe[current]))}
        else:
            current = built[origin]["end_vertex"]
            prefix = []
            notes[name] = {}
        vertices = [current]
        for landmark, cost in vessel["legs"]:
            vertices += route(vertices[-1], landmarks[landmark], cost)[1:]
        polyline = np.array(prefix + [xe[v] for v in vertices])
        controls = _smooth_resample(polyline, spec.smoothing_window_m, spec.control_step_m)
        if origin not in OSTIA:  # continue exactly from the parent's last control point
            controls = np.vstack([built[origin]["last_control"], controls[1:]])
        pts = torch.as_tensor(controls, dtype=torch.float64, device=device)
        tri_id, bary, _gap = project_to_surface(pts, triangles_t, positions_t)
        corners = triangles_t[tri_id]
        base = (bary[..., None] * positions_t[corners]).sum(1)
        normal = (bary[..., None] * surface.normals[corners]).sum(1)
        normal = tubes.unit(normal)
        fat = (bary * fat_t[corners]).sum(1)
        lift = torch.clamp(spec.offset_fraction * fat, min=spec.min_offset_m)
        if origin in OSTIA:  # the first control keeps its measured offset from the surface
            lift[0] = ((pts[0] - base[0]) * normal[0]).sum()
        elif origin in built:
            lift[0] = built[origin]["last_lift"]
            tri_id[0], bary[0] = built[origin]["last_attach"]
        world = base + lift[:, None] * normal
        seg = (world[1:] - world[:-1]).norm(dim=1)
        s = torch.cat([seg.new_zeros(1), torch.cumsum(seg, 0)])
        r0, r1 = vessel["radius_m"]
        radius = r0 + (r1 - r0) * s / s[-1]
        tube = tubes.Tube(
            name, "scene:coronary_lumen", "scene:coronary_wall", world, s, radius, vessel["wall_m"]
        )
        tube_list.append(tube)
        attach.append((tri_id, bary, lift))
        built[name] = {
            "end_vertex": vertices[-1],
            "last_control": controls[-1],
            "last_lift": lift[-1].clone(),
            "last_attach": (tri_id[-1].clone(), bary[-1].clone()),
        }
        notes[name].update(
            {
                "vertices": len(vertices),
                "length_m": float(s[-1]),
                "mean_lift_m": float(lift.mean()),
                "controls": len(controls),
            }
        )
    summary = {
        "landmarks_m": {k: xe[v].tolist() for k, v in landmarks.items()},
        "ostia_m": {k: v.tolist() for k, v in ostia.items()},
        "left_av_ring_label": left_label,
        "right_av_ring_label": right_label,
        "vessels": notes,
    }
    if (
        root_record is not None
    ):  # only a long native aortic lumen has one: the default's is unchanged
        summary["ostium_root"] = root_record
    return CoronaryScene(spec, pericardium, tube_list, attach, landmarks, summary)


class CoronaryLayer(tubes.TubeSceneLayer):
    """Coronary arteries as a scene layer (``SceneLayer`` protocol of ``imaging.scene.layer``)."""

    name = "coronary_arteries"
    part_names = mesh_parts.CORONARY_PART_NAMES
    writable_lumen = (
        "background",
        "60",
        "61",
        "scene:epicardial_fat",
        "scene:pericardial_fluid",
    )
    writable_wall = writable_lumen

    def __init__(self, scene: CoronaryScene, mesh_identity, node_count):
        self.scene = scene
        self.tubes = scene.tubes
        self.mesh_identity = mesh_identity
        self.node_count = int(node_count)
        spec = scene.spec
        self.paint_step_m = spec.paint_step_m
        self.interface_step_m = spec.interface_step_m
        self.ring_points = spec.ring_points
        self.spec = spec.to_dict()
        self.surface = scene.pericardium.surface
        self.plaque = {}
        for entry in spec.plaque:
            self.plaque.setdefault(entry["vessel"], []).append(
                (entry["s_m"], entry["s_m"] + entry["length_m"], entry["thickness_m"])
            )
        self.identity = tubes.digest(
            {
                "layer": self.name,
                "spec": self.spec,
                "mesh": mesh_identity,
                "pericardium": scene.pericardium.spec.to_dict(),
            }
        )

    @classmethod
    def build(cls, parts, reference_positions, spec_path=None, pericardium=None):
        """``pericardium`` is a ``PericardiumScene`` or a ``PericardiumLayer`` (reused for the
        surface, grooves and fat thickness); default: the canonical envelope fat prior."""
        if spec_path is not None and json.loads(Path(spec_path).read_text()).get("format") in (
            "prepared-coronary-tree-v1",
            "prepared-coronary-tree-v2",
        ):
            from cardioforger.imaging.scene.coronary_tree import CoronaryTreeLayer

            return CoronaryTreeLayer.build(parts, reference_positions, spec_path)
        pericardium = getattr(pericardium, "scene", pericardium)
        spec = load_coronary_spec(spec_path)
        scene = build_coronaries(parts, reference_positions, spec, pericardium)
        return cls(scene, parts.mesh_identity, parts.node_count)

    def scatterers(self, density_per_mm3, seed):
        cloud = super().scatterers(density_per_mm3, seed)
        cloud.rf_record_radius_bound = self.rf_record_radius_bound
        return cloud

    def rf_record_radius_bound(self, frames, origin, selection=None, *, motion_reach=None):
        """Bound attached control bases and normal lifts without constructing normals."""
        tensors = (
            self.surface.triangles,
            *(value for row in self.scene.attach for value in row),
            *(tube.radius for tube in self.tubes),
        )
        try:
            key = (
                tuple((id(value), value._version) for value in tensors),
                tuple(tube.wall_m for tube in self.tubes),
            )
        except RuntimeError:
            key = None
        held = getattr(self, "_rf_attachment_bound_data", None)
        if key is not None and held is not None and held[0] == key:
            corners, host_corners, bary, lift, offsets, coefficients = held[1:]
        else:
            corners = torch.cat(
                [self.surface.triangles[tri_id] for tri_id, _, _ in self.scene.attach]
            )
            host_corners = corners.detach().cpu().numpy()
            bary = torch.cat([bary for _, bary, _ in self.scene.attach])
            lift = torch.cat([lift.abs() for _, _, lift in self.scene.attach])
            offsets = torch.cat(
                [
                    torch.full_like(lift, 12 * (tube.radius.max() + tube.wall_m))
                    for (_, _, lift), tube in zip(self.scene.attach, self.tubes, strict=True)
                ]
            )
            coefficients = torch.stack(
                (
                    bary.abs().sum(1).max(),
                    (bary.sum(1) - 1).abs().max(),
                    lift.max(),
                    offsets.max(),
                    corners.min().double(),
                    corners.max().double(),
                )
            ).tolist()
            if key is not None:
                self._rf_attachment_bound_data = (
                    key,
                    corners,
                    host_corners,
                    bary,
                    lift,
                    offsets,
                    coefficients,
                )
        native_radius = getattr(motion_reach, "native_vertex_radius", None)
        if len(frames) == 1 and native_radius is not None:

            def compute():
                coefficient, row_error, maximum_lift, maximum_offset, first, last = coefficients
                if first < -len(frames[0].positions_m) or last >= len(frames[0].positions_m):
                    return None
                extent, camera_radius = native_radius_and_origin(motion_reach, origin)
                if not all(math.isfinite(v) for v in (*coefficients, extent, camera_radius)):
                    return None
                # base-origin = sum b*(vertex-origin) + (sum b-1)*origin.
                value = max(
                    camera_radius,
                    1.25 * (coefficient * extent + row_error * camera_radius + maximum_lift)
                    + maximum_offset,
                )
                if not math.isfinite(value) or value > 10:
                    return None
                return math.nextafter(value + 1e-6, math.inf)

            memoize = getattr(motion_reach, "memoize_bound", None)
            return compute() if memoize is None else memoize(self, compute)
        values = [torch.as_tensor(origin).norm()]  # interface zero padding
        for frame in frames:
            if isinstance(frame.positions_m, torch.Tensor):
                vertices = device_positions(frame.positions_m, self.device)[corners]
            else:
                # Read identical FP64 coordinates, transferring attachment corners
                # rather than the complete native mesh for this bound alone.
                selected = np.asarray(frame.positions_m, dtype=np.float64)[host_corners]
                vertices = torch.as_tensor(selected, device=self.device)
            base = (bary[..., None] * vertices).sum(1)
            control_radius = (base - origin).norm(dim=1) + lift
            # Unit normal lifts, Catmull-Rom Lebesgue1.25, then the same
            # conservative minimal-frame tube offset as the tree provider.
            values.append((1.25 * control_radius + offsets).max())
        result = float(torch.stack(values).max())
        if not math.isfinite(result) or result > 10:
            return None
        return math.nextafter(result + 1e-6, math.inf)

    def controls(self, frame):
        positions = device_positions(frame.positions_m, self.device)
        normals = vertex_normals(self.surface.triangles, positions, self.surface.node_count)
        out = []
        for tri_id, bary, lift in self.scene.attach:
            corners = self.surface.triangles[tri_id]
            base = (bary[..., None] * positions[corners]).sum(1)
            normal = tubes.unit((bary[..., None] * normals[corners]).sum(1))
            out.append(base + lift[:, None] * normal)
        return out

    def metadata(self):
        return {
            "name": self.name,
            "identity": self.identity,
            "spec": self.spec,
            "spec_sha256": self.scene.spec.sha256,
            "attachment_fat_prior": self.scene.pericardium.spec.to_dict(),
            "parts": list(self.part_names),
            "epicardial_outside_role": self.epicardial_outside_role,
            "summary": self.scene.summary,
            "tubes": self.tube_summary(),
            "writable": list(self.writable_lumen),
        }
