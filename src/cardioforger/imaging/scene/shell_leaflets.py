"""Accepted physical shell geometry shared by voxel and acoustic image formation.

Open triangles retain shape and recorded finite tissue thickness. An explicit imaging thickness
floor remains available for reference comparisons. No enclosed-volume fill or independent opening
waveform is introduced. Acoustic/CT/MR properties remain priors.
"""

import hashlib
import json
from collections.abc import Callable
from dataclasses import dataclass, field, replace
from functools import partial

import numpy as np
import torch

from cardioforger.imaging import parts as mesh_parts
from cardioforger.imaging.scene.layer import LayerInterface, LayerScatterers, Scene
from cardioforger.imaging.scene.paint import closest_point_barycentric
from cardioforger.valves.shell_frames import ShellSurface

PARTS = {
    "aortic": "scene:aortic_leaflet",
    "mitral": "scene:mitral_leaflet",
    "tricuspid": "scene:tricuspid_leaflet",
    "pulmonary": "scene:pulmonary_leaflet",
}
PAIR_BUDGET = 262144
DEFAULT_IMAGING_LEAFLET_THICKNESS_M = None
DEFAULT_IMAGING_LEAFLET_THICKNESS_MM = (
    0.0
    if DEFAULT_IMAGING_LEAFLET_THICKNESS_M is None
    else DEFAULT_IMAGING_LEAFLET_THICKNESS_M * 1000
)
# Native attachment tissue retains ownership where the display floor expands a leaflet.
LEAFLET_PROTECTED_PART_IDS = (30, 31, 32, 33, 39, 40, 41, 42, 2305, 2402, 2501)


def imaging_shell_surface(
    surface, minimum_thickness_m=DEFAULT_IMAGING_LEAFLET_THICKNESS_M, *, thickness_m=None
):
    """Imaging-only finite thickness; accepted mechanics arrays remain immutable.

    None (the default) retains each triangle's recorded finite tissue thickness.
    A positive floor is explicit visibility geometry, not an anatomical measurement.
    """
    if thickness_m is not None:
        if not np.isfinite(thickness_m) or thickness_m <= 0:
            raise ValueError("Imaging leaflet thickness must be finite and positive")
        return replace(
            surface,
            triangle_thickness_m=np.full_like(surface.triangle_thickness_m, thickness_m),
            provenance={
                **surface.provenance,
                "imaging_thickness_m": thickness_m,
                "recorded_thickness_m_range": [
                    float(np.min(surface.triangle_thickness_m)),
                    float(np.max(surface.triangle_thickness_m)),
                ],
                "thickness_policy": "explicit imaging thickness; mechanics unchanged",
            },
        )
    if minimum_thickness_m is None:
        return surface
    if not np.isfinite(minimum_thickness_m) or minimum_thickness_m <= 0:
        raise ValueError("Imaging leaflet minimum thickness must be finite and positive")
    original = np.asarray(surface.triangle_thickness_m)
    if np.all(original >= minimum_thickness_m):
        return surface
    return replace(
        surface,
        triangle_thickness_m=np.maximum(original, minimum_thickness_m),
        provenance={
            **surface.provenance,
            "imaging_minimum_thickness_m": minimum_thickness_m,
            "recorded_thickness_m_range": [float(original.min()), float(original.max())],
            "thickness_policy": "requested imaging floor; mechanics unchanged",
        },
    )


def thin_surface_contains(points, triangles, thickness, *, backend="auto"):
    """Exact Euclidean distance; ``torch`` retains the bounded reference path."""
    if backend not in ("auto", "torch", "fused"):
        raise ValueError("backend must be auto, torch or fused")
    eligible = points.is_cuda and all(
        x.device == points.device
        and x.dtype in (torch.float32, torch.float64)
        and not x.requires_grad
        for x in (points, triangles, thickness)
    )
    if backend == "fused" and not eligible:
        raise ValueError("fused shell occupancy needs CUDA float tensors on one device")
    if backend != "torch" and eligible:
        from cardioforger.imaging.scene.shell_occupancy_cuda import contains

        return contains(points, triangles, thickness)
    return _thin_surface_contains_torch(points, triangles, thickness)


def _thin_surface_contains_torch(points, triangles, thickness):
    """Original bounded-pair implementation, including its global candidate box."""
    occupied = torch.zeros(len(points), dtype=torch.bool, device=points.device)
    if not len(points) or not len(triangles):
        return occupied
    reach = thickness.max() / 2
    candidates = torch.nonzero(
        (
            (points >= triangles.amin((0, 1)) - reach) & (points <= triangles.amax((0, 1)) + reach)
        ).all(1)
    ).flatten()
    if not len(candidates):
        return occupied
    for rows in candidates.split(512):
        p = points[rows, None].double()
        hit = torch.zeros(len(rows), dtype=torch.bool, device=points.device)
        size = max(1, PAIR_BUDGET // len(rows))
        for start in range(0, len(triangles), size):
            tri = triangles[start : start + size].double()
            bary = closest_point_barycentric(p, tri[None, :, 0], tri[None, :, 1], tri[None, :, 2])
            closest = (bary[..., None] * tri[None]).sum(-2)
            distance2 = ((p - closest) ** 2).sum(-1)
            hit |= (distance2 <= (thickness[start : start + size][None] / 2) ** 2).any(1)
        occupied[rows] = hit
    return occupied


class RecordShellSource:
    """Accepted shells of a ``BeatRecord``: world metres, already registered by the record.

    Imaging reads the record's world shells here. Geometry (triangles, thickness, chord edges)
    is the record's static shell table; vertices and mitral chord anchors are the frame's
    ``shell_<valve>_position_m`` / ``shell_mitral_chord_anchor_m``. A step whose shell
    fields are ``None`` (no shell sample, e.g. the resumed first state of an older run)
    is rejected, never filled.
    """

    coordinate_system = "world"

    def __init__(self, record):
        self.record = record
        self.physical_configuration = {}  # the record has none; anchors absent if following
        static = record.static
        self.valve_names = tuple(n for n in PARTS if n in static.shells)
        if not self.valve_names:
            raise ValueError("The beat record holds no accepted shell geometry")
        self.static = static.shells
        times = np.asarray(record.times)
        try:  # unified layout: exact per-step validity
            valid = np.asarray(record.series("shell_valid"), dtype=bool)
            times = times[valid]
        except KeyError:  # older layout: validity is only known per frame (sample checks it)
            pass
        self.times_s = times
        self.provenance = {
            "beat_record": str(getattr(record, "run", "")),
            "layout": record.layout,
            "coordinate_system": "world",
        }
        self._cached = (None, None)

    def _beat(self, index):
        if self._cached[0] != index:
            self._cached = (index, self.record.frame(index))
        return self._cached[1]

    def _surfaces_at(self, index, time_s, sampling, source_times, frame=None):
        frame = self._beat(index) if frame is None else frame
        surfaces = []
        for name in self.valve_names:
            vertices = getattr(frame, f"shell_{name}_position_m")
            if vertices is None:
                raise ValueError(f"No accepted shell sample at {time_s:.9f} s")
            anchors = getattr(frame, f"shell_{name}_chord_anchor_m", None)
            shell = self.static[name]
            surfaces.append(
                ShellSurface(
                    name,
                    float(time_s),
                    np.asarray(vertices),
                    shell.triangles,
                    shell.triangle_thickness_m,
                    np.zeros((0, 3)) if anchors is None else np.asarray(anchors),
                    shell.chords,
                    {
                        **self.provenance,
                        "sampling": sampling,
                        "source_times_s": source_times,
                    },
                )
            )
        return tuple(surfaces), frame

    def sample(self, time_s, positions_m, *, policy="exact", source_frame=None):
        if policy not in ("exact", "linear") or not np.isfinite(time_s):
            raise ValueError("Shell sampling needs finite time and exact/linear policy")
        times = np.asarray(self.record.times)
        nearest = int(np.argmin(abs(times - time_s)))
        if abs(times[nearest] - time_s) <= 1e-9:
            surfaces, frame = self._surfaces_at(
                nearest,
                times[nearest],
                "exact",
                [float(times[nearest])] * 2,
                frame=source_frame
                if source_frame is not None and source_frame.index == nearest
                else None,
            )
            if not np.array_equal(np.asarray(positions_m), frame.position):
                raise ValueError(
                    "Myocardial frame differs from actual accepted shell source trajectory"
                )
            return surfaces
        upper = int(np.searchsorted(times, time_s))
        lower = upper - 1
        if policy == "exact" or lower < 0 or upper == len(times):
            raise ValueError(f"No accepted shell sample at {time_s:.9f} s ({policy})")
        weight = (time_s - times[lower]) / (times[upper] - times[lower])
        low, _ = self._surfaces_at(lower, time_s, "", [])
        high, _ = self._surfaces_at(upper, time_s, "", [])
        span = [float(times[lower]), float(times[upper])]
        return tuple(
            ShellSurface(
                a.name,
                float(time_s),
                (1 - weight) * a.vertices_m + weight * b.vertices_m,
                a.triangles,
                a.triangle_thickness_m,
                (1 - weight) * a.chord_anchors_m + weight * b.chord_anchors_m
                if len(a.chord_anchors_m) == len(b.chord_anchors_m)
                else a.chord_anchors_m,
                a.chord_edges,
                {**a.provenance, "sampling": "linear-world-geometry", "source_times_s": span},
            )
            for a, b in zip(low, high, strict=True)
        )


@dataclass
class TensorShellScatterers(LayerScatterers):
    """The archival cloud plus fixed draws for independent tensor shell geometry."""

    tensor_samples: tuple = ()
    radius_bound: Callable | None = field(default=None, kw_only=True)

    def rf_record_radius_bound(self, frames, origin, *, selection=None, motion_reach=None):
        if self.radius_bound is None:
            return None
        return self.radius_bound(frames, origin, motion_reach=motion_reach)

    def move_vertices(self, vertices_by_name):
        """Same sampled triangle/barycentric/normal-offset law on tensor vertices.

        These are independent acoustic shell coordinates at one accepted endpoint;
        this does not differentiate the archived mechanical shell trajectory.
        """
        clouds = []
        for name, triangles, face, barycentric, offset_m in self.tensor_samples:
            vertices = vertices_by_name[name]
            ids = torch.as_tensor(triangles[face], dtype=torch.long, device=vertices.device)
            bary = vertices.new_tensor(barycentric)
            offset = vertices.new_tensor(offset_m)
            tri = vertices[ids]
            normal = torch.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0], dim=1)
            normal = normal / normal.norm(dim=1, keepdim=True).clamp_min(1e-30)
            clouds.append((tri * bary[..., None]).sum(1) + normal * offset[:, None])
        return torch.cat(clouds)


class AcceptedShellLayer:
    name = "accepted_shell_leaflets"
    part_names = tuple(PARTS.values())
    epicardial_outside_role = None

    def __init__(
        self,
        source,
        reference_frame,
        device,
        *,
        hollow_rings=False,
        minimum_thickness_m=DEFAULT_IMAGING_LEAFLET_THICKNESS_M,
        thickness_m_by_valve=None,
    ):
        self.source, self.device = source, device
        self.thickness_m_by_valve = dict(thickness_m_by_valve or {})
        if set(self.thickness_m_by_valve) - set(PARTS):
            raise ValueError("Unknown valve in imaging thickness override")
        if any(
            isinstance(value, bool) or not np.isfinite(value) or value <= 0
            for value in self.thickness_m_by_valve.values()
        ):
            raise ValueError("Imaging leaflet thickness must be finite and positive")
        self.minimum_thickness_m = minimum_thickness_m
        self.reference_frame = reference_frame
        self.reference = self._surfaces(reference_frame)
        self.part_names = tuple(PARTS[surface.name] for surface in self.reference)
        self.material_role_overrides = {
            mesh_parts.SHELL_PASSAGE_LABELS[s.name]: "blood"
            for s in self.reference
            if s.name in mesh_parts.SHELL_PASSAGE_LABELS and not hollow_rings
        }
        self.part_names += tuple(f"lumen:{label}" for label in self.material_role_overrides)
        self.provenance = [surface.provenance for surface in self.reference]
        payload = {
            "source": self.provenance,
            "imaging_minimum_thickness_m": self.minimum_thickness_m,
            "times_s": source.times_s.tolist(),
            "mesh_identity": reference_frame.mesh_identity,
            "reference_frame": reference_frame.source_identity,
        }
        if self.thickness_m_by_valve:
            payload["imaging_thickness_m_by_valve"] = self.thickness_m_by_valve
        if hollow_rings:
            payload["native_hollow_rings"] = True
        self.identity = hashlib.sha256(
            json.dumps(payload, sort_keys=True, default=str).encode()
        ).hexdigest()

    def _surfaces(self, frame):
        return tuple(
            imaging_shell_surface(
                s, self.minimum_thickness_m, thickness_m=self.thickness_m_by_valve.get(s.name)
            )
            for s in self._recorded_surfaces(frame)
        )

    def _recorded_surfaces(self, frame):
        saved = getattr(frame, "_source_frame", None)
        if isinstance(self.source, RecordShellSource) and saved is not None:
            record, original = saved
            if record() is self.source.record and original.time_s == frame.time_s:
                return self.source.sample(
                    frame.time_s, frame.positions_m, policy="exact", source_frame=original
                )
        return self.source.sample(frame.time_s, frame.positions_m, policy="exact")

    def _geometry(self, surface, device):
        vertices = torch.tensor(np.array(surface.vertices_m), dtype=torch.float64, device=device)
        faces = torch.tensor(np.array(surface.triangles), dtype=torch.long, device=device)
        thickness = torch.tensor(
            np.array(surface.triangle_thickness_m), dtype=torch.float64, device=device
        )
        return vertices, faces, thickness

    def solid_occupancy(self, points_m, frame, *, backend="auto"):
        occupied = torch.zeros(len(points_m), dtype=torch.bool, device=points_m.device)
        for surface in self._surfaces(frame):
            vertices, faces, thickness = self._geometry(surface, points_m.device)
            occupied |= thin_surface_contains(points_m, vertices[faces], thickness, backend=backend)
        return occupied

    def material_at(self, points_m, frame, base_part_id, *, backend="auto"):
        result = base_part_id.clone()
        for label in self.material_role_overrides:
            result[result == label] = mesh_parts.PROXY_ID_OFFSET + label
        protected = torch.isin(result, result.new_tensor(LEAFLET_PROTECTED_PART_IDS))
        for surface in self._surfaces(frame):
            vertices, faces, thickness = self._geometry(surface, points_m.device)
            hit = thin_surface_contains(points_m, vertices[faces], thickness, backend=backend)
            result[hit & ~protected] = mesh_parts.part_ids()[PARTS[surface.name]]
        return result

    def paint(self, part_id, grid, frame):
        painted = part_id.clone()
        for label in self.material_role_overrides:
            painted[painted == label] = mesh_parts.PROXY_ID_OFFSET + label
        counts = {}
        for surface in self._surfaces(frame):
            name = PARTS[surface.name]
            vertices, faces, thickness = self._geometry(surface, part_id.device)
            if (
                np.isfinite(surface.vertices_m).all()
                and np.isfinite(surface.triangle_thickness_m).all()
            ):
                # The surface is enclosed by its vertex bounds dilated by half
                # its thickness. Rigid rotation preserves the dilation radius.
                xyz = (np.asarray(surface.vertices_m) - grid.origin_m) @ np.asarray(grid.rotation)
                reach = np.max(surface.triangle_thickness_m) / 2
                low = np.maximum(
                    0, np.floor((xyz.min(0) - reach) / grid.spacing_m - 0.5).astype(int) - 1
                )
                high = np.minimum(
                    grid.shape, np.ceil((xyz.max(0) + reach) / grid.spacing_m - 0.5).astype(int) + 2
                )
                axes = [
                    torch.arange(int(a), int(b), device=part_id.device, dtype=torch.float64)
                    for a, b in zip(low, np.maximum(low, high), strict=True)
                ]
                ijk = torch.stack(torch.meshgrid(*axes, indexing="ij"), -1).reshape(-1, 3)
                points = grid.to_world((ijk + 0.5) * grid.spacing_m)
                linear = (ijk[:, 0].long() * grid.shape[1] + ijk[:, 1].long()) * grid.shape[
                    2
                ] + ijk[:, 2].long()
            else:
                points = grid.world_centres(part_id.device).reshape(-1, 3)
                linear = torch.arange(len(points), device=part_id.device)
            mask = thin_surface_contains(points, vertices[faces], thickness)
            protected = torch.isin(
                painted.reshape(-1)[linear], painted.new_tensor(LEAFLET_PROTECTED_PART_IDS)
            )
            mask &= ~protected
            painted.reshape(-1)[linear[mask]] = mesh_parts.part_ids()[name]
            counts[name] = int(mask.sum().item())
        return painted, counts

    def interfaces(self, frame):
        interfaces = []
        for surface in self._surfaces(frame):
            vertices, faces, _ = self._geometry(surface, self.device)
            interfaces.append(
                LayerInterface(f"{surface.name}:leaflet", vertices, faces, "blood", "connective")
            )
        return interfaces

    def rf_record_radius_bound(
        self, frames, origin, *, selection=None, motion_reach=None, normal_offset_m=0.0
    ):
        """Bound recorded shell vertices and scatterers drawn within their thickness."""
        proof = self._recorded_radius_proof(frames, origin, motion_reach)
        if proof is None or not 0 <= normal_offset_m < 1e6:
            return None
        # Barycentric samples lie on the triangle before the normal offset.
        # Three offset magnitudes bound the normal displacement with roundoff.
        return proof[0] + 3 * normal_offset_m

    def rf_record_anchor_radius_bound(self, frames, origin, valve, *, motion_reach=None):
        """Share the validated saved anchor envelope with attached tissue proofs."""
        proof = self._recorded_radius_proof(frames, origin, motion_reach)
        return None if proof is None else proof[1].get(valve)

    def _recorded_radius_proof(self, frames, origin, motion_reach):
        memoize = getattr(motion_reach, "memoize_bound", None)
        if memoize is None:
            return self._recorded_geometry_radius_bounds(frames, origin)
        return memoize(self, lambda: self._recorded_geometry_radius_bounds(frames, origin))

    def _recorded_geometry_radius_bounds(self, frames, origin):
        if type(self.source) is not RecordShellSource or not frames or origin.shape != (3,):
            return None
        centre = np.asarray(origin.tolist(), dtype=np.float64)
        reference_shapes = {surface.name: surface.vertices_m.shape for surface in self.reference}
        reference_anchor_shapes = {
            surface.name: np.asarray(surface.chord_anchors_m).shape for surface in self.reference
        }
        extent = 0.0
        anchors = {}
        scale = float(np.max(np.abs(centre))) + 1.0
        for frame in frames:
            # Keep exact-clock and myocardial-frame validation from the renderer.
            for surface in self._surfaces(frame):
                vertices = np.asarray(surface.vertices_m, dtype=np.float64)
                if vertices.shape != reference_shapes[surface.name] or not vertices.size:
                    return None
                local_scale = float(np.max(np.abs(vertices)))
                if not np.isfinite(local_scale) or scale + local_scale > 1e6:
                    return None
                radius = float(np.max(np.linalg.norm(vertices - centre, axis=1)))
                margin = 64 * np.finfo(np.float64).eps * (scale + local_scale)
                extent = max(extent, radius + margin)
                points = np.asarray(surface.chord_anchors_m, dtype=np.float64)
                anchor = None
                if (
                    points.shape == reference_anchor_shapes[surface.name]
                    and points.shape == (len(surface.chord_edges), 3)
                    and points.size
                ):
                    local = float(np.max(np.abs(points)))
                    value = float(np.max(np.linalg.norm(points - centre, axis=1)))
                    if np.isfinite(local) and np.isfinite(value) and scale + local <= 1e6:
                        anchor = value + 64 * np.finfo(np.float64).eps * (scale + local)
                # An invalid or missing anchor packet invalidates only that
                # valve's attached-family proof, including across endpoints.
                previous = anchors.get(surface.name, 0.0)
                anchors[surface.name] = (
                    None if previous is None or anchor is None else max(previous, anchor)
                )
        return (extent, anchors) if np.isfinite(extent) and np.isfinite(scale) else None

    def tensor_vertices(self, frame):
        """Verify the accepted source once, then expose its independent world vertices."""
        return {
            surface.name: self._geometry(surface, self.device)[0]
            for surface in self._surfaces(frame)
        }

    def tensor_interfaces(self, vertices_by_name):
        """Fixed shell topology and continuous independent endpoint world geometry."""
        return [
            LayerInterface(
                f"{surface.name}:leaflet",
                vertices_by_name[surface.name],
                torch.as_tensor(surface.triangles.copy(), dtype=torch.long, device=self.device),
                "blood",
                "connective",
            )
            for surface in self.reference
        ]

    def scatterers(self, density_per_mm3, seed):
        rng = np.random.default_rng(seed)
        samples, ids, counts = [], [], {}
        for surface in self.reference:
            xyz = surface.vertices_m[surface.triangles]
            area = (
                np.linalg.norm(np.cross(xyz[:, 1] - xyz[:, 0], xyz[:, 2] - xyz[:, 0]), axis=1) / 2
            )
            volume = area * surface.triangle_thickness_m
            count = round(volume.sum() * 1e9 * density_per_mm3)
            face = rng.choice(len(area), count, p=volume / volume.sum())
            uv = rng.random((count, 2))
            uv[uv.sum(1) > 1] = 1 - uv[uv.sum(1) > 1]
            bary = np.column_stack((1 - uv.sum(1), uv))
            offset = (rng.random(count) - 0.5) * surface.triangle_thickness_m[face]
            samples.append((surface.name, face, bary, offset))
            name = PARTS[surface.name]
            counts[name] = count
            ids.extend([mesh_parts.part_ids()[name]] * count)

        def move(frame):
            current = {s.name: s for s in self._surfaces(frame)}
            clouds = []
            for name, face, bary, offset in samples:
                surface = current[name]
                tri = surface.vertices_m[surface.triangles[face]]
                normal = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
                normal /= np.maximum(np.linalg.norm(normal, axis=1, keepdims=True), 1e-30)
                clouds.append((tri * bary[..., None]).sum(1) + normal * offset[:, None])
            return torch.tensor(np.concatenate(clouds), dtype=torch.float64, device=self.device)

        reference_triangles = {s.name: s.triangles for s in self.reference}
        offset_m = np.max(
            [np.max(np.abs(offset), initial=0.0) for _, _, _, offset in samples], initial=0.0
        )
        return TensorShellScatterers(
            torch.tensor(ids, dtype=torch.int32, device=self.device),
            counts,
            seed,
            move,
            tensor_samples=tuple(
                (name, reference_triangles[name], face, bary, offset)
                for name, face, bary, offset in samples
            ),
            radius_bound=partial(self.rf_record_radius_bound, normal_offset_m=offset_m),
        )

    def metadata(self):
        return {
            "name": self.name,
            "identity": self.identity,
            "parts": self.part_names,
            "clock": "exact accepted shell and myocardial frame; no extrapolation",
            "occupancy": "Euclidean triangle distance <= imaging thickness/2; centre sampled",
            "imaging_minimum_thickness_m": self.minimum_thickness_m,
            "protected_attachment_part_ids": list(LEAFLET_PROTECTED_PART_IDS),
            "material": "scanner role assignment; US interfaces retain the connective prior",
            "chordae": "not rendered: structural springs have no physical cross-sectional radius",
            "replaced_proxy_materials": self.material_role_overrides,
            "proxy_policy": "native valve blocks become blood; accepted thin shells are tissue",
            "us_connector_blood": (
                "native-tet blood-prior scatterers follow myocardium without flow; "
                "with flow, covered connector blood joins saved-field advection"
            ),
            "geometry": [
                {
                    "valve": surface.name,
                    "part_id": mesh_parts.part_ids()[PARTS[surface.name]],
                    "triangles": len(surface.triangles),
                    "triangle_thickness_m_range": [
                        float(surface.triangle_thickness_m.min()),
                        float(surface.triangle_thickness_m.max()),
                    ],
                }
                for surface in self.reference
            ],
            "provenance": self.provenance,
        }


def add_shell_arguments(parser):
    parser.add_argument(
        "--shell-thickness-mm-by-valve",
        type=json.loads,
        default={},
        help='Explicit imaging thickness in mm as JSON, e.g. {"mitral": 2.0}',
    )
    parser.add_argument(
        "--shell-min-thickness-mm",
        type=float,
        default=DEFAULT_IMAGING_LEAFLET_THICKNESS_MM,
        help="Imaging-only leaflet thickness floor in mm (default 0 keeps recorded thickness)",
    )
    parser.add_argument(
        "--no-shell-leaflets",
        action="store_true",
        help="explicit reference image path without saved shell leaflets",
    )


def append_shell_scene(scene, args, reference_frame, device, *, parts=None):
    stubs_left_out = False
    if scene is not None and parts is not None:
        # the layers added here (native outlets, passage exclusion) belong to the mesh the
        # scanners use: a layered model's venous stubs are not part of it
        kept = scene.native_parts(parts)
        stubs_left_out = kept is not parts or "native_exclusion" in parts.derived
        parts = kept
    requested_spec = getattr(scene, "subvalvular_spec", None)
    requested_right = getattr(scene, "tricuspid_subvalvular_spec", None)
    wants_left = requested_spec is not None
    wants_subvalvular = wants_left or requested_right is not None

    def finish(current):
        if parts is not None and current is not None:
            labels = tuple(current.material_role_overrides)
            vessels = tuple(
                layer
                for layer in current.layers
                if getattr(layer, "material_policy", None) == "lumen_first"
            )
            if labels or vessels:
                for item in current.layers:
                    if callable(getattr(item, "exclude_passages", None)):
                        item.exclude_passages(parts, reference_frame, labels, vessel_layers=vessels)
                return Scene(current.layers, current.variation)
        return current

    if getattr(parts, "native_arterial_lumens", None):
        from cardioforger.imaging.native_arterial_lumens import (
            NativeArterialInterfaceLayer,
            validate_record_case,
        )

        source_record = getattr(args, "beat_record", None)
        if source_record is not None:
            validate_record_case(source_record, args.case)
        assignment = None
        if getattr(args, "roles", None) is not None:
            from cardioforger.imaging.materials import load_role_assignment

            assignment = load_role_assignment(args.roles)
        scene = Scene(
            [
                *(scene.layers if scene else ()),
                NativeArterialInterfaceLayer(
                    parts, reference_frame, device, role_assignment=assignment
                ),
            ],
            scene.variation if scene else None,
        )
    if parts is not None and (stubs_left_out or bool((parts.labels == 39).any())):
        from cardioforger.imaging.scene.native_outlets import (
            NativeOutletLayer,
            RetiredOutletLayer,
        )

        outlets = (
            RetiredOutletLayer(parts, device)
            if stubs_left_out
            else NativeOutletLayer(parts, reference_frame, device)
        )
        scene = Scene(
            [*(scene.layers if scene else ()), outlets], scene.variation if scene else None
        )
    if getattr(args, "no_shell_leaflets", False):
        if wants_subvalvular:
            raise ValueError("Papillary/chord anatomy requires accepted shell leaflets")
        return finish(scene)
    record = getattr(args, "beat_record", None)
    if record is None:
        from cardioforger.imaging.inputs import open_record

        record = open_record(args.run, args.case)
    from cardioforger.imaging.scene.anatomy import AnatomyLayer

    fitted_anatomy = any(isinstance(item, AnatomyLayer) for item in getattr(scene, "layers", ()))
    if fitted_anatomy:
        missing = sorted(set(PARTS) - set(record.static.shells))
        if missing:
            raise ValueError(
                "Fitted anatomy requires all four accepted valves; missing: " + ", ".join(missing)
            )
    if not record.static.shells:
        if wants_subvalvular:
            raise ValueError("Papillary/chord anatomy requires shell geometry in the beat record")
        return finish(scene)
    minimum_mm = getattr(args, "shell_min_thickness_mm", DEFAULT_IMAGING_LEAFLET_THICKNESS_MM)
    if not np.isfinite(minimum_mm) or minimum_mm < 0:
        raise ValueError("Imaging leaflet minimum thickness must be finite and nonnegative")
    layer = AcceptedShellLayer(
        RecordShellSource(record),
        reference_frame,
        device,
        hollow_rings=bool(getattr(parts, "native_arterial_lumens", None)),
        minimum_thickness_m=minimum_mm * 1e-3 if minimum_mm else None,
        thickness_m_by_valve={
            name: value * 1e-3
            for name, value in getattr(args, "shell_thickness_mm_by_valve", {}).items()
        },
    )
    layers = [*(scene.layers if scene else ()), layer]
    if wants_subvalvular:
        from cardioforger.imaging.frames import beat_frame_to_imaging
        from cardioforger.imaging.scene.subvalvular import SubvalvularLayer

        # Bind once in source-beat coordinates, independent of each scanner's
        # acquisition start. Otherwise CT and MR can choose different wall bases.
        if parts is None:
            raise ValueError("Subvalvular anatomy requires matching prepared topology")
        anchor_time = float(layer.source.times_s[0])
        anchor_index = int(np.argmin(np.abs(np.asarray(record.times) - anchor_time)))
        anatomy_reference = beat_frame_to_imaging(
            record, anchor_index, parts.node_count, parts.mesh_identity
        )
        if wants_left:
            layers.append(SubvalvularLayer(layer, parts, anatomy_reference, requested_spec))
        if requested_right is not None:
            layers.append(
                SubvalvularLayer(
                    layer, parts, anatomy_reference, requested_right, valve="tricuspid"
                )
            )
    return finish(Scene(layers, scene.variation if scene else None))
