"""Blood-filled native vessel stubs with an open-ended imaging wall.

Label 39 is a solid meshing proxy, not a solid biological vessel. Its native
tetrahedra supply blood samples; only the declared lateral wall supplies tissue.
This changes image formation, never the mechanics or the saved fluid domain.
"""

import hashlib
import json
import math

import torch

from cardioforger.imaging import parts as mesh_parts
from cardioforger.imaging.scene.epicardium import (
    _cell_faces,
    _face_keys,
    device_positions,
    vertex_normals,
)
from cardioforger.imaging.scene.layer import (
    LayerInterface,
    LayerScatterers,
    native_radius_and_origin,
)
from cardioforger.imaging.scene.paint import closest_point_barycentric
from cardioforger.imaging.scene.vessels import _components

LABEL = mesh_parts.NATIVE_VESSEL_PROXY_LABEL


# Normal-to-axis prior separating transverse end patches from the lateral wall.
END_NORMAL_PRIOR = 0.7


def native_stub_faces(parts, device, positions_m=None):
    """Classify the label39 boundary into lateral wall, openings and cut ends.

    ``entry`` faces are shared with other tetrahedra (openings into the heart), the
    exposed ``proximal_end`` faces the heart through blood and ``cap`` is the free
    distal cut. Only ``lateral`` faces (oriented outward) are vessel wall. The
    decision uses the reference positions of ``parts`` (cached) when declared.
    """
    reference = getattr(parts, "reference_positions_m", None)
    if reference is None:
        return _classify_stub_faces(parts, device_positions(positions_m, device), device)
    key = ("native_stub_faces", str(device))
    if key not in parts.derived:
        parts.derived[key] = _classify_stub_faces(parts, reference.to(device), device)
    return parts.derived[key]


def _classify_stub_faces(parts, points, device):
    cells = parts.cells.to(device)
    selected = parts.labels.to(device) == LABEL
    stubs = cells[selected]
    faces, opposite = _cell_faces(stubs)
    keys = _face_keys(faces, parts.node_count)
    _, inverse, counts = torch.unique(keys, return_inverse=True, return_counts=True)
    # Faces shared with a valve/venous closure are openings into the heart.
    other, _ = _cell_faces(cells[~selected])
    shared = torch.isin(keys, _face_keys(other, parts.node_count))
    boundary = counts[inverse] == 1
    entry = boundary & shared
    keep = boundary & ~shared
    cross = torch.cross(
        points[faces[:, 1]] - points[faces[:, 0]],
        points[faces[:, 2]] - points[faces[:, 0]],
        dim=1,
    )
    inward = (cross * (points[opposite] - points[faces].mean(1))).sum(1) > 0
    faces[inward] = faces[inward][:, [0, 2, 1]]
    # Arterial distal caps are recorded exactly by surface 159.
    cap = torch.zeros_like(keep)
    if parts.outlet_triangles is not None:
        cap |= torch.isin(keys, _face_keys(parts.outlet_triangles.to(device), parts.node_count))
    proximal_end = torch.zeros_like(keep)
    # Venous distal cuts are untagged and not exactly planar. Identify the
    # far, outward-facing patch using a declared angular prior. The exposed
    # proximal end facing the heart (not shared with a closure) is the opening
    # by the same prior. This fixed reference topology decision is recorded,
    # not repeated every frame.
    n, component = _components(stubs.cpu().numpy(), parts.node_count) if len(stubs) else (0, [])
    component = torch.as_tensor(component, device=device, dtype=torch.long).repeat(4)
    tri = points[faces]
    normal = torch.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0], dim=1)
    normal /= normal.norm(dim=1, keepdim=True).clamp_min(1e-30)
    inferred = []
    for k in range(n):
        mine = component == k
        proximal = entry & mine
        if not bool(proximal.any()):
            raise ValueError("Native vessel stub has no identifiable proximal opening")
        ids = torch.unique(stubs[component[: len(stubs)] == k])
        centre = points[ids].mean(0)
        direction = centre - tri[proximal].mean((0, 1))
        direction /= direction.norm().clamp_min(1e-30)
        along = (tri.mean(1) - centre) @ direction
        facing = normal @ direction
        free = keep & mine & ~cap
        proximal_end |= free & (along < 0) & (facing < -END_NORMAL_PRIOR)
        if bool((cap & mine).any()):
            continue
        terminal = free & (along >= 0) & (facing > END_NORMAL_PRIOR)
        if not bool(terminal.any()):
            raise ValueError("Native vessel distal cut cannot be identified; use legacy policy")
        cap |= terminal
        inferred.append(int(terminal.sum()))
    lateral = faces[keep & ~cap & ~proximal_end]
    # rim[f, j]: the edge opposite vertex j of lateral face f bounds the lateral sheet.
    edges = torch.stack([lateral[:, [1, 2]], lateral[:, [2, 0]], lateral[:, [0, 1]]], 1)
    edges = edges.sort(-1).values
    _, inverse, counts = torch.unique(
        edges[..., 0] * parts.node_count + edges[..., 1], return_inverse=True, return_counts=True
    )
    return {
        "lateral": lateral,
        "rim": (counts[inverse] == 1).reshape(-1, 3),
        "cap": faces[cap & boundary],
        "entry": faces[entry],
        "proximal_end": faces[proximal_end],
        "components": n,
        "inferred_venous_cap_face_counts": inferred,
    }


def lateral_wall_contains(points_m, positions, stub, band_m, node_count, budget=1 << 22):
    """Points with signed distance ``-band_m <= d <= 0`` to the lateral surface.

    ``d`` is the distance to the nearest lateral triangle, negative inside (vertex
    normals interpolated at the closest point). Points whose closest point lies on
    the free rim of the lateral sheet are beyond an opening or cut end, not wall.
    ``stub`` is a ``native_stub_faces`` result.
    """
    faces, rim = stub["lateral"], stub["rim"]
    inside = torch.zeros(len(points_m), dtype=torch.bool, device=points_m.device)
    if not len(faces):
        return inside
    positions = positions.to(points_m)
    tri = positions[faces]
    low, high = tri.amin((0, 1)) - band_m, tri.amax((0, 1)) + band_m
    near = torch.nonzero(((points_m >= low) & (points_m <= high)).all(1)).flatten()
    normal = vertex_normals(faces, positions, node_count).to(points_m)
    if (
        points_m.is_cuda
        and points_m.dtype == torch.float64
        and not (positions.requires_grad or points_m.requires_grad)
    ):
        from .native_wall_cuda import signed_wall

        inside[near] = signed_wall(points_m[near], tri, normal[faces], rim, band_m)
        return inside
    for rows in near.split(max(1, budget // len(faces))):
        p = points_m[rows]
        bary = closest_point_barycentric(p[:, None], *(tri[None, :, i] for i in range(3)))
        closest = (bary[..., None] * tri[None]).sum(2)
        nearest = ((p[:, None] - closest) ** 2).sum(-1).argmin(1)
        pick = torch.arange(len(rows), device=p.device)
        bary, offset = bary[pick, nearest], p - closest[pick, nearest]
        outward = (bary[:, :, None] * normal[faces[nearest]]).sum(1)
        inside[rows] = (
            ((offset * outward).sum(1) <= 0)
            & ((offset**2).sum(1) <= band_m**2)
            & ~((bary <= 0) & rim[nearest]).any(1)
        )
    return inside


def lateral_wall_voxels(part, positions, stub, band_m, spacing_m, node_count, writable):
    """Flat indices of ``part`` voxels (ids in ``writable``) in the lateral wall band.

    ``positions`` are grid coordinates, so voxel centers are ``(i + 0.5) h``. The
    candidates are the voxel boxes of each lateral triangle grown by the band; the
    band itself is ``lateral_wall_contains``, independent of the element raster.
    """
    tri = positions[stub["lateral"]]
    if not len(tri):
        return torch.zeros(0, dtype=torch.long, device=part.device)
    shape = torch.tensor(part.shape, device=part.device)
    low = torch.floor((tri.amin(1) - band_m) / spacing_m - 0.5).long().clamp(min=0)
    high = torch.minimum(torch.ceil((tri.amax(1) + band_m) / spacing_m - 0.5).long(), shape - 1)
    box = (high - low + 1).clamp(min=0).amax(0).tolist()
    grid = torch.meshgrid(*(torch.arange(n, device=part.device) for n in box), indexing="ij")
    index = low[:, None] + torch.stack(grid, -1).reshape(1, -1, 3)
    index = index[(index <= high[:, None]).all(-1)]
    rows = torch.unique((index[:, 0] * part.shape[1] + index[:, 1]) * part.shape[2] + index[:, 2])
    rows = rows[torch.isin(part.reshape(-1)[rows], writable)]
    centres = torch.stack(torch.unravel_index(rows, part.shape), 1).to(positions) + 0.5
    return rows[lateral_wall_contains(centres * spacing_m, positions, stub, band_m, node_count)]


class NativeOutletLayer:
    name = "native_outlet_lumens"
    part_names = ("39", "lumen:39")
    epicardial_outside_role = None

    def __init__(self, parts, reference_frame, device):
        self.material_role_overrides = {LABEL: "blood"}
        self.device, self.parts = device, parts
        if LABEL not in parts.wall_band_m:
            raise ValueError(
                "Native outlet blood policy requires label39 wall_band_m; use legacy otherwise"
            )
        self.band_m = parts.wall_band_m[LABEL]
        self.reference_frame = reference_frame
        stub = native_stub_faces(parts, device, reference_frame.positions_m)
        self.stub, self.faces = stub, stub["lateral"]
        payload = {
            "mesh": parts.mesh_identity,
            "wall_m": self.band_m,
            "wall": "signed distance -band..0 to the lateral faces",
            "lateral_faces": self.faces.cpu().tolist(),
            "removed_cap_faces": stub["cap"].cpu().tolist(),
            "removed_proximal_end_faces": stub["proximal_end"].cpu().tolist(),
        }
        self.identity = hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()
        self.summary = {
            "components": stub["components"],
            "lateral_faces": len(self.faces),
            "removed_cap_faces": len(stub["cap"]),
            "proximal_open_faces": len(stub["entry"]),
            "removed_proximal_end_faces": len(stub["proximal_end"]),
            "inferred_venous_cap_face_counts": stub["inferred_venous_cap_face_counts"],
        }

    def _surfaces(self, frame):
        points = device_positions(frame.positions_m, self.device)
        normal = vertex_normals(self.faces, points, self.parts.node_count)
        return points, normal

    def solid_occupancy(self, points_m, frame):
        positions = device_positions(frame.positions_m, self.device)
        return lateral_wall_contains(
            points_m, positions, self.stub, self.band_m, self.parts.node_count
        )

    def paint(self, part_id, grid, frame):
        """The raster already splits label39 by these lateral faces (``volume``)."""
        return part_id, {}

    def interfaces(self, frame):
        outer, normal = self._surfaces(frame)
        return [
            LayerInterface(
                "native_outlet:inner_wall",
                outer - self.band_m * normal,
                self.faces,
                "blood",
                "vessel_unknown",
                normal_first_to_second=True,
            )
        ]

    def rf_record_radius_bound(self, frames, origin, selection=None, *, motion_reach=None):
        """Bound both native wall sources without constructing vertex normals."""

        def compute():
            if not frames or origin.shape != (3,) or not math.isfinite(self.band_m):
                return None
            native_radius = getattr(motion_reach, "native_vertex_radius", None)
            if len(frames) == 1 and native_radius is not None:
                extent, origin_scale = native_radius_and_origin(motion_reach, origin, maximum=True)
                # The mesh reduction already covered all native vertices. Its
                # radius also bounds their absolute scale together with the origin.
                scale = extent + 2 * origin_scale + 1
                if not math.isfinite(scale) or scale > 1e6:
                    return None
                return extent + abs(self.band_m) + 128 * torch.finfo(torch.float64).eps * scale
            maximum = 0.0
            for frame in frames:
                points = torch.as_tensor(frame.positions_m).double()
                if points.ndim != 2 or points.shape[1] != 3 or not len(points):
                    return None
                offset = origin.to(points)
                extent = (points - offset).abs().sum(-1).amax()
                scale = points.abs().amax() + offset.abs().amax() + 1
                # Both normalized vertex normals and interpolated cloud axes
                # have length at most one; the entire interface packet includes
                # native vertices outside the lateral faces too.
                upper = extent + abs(self.band_m) + 128 * torch.finfo(torch.float64).eps * scale
                value, span = torch.stack((upper, scale)).tolist()
                if not math.isfinite(value) or not math.isfinite(span) or span > 1e6:
                    return None
                maximum = max(maximum, value)
            return maximum

        memoize = getattr(motion_reach, "memoize_bound", None)
        return compute() if memoize is None else memoize(self, compute)

    def scatterers(self, density_per_mm3, seed):
        outer, _ = self._surfaces(self.reference_frame)
        tri = outer[self.faces]
        area = torch.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0], dim=1).norm(dim=1) / 2
        count = round(float(area.sum()) * self.band_m * 1e9 * density_per_mm3)
        generator = torch.Generator(device=self.device).manual_seed(int(seed) * 1000 + 91)
        face = torch.multinomial(area, count, replacement=True, generator=generator)
        u = torch.rand(count, 3, generator=generator, device=self.device, dtype=torch.float64)
        root = u[:, 0].sqrt()
        bary = torch.stack((1 - root, root * (1 - u[:, 1]), root * u[:, 1]), 1)
        offset = u[:, 2] * self.band_m
        corners = self.faces[face]

        def move(frame):
            points, normal = self._surfaces(frame)
            axis = (normal[corners] * bary[..., None]).sum(1)
            axis = axis / axis.norm(dim=1, keepdim=True).clamp_min(1e-30)
            return (points[corners] * bary[..., None]).sum(1) - offset[:, None] * axis

        result = LayerScatterers(
            torch.full((count,), LABEL, dtype=torch.int32, device=self.device),
            {"39": count},
            int(seed),
            move,
        )
        result.rf_record_radius_bound = self.rf_record_radius_bound
        return result

    def metadata(self):
        return {
            "name": self.name,
            "identity": self.identity,
            **self.summary,
            "wall_m": self.band_m,
            "replaced_proxy_materials": self.material_role_overrides,
            "policy": "native label39 blood interior; lateral wall only; open ends",
            "proximal_end_prior": "proximal half; normal dot proximal-to-stub axis < -0.7",
            "motion": "native mesh barycentric attachment and current vertex normals",
            "untagged_cut_prior": "distal half; outward normal dot proximal-to-stub axis >0.7",
            "limits": "wall thickness and untagged-cut priors; no new fluid velocities",
        }


class RetiredOutletLayer:
    """What stands in the scene for the ``NativeOutletLayer`` when a layered anatomical model left
    the venous stubs out of the native mesh: it owns nothing (no part, source, interface or
    solid) and keeps the place of the outlet layer in the layer order, so that the seeded
    scatterer streams of the layers after it are the ones they had with the stubs."""

    name = "native_outlet_lumens"
    part_names = ()
    epicardial_outside_role = None

    def __init__(self, parts, device):
        self.device = device
        self.material_role_overrides = {}
        self.identity = hashlib.sha256(
            json.dumps({"retired_outlets": parts.mesh_identity}, sort_keys=True).encode()
        ).hexdigest()

    def paint(self, part_id, grid, frame):
        return part_id, {}

    def scatterers(self, density_per_mm3, seed):
        empty = torch.zeros(0, dtype=torch.int32, device=self.device)
        return LayerScatterers(
            empty,
            {},
            int(seed),
            lambda frame: torch.zeros(0, 3, dtype=torch.float64, device=self.device),
        )

    def interfaces(self, frame):
        return []

    def metadata(self):
        return {
            "name": self.name,
            "identity": self.identity,
            "policy": "the layered model left the native venous stubs out: no label-39 blood "
            "interior, wall or interface; the layer keeps its place in the layer order",
        }
