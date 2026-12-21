"""Persistent pericardial scatterers and the fibrous-pericardium interface for ultrasound.

Scatterers are sampled once in the reference configuration inside each layer (counts per
triangle and layer are Poisson with mean ``density_per_mm3`` x layer volume, the volume being
the reference triangle area times the mean layer thickness of its corners) and attached by
(epicardial triangle, barycentric weights, signed normal offset). ``move`` places them in a
frame from the deformed triangle corners and normals recomputed from the deformed triangles,
so a rigid motion of the mesh moves them exactly. Random draws come from a ``torch.Generator``
on the target device seeded with the seed (same seed, same cloud on one device type).
The offset is between the interpolated lower and upper layer boundaries at the sampled point;
layer thickness is kept in deformed frames (declared simplification, see ``pericardium``).
"""

from dataclasses import dataclass

import torch

from cardioforger.imaging import parts as mesh_parts
from cardioforger.imaging.scene.epicardium import device_positions, vertex_normals
from cardioforger.imaging.scene.pericardium import PericardiumScene

MM3 = 1e-9  # m^3 per mm^3
INTERFACE_BOUNDARIES = {"fat": 0, "fluid": 1, "pericardium": 2, "connective": 3}


@dataclass
class PericardialScatterers:
    layer_part_id: torch.Tensor  # (N,) int32 scene part id
    triangle: torch.Tensor  # (N,) int64 index into scene.triangles
    barycentric: torch.Tensor  # (N, 3) float64
    offset_m: torch.Tensor  # (N,) float64 along the interpolated outward normal
    seed: int
    counts_by_part: dict

    def move(self, scene, frame_positions):
        """Positions (N, 3) float64 in the frame (metres), on the scatterers' device."""
        return move(scene, self, frame_positions)


def pericardium_scatterers(scene: PericardiumScene, density_per_mm3, seed, *, spec=None):
    """Persistent points inside each layer. ``spec`` (optional) must equal ``scene.spec``."""
    if spec is not None and spec != scene.spec:
        raise ValueError("spec differs from the spec the scene was built with")
    if not density_per_mm3 > 0:
        raise ValueError("density_per_mm3 must be positive")
    device = scene.device
    generator = torch.Generator(device=device)
    generator.manual_seed(int(seed) * 1000 + 7)
    tri = scene.triangles
    lower = torch.cat(
        [
            torch.zeros(scene.cumulative_m.shape[0], 1, dtype=torch.float64, device=device),
            scene.cumulative_m[:, :3],
        ],
        dim=1,
    )  # (N, 4) lower boundary of each layer
    upper = scene.cumulative_m
    mean_thickness = (upper - lower)[tri].mean(1)  # (T, 4)
    expected = density_per_mm3 * scene.reference_triangle_area_m2[:, None] * mean_thickness / MM3
    n = torch.poisson(expected.float(), generator=generator).long()  # (T, 4)
    triangle = torch.arange(len(tri), device=device)[:, None].expand_as(n)
    layer = torch.arange(4, device=device)[None].expand_as(n)
    triangle = triangle.reshape(-1).repeat_interleave(n.reshape(-1))
    layer = layer.reshape(-1).repeat_interleave(n.reshape(-1))
    total = len(triangle)
    u = torch.rand(total, 3, generator=generator, device=device, dtype=torch.float64)
    root = u[:, 0].sqrt()
    bary = torch.stack([1 - root, root * (1 - u[:, 1]), root * u[:, 1]], 1)
    corners = tri[triangle]  # (N, 3)
    lo = (bary * lower[corners, layer[:, None]]).sum(1)
    hi = (bary * upper[corners, layer[:, None]]).sum(1)
    offset = lo + (hi - lo) * u[:, 2]
    ids = torch.tensor(
        [mesh_parts.SCENE_PART_IDS[name] for name in mesh_parts.SCENE_PART_NAMES],
        dtype=torch.int32,
        device=device,
    )
    layer_ids = ids[layer]
    counts = {name: int((layer == k).sum()) for k, name in enumerate(mesh_parts.SCENE_PART_NAMES)}
    return PericardialScatterers(layer_ids, triangle, bary, offset, int(seed), counts)


def move(scene, scatterers, frame_positions):
    device = scene.device
    points = device_positions(frame_positions, device)
    normals = vertex_normals(scene.triangles, points, scene.surface.node_count)
    corners = scene.triangles[scatterers.triangle]
    w = scatterers.barycentric[..., None]
    base = (w * points[corners]).sum(1)
    normal = (w * normals[corners]).sum(1)
    normal = normal / normal.norm(dim=1, keepdim=True).clamp(min=1e-300)
    return base + scatterers.offset_m[:, None] * normal


@dataclass
class PericardialInterface:
    """Offset surface for specular echoes: all-vertex positions, triangles, unit normals."""

    positions: torch.Tensor  # (N, 3) float64; off-surface vertices are unchanged
    triangles: torch.Tensor  # (T, 3) int64, outward oriented
    normals: torch.Tensor  # (N, 3) float64 frame normals of the epicardium
    boundary: str


def pericardial_interface(scene, frame_positions, boundary="fluid"):
    """Surface at the outer boundary of ``boundary`` ('fat', 'fluid', 'pericardium',
    'connective') per frame; default 'fluid' = the fat/fluid-outer face that is the inner face
    of the fibrous pericardium (cumulative fat + fluid). 'pericardium' is its outer face.
    Vertex offsets along frame normals. Triangles whose offset flips or degenerates in the
    reference configuration (offset beyond the concave curvature radius, e.g. over deep groove
    fat) are dropped once (``scene.interface_keep``), so the triangle set is fixed per scene;
    flips that only appear in deformed frames and offset sheets that cross without flipping
    are not handled."""
    if boundary not in INTERFACE_BOUNDARIES:
        raise ValueError(f"boundary must be one of {sorted(INTERFACE_BOUNDARIES)}")
    device = scene.device
    points = device_positions(frame_positions, device)
    normals = vertex_normals(scene.triangles, points, scene.surface.node_count)
    k = INTERFACE_BOUNDARIES[boundary]
    offset = scene.cumulative_m[:, k]
    triangles = scene.triangles[scene.interface_keep[:, k]]
    return PericardialInterface(points + offset[:, None] * normals, triangles, normals, boundary)
