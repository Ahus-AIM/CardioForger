"""Synthetic tetrahedral fixtures for the imaging tests (no external data)."""

import hashlib
import itertools

import numpy as np
import torch

from cardioforger.imaging import parts as mesh_parts
from cardioforger.imaging.frames import ImagingFrame
from cardioforger.imaging.scene.paint import closest_point_barycentric
from cardioforger.imaging.scene.solids import cavity_contains

IDENTITY = "synthetic-mesh"
KUHN = [  # six tetrahedra sharing the cube diagonal 0-7
    (0, 1, 3, 7),
    (0, 1, 5, 7),
    (0, 2, 3, 7),
    (0, 2, 6, 7),
    (0, 4, 5, 7),
    (0, 4, 6, 7),
]


def devices():
    return ["cpu", pytest_cuda()]


def pytest_cuda():
    import pytest

    return pytest.param(
        "cuda:0",
        marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is unavailable"),
    )


def cube_mesh(n, size_m, origin=(0.0, 0.0, 0.0)):
    """n^3 cubes split into Kuhn tetrahedra: points (m), cells, and per-cube index."""
    axis = np.linspace(0, size_m, n + 1)
    grid = np.array(list(itertools.product(range(n + 1), repeat=3)))
    points = np.stack([axis[grid[:, 0]], axis[grid[:, 1]], axis[grid[:, 2]]], 1) + origin
    node = {tuple(g): i for i, g in enumerate(grid)}
    cells, cube = [], []
    for c in itertools.product(range(n), repeat=3):
        corners = [
            node[(c[0] + (k & 1), c[1] + ((k >> 1) & 1), c[2] + ((k >> 2) & 1))] for k in range(8)
        ]
        for tet in KUHN:
            cells.append([corners[i] for i in tet])
            cube.append(c)
    return points, np.array(cells), np.array(cube)


def boundary_faces(cells):
    faces = {}
    for cell in cells:
        for drop in range(4):
            tri = tuple(np.delete(cell, drop))
            faces.setdefault(tuple(sorted(tri)), []).append(tri)
    return np.array([v[0] for v in faces.values() if len(v) == 1])


def hollow_block(n=8, size_m=0.08, core=(3, 5)):
    """Label-30 block with an empty cubic core: returns points, cells, labels, core surface."""
    points, cells, cube = cube_mesh(n, size_m)
    in_core = ((cube >= core[0]) & (cube < core[1])).all(1)
    surface = boundary_faces(cells[in_core])
    return points, cells[~in_core], np.full((~in_core).sum(), 30), surface


def make_parts(points, cells, labels, cavity=None, wall_band_m=None, device="cpu"):
    """Returns (parts, positions) with tiny far-away closed surfaces for unused chambers."""
    extra = []
    surfaces = {}
    base = len(points)
    for k, sid in enumerate((131, 132, 130, 133)):
        if sid == 131 and cavity is not None:
            surfaces[sid] = cavity
            continue
        corner = np.array([100.0 + 5 * k, 0, 0])
        extra.extend(
            [
                corner,
                corner + np.array([1, 0, 0]),
                corner + np.array([0, 1, 0]),
                corner + np.array([0, 0, 1]),
            ]
        )
        a = base + len(extra) - 4
        surfaces[sid] = np.array(
            [[a, a + 1, a + 2], [a, a + 1, a + 3], [a, a + 2, a + 3], [a + 1, a + 2, a + 3]]
        )
    positions = np.vstack([points, *extra]) if extra else points
    parts = mesh_parts.MeshParts.from_arrays(
        cells, labels, surfaces, len(positions), IDENTITY, wall_band_m or {}, device
    )
    return parts, positions


def make_frame(positions, time_s, tag=None):
    """Synthetic frame; the default identity hashes time and positions (as a file hash would)."""
    if tag is None:
        digest = hashlib.sha256(np.asarray(positions, dtype=float).tobytes())
        tag = hashlib.sha256(digest.digest() + repr(float(time_s)).encode()).hexdigest()
    return ImagingFrame(
        time_s=time_s,
        positions_m=np.array(positions, dtype=float),
        vertex_ids=np.arange(len(positions)),
        mesh_identity=IDENTITY,
        source_identity=(tag * 64)[:64],
    )


class _Topology:
    pass


def cavity_topology(parts, reference):
    """Chamber-style topology of the LV cavity: ``triangles`` (mesh ids), ``local`` (chamber ids),
    ``vertices`` (mesh ids) and ``incident`` (the faces around each vertex, -1 padded)."""
    triangles = parts.cavity_triangles["LV"]
    vertices, local = torch.unique(triangles, return_inverse=True)
    local = local.reshape(triangles.shape)
    degree = torch.bincount(local.flatten(), minlength=len(vertices))
    order = torch.argsort(local.flatten(), stable=True)
    slot = (
        torch.arange(len(order), device=triangles.device)
        - (torch.cumsum(degree, 0) - degree)[local.flatten()[order]]
    )
    incident = torch.full(
        (len(vertices), int(degree.max())), -1, dtype=torch.int64, device=triangles.device
    )
    incident[local.flatten()[order], slot] = order // 3
    topology = _Topology()  # a plain object: the packed-query certificate keeps weak references
    topology.triangles, topology.local = triangles, local
    topology.vertices, topology.incident = vertices, incident
    return topology


class CavityShellLayer:
    """Test double of an added solid inside the LV lumen: its ``depth`` m shell below the cavity
    surface, painted as ``scene:trabeculae`` (the part id every consumer already treats as
    solid), with moving scatterers bound to the cavity triangles and the myocardial fiber owners."""

    name, part_names, epicardial_outside_role = "trabeculae", ("scene:trabeculae",), None
    identity, depth = "cavity-shell-fixture", 0.004

    def __init__(self, parts, reference):
        self.parts, self.reference = parts, reference
        self.triangles = parts.cavity_triangles["LV"]
        self.device = self.triangles.device
        corners = self._positions(reference)[self.triangles]
        normal = torch.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0], dim=1)
        inward = corners.reshape(-1, 3).mean(0) - corners.mean(1)
        self.sign = torch.where((normal * inward).sum(1) < 0, -1.0, 1.0).double()

    def _positions(self, positions):
        if not torch.is_tensor(positions):
            positions = np.array(positions, dtype=np.float64)
        return torch.as_tensor(positions, dtype=torch.float64, device=self.device)

    def _depth(self, points, positions):
        tri = positions[self.triangles]
        bary = closest_point_barycentric(
            points[:, None], tri[None, :, 0], tri[None, :, 1], tri[None, :, 2]
        )
        closest = (tri[None] * bary[..., None]).sum(2)
        return (closest - points[:, None]).norm(dim=-1).amin(1)

    def solid_occupancy(self, points_m, frame):
        positions = self._positions(frame.positions_m)
        points = points_m.double()
        depth = self._depth(points, positions)
        inside = cavity_contains(points, positions[self.triangles])
        return inside & (depth > 1e-9) & (depth < self.depth)

    def paint(self, part_id, grid, frame):
        out = part_id.clone()
        lumen = part_id == mesh_parts.CHAMBER_SURFACES["LV"]
        centres = grid.world_centres(part_id.device)[lumen]
        shell = self.solid_occupancy(centres, frame)
        painted = torch.nonzero(lumen)[shell]
        out[painted[:, 0], painted[:, 1], painted[:, 2]] = mesh_parts.part_ids()["scene:trabeculae"]
        return out, {"scene:trabeculae": len(painted)}

    def scatterers(self, density_per_mm3, seed):
        from cardioforger.imaging.scene.fibres import (
            LayerFibreAttachment,
            unique_myocardial_face_owners,
        )
        from cardioforger.imaging.scene.layer import LayerScatterers

        generator = torch.Generator(self.device).manual_seed(int(seed) * 1000 + 11)
        reference = self._positions(self.reference)
        corners = reference[self.triangles]
        area = 0.5 * torch.cross(
            corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0], dim=1
        ).norm(dim=1)
        count = torch.poisson(
            (density_per_mm3 * area * self.depth / 2e-9).float(), generator=generator
        ).long()
        triangle = torch.repeat_interleave(torch.arange(len(count), device=self.device), count)
        u = torch.rand(
            len(triangle), 3, generator=generator, dtype=torch.float64, device=self.device
        )
        root = u[:, 0].sqrt()
        bary = torch.stack([1 - root, root * (1 - u[:, 1]), root * u[:, 1]], 1)
        depth = u[:, 2] * self.depth
        part_id = torch.full(
            (len(triangle),), mesh_parts.part_ids()["scene:trabeculae"], dtype=torch.int32
        )

        def move(frame):
            tri = self._positions(frame.positions_m)[self.triangles[triangle]]
            normal = torch.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0], dim=1)
            normal = normal / normal.norm(dim=1, keepdim=True)
            return (bary[..., None] * tri).sum(1) + (depth * self.sign[triangle])[:, None] * normal

        owners = unique_myocardial_face_owners(self.parts, self.triangles)[triangle]
        result = LayerScatterers(
            part_id,
            {"scene:trabeculae": len(triangle)},
            int(seed),
            move,
            lambda: LayerFibreAttachment(owners, self.parts),
        )
        return result

    def interfaces(self, frame):
        return []

    def metadata(self):
        return {"name": self.name, "identity": self.identity}
