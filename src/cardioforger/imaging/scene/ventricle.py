"""Frame of a ventricle at the reference configuration, shared by the intraventricular layers.

The long axis runs from the inflow valve (center of the shell ring, or of the largest valve cap) to
the apical wall vertex farthest from it; the septal direction points to the other ventricle, the
anterior one is chosen so that the outflow orifice lies anterior of the inflow orifice. ``azimuth``
is measured about the axis from the septal direction toward the anterior one.
"""

import math

import torch

from cardioforger.imaging import parts as mesh_parts
from cardioforger.imaging.scene.paint import closest_point_barycentric

LEVELS = ("basal", "mid", "apical")
SECTORS = ("septal", "anterior", "lateral", "inferior")


def unit(value):
    return value / value.norm(dim=-1, keepdim=True).clamp_min(1e-15)


def ray_hits(origin, direction, triangles):
    """Möller-Trumbore: ``(t, barycentric (T, 3), hit (T,))`` of the ray against ``triangles``
    (T, 3, 3); a hit has ``t > 0``."""
    e1, e2 = triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0]
    p = torch.cross(direction.expand_as(e2), e2, dim=-1)
    det = (e1 * p).sum(-1)
    inv = 1 / torch.where(det.abs() < 1e-18, torch.full_like(det, torch.inf), det)
    offset = origin - triangles[:, 0]
    u = (offset * p).sum(-1) * inv
    q = torch.cross(offset.expand_as(e1), e1, dim=-1)
    v = (direction * q).sum(-1) * inv
    t = (e2 * q).sum(-1) * inv
    hit = (u >= 0) & (v >= 0) & (u + v <= 1) & (t > 0)
    return t, torch.stack((1 - u - v, u, v), 1), hit


def owner_labels(parts, triangles):
    """Label of the one tetrahedron whose face each of ``triangles`` is (-1: none)."""
    cells, n = parts.cells.to(triangles.device), parts.node_count
    faces = torch.cat([cells[:, [i for i in range(4) if i != drop]] for drop in range(4)])
    owner = torch.arange(len(cells), device=cells.device).repeat(4)

    def key(f):
        f = f.sort(dim=1).values
        return (f[:, 0] * n + f[:, 1]) * n + f[:, 2]

    keys = key(faces)
    order = keys.argsort()
    found = order[torch.searchsorted(keys[order], key(triangles)).clamp(max=len(keys) - 1)]
    labels = parts.labels.to(cells.device)[owner[found]]
    return torch.where(keys[found] == key(triangles), labels, torch.full_like(labels, -1))


def perpendicular(vector, axis):
    return vector - (vector @ axis) * axis


def orient_cavity(parts, triangles, reference):
    """Triangles turned to face away from their owning element (into the lumen) and a (T,)
    bool mask of those owned by a myocardial element. A cavity triangle is a face of one
    element (wall or valve block); the other side is lumen. Triangles of no element (synthetic
    stand-in surfaces) are kept as given and never myocardial."""
    cells, n = parts.cells.to(triangles.device), parts.node_count
    faces = torch.cat([cells[:, [i for i in range(4) if i != drop]] for drop in range(4)])
    opposite = torch.cat([cells[:, drop] for drop in range(4)])
    owner = torch.arange(len(cells), device=cells.device).repeat(4)

    def key(f):
        f = f.sort(dim=1).values
        return (f[:, 0] * n + f[:, 1]) * n + f[:, 2]

    keys = key(faces)
    order = keys.argsort()
    found = order[torch.searchsorted(keys[order], key(triangles)).clamp(max=len(keys) - 1)]
    owned = keys[found] == key(triangles)  # False only for synthetic stand-in surfaces
    a, b, c = (reference[triangles[:, i]] for i in range(3))
    normal = torch.cross(b - a, c - a, dim=1)
    flip = owned & ((normal * (reference[opposite[found]] - a)).sum(1) > 0)
    oriented = torch.where(flip[:, None], triangles[:, [0, 2, 1]], triangles)
    labels = parts.labels.to(cells.device)[owner[found]]
    myo = torch.tensor(mesh_parts.MYOCARDIUM_LABELS, device=cells.device)
    return oriented, owned & torch.isin(labels, myo)


def septal_faces(triangles, opposing, *, maximum_wall_m=0.030):
    """Reference-wall classification from facing LV/RV endocardial surfaces.

    Input faces point into their respective lumens. Septal faces point away
    from the opposite cavity, while the opposite wall points toward that cavity.
    The closest of eight centroid-neighbor triangle projections is used. The
    30mm maximum and opposing-normal cosine0.3 bound this geometric classifier;
    it is not a native anatomical septum label. Classification is frozen in
    material coordinates, so moving anatomy cannot toggle the procedural layer.
    """
    from scipy.spatial import cKDTree

    if not len(triangles) or not len(opposing):
        return torch.zeros(len(triangles), dtype=torch.bool, device=triangles.device)
    centres = triangles.mean(1)
    k = min(8, len(opposing))
    indices = cKDTree(opposing.mean(1).detach().cpu().numpy()).query(
        centres.detach().cpu().numpy(), k=k
    )[1]
    indices = torch.as_tensor(indices, device=triangles.device).reshape(len(triangles), k)
    faces = opposing[indices]
    points = centres[:, None].expand(-1, k, -1)
    bary = closest_point_barycentric(
        points, faces[..., 0, :], faces[..., 1, :], faces[..., 2, :], backend="torch"
    )
    closest = (faces * bary[..., None]).sum(-2)
    distance = (closest - points).norm(dim=-1)
    nearest = distance.argmin(1)
    row = torch.arange(len(triangles), device=triangles.device)
    delta = closest[row, nearest] - centres
    length = delta.norm(dim=1)
    direction = delta / length[:, None].clamp_min(1e-12)
    inward = torch.cross(
        triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0], dim=1
    )
    inward = inward / inward.norm(dim=1, keepdim=True).clamp_min(1e-12)
    other = faces[row, nearest]
    other_inward = torch.cross(other[:, 1] - other[:, 0], other[:, 2] - other[:, 0], dim=1)
    other_inward = other_inward / other_inward.norm(dim=1, keepdim=True).clamp_min(1e-12)
    return (
        (length <= maximum_wall_m)
        & (length > 1e-9)
        & ((-inward * direction).sum(1) > 0.3)
        & ((other_inward * direction).sum(1) > 0.3)
    )


class Ventricle:
    """Reference-frame view of one ventricle: its myocardial cavity triangles (turned into the
    lumen), the long axis and the directions of the septum and of the anterior wall."""

    def __init__(self, parts, chamber, vertices, other, ring=None):
        self.parts, self.chamber, self.other = parts, chamber, other
        triangles, myocardial = orient_cavity(
            parts, parts.cavity_triangles[chamber].to(vertices.device), vertices
        )
        self.caps, self.triangles = triangles[~myocardial], triangles[myocardial]
        if not len(self.triangles):
            raise ValueError(
                f"Papillary bases require identifiable {chamber} myocardial wall triangles"
            )
        self.groups = self._cap_groups(vertices)
        if ring is None:
            # a cavity without identifiable valve caps (a closed synthetic shape) is framed from
            # its centroid: the apex is then the farthest wall vertex
            ring = (
                self.groups[0][1] if self.groups else vertices[torch.unique(self.triangles)].mean(0)
            )
        shell_centre = self.ring = ring
        points = torch.unique(self.triangles)
        self.apex = points[(vertices[points] - shell_centre).norm(dim=1).argmax()]
        self.axis = unit(vertices[self.apex] - shell_centre)
        self.length = float((vertices[self.apex] - shell_centre).norm())
        side = vertices.new_zeros(3)
        if other in parts.cavity_triangles and len(parts.cavity_triangles[other]):
            side = vertices[torch.unique(parts.cavity_triangles[other].to(vertices.device))].mean(0)
        toward = perpendicular(side - shell_centre, self.axis)
        for seed in ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0)):
            if float(toward.norm()) >= 1e-9:
                break
            toward = perpendicular(vertices.new_tensor(seed), self.axis)
        self.septal = unit(toward)
        self.anterior = torch.cross(self.axis, self.septal, dim=0)
        hint = self._outflow_direction(shell_centre)
        if hint is not None and float(hint @ self.anterior) < 0:
            self.anterior = -self.anterior

    def _cap_groups(self, vertices):
        """``[(triangle count, center)]`` of the valve caps of the chamber by owning label,
        largest first."""
        if not len(self.caps):
            return []
        labels = owner_labels(self.parts, self.caps)
        groups = [
            (int((labels == k).sum()), vertices[torch.unique(self.caps[labels == k])].mean(0))
            for k in torch.unique(labels)
            if int(k) >= 0
        ]
        return sorted(groups, key=lambda g: -g[0])

    def _outflow_direction(self, inflow_centre):
        """Unit vector (perpendicular to the axis) from the inflow valve to the chamber's other
        valve cap: the outflow orifice lies anterior of the inflow orifice. None without it."""
        if len(self.groups) < 2:
            return None
        inflow = min(self.groups, key=lambda g: float((g[1] - inflow_centre).norm()))
        centre = next(g for g in self.groups if g is not inflow)[1]
        delta = perpendicular(centre - inflow[1], self.axis)
        return None if float(delta.norm()) < 1e-9 else unit(delta)

    def direction(self, azimuth_deg):
        """Unit direction about the axis: 0 toward the other ventricle, +90 anterior."""
        phi = math.radians(azimuth_deg)
        return math.cos(phi) * self.septal + math.sin(phi) * self.anterior

    def azimuth(self, points):
        """Azimuth (radians, as ``direction``) of ``points`` about the long axis."""
        radial = points - self.ring
        radial = radial - (radial @ self.axis)[:, None] * self.axis
        return torch.atan2(radial @ self.anterior, radial @ self.septal)

    def axis_point(self, height):
        return self.ring + height * self.length * self.axis

    def point(self, origin, direction, vertices):
        """``(triangle row, barycentric)`` of the wall point met farthest along the ray from
        ``origin``; the closest wall point to 25 mm out when the ray misses."""
        t, bary, hit = ray_hits(origin, direction, vertices[self.triangles])
        if bool(hit.any()):
            k = int(torch.where(hit, t, torch.full_like(t, -1)).argmax())
            return k, bary[k]
        index, weights, _ = self.nearest((origin + 0.025 * direction)[None], vertices)
        return int(index[0]), weights[0]

    def opposite(self, index, attachments, vertices):
        """``(triangle row, barycentric)`` of the wall point first met from attachment ``index``
        along the inward normal of its triangle (the other side of the cavity)."""
        ids, bary = attachments[index]
        corners = vertices[ids]
        normal = unit(torch.cross(corners[1] - corners[0], corners[2] - corners[0], dim=0))
        origin = (corners * bary[:, None]).sum(0) + 1e-3 * normal
        t, weights, hit = ray_hits(origin, normal, vertices[self.triangles])
        if bool(hit.any()):
            k = int(torch.where(hit, t, torch.full_like(t, torch.inf)).argmin())
            return k, weights[k]
        index_, weights, _ = self.nearest((origin + 0.03 * normal)[None], vertices)
        return int(index_[0]), weights[0]

    def nearest(self, points, vertices, subset=None):
        """(triangle row, barycentric, distance) of the closest wall point of each of ``points``,
        among the triangle rows ``subset`` when given."""
        rows = torch.arange(len(self.triangles), device=points.device) if subset is None else subset
        xyz = vertices[self.triangles[rows]]
        bary = closest_point_barycentric(
            points[:, None], xyz[None, :, 0], xyz[None, :, 1], xyz[None, :, 2]
        )
        closest = (xyz[None] * bary[..., None]).sum(-2)
        distance = (closest - points[:, None]).norm(dim=-1)
        k = distance.argmin(1)
        index = torch.arange(len(points), device=points.device)
        return rows[k], bary[index, k], distance[index, k]

    def regional(self, points, table, outflow_m=0.0):
        """Value of a level x sector ``table`` (``{level: {sector: value}}``, levels basal, mid,
        apical thirds of the ring-to-apex axis; sectors septal, anterior, lateral, inferior about
        it) at ``points`` (N, 3): bilinear over level (centers at 1/6, 1/2, 5/6) and azimuth
        (sectors centered on 0, 90, 180, 270 degrees), smoothed to zero within ``outflow_m`` of the
        outflow orifice (the second valve cap of the chamber)."""
        grid = points.new_tensor(
            [[table[level][sector] for sector in SECTORS] for level in LEVELS], dtype=points.dtype
        )
        offset = points - self.ring
        height = ((offset @ self.axis) / self.length).clamp(0, 1)
        radial = offset - (offset @ self.axis)[:, None] * self.axis
        angle = torch.atan2(radial @ self.anterior, radial @ self.septal)
        position = (height * 3 - 0.5).clamp(0, 2)
        low = position.floor().long().clamp(max=1)
        t = (position - low)[:, None]
        by_level = grid[low] * (1 - t) + grid[low + 1] * t
        around = (angle / (math.pi / 2)) % 4
        k = around.floor().long() % 4
        u = around - around.floor()
        rows = torch.arange(len(points), device=points.device)
        value = by_level[rows, k] * (1 - u) + by_level[rows, (k + 1) % 4] * u
        if outflow_m > 0 and len(self.groups) > 1:
            gap = (points - self.groups[1][1]).norm(dim=1)
            x = ((gap - outflow_m) / (0.5 * outflow_m)).clamp(0, 1)
            value = value * x * x * (3 - 2 * x)
        return value

    def septal_rows(self, vertices):
        """Rows of the wall triangles that face the other ventricle (the septum)."""
        other = self.parts.cavity_triangles.get(self.other)
        if other is None or not len(other):
            return None
        faces, wall = orient_cavity(self.parts, other.to(vertices.device), vertices)
        return torch.nonzero(
            septal_faces(vertices[self.triangles], vertices[faces[wall]])
        ).flatten()
