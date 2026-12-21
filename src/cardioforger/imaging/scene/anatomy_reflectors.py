"""Reflector surfaces of a layered anatomical model (v2): triangle level sets, no voxel faces.

Candidate surfaces (``Candidates``: native-metre triangles whose raw normal points from the first to
the second material) come from the layers themselves:

* chest: level sets of the chest field (``ChestField.surface``), one surface per group of classes
  with the same acoustic role. In the ``us`` position the surface of a mobile class is carried by
  the same map as the class (the Gaussian translation for lung and wall tissue, the rigid pose of
  one rib or the sternum, nothing for fixed organs), so every candidate lies where the analytic
  chest map puts that tissue;
* vessels: ``VesselLayer.surface`` of every system, lumen and outer wall, for the vessel state of
  the frame (``vessel_scene_for_frame``).

The scene layering decides which candidates are reflectors. Both sides of a triangle are classified
with the layered query of the frame (``LayeredAnatomyLayer.compose``), so a triangle that the
pericardial complex covers, that lies in the moving native heart, or whose sides have the same
acoustic role is not a reflector in that frame; places the moving layers vacate show the chest
candidates under them. Interfaces that involve the pericardial layers belong to the continuous
pericardial interfaces and are not repeated here (as in the voxel-face reflectors they replace).

Candidates farther than ``NEAR_MARGIN_M`` from the heart-attached support are classified once, at
the source frame; the others in every frame.
"""

from dataclasses import dataclass

import numpy as np
import torch

from cardioforger.anatomy import labels as label_codes
from cardioforger.anatomy.vessel_graph import SYSTEMS

SIDE_OFFSET_M = 1.5e-4
RIGID, FIXED, MOVING = 0, 1, 2
SLAB_CELLS = 120
NEAR_MARGIN_M = 0.035
PERICARDIAL_IDS = (2001, 2002, 2003, 2004)
CAP_PROBE_MM = 1.0


@dataclass
class Candidates:
    """Triangles in native metres with the raw normal pointing from first to second material."""

    vertices: torch.Tensor  # (V, 3) float64
    triangles: torch.Tensor  # (T, 3) int64
    tag: np.ndarray  # (T,) int32 index into ``tags``
    tags: list

    @classmethod
    def empty(cls, device):
        return cls(
            torch.zeros((0, 3), dtype=torch.float64, device=device),
            torch.zeros((0, 3), dtype=torch.int64, device=device),
            np.zeros(0, np.int32),
            [],
        )

    def __len__(self):
        return len(self.triangles)

    def geometry(self):
        """Centroid, unit normal and area (m^2) of every triangle (native frame)."""
        p = self.vertices[self.triangles]
        cross = torch.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0], dim=1)
        norm = cross.norm(dim=1).clamp_min(1e-30)
        return p.mean(1), cross / norm[:, None], 0.5 * norm

    def select(self, index):
        index = torch.as_tensor(index, device=self.triangles.device)
        used, local = torch.unique(self.triangles[index], return_inverse=True)
        return Candidates(
            self.vertices[used],
            local.reshape(-1, 3),
            self.tag[index.cpu().numpy()],
            self.tags,
        )

    @classmethod
    def join(cls, parts):
        parts = [p for p in parts if len(p)]
        if not parts:
            raise ValueError("No candidate surface")
        tags, shift, vertices, triangles, tag = [], 0, [], [], []
        for part in parts:
            remap = {}
            for name in part.tags:
                if name not in tags:
                    tags.append(name)
                remap[name] = tags.index(name)
            lookup = np.array([remap[n] for n in part.tags], np.int32)
            vertices.append(part.vertices)
            triangles.append(part.triangles + shift)
            tag.append(lookup[part.tag])
            shift += len(part.vertices)
        return cls(torch.cat(vertices), torch.cat(triangles), np.concatenate(tag), tags)


# --------------------------------------------------------------------------------- transforms
def chest_to_native(scene, points_mm):
    """Native metres (float64) of points in the chest frame of the scene's position."""
    k = scene.transform.tensors(points_mm.device, torch.float64)
    y = (points_mm.double() - k["pivot"] - k["tr"]) @ k["rot"] + k["pivot"]
    return (y - k["o"]) @ k["minv"].T


def orientation_preserving(scene):
    return float(np.linalg.det(np.asarray(scene.transform.matrix, np.float64))) > 0


def _oriented(vertices, triangles, flip):
    return triangles[:, [0, 2, 1]] if flip else triangles


# ------------------------------------------------------------------------------ chest surfaces
def class_groups(field, chest_map, role_of):
    """``{key: codes}`` of the classes of the chest field, grouped by acoustic role and mobility.

    Keys sort as the order of emission: rigid bones (one group each) before fixed classes before
    classes carried by the Gaussian map; a boundary is extracted from the lower key."""
    moving, rigid = set(), set()
    if chest_map is not None:
        moving = {*chest_map.lung_codes, *chest_map.wall_codes, label_codes.AIR}
        rigid = set(chest_map._bones)
    groups = {}
    for code in (int(c) for c in field.codes):
        role = role_of(code)
        if role is None:
            continue
        key = (RIGID, code) if code in rigid else (MOVING if code in moving else FIXED, role)
        groups.setdefault(key, []).append(code)
    return groups


def chest_candidates(scene, field, chest_map, role_of, device, *, step_mm=1.0, side_mm=0.2):
    """Candidate surfaces of the chest field in native metres (see the module docstring)."""
    groups = class_groups(field, chest_map, role_of)
    flip = not orientation_preserving(scene)
    code_volume = torch.as_tensor(field.code_volume().astype(np.int32), device=device)
    key_of = {code: key for key, codes in groups.items() for code in codes}
    roles = _role_table(groups, role_of, device)
    parts = []
    for key, codes in sorted(groups.items(), key=lambda item: item[0]):
        present = torch.isin(
            code_volume, torch.as_tensor(sorted(codes), device=device, dtype=torch.int32)
        )
        if not bool(present.any()):
            continue
        box = _bounding_box(present)
        lo = field.origin_mm + box[0] * field.spacing_mm - 2 * field.spacing_mm
        hi = field.origin_mm + box[1] * field.spacing_mm + 2 * field.spacing_mm
        for slab_lo, slab_hi in _slabs(lo, hi, field.origin_mm, step_mm):
            v, t = field.surface(
                codes, None, lo_mm=slab_lo, hi_mm=slab_hi, step_mm=step_mm, device=device
            )
            if not len(t):
                continue
            part = _classified_part(
                scene, field, chest_map, key, key_of, codes, v, t, device, side_mm, flip, roles
            )
            if part is not None:
                parts.append(part)
    del code_volume
    return Candidates.join(parts) if parts else Candidates.empty(device)


def _bounding_box(mask):
    lo, hi = [], []
    for axis in range(3):
        other = tuple(a for a in range(3) if a != axis)
        line = mask.any(dim=other[0]).any(dim=other[1] - 1)
        index = torch.nonzero(line).flatten()
        lo.append(int(index.min()))
        hi.append(int(index.max()))
    return np.array(lo), np.array(hi)


def _slabs(lo, hi, origin, step_mm):
    """Boxes of at most ``SLAB_CELLS`` cells on the global lattice of ``origin`` and ``step_mm``."""
    first = np.floor((lo - origin) / step_mm).astype(int)
    last = np.ceil((hi - origin) / step_mm).astype(int)
    edges = [[*range(first[a], last[a], SLAB_CELLS), last[a]] for a in range(3)]
    for i in range(len(edges[0]) - 1):
        for j in range(len(edges[1]) - 1):
            for k in range(len(edges[2]) - 1):
                a = np.array([edges[0][i], edges[1][j], edges[2][k]])
                b = np.array([edges[0][i + 1], edges[1][j + 1], edges[2][k + 1]])
                yield origin + a * step_mm, origin + b * step_mm


def _role_table(groups, role_of, device):
    """Role index per class code (0 without a role); same-role boundaries are no reflectors."""
    names = {}
    table = np.zeros(65536, np.int32)
    for codes in groups.values():
        for code in codes:
            table[code] = names.setdefault(role_of(code), len(names) + 1)
    return torch.as_tensor(table, device=device)


def _classified_part(
    scene, field, chest_map, key, key_of, codes, v, t, device, side_mm, flip, roles
):
    """Orient the triangles of one group surface, keep the boundaries this group emits, map them
    to the position and convert to native metres."""
    vertices = torch.as_tensor(v, device=device, dtype=torch.float64)
    triangles = torch.as_tensor(t, device=device, dtype=torch.int64)
    p = vertices[triangles]
    cross = torch.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0], dim=1)
    normal = cross / cross.norm(dim=1).clamp_min(1e-30)[:, None]
    centre = p.mean(1)
    own = torch.as_tensor(sorted(codes), device=device, dtype=torch.int32)
    first = field.classify((centre - side_mm * normal).float(), device)
    second = field.classify((centre + side_mm * normal).float(), device)
    a_in, b_in = torch.isin(first, own), torch.isin(second, own)
    swap = ~a_in & b_in
    keep = (a_in != b_in) & (first != label_codes.UNKNOWN) & (second != label_codes.UNKNOWN)
    other = torch.where(swap, first, second)
    keep &= _other_key_rank(other, key_of, key, device)
    own_role = roles[int(codes[0])]
    keep &= roles[other.long().clamp(0, 65535)] != own_role
    if not bool(keep.any()):
        return None
    triangles = triangles[keep]
    triangles = torch.where(swap[keep][:, None], triangles[:, [0, 2, 1]], triangles)
    used, local = torch.unique(triangles, return_inverse=True)
    mm = vertices[used]
    if chest_map is not None:
        mm = _carry(chest_map, key, mm)
    native = chest_to_native(scene, mm)
    local = _oriented(native, local.reshape(-1, 3), flip)
    return Candidates(native, local, np.zeros(len(local), np.int32), [f"chest:{key}"])


def _other_key_rank(other_codes, key_of, key, device):
    """True where the group on the other side sorts after ``key`` (this group emits the pair)."""
    table = np.zeros(65536, bool)
    for code, other in key_of.items():
        table[code] = other > key
    return torch.as_tensor(table, device=device)[other_codes.long().clamp(0, 65535)]


def _carry(chest_map, key, mm):
    """Move vertices of a group of the reference chest to its position (``us``)."""
    kind = key[0]
    p = mm.float()
    if kind == MOVING:
        return chest_map.forward(p).double()
    if kind == RIGID:
        bone = chest_map._bones.get(key[1])
        if bone is None:
            return mm
        moved = (p - bone["pivot"]) @ bone["matrix"].T + bone["pivot"] + bone["translation"]
        return moved.double()
    return mm


# ----------------------------------------------------------------------------- vessel surfaces
def vessel_candidates(scene, vessel_scene, device, *, spacing_mm=0.5):
    """Lumen and outer-wall surfaces of every vessel system of ``vessel_scene`` (native metres),
    without the truncation faces where a vessel is cut flat at the edge of its data."""
    layer, state = vessel_scene.layer, vessel_scene.state
    flip = not orientation_preserving(scene)
    parts = []
    for index, system in enumerate(SYSTEMS):
        for level in ("lumen", "wall"):
            mesh = layer.surface(system, level, state, spacing_mm)
            if not len(mesh.triangles):
                continue
            mm = mesh.vertices.double().to(device)
            native = chest_to_native(scene, mm)
            triangles = mesh.triangles.long().to(device)
            outward = _outward(layer, state, index, level, mm, triangles)
            triangles = torch.where(outward[:, None], triangles, triangles[:, [0, 2, 1]])
            keep = ~_truncation_face(layer, state, index, mm, triangles)
            triangles = _oriented(native, triangles[keep], flip)
            parts.append(
                Candidates(
                    native,
                    triangles,
                    np.zeros(len(triangles), np.int32),
                    [f"vessel:{system}:{level}"],
                )
            )
    return Candidates.join(parts) if parts else Candidates.empty(device)


def _truncation_face(layer, state, system_index, mm, triangles, probe_mm=CAP_PROBE_MM):
    """Triangles where the vessel data ends rather than the vessel: a point ``probe_mm`` off the
    surface is outside the support of the system's data (its distance saturates at the layer's
    reach), which a real lumen or wall surface never is. A vessel cut flat at the edge of its
    data presents such a face; it is no acoustic interface (blood against nothing)."""
    p = mm[triangles]
    cross = torch.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0], dim=1)
    normal = cross / cross.norm(dim=1).clamp_min(1e-30)[:, None]
    centre = p.mean(1)
    out = torch.zeros(len(centre), dtype=torch.bool, device=mm.device)
    for start in range(0, len(centre), 1 << 20):
        s = slice(start, start + (1 << 20))
        for sign in (-1.0, 1.0):
            d = layer.distance((centre[s] + sign * probe_mm * normal[s]).float(), state)
            out[s] |= d.distance[:, system_index] >= layer.reach_mm - 1e-3
    return out


def _outward(layer, state, system_index, level, mm, triangles, probe_mm=0.1):
    """Whether the raw normal of each triangle points to increasing level-set value."""
    p = mm[triangles]
    cross = torch.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0], dim=1)
    normal = cross / cross.norm(dim=1).clamp_min(1e-30)[:, None]
    centre = p.mean(1)
    out = torch.empty(len(centre), dtype=torch.bool, device=mm.device)
    for start in range(0, len(centre), 1 << 20):
        s = slice(start, start + (1 << 20))
        inner = layer.distance((centre[s] - probe_mm * normal[s]).float(), state)
        outer = layer.distance((centre[s] + probe_mm * normal[s]).float(), state)
        di, do = inner.distance[:, system_index], outer.distance[:, system_index]
        if level == "wall":
            di, do = di - inner.wall_mm[:, system_index], do - outer.wall_mm[:, system_index]
        out[s] = do > di
    return out


# ------------------------------------------------------------------------- frame classification
def side_codes(layer, candidates, index, positions, offset_m=SIDE_OFFSET_M):
    """Layered class codes on both sides of the candidate triangles ``index`` in a frame, and the
    centroid, area and clip mask (True where the moving native heart owns the place)."""
    centre, normal, area = candidates.geometry()
    centre, normal, area = centre[index], normal[index], area[index]
    behind, ahead = centre - offset_m * normal, centre + offset_m * normal
    first, second = layer.compose(behind, positions), layer.compose(ahead, positions)
    # the native heart's own surface is not repeated: a side in its footprint clips the triangle
    clip = native_footprint(layer, behind, positions) | native_footprint(layer, ahead, positions)
    return first, second, centre, area, clip


def native_footprint(layer, points, positions):
    """Whether the native heart owns ``points`` in the frame (source footprint, pulled back; for a
    layered model without the native tissue its vein mouths and artery tubes open)."""
    owner = getattr(layer, "native_footprint", None)
    if callable(owner):
        return owner(points, positions)
    native = layer.scene.native
    if native is None:
        return torch.zeros(len(points), dtype=torch.bool, device=points.device)
    source = (
        points
        if positions is None or layer.motion is None
        else layer.motion.pull_back(points, positions)
    )
    out = torch.zeros(len(points), dtype=torch.bool, device=points.device)
    for start in range(0, len(points), 1 << 21):
        chunk = source[start : start + (1 << 21)]
        out[start : start + len(chunk)] = native.classify(chunk.float()) > 0
    return out


def reflector_pairs(layer, first, second, clip):
    """Part ids of both sides and the mask of triangles that are reflectors."""
    lut = layer._code_to_part
    a, b = lut[first.long()], lut[second.long()]
    keep = (a >= 0) & (b >= 0) & (a != b) & ~clip
    pericardial = torch.as_tensor(PERICARDIAL_IDS, device=a.device)
    keep &= ~torch.isin(a, pericardial) & ~torch.isin(b, pericardial)
    roles = layer._native_roles
    table = torch.zeros((max(roles) + 1,), dtype=torch.int64, device=a.device)
    names = sorted({r for r in roles.values()})
    for pid, role in roles.items():
        table[pid] = names.index(role) + 1
    same = table[a.clamp(0, len(table) - 1)] == table[b.clamp(0, len(table) - 1)]
    return a, b, keep & ~same


# ------------------------------------------------------------------------------- statistics
def packet_statistics(layer, packets, *, tolerance_deg=1.0):
    """Triangles, area (mm^2) and axis-aligned area of anatomy packets per material pair.

    ``axis aligned`` is the area whose normal lies within ``tolerance_deg`` of a coordinate axis of
    the model volume (the frame of the voxel-face reflectors this replaces)."""
    cosine = float(np.cos(np.deg2rad(tolerance_deg)))
    out = {}
    for item in packets:
        if not item.name.startswith("anatomy:") or not len(item.triangles):
            continue
        tri = item.triangles.long()
        used = torch.unique(tri)
        native = item.positions[used].detach().cpu().numpy()
        volume = layer.model.native_to_volume(native, layer.position)
        lookup = np.full(len(item.positions), -1, np.int64)
        lookup[used.cpu().numpy()] = np.arange(len(used))
        p = volume[lookup[tri.cpu().numpy()]]
        cross = np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0])
        norm = np.linalg.norm(cross, axis=1)
        area = 0.5 * norm
        aligned = (np.abs(cross / np.maximum(norm, 1e-30)[:, None]).max(1) >= cosine) & (norm > 0)
        key = f"{item.first_role}|{item.second_role}"
        row = out.setdefault(key, [0, 0.0, 0.0])
        row[0] += len(tri)
        row[1] += float(area.sum())
        row[2] += float(area[aligned].sum())
    return out
