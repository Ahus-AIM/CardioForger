"""Intraventricular anatomy of an atrioventricular valve: papillary muscles, chordae, the
moderator band (RV) and the optional false tendon (LV). Imaging only, one construction.

Every structure is placed by its anatomical role in the frame of its ventricle, not by the saved
valve anchors (those are commissure proxies and lie within millimetres of the wall in systole).
The frame is the valve-ring center (mean of the saved leaflet shell) and a fixed apical wall
vertex; both move with the mesh, so the long axis ``a``, its length ``L`` and the radial vector
``r`` from the axis to a wall point are known at every saved frame.

* A papillary head has its base on the wall (barycentric on one myocardial cavity triangle,
  found once by a ray from the long axis at the role's azimuth and height) and rises toward the
  valve: ``tip = base - dz L(t)/L(ref) a(t) - rho r_b(t)``. ``dz`` and ``rho`` follow from the
  role's length and angle to the long axis at the reference frame; the radial part follows the
  wall, so the tip keeps its clearance from the wall as the cavity shrinks.
* Chords run from the tip of the head nearest to each saved leaflet chord attachment (or, in the
  RV, from the septal wall when that is nearer: septal-leaflet chords insert there directly) to
  that attachment. Chords are imaging geometry; the simulation does not see them.
* The moderator band joins the RV septal surface to the base of the anterior papillary muscle,
  both ends bound to wall triangles. The false tendon joins the LV septum to the free wall or a
  papillary muscle; it exists in a seeded fraction of the hearts.

Muscles and the band are myocardium, chords and the tendon connective tissue; the fiber axis
follows each body.
"""

import hashlib
import json
import math
from collections.abc import Callable
from dataclasses import asdict, dataclass, field

import numpy as np
import torch

from cardioforger.imaging import parts as mesh_parts
from cardioforger.imaging.scene.fibres import (
    LayerAxialFibreAttachment,
)
from cardioforger.imaging.scene.layer import LayerInterface, LayerScatterers
from cardioforger.imaging.scene.ventricle import (
    LEVELS,
    SECTORS,
    Ventricle,
    perpendicular,
    unit,
)

PARTS = ("scene:papillary_muscle", "scene:chordae", "scene:trabeculae")
GROUP = 8  # primitives per spatial group of the occupancy test
POLICY = "intraventricular_strands_v1"  # recorded in training states; change with the geometry law


def geometry_record(layers):
    """Policy and layer identities of the scene's intraventricular geometry (state metadata)."""
    found = {layer.name: layer.identity for layer in layers if isinstance(layer, SubvalvularLayer)}
    return {"policy": POLICY, "identities": found} if found else {"policy": "absent"}


CHUNK = 65536
TAPER_START = 0.65
CLEARANCE = 0.45


@dataclass(frozen=True)
class MuscleSpec:
    """A papillary muscle by role: where its base is, how long and wide it is, how it rises.

    ``azimuth_deg`` is the angle about the long axis from the direction to the other ventricle
    (0, the septum) toward the anterior wall (+90); ``height`` the base height as a fraction of the
    ring-to-apex distance; ``radius_m`` the trunk radius of each of ``heads`` heads;
    ``rise_deg`` the angle between the muscle and the wall at the reference frame."""

    role: str
    azimuth_deg: float
    height: float
    heads: int
    length_m: float
    radius_m: float
    rise_deg: float

    def __post_init__(self):
        if not isinstance(self.role, str) or not self.role:
            raise ValueError("muscle role must be a name")
        if type(self.heads) is not int or not 1 <= self.heads <= 3:
            raise ValueError("muscle heads must be an integer in [1, 3]")
        for name in ("azimuth_deg", "height", "length_m", "radius_m", "rise_deg"):
            value = getattr(self, name)
            if isinstance(value, bool) or not math.isfinite(value):
                raise ValueError(f"{name} must be finite")
        if not 0.05 <= self.height <= 0.95:
            raise ValueError("muscle height must lie in [0.05, 0.95]")
        if self.length_m <= 0 or self.radius_m <= 0 or not 0 < self.rise_deg < 90:
            raise ValueError("muscle length and radius must be positive, rise in (0, 90) degrees")


@dataclass(frozen=True)
class StrandSpec:
    """Trabeculae as ``count`` discrete cords (tubes of the layer, barycentrically bound to wall
    triangles at both ends, or to a papillary head), not a layer: placed over the wall with
    probability ``weights`` (level x sector, zero where the wall is bare), running at
    +/- ``crossing_deg`` to the long axis in the wall plane, ``length_m`` and ``radius_m`` (min,
    max; log-uniform) long and thick. A cord between two nearby wall points is a ridge, a longer
    one floats free over the cavity; ``head_fraction`` of them end on a papillary muscle."""

    count: int
    length_m: tuple
    radius_m: tuple
    crossing_deg: float
    head_fraction: float
    smooth_outflow_m: float
    weights: dict
    seed: int = 20261214

    def __post_init__(self):
        for name in ("length_m", "radius_m"):
            low, high = (float(v) for v in getattr(self, name))
            object.__setattr__(self, name, (low, high))
            if not 0 < low <= high or not math.isfinite(high):
                raise ValueError(f"{name} must be a positive increasing pair")
        if type(self.count) is not int or self.count < 0 or type(self.seed) is not int:
            raise ValueError("strand count and seed must be integers, count >= 0")
        if not 0 < self.crossing_deg < 90 or not 0 <= self.head_fraction <= 1:
            raise ValueError("strand crossing in (0, 90) degrees, head_fraction in [0, 1]")
        if not self.smooth_outflow_m >= 0:
            raise ValueError("smooth_outflow_m must be >= 0")
        if set(self.weights) != set(LEVELS) or any(
            set(self.weights[level]) != set(SECTORS)
            or not all(0 <= v <= 1 for v in self.weights[level].values())
            for level in LEVELS
        ):
            raise ValueError("strand weights: every level and sector, values in [0, 1]")


def _weights(basal, mid, apical):
    return {
        level: dict(zip(SECTORS, values, strict=True))
        for level, values in zip(LEVELS, (basal, mid, apical), strict=True)
    }


# LV: strongest at the apical and the lateral/anterior/inferior walls (Kawel et al., MESA), bare
# base and mid septum, some at the apical septum. RV: coarse, including the apical septum.
LEFT_STRANDS = StrandSpec(
    90, (0.008, 0.030), (0.0005, 0.0012), 35.0, 0.15, 0.02,
    _weights((0, 0, 0, 0), (0, 0.5, 0.9, 0.7), (0.3, 1, 1, 1)),
)  # fmt: skip
RIGHT_STRANDS = StrandSpec(
    45, (0.010, 0.035), (0.0009, 0.0020), 40.0, 0.10, 0.03,
    _weights((0, 0.3, 0.3, 0.3), (0.4, 0.8, 0.8, 0.8), (1, 1, 1, 1)),
)  # fmt: skip

LEFT_MUSCLES = (
    MuscleSpec("anterolateral", 145.0, 0.50, 1, 0.020, 0.0040, 45.0),
    MuscleSpec("posteromedial", -80.0, 0.48, 2, 0.020, 0.0030, 45.0),
)
RIGHT_MUSCLES = (
    MuscleSpec("anterior", 100.0, 0.52, 1, 0.0105, 0.0035, 45.0),
    MuscleSpec("posterior", -110.0, 0.55, 2, 0.012, 0.0028, 45.0),
)


@dataclass(frozen=True)
class SubvalvularSpec:
    """Mitral (LV) recipe: papillary muscles by role, chords and the optional false tendon."""

    muscles: tuple = LEFT_MUSCLES
    base_flare: float = 0.3
    base_embed_m: float = 0.001
    chord_radius_m: float = 0.00025
    basal_chords_per_head: int = 2
    basal_chord_radius_m: float = 0.0005
    strands: StrandSpec = LEFT_STRANDS
    ring_points: int = 12
    axial_samples: int = 10
    false_tendon_probability: float = 0.5
    false_tendon_radius_m: float = 0.001
    valve = "mitral"

    def __post_init__(self):
        muscles = tuple(m if isinstance(m, MuscleSpec) else MuscleSpec(**m) for m in self.muscles)
        object.__setattr__(self, "muscles", muscles)
        if not isinstance(self.strands, StrandSpec):
            object.__setattr__(self, "strands", StrandSpec(**self.strands))
        self._validate()

    def recipe(self):
        """The JSON form of the recipe (lists, not tuples): what a scene file carries."""
        return json.loads(json.dumps(asdict(self)))

    @property
    def outer_scale(self):
        return 1 + self.base_flare

    def _validate(self):
        if not self.muscles:
            raise ValueError("a recipe needs at least one papillary muscle")
        if len({m.role for m in self.muscles}) != len(self.muscles):
            raise ValueError("muscle roles must be distinct")
        for name in ("base_flare", "false_tendon_probability"):
            value = getattr(self, name)
            if isinstance(value, bool) or not math.isfinite(value) or not 0 <= value <= 1:
                raise ValueError(f"{name} must be finite in [0, 1]")
        for name in (
            "base_embed_m",
            "chord_radius_m",
            "basal_chord_radius_m",
            "false_tendon_radius_m",
        ):
            value = getattr(self, name)
            if isinstance(value, bool) or not math.isfinite(value) or value <= 0:
                raise ValueError(f"{name} must be finite and positive")
        if type(self.basal_chords_per_head) is not int or not 0 <= self.basal_chords_per_head <= 4:
            raise ValueError("basal_chords_per_head must be an integer in [0, 4]")
        for name, minimum in (("ring_points", 6), ("axial_samples", 4)):
            if type(getattr(self, name)) is not int or getattr(self, name) < minimum:
                raise ValueError(f"{name} must be an integer >= {minimum}")


@dataclass(frozen=True)
class TricuspidSubvalvularSpec(SubvalvularSpec):
    """Tricuspid (RV) recipe: anterior and posterior muscles, chords, the moderator band.

    No septal papillary muscle: septal-leaflet chords insert on the septal wall."""

    muscles: tuple = RIGHT_MUSCLES
    strands: StrandSpec = RIGHT_STRANDS
    moderator_band_radius_m: float = 0.00225
    moderator_band_heights: tuple = (0.36, 0.50)
    false_tendon_probability: float = 0.0
    valve = "tricuspid"

    def _validate(self):
        super()._validate()
        low, high = self.moderator_band_heights
        object.__setattr__(self, "moderator_band_heights", (float(low), float(high)))
        if not 0.2 <= low < high <= 0.6:
            raise ValueError("moderator_band_heights must be an increasing pair in [0.2, 0.6]")
        if not self.moderator_band_radius_m > 0:
            raise ValueError("moderator_band_radius_m must be positive")
        if self.false_tendon_probability:
            raise ValueError("the RV recipe has no false tendon")


def radial_profile(s, flare=0.0):
    """Broad muscular trunk with a rounded taper to the tip, widened to ``1 + flare`` times the
    trunk over the first quarter (a cone onto the wall)."""
    shoulder = 1 - 0.25 * s
    cap = (1 - ((s - TAPER_START).clamp_min(0) / (1 - TAPER_START)).square()).clamp_min(0).sqrt()
    return shoulder * cap * (1 + flare * (1 - s / 0.25).clamp_min(0))


def axis_frames(endpoints):
    """(axis, first, second) unit vectors (K, 3) of every ``endpoints`` pair (K, 2, 3): a fixed
    choice per current axis; derivatives are local to this chart."""
    axis = unit(endpoints[:, 1] - endpoints[:, 0])
    seed = torch.nn.functional.one_hot(axis.abs().argmin(-1), 3).to(axis)
    first = unit(torch.cross(axis, seed, dim=-1))
    return axis, first, torch.cross(axis, first, dim=-1)


def axis_frame(endpoints):
    axis, first, second = axis_frames(endpoints[None])
    return axis[0], first[0], second[0]


def tube_meshes(endpoints, radius, rings, segments, *, taper=False, flare=0.0):
    """``K`` ``(points, faces)`` pairs of tubes along ``endpoints`` (K, 2, 3) with ``radius`` (K,)
    or a scalar, in one batch of elementwise device ops: open wall junction/chord ends; with
    ``taper`` a muscular profile closed by a nondegenerate tip cap at the second endpoint. The
    faces of one family share a single index tensor."""
    start, stop = endpoints[:, 0], endpoints[:, 1]
    _, first, second = axis_frames(endpoints)
    radius = torch.as_tensor(radius).to(start).expand(len(endpoints))
    s = torch.linspace(0, 0.97 if taper else 1, rings, device=start.device, dtype=start.dtype)
    theta = torch.arange(segments, device=start.device, dtype=start.dtype) * (
        2 * math.pi / segments
    )
    scale = radial_profile(s, flare) if taper else torch.ones_like(s)
    radial = (
        theta.cos()[None, :, None] * first[:, None] + theta.sin()[None, :, None] * second[:, None]
    )
    centres = start[:, None] + s[None, :, None] * (stop - start)[:, None]
    points = (
        centres[:, :, None] + (radius[:, None] * scale[None])[:, :, None, None] * radial[:, None]
    ).reshape(len(endpoints), -1, 3)
    i = torch.arange(rings - 1, device=start.device)[:, None]
    j = torch.arange(segments, device=start.device)[None]
    a = (i * segments + j).expand(-1, segments).flatten()
    b = (i * segments + (j + 1) % segments).expand(-1, segments).flatten()
    faces = torch.cat(
        (torch.stack((a, b, a + segments), 1), torch.stack((b, b + segments, a + segments), 1))
    )
    if taper:
        points = torch.cat((points, stop[:, None]), 1)
        last = (rings - 1) * segments + j.flatten()
        faces = torch.cat(
            (
                faces,
                torch.stack(
                    (
                        last,
                        (rings - 1) * segments + (j.flatten() + 1) % segments,
                        torch.full_like(last, points.shape[1] - 1),
                    ),
                    1,
                ),
            )
        )
    faces = faces.long()
    return [(row, faces) for row in points]


@dataclass
class SubvalvularScatterers(LayerScatterers):
    """Fixed material samples, regenerated from continuous primitive endpoints."""

    endpoint_mover: object = None
    material_mover: object = None
    endpoint_key: str = "subvalvular_endpoints"
    radius_bound: Callable | None = field(default=None, kw_only=True)

    def move_vertices(self, vertices_by_name):
        return self.endpoint_mover(vertices_by_name[self.endpoint_key])

    def material_coordinates(self, reference_frame):
        return self.material_mover(reference_frame)

    def rf_record_radius_bound(self, frames, origin, *, selection=None, motion_reach=None):
        if self.radius_bound is None:
            return None
        return self.radius_bound(frames, origin, motion_reach=motion_reach)


class SubvalvularLayer:
    name = "mitral_subvalvular"
    part_names = PARTS
    epicardial_outside_role = None

    def __init__(self, shell_layer, parts, reference_frame, spec=None, *, valve="mitral"):
        if valve not in ("mitral", "tricuspid"):
            raise ValueError("Subvalvular anatomy requires an atrioventricular valve")
        self.valve = valve
        self.chamber = "LV" if valve == "mitral" else "RV"
        self.name = valve + "_subvalvular"
        self.endpoint_key = self.name + "_endpoints"
        self.shell_layer, self.parts = shell_layer, parts
        spec_class = SubvalvularSpec if valve == "mitral" else TricuspidSubvalvularSpec
        self.spec = spec_class() if spec is None else spec
        if self.spec.valve != valve:
            raise ValueError(f"a {self.spec.valve} recipe cannot build {valve} anatomy")
        self.device = shell_layer.device
        self.reference_frame = reference_frame
        configuration = getattr(
            shell_layer.source,
            "physical_configuration",
            shell_layer.source.provenance.get("physical_configuration", {}),
        )
        if shell_layer.source.coordinate_system == "local" and configuration.get(
            "papillary_follow"
        ):
            raise ValueError(
                "Local moving papillary anchors were not exported; cannot invent chord poses"
            )
        surface = self._surface(reference_frame)
        if not len(surface.chord_edges):
            raise ValueError(
                f"Papillary anatomy requires saved {self.valve} chord anchors and connectivity"
            )
        self.chord_vertices = torch.as_tensor(surface.chord_edges[:, 0].copy(), device=self.device)
        vertices = torch.as_tensor(np.array(reference_frame.positions_m), device=self.device)
        wall = Ventricle(
            parts,
            self.chamber,
            vertices,
            "RV" if self.chamber == "LV" else "LV",
            torch.as_tensor(surface.vertices_m.mean(0), device=self.device),
        )
        self._build(wall, vertices, surface)
        self.reference_endpoints = self.endpoints(reference_frame)
        self.groups = self._groups(self.reference_endpoints)
        payload = {
            "shell": shell_layer.identity,
            "spec": self.spec.recipe(),
            "wall_ids": self.wall_ids.cpu().tolist(),
            "wall_bary": self.wall_bary.cpu().tolist(),
            "chord_roots": self.chord_root.cpu().tolist(),
            "tubes": self.tube_ends.cpu().tolist(),
        }
        self.identity = hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()

    def _surface(self, frame):
        return next(s for s in self.shell_layer._surfaces(frame) if s.name == self.valve)

    # -- construction at the reference frame -------------------------------------------------
    def _build(self, wall, vertices, surface):
        spec, device = self.spec, self.device
        attachments = []  # (triangle ids, barycentric) of every wall attachment

        def attach(row, bary):
            attachments.append((wall.triangles[row], bary))
            return len(attachments) - 1

        def locate(index):
            ids = torch.stack([a[0] for a in attachments])
            bary = torch.stack([a[1] for a in attachments])
            return (vertices[ids] * bary[..., None]).sum(1)[index]

        head_wall, head_far, head_dz, head_rise = [], [], [], []
        head_depth, head_radius, head_muscle = [], [], []
        for number, muscle in enumerate(spec.muscles):
            direction = wall.direction(muscle.azimuth_deg)
            tangent = unit(torch.cross(wall.axis, direction, dim=0))
            spread = 2.3 * muscle.radius_m
            for offset in (np.arange(muscle.heads) - (muscle.heads - 1) / 2) * spread:
                origin = wall.axis_point(muscle.height) + float(offset) * tangent
                head_wall.append(attach(*wall.point(origin, direction, vertices)))
                base = locate(head_wall[-1])
                head_far.append(attach(*wall.opposite(head_wall[-1], attachments, vertices)))
                depth = float(perpendicular(base - wall.ring, wall.axis).norm())
                rise = math.radians(muscle.rise_deg)
                head_dz.append(muscle.length_m * math.cos(rise))
                head_rise.append(muscle.length_m * math.sin(rise))
                head_depth.append(max(depth, 1e-6))
                head_radius.append(muscle.radius_m)
                head_muscle.append(number)
        self.n_head = len(head_wall)
        self.head_wall = torch.tensor(head_wall, device=device)
        self.head_dz = vertices.new_tensor(head_dz)
        self.head_rise = vertices.new_tensor(head_rise)
        self.head_depth = vertices.new_tensor(head_depth)
        self.head_far = torch.tensor(head_far, device=device)
        self.head_muscle = tuple(head_muscle)
        self.apex_vertex = wall.apex
        self.reference_length = wall.length
        tips = self._tips(vertices, wall.ring, locate(slice(None)))
        tubes = []  # (wall a, wall b or -1, head b, fraction along that head, radius, name, kind)
        if self.valve == "tricuspid":
            tubes.append(self._moderator_band(wall, vertices, attach, locate, head_wall))
        else:
            tendon = self._false_tendon(wall, vertices, attach, locate, head_wall, tips)
            if tendon is not None:
                tubes.append(tendon)
        self.n_special = len(tubes)
        tubes += self._strands(wall, vertices, attach, locate, head_wall, tips)
        self.n_strand = len(tubes) - self.n_special
        septal = wall.septal_rows(vertices) if self.valve == "tricuspid" else None
        leaflet = vertices.new_tensor(surface.vertices_m[self.chord_vertices.cpu().numpy()])
        gaps = torch.cdist(leaflet, tips)
        # a chord leaves the head at the azimuth of its leaflet attachment: the chords fan over
        # all heads, instead of all leaving the head nearest the whole leaflet
        turn = wall.azimuth(leaflet)[:, None] - wall.azimuth(tips)[None]
        nearest = torch.atan2(turn.sin(), turn.cos()).abs().argmin(1)
        root_wall = torch.full((len(leaflet),), -1, dtype=torch.long, device=device)
        if septal is not None and len(septal):
            rows, bary, gap = wall.nearest(leaflet, vertices, septal)
            for chord in torch.nonzero(gap < gaps.min(1).values).flatten().tolist():
                root_wall[chord] = attach(rows[chord], bary[chord])
        # basal chords: from the middle of a head to the belly of the leaflet its marginal
        # chords reach, thicker than the marginal ones
        roots = locate(torch.as_tensor(head_wall, device=device))
        origin = torch.where(
            (root_wall >= 0)[:, None], locate(root_wall.clamp_min(0)), tips[nearest]
        )
        lengths = (leaflet - origin).norm(dim=1)
        basal_vertex, basal_head = self._basal_chords(
            surface, leaflet, nearest, wall.axis, vertices, roots, tips, lengths
        )
        self.chord_vertices = torch.cat((self.chord_vertices, basal_vertex))
        self.chord_root = torch.cat(
            (
                torch.stack((nearest, root_wall), 1),
                torch.stack((basal_head, -torch.ones_like(basal_head)), 1),
            )
        )
        self.chord_fraction = torch.cat(
            (
                torch.ones(len(leaflet), dtype=vertices.dtype, device=device),
                torch.full((len(basal_head),), 0.7, dtype=vertices.dtype, device=device),
            )
        )
        self.n_marginal = len(leaflet)
        self.wall_ids = torch.stack([a[0] for a in attachments])
        self.wall_bary = torch.stack([a[1] for a in attachments])
        self.n_tube, count = len(tubes), len(self.chord_vertices)
        self.tube_ends = torch.tensor(
            [[t[0], t[1], t[2]] for t in tubes], dtype=torch.long, device=device
        ).reshape(-1, 3)
        self.tube_fraction = vertices.new_tensor([t[3] for t in tubes])
        self.tube_names = tuple(t[5] for t in tubes[: self.n_special])
        self.tube_kinds = tuple(t[6] for t in tubes)
        self.muscle_count = self.n_head
        self.primitive_count = self.n_head + self.n_tube + count
        self.radii = vertices.new_tensor(
            [
                *head_radius,
                *(t[4] for t in tubes),
                *([spec.chord_radius_m] * self.n_marginal),
                *([spec.basal_chord_radius_m] * len(basal_head)),
            ]
        )
        self.taper = torch.tensor(
            [True] * self.n_head + [False] * (self.n_tube + count), device=device
        )
        # 0: myocardium (muscle, moderator band), 1: connective tissue (chord, tendon),
        # 2: trabecular cord
        index = {"band": 0, "tendon": 1, "strand": 2}
        self.part_index = torch.tensor(
            [0] * self.n_head + [index[k] for k in self.tube_kinds] + [1] * count, device=device
        )
        own = [*head_wall, *(t[0] for t in tubes)]
        own += [
            int(root_wall[k]) if root_wall[k] >= 0 else head_wall[int(nearest[k])]
            for k in range(self.n_marginal)
        ]
        own += [head_wall[int(h)] for h in basal_head]
        self.owner_wall = torch.tensor(own, device=device)

    def _basal_chords(self, surface, leaflet, nearest, axis, vertices, bases, tips, lengths):
        """Leaflet vertices (and the head each leaves from) of the basal chords: a seventh of the
        way from the marginal attachments of each head back toward the valve ring, spread across
        the leaflet, within 1.3 marginal chord lengths of the head."""
        per_head = self.spec.basal_chords_per_head
        empty = torch.empty(0, dtype=torch.long, device=self.device)
        if not per_head or not self.n_head:
            return empty, empty
        ids = torch.unique(torch.as_tensor(np.asarray(surface.triangles))).to(self.device)
        belly = vertices.new_tensor(surface.vertices_m)[ids]
        ring = vertices.new_tensor(surface.vertices_m.mean(0))
        found, heads = [], []
        for head in range(self.n_head):
            mine = nearest == head
            if not bool(mine.any()):
                continue
            edge = leaflet[mine].mean(0)
            root = bases[head] + 0.7 * (tips[head] - bases[head])
            reach = (belly - root).norm(dim=1)
            near = reach <= max(1.3 * float(lengths[mine].mean()), float(reach.min()) + 0.004)
            side = unit(torch.cross(axis, edge - ring, dim=0))
            for k in range(per_head):
                target = edge + 0.15 * (ring - edge) + (k - (per_head - 1) / 2) * 0.006 * side
                gap = (belly - target).norm(dim=1)
                found.append(ids[torch.where(near, gap, torch.full_like(gap, torch.inf)).argmin()])
                heads.append(head)
        if not found:
            return empty, empty
        pairs = torch.unique(
            torch.stack((torch.stack(found), torch.tensor(heads, device=self.device)), 1), dim=0
        )
        return pairs[:, 0], pairs[:, 1]

    def _strands(self, wall, vertices, attach, locate, head_wall, tips):
        """The trabecular cords: ``(wall a, wall b or -1, head, fraction, radius, name, kind)``."""
        spec = self.spec.strands
        device = self.device
        digest = hashlib.sha256(
            f"{self.parts.mesh_identity}{self.valve}{spec.seed}".encode()
        ).digest()
        gen = torch.Generator().manual_seed(int.from_bytes(digest[:8], "little") >> 1)
        corners = vertices[wall.triangles]
        area = 0.5 * torch.cross(
            corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0], dim=1
        ).norm(dim=1)
        weight = wall.regional(corners.mean(1), spec.weights, spec.smooth_outflow_m).clamp(min=0)
        mass = area * weight
        if not spec.count or not float(mass.sum()) > 0:
            return []
        n = 8 * spec.count
        rows = torch.multinomial((mass / mass.sum()).cpu(), n, replacement=True, generator=gen).to(
            device
        )
        draw = torch.rand(n, 9, dtype=torch.float64, generator=gen).to(device)
        root = draw[:, 0].sqrt()
        bary = torch.stack((1 - root, root * (1 - draw[:, 1]), root * draw[:, 1]), 1)
        start = (corners[rows] * bary[..., None]).sum(1)
        normal = unit(
            torch.cross(
                corners[rows, 1] - corners[rows, 0], corners[rows, 2] - corners[rows, 0], dim=1
            )
        )
        inward = vertices[torch.unique(wall.triangles)].mean(0) - start
        normal = torch.where(((normal * inward).sum(1) < 0)[:, None], -normal, normal)
        along = unit(wall.axis - (normal @ wall.axis)[:, None] * normal)
        around = torch.cross(normal, along, dim=1)
        theta = math.radians(spec.crossing_deg) * torch.where(draw[:, 2] < 0.5, 1.0, -1.0)
        theta = theta + (draw[:, 3] - 0.5) * math.radians(24.0)
        way = torch.where(draw[:, 4] < 0.5, 1.0, -1.0)[:, None]
        direction = way * (theta.cos()[:, None] * along + theta.sin()[:, None] * around)
        low, high = spec.length_m
        length = low * (high / low) ** draw[:, 5]
        far_row, far_bary, _ = wall.nearest(start + length[:, None] * direction, vertices)
        end = (vertices[wall.triangles[far_row]] * far_bary[..., None]).sum(1)
        span = (end - start).norm(dim=1)
        far_weight = wall.regional(end, spec.weights, spec.smooth_outflow_m)
        free = (span > 0.5 * low) & (span < 1.2 * high) & (far_weight > 0.1 * float(weight.max()))
        radius = spec.radius_m[0] * (spec.radius_m[1] / spec.radius_m[0]) ** draw[:, 6]
        used = torch.zeros(n, dtype=torch.bool, device=device)
        out = []
        heads = round(spec.head_fraction * spec.count) if self.n_head else 0
        if heads:
            pick = (draw[:, 7] * self.n_head).long().clamp(max=self.n_head - 1)
            fraction = 0.35 + 0.5 * draw[:, 8]
            base = locate(slice(None))[torch.as_tensor(head_wall, device=device)]
            target = base[pick] + fraction[:, None] * (tips[pick] - base[pick])
            reach = (target - start).norm(dim=1)
            near = torch.nonzero((reach >= low) & (reach <= high)).flatten()[:heads]
            used[near] = True
            out.extend(
                (attach(rows[k], bary[k]), -1, int(pick[k]), float(fraction[k]), float(radius[k]))
                for k in near.tolist()
            )
        rest = torch.nonzero(free & ~used).flatten()[: spec.count - len(out)].tolist()
        out.extend(
            (attach(rows[k], bary[k]), attach(far_row[k], far_bary[k]), -1, 0.0, float(radius[k]))
            for k in rest
        )
        return [(*row, "strand", "strand") for row in out]

    def _moderator_band(self, wall, vertices, attach, locate, head_wall):
        """Band from the RV septal surface (height range ``moderator_band_heights``) to the base
        of the anterior papillary muscle: both ends on wall triangles."""
        spec = self.spec
        septal = wall.septal_rows(vertices)
        number = next((i for i, m in enumerate(spec.muscles) if m.role == "anterior"), None)
        if septal is None or not len(septal) or number is None:
            raise ValueError("The moderator band needs an RV septal surface and an anterior muscle")
        end = head_wall[self.head_muscle.index(number)]
        target = locate(end)
        centres = vertices[wall.triangles[septal]].mean(1)
        height = ((centres - wall.ring) @ wall.axis) / wall.length
        low, high = spec.moderator_band_heights
        window = septal[(height >= low) & (height <= high)]
        rows, bary, _ = wall.nearest(target[None], vertices, window if len(window) else septal)
        return (attach(rows[0], bary[0]), end, -1, 0.0, spec.moderator_band_radius_m,
                "moderator_band", "band")  # fmt: skip

    def _false_tendon(self, wall, vertices, attach, locate, head_wall, tips):
        """The seeded LV false tendon: from the septum to the free wall or to the middle of a
        papillary muscle, in the apical half; None in the hearts that have none."""
        spec = self.spec
        digest = hashlib.sha256(str(self.parts.mesh_identity).encode()).digest()
        rng = np.random.default_rng(int.from_bytes(digest[:8], "little"))
        present, partner, height, scale, head = rng.random(5)
        if present >= spec.false_tendon_probability:
            return None
        radius = spec.false_tendon_radius_m * (0.5 + scale)
        if partner < 0.5 and self.n_head:
            number = int(head * self.n_head)
            mid = 0.5 * (locate(head_wall[number]) + tips[number])
            level = float((mid - wall.ring) @ wall.axis) / wall.length
            end, far, fraction = -1, number, 0.5
        else:
            level = 0.55 + 0.20 * height
            far, fraction = -1, 0.0
        row, bary = wall.point(wall.axis_point(level), wall.direction(0.0), vertices)
        septum = attach(row, bary)
        if far < 0:
            row, bary = wall.point(wall.axis_point(level), wall.direction(180.0), vertices)
            end = attach(row, bary)
        return (septum, end, far, fraction, radius, "false_tendon", "tendon")

    # -- geometry at a saved frame -----------------------------------------------------------
    def _tips(self, positions, ring, wall_points):
        """Tips (heads, 3): the base moved toward the valve along the current long axis and
        across the cavity toward the wall opposite the base. The rise follows the radial
        distance of the base from the axis (square root: a papillary muscle shortens less than
        the wall moves) and never exceeds a fraction of the width of the cavity there, so the
        tip keeps its clearance and the muscle its angle to the wall as the cavity shrinks."""
        axis = positions[self.apex_vertex] - ring
        length = axis.norm()
        axis = axis / length
        base = wall_points[self.head_wall]
        across = wall_points[self.head_far] - base
        offset = base - ring
        depth = (offset - (offset @ axis)[:, None] * axis).norm(dim=1)
        rise = torch.minimum(
            self.head_rise * (depth / self.head_depth).sqrt(), CLEARANCE * across.norm(dim=1)
        )
        return (
            base
            - (self.head_dz * (length / self.reference_length))[:, None] * axis
            + rise[:, None] * unit(across)
        )

    def endpoints(self, frame):
        """(primitives, 2, 3) world endpoints: heads (base in the wall, tip), tubes, chords."""
        surface = self._surface(frame)
        vertices = torch.as_tensor(
            np.array(frame.positions_m), dtype=torch.float64, device=self.device
        )
        embed = self.spec.base_embed_m
        wall = (vertices[self.wall_ids] * self.wall_bary[..., None]).sum(1)
        ring = vertices.new_tensor(surface.vertices_m.mean(0))
        tips = self._tips(vertices, ring, wall)
        base = wall[self.head_wall]
        pairs = [torch.stack((base + embed * unit(base - tips), tips), 1)]
        if self.n_tube:
            first = wall[self.tube_ends[:, 0]]
            head = self.tube_ends[:, 2]
            inner = base[head.clamp_min(0)]
            inner = inner + self.tube_fraction[:, None] * (tips[head.clamp_min(0)] - inner)
            second = torch.where(
                (self.tube_ends[:, 1] >= 0)[:, None], wall[self.tube_ends[:, 1].clamp_min(0)], inner
            )
            embedded = torch.stack(
                (first + embed * unit(first - second), second + embed * unit(second - first)), 1
            )
            keep = (self.tube_ends[:, 1] >= 0)[:, None]
            pairs.append(
                torch.stack((embedded[:, 0], torch.where(keep, embedded[:, 1], second)), 1)
            )
        head = self.chord_root[:, 0]
        along = base[head] + self.chord_fraction[:, None] * (tips[head] - base[head])
        root = torch.where(
            (self.chord_root[:, 1] >= 0)[:, None], wall[self.chord_root[:, 1].clamp_min(0)], along
        )
        leaflet = vertices.new_tensor(surface.vertices_m[self.chord_vertices.cpu().numpy()])
        pairs.append(torch.stack((root, leaflet), 1))
        return torch.cat(pairs)

    def tensor_vertices(self, frame):
        return {self.endpoint_key: self.endpoints(frame).reshape(-1, 3)}

    # -- interfaces, bounds, occupancy -------------------------------------------------------
    def _interfaces(self, endpoints):
        """Specular surfaces of the heads, the band, the tendon and the chords; the trabecular
        cords add scatterers and occupancy only (as the trabeculae always did)."""
        endpoints = endpoints.reshape(-1, 2, 3)
        heads, special, tubes = self.n_head, self.n_head + self.n_special, self.n_head + self.n_tube
        meshes = [
            *tube_meshes(
                endpoints[:heads],
                self.radii[:heads],
                self.spec.axial_samples,
                self.spec.ring_points,
                taper=True,
                flare=self.spec.base_flare,
            ),
            *(
                tube_meshes(endpoints[heads:special], self.radii[heads:special], 6, 12)
                if self.n_special
                else ()
            ),
            *tube_meshes(endpoints[tubes:], self.radii[tubes:], 2, 8),
        ]
        prefix = "" if self.valve == "mitral" else "tricuspid:"
        count = len(endpoints) - tubes
        names = [
            *(f"{prefix}papillary:{k}" for k in range(heads)),
            *(prefix + name for name in self.tube_names),
            *(f"{prefix}chorda:{k}" for k in range(count)),
        ]
        classes = [
            *(["myocardium"] * heads),
            *(
                "myocardium" if k == "band" else "connective"
                for k in self.tube_kinds[: self.n_special]
            ),
            *(["connective"] * count),
        ]
        return [
            LayerInterface(name, points, faces, kind, "blood", normal_first_to_second=True)
            for name, (points, faces), kind in zip(names, meshes, classes, strict=True)
        ]

    def interfaces(self, frame):
        return self._interfaces(self.endpoints(frame))

    def tensor_interfaces(self, vertices_by_name):
        return self._interfaces(vertices_by_name[self.endpoint_key])

    def rf_record_radius_bound(self, frames, origin, *, selection=None, motion_reach=None):
        """Bound all papillary and chordal samples by their live tube endpoints."""
        if not frames or origin.shape != (3,):
            return None

        def compute():
            endpoints = torch.stack([self.endpoints(frame) for frame in frames])
            centre = origin.to(endpoints)
            extent = (endpoints - centre).abs().sum(-1).amax()
            scale = endpoints.abs().amax() + centre.abs().amax() + 1.0
            radius = float(self.radii.max()) * (1 + self.spec.base_flare)
            # Centers interpolate between endpoints; each of the two radial-axis components has
            # magnitude at most the tube radius. The third radius and a coordinate-scaled FP64
            # margin make this an outward bound.
            upper = extent + 3 * radius + 64 * torch.finfo(torch.float64).eps * scale
            value, span = torch.stack((upper, scale)).tolist()
            return value if math.isfinite(value) and span <= 1e6 else None

        memoize = getattr(motion_reach, "memoize_bound", None)
        return memoize(self, compute) if memoize is not None else compute()

    def _body(self, points, endpoints):
        """(inside (n, P), axial (n, P), radial (n, P, 3)) of ``points`` against every primitive."""
        start, stop = endpoints[:, 0], endpoints[:, 1]
        delta = stop - start
        relative = points[:, None] - start[None]
        axial = (relative * delta).sum(-1) / delta.square().sum(-1).clamp_min(1e-20)
        radial = relative - axial[..., None] * delta
        radius = self.radii.to(points) * torch.where(
            self.taper,
            radial_profile(axial.clamp(0, 1), self.spec.base_flare),
            torch.ones_like(axial),
        )
        inside = (axial >= 0) & (axial <= 1) & (radial.norm(dim=-1) <= radius)
        return inside, axial, radial

    def _inside(self, points, endpoints, index=None):
        """``inside`` of ``_body`` without the radial vectors (the occupancy test needs only
        the distance to the axis, from the squared norms); ``index`` selects primitives."""
        index = torch.arange(len(endpoints), device=endpoints.device) if index is None else index
        endpoints, taper = endpoints[index], self.taper[index]
        start, delta = endpoints[:, 0], endpoints[:, 1] - endpoints[:, 0]
        length2 = delta.square().sum(-1).clamp_min(1e-20)
        relative = points[:, None] - start[None]
        along = (relative * delta).sum(-1)
        axial = along / length2
        radial2 = relative.square().sum(-1) - along * axial
        radius = self.radii.to(points)[index]
        if bool(taper.any()):
            radius = radius * torch.where(
                taper,
                radial_profile(axial.clamp(0, 1), self.spec.base_flare),
                torch.ones_like(axial),
            )
        return (axial >= 0) & (axial <= 1) & (radial2 <= radius * radius)

    def _groups(self, endpoints):
        """Primitive indices in rows of ``GROUP`` (padded by repeats), ordered along a Morton curve
        of the reference midpoints so that the rows are spatially coherent."""
        middle = endpoints.mean(1)
        span = (middle.amax(0) - middle.amin(0)).clamp_min(1e-9)
        cell = ((middle - middle.amin(0)) / span * 1023).long()
        key = torch.zeros(len(middle), dtype=torch.long, device=middle.device)
        for bit in range(10):
            for axis in range(3):
                key |= ((cell[:, axis] >> bit) & 1) << (3 * bit + axis)
        order = key.argsort()
        pad = -len(order) % GROUP
        order = torch.cat((order, order[:pad]))
        return order.reshape(-1, GROUP)

    def _chunks(self, count):
        size = max(1024, 4_000_000 // GROUP)
        return range(0, count, size), size

    def _masks(self, points, endpoints):
        result = [torch.zeros(len(points), dtype=torch.bool, device=points.device) for _ in PARTS]
        endpoints = endpoints.to(points).reshape(-1, 2, 3)
        reach = self.radii.to(points) * (1 + self.spec.base_flare)
        low = torch.minimum(endpoints[:, 0], endpoints[:, 1]) - reach[:, None]
        high = torch.maximum(endpoints[:, 0], endpoints[:, 1]) + reach[:, None]
        # spatially coherent groups of GROUP primitives: a point is tested only against the
        # primitives of the groups whose joint bounding box contains it
        for group in self.groups.to(points.device):
            lo, hi = low[group].amin(0), high[group].amax(0)
            selected = torch.nonzero(((points >= lo) & (points <= hi)).all(1)).flatten()
            starts, size = self._chunks(len(selected))
            for start in starts:
                at = selected[start : start + size]
                inside = self._inside(points[at], endpoints, group)
                for k in range(len(PARTS)):
                    member = self.part_index[group] == k
                    if bool(member.any()):
                        result[k][at] |= inside[:, member].any(1)
        return tuple(result)

    def solid_occupancy(self, points_m, frame):
        return torch.stack(self._masks(points_m, self.endpoints(frame))).any(0)

    def velocity_m_s(self, points_m, frame, previous_frame, next_frame):
        """Moving body/chord velocity from explicitly bracketed saved endpoints.

        Axial attachment follows endpoint motion; the cross-section uses minimal
        rotation of the axis, with no invented twist about an unobserved axis. Where bodies
        overlap, the first in the order muscles, tubes, chords decides.
        """
        low = previous_frame if previous_frame is not None else frame
        high = next_frame if next_frame is not None else frame
        if not low.time_s < high.time_s or not low.time_s <= frame.time_s <= high.time_s:
            raise ValueError("Subvalvular velocity requires saved bracketing frames")
        endpoints = self.endpoints(frame).to(points_m)
        rate = (self.endpoints(high) - self.endpoints(low)).to(points_m) / (
            high.time_s - low.time_s
        )
        axis = endpoints[:, 1] - endpoints[:, 0]
        axis_rate = rate[:, 1] - rate[:, 0]
        omega = torch.cross(axis, axis_rate, dim=-1) / axis.square().sum(
            -1, keepdim=True
        ).clamp_min(1e-20)
        result = torch.zeros_like(points_m)
        starts, size = self._chunks(len(points_m))
        for start in starts:
            chunk = points_m[start : start + size]
            inside, axial, radial = self._body(chunk, endpoints)
            first = inside.to(torch.uint8).argmax(1)
            rows = torch.arange(len(chunk), device=chunk.device)
            value = (
                rate[first, 0]
                + axial[rows, first][:, None] * axis_rate[first]
                + torch.cross(omega[first], radial[rows, first], dim=-1)
            )
            result[start : start + size] = torch.where(
                inside.any(1)[:, None], value, torch.zeros_like(value)
            )
        return result

    def paint(self, part_id, grid, frame):
        painted = part_id.clone(memory_format=torch.contiguous_format)
        allowed = painted == mesh_parts.CHAMBER_SURFACES[self.chamber]
        if self.valve == "mitral":
            allowed |= painted == mesh_parts.PROXY_ID_OFFSET + 37
        indices = allowed.flatten().nonzero().flatten()
        points = grid.indexed_centres(indices)
        masks = self._masks(points, self.endpoints(frame))
        counts, taken = {}, torch.zeros_like(masks[0])
        for name, mask in zip(PARTS, masks, strict=True):  # a body wins over a cord it meets
            selected = indices[mask & ~taken]
            taken |= mask
            painted.reshape(-1)[selected] = mesh_parts.part_ids()[name]
            counts[name] = selected.numel()
        return painted, counts

    # -- ultrasound --------------------------------------------------------------------------
    def scatterers(self, density_per_mm3, seed):
        generator = torch.Generator(device=self.device).manual_seed(
            int(seed) * 1000 + (71 if self.valve == "mitral" else 73)
        )
        reference = self.reference_endpoints
        flare = self.spec.base_flare
        outer = self.radii * torch.where(
            self.taper, torch.tensor(1 + flare, dtype=self.radii.dtype, device=self.device), 1.0
        )
        length = (reference[:, 1] - reference[:, 0]).norm(dim=1)
        # Rejection sample the tapered profile inside the bounding cylinder of each body.
        mean = length * math.pi * outer.square() * 1e9 * density_per_mm3
        group = torch.repeat_interleave(
            torch.arange(len(reference), device=self.device),
            torch.poisson(mean, generator=generator).long(),
        )
        draws = torch.rand(
            (len(group), 3), dtype=torch.float64, device=self.device, generator=generator
        )
        profile = radial_profile(draws[:, 0], flare) / (1 + flare)
        keep = ~self.taper[group] | (draws[:, 1] <= profile.square())
        group, draws = group[keep], draws[keep]
        s = draws[:, 0]
        theta = draws[:, 2] * 2 * math.pi
        offset = (
            torch.stack((theta.cos(), theta.sin()), 1)
            * (outer[group] * draws[:, 1].sqrt())[:, None]
        )
        owner_part = self.part_index[group]
        part_id = torch.tensor(
            [mesh_parts.part_ids()[name] for name in PARTS], dtype=torch.int32, device=self.device
        )[owner_part]
        counts = {name: int((owner_part == k).sum()) for k, name in enumerate(PARTS)}

        def move(endpoints):
            endpoints = endpoints.reshape(-1, 2, 3)
            _, first, second = axis_frames(endpoints)
            pair = endpoints[group]
            return (
                pair[:, 0]
                + s[:, None] * (pair[:, 1] - pair[:, 0])
                + offset[:, :1] * first[group]
                + offset[:, 1:] * second[group]
            )

        def directions(vertices, frame=None, independent_vertices=None):
            endpoints = (
                self.endpoints(self.reference_frame if frame is None else frame)
                if independent_vertices is None
                else independent_vertices[self.endpoint_key].reshape(-1, 2, 3)
            )
            return unit(endpoints[:, 1] - endpoints[:, 0])[group]

        def material_coordinates(frame):
            material_vertices = torch.as_tensor(
                np.array(frame.positions_m), dtype=torch.float64, device=self.device
            )
            seed_vertices = material_vertices.new_tensor(self.reference_frame.positions_m)

            def triangle_basis(triangle):
                first = unit(triangle[:, 1] - triangle[:, 0])
                normal = unit(torch.cross(first, triangle[:, 2] - triangle[:, 0], dim=1))
                return torch.stack((first, torch.cross(normal, first, dim=1), normal), 1)

            target_tri = material_vertices[self.wall_ids]
            seed_tri = seed_vertices[self.wall_ids]
            rotation = triangle_basis(seed_tri).transpose(1, 2) @ triangle_basis(target_tri)
            source_base = (seed_tri * self.wall_bary[..., None]).sum(1)
            target_base = (target_tri * self.wall_bary[..., None]).sum(1)
            owners = self.owner_wall[group]
            positions = move(reference)
            material = target_base[owners] + torch.einsum(
                "ni,nij->nj", positions - source_base[owners], rotation[owners]
            )
            direction = unit(reference[:, 1] - reference[:, 0])[group]
            material_direction = torch.einsum("ni,nij->nj", direction, rotation[owners])
            return material, unit(material_direction)

        attachment = LayerAxialFibreAttachment(
            len(group),
            directions,
            "Myocardial fibres along the current wall-base to tip axis of each body",
        )
        return SubvalvularScatterers(
            part_id,
            counts,
            int(seed),
            lambda frame: move(self.endpoints(frame)),
            lambda: attachment,
            move,
            material_coordinates,
            self.endpoint_key,
            radius_bound=self.rf_record_radius_bound,
        )

    def metadata(self):
        return {
            "name": self.name,
            "identity": self.identity,
            "policy": POLICY,
            "spec": self.spec.recipe(),
            "parts": PARTS,
            "muscles": len(self.spec.muscles),
            "heads": self.n_head,
            "tubes": list(self.tube_names),
            "strands": self.n_strand,
            "valve": self.valve,
            "ventricle": self.chamber,
            "chordae": len(self.chord_vertices),
            "marginal_chordae": self.n_marginal,
            "wall_source_vertex_ids": self.wall_ids.cpu().tolist(),
            "wall_barycentric_weights": self.wall_bary.cpu().tolist(),
            "reference_time_s": float(self.reference_frame.time_s),
            "placement": (
                "Bases on the wall at each muscle's azimuth and height about the ventricular "
                "long axis (valve-ring centre to a fixed apical vertex); tips rise toward the "
                "valve by the role's length and angle to the axis and follow the wall frame at "
                "every saved frame. Chords run from the nearest tip (RV: or the septal wall) to "
                "the saved leaflet chord attachments."
            ),
            "reference_endpoints_m": self.reference_endpoints.cpu().tolist(),
            "fibres": "Longitudinal axes of each body; existing myocardial angle law/strength",
            "qualification": (
                "Imaging-only anatomical prior from published morphometry, not subject-specific "
                "anatomy, active papillary mechanics or fluid coupling."
            ),
        }
