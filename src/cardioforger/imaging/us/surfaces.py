"""Persistent interface scatterers on the epicardium and the endocardium (first order, assumed).

Thin bright layers are mostly interface echoes, not volume speckle. Two surface families
are sampled once at a declared density per mm^2 (area-proportional, barycentric weights, so
they ride the mesh exactly):

- epicardium: faces of myocardial elements (labels 30-33) that no other myocardial element
  shares and that are not cavity faces; the other side is the protocol's ``outside_role``
  (default ``pericardial_surface``; ``fat`` when a scene supplies the pericardial region, whose
  fat layer then touches the epicardium). Faces shared with a non-myocardial element (valve
  block, surround) are kept and get the same outside role: an assumption, recorded in the
  metadata.
- endocardium: the four cavity triangle sets; the other side is the ``blood`` role.
- scene interfaces (optional, ``LayerInterface`` of ``imaging.scene.layer``): offset surfaces
  such as the fibrous pericardium's inner face, sampled once on their reference triangles and
  evaluated per frame on that frame's offset vertices, with the reflection coefficient of the
  two roles they separate. Vertex ids use cumulative interface vertex counts;
  ``evaluate`` takes the frame vertices followed by each interface's.
"""

import contextlib
import hashlib
import json
from dataclasses import dataclass

import numpy as np
import torch

from cardioforger.anatomy.native_exclusion import BLOCKED_KEYS, OPENING_KEYS
from cardioforger.imaging import parts as mesh_parts
from cardioforger.imaging.us import anisotropy
from cardioforger.imaging.us.scatterers import CHUNK, _generator

MM2 = 1e-6  # m^2 per mm^2
FACE_VERTICES = ((1, 2, 3), (0, 2, 3), (0, 1, 3), (0, 1, 2))
MAX_KEY_NODES = 2_097_151  # three vertex ids packed in 63 bits


def impedance(role):
    return role.density_kg_m3 * role.sound_speed_m_s


def reflection_coefficient(first, second):
    """Normal-incidence pressure reflection magnitude ``|Z1 - Z2| / (Z1 + Z2)`` of two roles."""
    z1, z2 = impedance(first), impedance(second)
    return abs(z1 - z2) / (z1 + z2)


def lobe(cosine, power):
    """Illustrative rough-surface lobe ``|cos|^p``: 1 at normal incidence, monotone."""
    return cosine.abs() ** power


def _keys(faces, node_count):
    if node_count > MAX_KEY_NODES:
        raise ValueError("Mesh too large for packed face keys")
    s = faces.sort(dim=1).values
    return (s[:, 0] * node_count + s[:, 1]) * node_count + s[:, 2]


def epicardial_faces(parts):
    """Faces (T, 3) of myocardial elements with no other myocardial element and no cavity."""
    myocardium = torch.isin(
        parts.labels, torch.tensor(mesh_parts.MYOCARDIUM_LABELS, device=parts.labels.device)
    )
    cells = parts.cells[myocardium]
    faces = torch.cat([cells[:, list(f)] for f in FACE_VERTICES])
    keys = _keys(faces, parts.node_count)
    _, inverse, counts = torch.unique(keys, return_inverse=True, return_counts=True)
    keep = counts[inverse] == 1
    cavity = torch.cat([t.to(faces.device) for t in parts.cavity_triangles.values()])
    if getattr(parts, "native_arterial_lumens", None):
        cavity = torch.cat(
            [
                cavity,
                *(
                    root.lateral_triangles.to(faces.device)
                    for root in parts.native_arterial_lumens.values()
                ),
            ]
        )
    lumens = getattr(parts, "vein_lumen_triangles", None)
    if lumens:  # native vein roots: the faces of a root's lumen are endocardium, not epicardium
        cavity = torch.cat([cavity, *(t.to(faces.device) for t in lumens.values())])
    keep &= ~torch.isin(keys, _keys(cavity, parts.node_count))
    return faces[keep]


def _endocardial_faces(parts, chamber, device):
    """Faces of the closed cavity surface of ``chamber``; of a mesh with native vein roots also
    the lumen faces of its roots that bound the tube wall (the lid and the port cap bound none)."""
    triangles = parts.cavity_triangles[chamber].to(device)
    lumens = getattr(parts, "vein_lumen_triangles", None)
    if not lumens or chamber not in lumens:
        return triangles
    cells = parts.cells.to(device)
    myocardium = torch.isin(parts.labels.to(device), cells.new_tensor(mesh_parts.MYOCARDIUM_LABELS))
    wall = cells[myocardium]
    wall_keys = _keys(torch.cat([wall[:, list(f)] for f in FACE_VERTICES]), parts.node_count)
    lumen = lumens[chamber].to(device)
    return torch.cat([triangles, lumen[torch.isin(_keys(lumen, parts.node_count), wall_keys)]])


def _owner_map(parts, device):
    cells = parts.cells.to(device)
    cells = cells[
        torch.isin(parts.labels.to(device), cells.new_tensor(mesh_parts.MYOCARDIUM_LABELS))
    ]
    faces = torch.cat([cells[:, list(face)] for face in FACE_VERTICES])
    opposite = torch.cat([cells[:, drop] for drop in range(4)])
    keys, inverse, counts = torch.unique(
        _keys(faces, parts.node_count), sorted=True, return_inverse=True, return_counts=True
    )
    owner_opposite = torch.zeros_like(keys)
    owner_opposite.scatter_(0, inverse, opposite)
    return keys, counts, owner_opposite


def _mesh_sides(triangles, points, node_count, owners):
    keys, counts, opposite = owners
    found = torch.zeros(len(triangles), dtype=torch.long, device=triangles.device)
    owner = torch.full_like(found, -1)
    if len(keys):
        query = _keys(triangles, node_count)
        index = torch.searchsorted(keys, query).clamp_max(len(keys) - 1)
        found = torch.where(keys[index] == query, counts[index], 0)
        owner = torch.where(found == 1, opposite[index], -1)
    tri = points[triangles]
    cross = torch.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0], dim=1)
    side = (cross * (tri.mean(1) - points[owner.clamp_min(0)])).sum(1)
    valid = (found == 1) & torch.isfinite(side) & (side != 0)
    orientation = torch.where(valid, side.sign(), 0).to(torch.int8)
    return (
        orientation,
        owner,
        {
            "missing_myocardial_owner_faces": int((found == 0).sum()),
            "ambiguous_myocardial_owner_faces": int((found > 1).sum()),
            "invalid_reference_owner_geometry_faces": int(((found == 1) & ~valid).sum()),
        },
    )


@dataclass
class _SideBinding:
    group: int
    start: int
    triangles: torch.Tensor
    chosen: torch.Tensor
    orientation: torch.Tensor
    area_mm2: torch.Tensor
    opposite: torch.Tensor | None = None
    scene_index: int | None = None
    scene_normal_first_to_second: bool | None = None


@dataclass
class SurfaceScatterers:
    vertex_ids: torch.Tensor  # (N, 3) int64
    barycentric: torch.Tensor  # (N, 3) float64
    group: (
        torch.Tensor
    )  # (N,) int32: 0 epicardium, 1-4 endocardium of mesh_parts.CHAMBERS, 5.. scene
    weight: torch.Tensor  # (N,) float64 gain * R * mm^2 per sample
    reference_twice_area_m2: torch.Tensor  # (N,) float64 of the sampled triangle
    lobe_power: float
    seed: int
    summary: dict
    outside_role: str
    node_count: int
    normal_orientation: torch.Tensor | None = None
    contrast_sign: torch.Tensor | None = None
    side_bindings: tuple = ()
    polarity_scope: dict | None = None
    signed_weight: torch.Tensor | None = None

    @property
    def count(self):
        return len(self.weight)

    @classmethod
    def sample(
        cls,
        parts,
        roles,
        reference_positions,
        settings,
        seed,
        device,
        outside_role=None,
        scene_interfaces=(),
        exclude_block_labels=(),
    ):
        """``outside_role`` overrides ``settings.outside_role`` (the role against the epicardium);
        ``scene_interfaces`` are reference-frame ``LayerInterface`` objects."""
        outside = settings.outside_role if outside_role is None else outside_role
        needed = ["myocardium", "blood", outside]
        needed += [r for item in scene_interfaces for r in (item.first_role, item.second_role)]
        for name in needed:
            if name not in roles:
                raise ValueError(f"Role {name!r} has no acoustic properties")
        points = torch.as_tensor(np.array(reference_positions, dtype=np.float64), device=device)
        generator = _generator(seed, device, 2)
        # (name, triangles, roles it separates, positions of the triangles' vertex ids, id offset)
        families = [
            ("epicardium", epicardial_faces(parts).to(device), ("myocardium", outside), points, 0)
        ]
        families += [
            (
                f"endocardium:{c}",
                _endocardial_faces(parts, c, device),
                ("myocardium", "blood"),
                points,
                0,
            )
            for c in mesh_parts.CHAMBERS
        ]
        # Closed cavity/volume topology includes numerical valve-opening disks.
        # Only explicitly named disks with no tetrahedral tissue owner are
        # suppressed acoustically. Preserve closed cavities for blood occupancy,
        # all real annular/fibrous tissue, and independent moving leaflet layers.
        excluded_caps = {}
        caps = getattr(parts, "native_orifice_triangles", None)
        if caps is not None and len(caps):
            caps = caps.to(device)
            cells = parts.cells.to(device)
            tissue_faces = cells[:, cells.new_tensor(FACE_VERTICES)].reshape(-1, 3)
            cap_keys = _keys(caps, parts.node_count)
            cap_keys = cap_keys[~torch.isin(cap_keys, _keys(tissue_faces, parts.node_count))]
            filtered = []
            for name, triangles, pair, xyz, offset in families:
                remove = torch.isin(_keys(triangles, parts.node_count), cap_keys)
                excluded_caps[name] = int(remove.sum())
                filtered.append((name, triangles[~remove], pair, xyz, offset))
            families = filtered
        scene_offset = parts.node_count
        if exclude_block_labels:
            selected = torch.isin(
                parts.labels.to(device), torch.tensor(exclude_block_labels, device=device)
            )
            cells = parts.cells.to(device)[selected]
            block_faces = cells[:, torch.tensor(FACE_VERTICES, device=device)].reshape(-1, 3)
            blocked = _keys(block_faces, parts.node_count)
            families = [
                (
                    name,
                    triangles[~torch.isin(_keys(triangles, parts.node_count), blocked)],
                    pair,
                    xyz,
                    offset,
                )
                for name, triangles, pair, xyz, offset in families
            ]
        # Cut faces of the atrial wall at the rings of left-out venous stubs (a layered model's
        # native exclusion): the caps and vein sleeves of the model continue the muscle there,
        # so they are no tissue surface. Those against a left-out label-39 piece leave the
        # families as the faces of label-39 blocks do; those against a label-38 piece keep their
        # place in the draw (the random stream of every other source stays the same) and their
        # samples are silenced.
        derived = getattr(parts, "derived", {})  # mesh parts of a test double carry none
        blocked = derived.get(BLOCKED_KEYS)
        if blocked is not None and len(blocked):
            families = [
                (
                    name,
                    triangles[~torch.isin(_keys(triangles, parts.node_count), blocked.to(device))],
                    pair,
                    xyz,
                    offset,
                )
                for name, triangles, pair, xyz, offset in families
            ]
        opening = derived.get(OPENING_KEYS)
        opening = opening.to(device) if opening is not None and len(opening) else None
        for item in scene_interfaces:
            families.append(
                (
                    f"scene:{item.name}",
                    item.triangles.to(device),
                    (item.first_role, item.second_role),
                    item.positions.to(device),
                    scene_offset,
                )
            )
            scene_offset += len(item.positions)
        signed = settings.reflection_polarity == "signed_chief_ray"
        owners = _owner_map(parts, device) if signed else None
        face_areas = []
        for _, triangles, _, family_points, _ in families:
            edges = family_points[triangles[:, 1:]] - family_points[triangles[:, :1]]
            face_areas.append(torch.cross(edges[:, 0], edges[:, 1], dim=1).norm(dim=1))
        # The packet areas determine the seeded sample counts. Keep the original
        # per-packet reductions and read them back together.
        packet_areas = torch.stack([area.sum() for area in face_areas]).tolist()
        ids, bary, group, weight, twice, summary = [], [], [], [], [], {}
        orientations, contrasts, bindings, cursor = [], [], [], 0
        for index, (name, triangles, pair, _, id_offset) in enumerate(families):
            other = pair[1]
            coefficient = reflection_coefficient(roles[pair[0]], roles[pair[1]])
            gain = settings.gain_for(name)
            if index >= 5:
                item = scene_interfaces[index - 5]
                gain *= item.amplitude_scale
                if item.transmission_roles is not None:
                    a, b = item.transmission_roles
                    inner_r = reflection_coefficient(roles[a], roles[b])
                    gain *= 1.0 - inner_r**2
            twice_area = face_areas[index]
            area_mm2 = packet_areas[index] / 2 / MM2
            count = round(area_mm2 * settings.density_per_mm2) if len(triangles) else 0
            summary[name] = {
                "excluded_nonphysical_orifice_cap_faces": excluded_caps.get(name, 0),
                "faces": len(triangles),
                "area_mm2": area_mm2,
                "samples": count,
                "roles": list(pair),
                "other_side_role": other,
                "reflection_coefficient": coefficient,
                "gain": gain,
            }
            if signed:
                if index < 5:
                    orientation, opposite, details = _mesh_sides(
                        triangles, points, parts.node_count, owners
                    )
                    contract = (
                        "canonical normal away from unique myocardial owner; "
                        "declared other role retained"
                    )
                else:
                    item = scene_interfaces[index - 5]
                    contract = (
                        "unresolved material sides; reference magnitude retained"
                        if item.normal_first_to_second is None
                        else "raw normal first to second"
                        if item.normal_first_to_second
                        else "raw normal second to first"
                    )
                    value = (
                        0
                        if item.normal_first_to_second is None
                        else (1 if item.normal_first_to_second else -1)
                    )
                    orientation = torch.full_like(twice_area, value, dtype=torch.int8)
                    opposite, details = None, {}
                orientation = torch.where(
                    torch.isfinite(twice_area) & (twice_area > 0), orientation, 0
                )
                summary[name]["polarity"] = {"normal_contract": contract, **details}
            if count == 0:
                if signed:
                    bindings.append(
                        _SideBinding(
                            index,
                            cursor,
                            triangles,
                            triangles.new_empty(0),
                            orientation,
                            twice_area / (2 * MM2),
                            opposite,
                            None if index < 5 else index - 5,
                            None
                            if index < 5
                            else scene_interfaces[index - 5].normal_first_to_second,
                        )
                    )
                continue
            chosen = torch.multinomial(twice_area, count, replacement=True, generator=generator)
            w = -torch.log(
                torch.rand(
                    count, 3, dtype=torch.float64, device=device, generator=generator
                ).clamp_min(1e-300)
            )
            ids.append(triangles[chosen] + id_offset)
            bary.append(w / w.sum(1, keepdim=True))
            group.append(torch.full((count,), index, dtype=torch.int32, device=device))
            sample_weight = torch.full(
                (count,), gain * coefficient * area_mm2 / count, dtype=torch.float64, device=device
            )
            if opening is not None and index < 5:
                on_opening = torch.isin(_keys(triangles[chosen], parts.node_count), opening)
                sample_weight[on_opening] = 0
                summary[name]["silenced_native_opening_samples"] = int(on_opening.sum())
            weight.append(sample_weight)
            twice.append(twice_area[chosen])
            if signed:
                orientations.append(orientation[chosen])
                contrast = impedance(roles[pair[1]]) - impedance(roles[pair[0]])
                contrasts.append(
                    torch.full((count,), int(np.sign(contrast)), dtype=torch.int8, device=device)
                )
                bindings.append(
                    _SideBinding(
                        index,
                        cursor,
                        triangles,
                        chosen,
                        orientation,
                        twice_area / (2 * MM2),
                        opposite,
                        None if index < 5 else index - 5,
                        None if index < 5 else scene_interfaces[index - 5].normal_first_to_second,
                    )
                )
            cursor += count
        if not ids:
            raise ValueError("No interface surface found to sample")
        return cls(
            torch.cat(ids),
            torch.cat(bary),
            torch.cat(group),
            torch.cat(weight),
            torch.cat(twice),
            float(settings.lobe_power),
            int(seed),
            summary,
            outside,
            parts.node_count,
            torch.cat(orientations) if signed else None,
            torch.cat(contrasts) if signed else None,
            tuple(bindings),
        )

    def qualify_polarity(self, frames, imaging_scene=None):
        """Freeze eligibility over the supplied saved endpoints, before any echo capture.

        Unsupported sides and any invalid orientation anywhere in this window keep
        reference magnitude for the entire window. This is not a temporal geometry
        certificate. A different window rebuilds from immutable reference bindings.
        Pass identical full source support to preview and full captures; output frame
        limits do not need to shorten this support.
        """
        if self.normal_orientation is None:
            return None
        frames = list(frames)
        if not frames:
            raise ValueError("Signed surface polarity needs a saved source window")
        scope = {
            "frames": [{"time_s": f.time_s, "source_sha256": f.source_identity} for f in frames],
            "scene_identity": None if imaging_scene is None else imaging_scene.identity,
        }
        key = hashlib.sha256(json.dumps(scope, sort_keys=True).encode()).hexdigest()
        if self.polarity_scope is not None and self.polarity_scope["sha256"] == key:
            return key
        device = self.vertex_ids.device
        scene_identity = scope["scene_identity"]
        if getattr(self, "_static_normal_scene", None) != scene_identity:
            self._static_normal_cache = {}
            self._polarity_applied = {}
            self._static_normal_scene = scene_identity
        cache = getattr(self, "_static_normal_cache", {})
        # Binding -> the static eligibility tensor whose rows and metadata are current.
        applied = getattr(self, "_polarity_applied", {})
        current_static = {}  # binding -> static eligibility current after this window
        hits, misses = 0, 0
        names = list(self.summary)
        window = []
        for frame in frames:
            vertices = torch.as_tensor(np.array(frame.positions_m, dtype=np.float64), device=device)
            interfaces = () if imaging_scene is None else imaging_scene.interfaces(frame)
            if len(interfaces) != len(self.summary) - 5:
                raise ValueError("Signed surface material-side interface count changed")
            window.append((vertices, interfaces))
        from .polarity_batched import scene_normals

        batched = scene_normals(self.side_bindings, window, device, static_cache=cache)
        valid = {}
        for j, binding in enumerate(self.side_bindings):
            if binding.scene_index is None:
                valid[j] = binding.orientation != 0
                for vertices, _ in window:
                    tri = vertices[binding.triangles]
                    cross = torch.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0], dim=1)
                    side = (cross * (tri.mean(1) - vertices[binding.opposite.clamp_min(0)])).sum(1)
                    valid[j] &= torch.isfinite(side) & (side.sign() == binding.orientation)
                continue
            name = names[binding.group]
            pair = self.summary[name]["roles"]
            held = []  # eligibility of static interfaces whose cached evaluation is current
            for _, interfaces in window:
                item = interfaces[binding.scene_index]
                if (
                    f"scene:{item.name}" != name
                    or [item.first_role, item.second_role] != pair
                    or item.normal_first_to_second != binding.scene_normal_first_to_second
                ):
                    raise ValueError("Signed surface material-side topology changed")
                version = None
                if (
                    getattr(item, "static_geometry", False)
                    and item._normal_valid_provider is None
                    and not item.positions.requires_grad
                ):
                    with contextlib.suppress(RuntimeError):
                        version = (item.positions._version, item.triangles._version)
                prior = cache.get(j)
                if (
                    version is not None
                    and prior is not None
                    and prior[0] is item.positions
                    and prior[1] is item.triangles
                    and prior[2] == version
                ):
                    held.append(prior[3])
                    hits += 1
                    continue
                if j not in valid:
                    valid[j] = binding.orientation != 0
                held_normal = batched.get((j, id(item)))
                if held_normal is not None:
                    current, topology_ok = held_normal
                    if not topology_ok:
                        raise ValueError("Signed surface material-side topology changed")
                else:
                    if not torch.equal(item.triangles.to(device), binding.triangles):
                        raise ValueError("Signed surface material-side topology changed")
                    tri = item.positions.to(device)[binding.triangles]
                    cross = torch.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0], dim=1)
                    current = torch.isfinite(cross).all(1) & (cross.square().sum(1) > 0)
                supplied = item.normal_validity()
                if supplied is not None:
                    if supplied.dtype != torch.bool or supplied.shape != valid[j].shape:
                        raise ValueError("Interface normal validity must be one bool per face")
                    current &= supplied.to(device)
                valid[j] &= current
                if version is not None:
                    cache[j] = (item.positions, item.triangles, version, current.detach())
                    misses += 1
            if len(held) == len(window) and all(x is held[0] for x in held):
                current_static[j] = held[0]
                if applied.get(j) is held[0]:
                    continue  # same static evaluation as the previous window: rows are current
            if j not in valid:
                valid[j] = binding.orientation != 0
            for current in held:
                valid[j] &= current
        from .polarity_batched import summarize

        batch_summary = summarize(self.side_bindings, valid, self.normal_orientation)
        if batch_summary is not None:
            rows, selected_bindings, count_rows = batch_summary
            for j, row in zip(selected_bindings, count_rows, strict=True):
                self.summary[names[self.side_bindings[j].group]]["polarity"].update(
                    eligible_faces=int(row[0]),
                    fallback_faces=int(row[1]),
                    eligible_sources=int(row[2]),
                    fallback_sources=int(row[3]),
                    reference_eligible_area_mm2=row[4],
                    reference_fallback_area_mm2=row[5],
                )
        else:
            rows = self.normal_orientation.clone()
            updated, counts = [], []
            for j, binding in enumerate(self.side_bindings):
                if j not in valid:
                    continue
                eligible = valid[j]
                selected = eligible[binding.chosen]
                stop = binding.start + len(binding.chosen)
                rows[binding.start : stop] = torch.where(
                    selected, binding.orientation[binding.chosen], 0
                )
                updated.append(self.summary[names[binding.group]]["polarity"])
                # Exact float64 counts and areas, read from the device in one transfer below.
                counts.append(
                    torch.stack(
                        [
                            eligible.sum().double(),
                            (~eligible).sum().double(),
                            selected.sum().double(),
                            (~selected).sum().double(),
                            binding.area_mm2[eligible].sum().double(),
                            binding.area_mm2[~eligible].sum().double(),
                        ]
                    )
                )
            if counts:
                for item, row in zip(updated, torch.stack(counts).tolist(), strict=True):
                    item.update(
                        eligible_faces=int(row[0]),
                        fallback_faces=int(row[1]),
                        eligible_sources=int(row[2]),
                        fallback_sources=int(row[3]),
                        reference_eligible_area_mm2=row[4],
                        reference_fallback_area_mm2=row[5],
                    )
        self.normal_orientation = rows
        self._static_normal_cache = cache
        self._polarity_applied = current_static
        self.polarity_scope = {
            "sha256": key,
            **scope,
            "static_interface_cache_hits": hits,
            "static_interface_cache_misses": misses,
        }
        return key

    def evaluate(
        self, vertices, origin, scene_vertices=(), *, pressure_boundary=False, with_vectors=False
    ):
        """Positions (N, 3) float64 and amplitudes (N,) float32 in the frame of ``vertices``
        (followed by the frame's vertices of each scene interface, in sampling order).

        ``pressure_boundary`` returns ``(positions, pressure-channel amplitudes, vectors)``.
        ``with_vectors`` returns ``(positions, scalar-law amplitudes, vectors)`` from one pass
        over the sources; both channels equal their separate evaluations.
        """
        if with_vectors and pressure_boundary:
            raise ValueError("Choose with_vectors or pressure_boundary, not both")
        if scene_vertices:
            vertices = torch.cat([vertices, *scene_vertices])
        positions, amplitudes, vectors = [], [], []
        if self.normal_orientation is not None and self.polarity_scope is None:
            raise ValueError("Signed surfaces need qualify_polarity before evaluation")
        start = 0
        for ids, bary, w, ref in zip(
            self.vertex_ids.split(CHUNK),
            self.barycentric.split(CHUNK),
            self.weight.split(CHUNK),
            self.reference_twice_area_m2.split(CHUNK),
            strict=True,
        ):
            triangle = vertices[ids]  # (n, 3, 3)
            position = (triangle * bary[..., None]).sum(1)
            cross = torch.cross(
                triangle[:, 1] - triangle[:, 0], triangle[:, 2] - triangle[:, 0], dim=1
            )
            twice = cross.norm(dim=1)
            normal = cross / twice.clamp_min(1e-30)[:, None]
            beam = anisotropy.insonification_direction(position, origin)
            cosine = (normal * beam).sum(1)
            area_ratio = twice / ref.clamp_min(1e-30)
            directional = lobe(cosine, self.lobe_power)
            amplitude = w * area_ratio * directional
            if self.normal_orientation is not None:
                stop = start + len(ids)
                orientation = self.normal_orientation[start:stop]
                signed = (
                    w * self.contrast_sign[start:stop]
                    if self.signed_weight is None
                    else self.signed_weight[start:stop]
                )
                if pressure_boundary or with_vectors:
                    vector = (-signed * orientation / ref.clamp_min(1e-30))[:, None] * cross
                    vectors.append(vector)
                if pressure_boundary:
                    amplitude = torch.where(orientation != 0, 0, amplitude)
                elif self.signed_weight is None:
                    multiplier = -cosine.sign() * orientation * self.contrast_sign[start:stop]
                    amplitude = amplitude * torch.where(orientation != 0, multiplier, 1)
                else:
                    signed_amplitude = (
                        signed * area_ratio * directional * (-cosine.sign() * orientation)
                    )
                    amplitude = torch.where(orientation != 0, signed_amplitude, amplitude)
            amplitudes.append(amplitude.float())
            positions.append(position)
            start += len(ids)
        result = torch.cat(positions), torch.cat(amplitudes)
        if pressure_boundary or with_vectors:
            if self.normal_orientation is None:
                raise ValueError("Pressure boundary needs qualified signed surface bindings")
            return *result, torch.cat(vectors)
        return result


def describe(surfaces, settings):
    result = {
        "enabled": True,
        "count": surfaces.count,
        "by_family": surfaces.summary,
        "density_per_mm2": settings.density_per_mm2,
        "lobe_power": settings.lobe_power,
        "interface_gain": settings.interface_gain,
        "epicardium_gain": settings.gain_for("epicardium"),
        "endocardium_gain": settings.gain_for("endocardium"),
        "outside_role": surfaces.outside_role,
        "amplitude": (
            "gain(family) * R * (mm^2 per sample) * (deformed/reference area) * |n.b|^p; "
            "gain(family) is epicardium_gain, endocardium_gain or interface_gain (scene "
            "interfaces); "
            "R = |Z1 - Z2| / (Z1 + Z2) with Z = density * sound speed of the two roles"
        ),
        "lobe": "illustrative rough-surface lobe |n.b|^p, not calibrated specular reflection",
        "epicardium_definition": (
            "faces of myocardial elements (labels 30-33) not shared with another myocardial "
            "element and not cavity faces; faces against valve or surround elements included"
        ),
    }
    if surfaces.normal_orientation is not None:
        result["amplitude"] = (
            "gain * signed chief-ray pressure R_eff * reference area per sample * "
            "deformed/reference area * |n.b|^p; unresolved sources retain magnitude"
        )
        result["reflection_polarity"] = {
            "mode": "signed_chief_ray",
            "equation": (
                "R_eff=-sign(n.b)*(Z_second-Z_first)/(Z_first+Z_second), "
                "n:first->second, b:source->array centre"
            ),
            "fallback": (
                "unresolved or orientation-invalid sources retain reference magnitude "
                "over the entire supplied saved window"
            ),
            "eligibility": surfaces.polarity_scope,
            "area_scope": (
                "reference sampling geometry, not a deformed-area or full temporal certificate"
            ),
            "limits": (
                "chief-ray scalar normal-incidence pressure extension of the existing "
                "absolute lobe; not element-dependent scattering, Fresnel/oblique reflection, "
                "transmission loss or finite-thickness multiple reflection; "
                "single leaflet midsurfaces remain unresolved"
            ),
        }
    return result
