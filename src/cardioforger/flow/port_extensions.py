"""Configurable straight tubes that move prescribed-profile ports away from the chamber walls.

An external cap (pulmonary vein, vena cava, pulmonary outlet) is a flat disc cut straight into the
chamber wall, so its prescribed Poiseuille-like profile starts jetting into the cavity at the wall.
``extend_ports`` replaces a selected cap by a straight tube along the cap's outward normal and
puts the port, with a recomputed profile, on the tube's distal end.

Every length is a parameter (``PortExtension``), stored in the replay provenance. The tube is a
new geometric assumption, like the connectors; a length of zero or an absent port leaves the cap
untouched.
"""

from dataclasses import dataclass, replace

import numpy as np

from cardioforger.flow.coarse_flow_geometry import _rim
from cardioforger.flow.connected_flow_geometry import _face_keys


@dataclass(frozen=True)
class PortExtension:
    """Tube length along the cap's outward normal, or along ``axis`` (a direction in the source
    frame) when the flat cut is oblique to the vessel; ``rings=0`` picks a mesh-matched count."""

    length_m: float
    rings: int = 0
    axis: tuple | None = None

    def __post_init__(self):
        if not np.isfinite(self.length_m) or self.length_m <= 0:
            raise ValueError("Port extension length must be finite and positive")
        if self.rings < 0:
            raise ValueError("Port extension ring count cannot be negative")
        if self.axis is not None:
            axis = np.asarray(self.axis, dtype=float)
            if axis.shape != (3,) or not np.isfinite(axis).all() or np.linalg.norm(axis) == 0:
                raise ValueError("Port extension axis must be a finite nonzero 3-vector")
            object.__setattr__(self, "axis", tuple((axis / np.linalg.norm(axis)).tolist()))


def _rigid_fit(reference, current):
    """Per-frame rotation R and centroid c with current - c ~ R (reference - c_ref)."""
    centred = reference - reference.mean(0)
    cloud_centre = current.mean(1)
    covariance = np.einsum("ni,tnj->tij", centred, current - cloud_centre[:, None])
    u, _, vt = np.linalg.svd(covariance)
    sign = np.sign(np.linalg.det(np.einsum("tji,tkj->tik", vt, u)))
    vt = vt.copy()
    vt[:, 2] *= sign[:, None]
    return np.einsum("tji,tkj->tik", vt, u), cloud_centre


def _rigid_velocity(current, velocity, centre):
    """Centroid velocity and least-squares angular velocity of the rim at every frame."""
    centre_velocity = velocity.mean(1)
    r = current - centre[:, None]
    relative = velocity - centre_velocity[:, None]
    inertia = np.einsum("tn,ij->tij", (r**2).sum(2), np.eye(3)) - np.einsum("tni,tnj->tij", r, r)
    momentum = np.cross(r, relative).sum(1)
    return centre_velocity, np.linalg.solve(inertia, momentum[..., None])[..., 0]


def extend_ports(replay, extensions):
    """Return a new ``ConnectedReplay`` with each listed external cap moved onto a tube end."""
    extensions = {int(group): value for group, value in dict(extensions).items()}
    if not extensions:
        return replay
    unknown = set(extensions) - set(replay.external_group_ids)
    if unknown:
        raise ValueError(f"Cannot extend non-external port groups {sorted(unknown)}")
    reference, positions, velocities = (
        replay.reference_nodes_m,
        replay.source_positions_m,
        replay.source_velocities_m_s,
    )
    faces = replay.boundary_triangles
    keep = np.ones(len(faces), dtype=bool)
    new_faces, new_groups, new_regions = [], [], []
    chambers = [np.asarray(c) for c in replay.original_chamber_triangles]
    new_reference, new_positions, new_velocities = [], [], []
    next_local = len(reference)
    summaries = {}
    for group, extension in sorted(extensions.items()):
        selection = replay.boundary_group_ids == group
        region = np.unique(replay.boundary_region_ids[selection])
        if len(region) != 1 or region[0] not in (0, 1):
            raise ValueError("A port extension needs one chamber-owned cap")
        cap = faces[selection]
        rim = _rim(cap)
        rim_reference = reference[rim]
        corner = reference[cap]
        area_vectors = 0.5 * np.cross(corner[:, 1] - corner[:, 0], corner[:, 2] - corner[:, 0])
        normal = area_vectors.sum(0)
        normal /= np.linalg.norm(normal)
        if extension.axis is not None:
            axis = np.asarray(extension.axis)
            if axis @ normal < 0.3:
                raise ValueError(
                    f"Port {group} axis {extension.axis} must leave the chamber: it makes an "
                    f"angle of {np.degrees(np.arccos(np.clip(axis @ normal, -1, 1))):.0f} deg "
                    "with the cap's outward normal (limit about 73 deg)"
                )
            normal = axis
        edge = np.linalg.norm(rim_reference - np.roll(rim_reference, -1, axis=0), axis=1).mean()
        rings = extension.rings or max(2, round(extension.length_m / edge))
        rotation, centre = _rigid_fit(rim_reference, positions[:, rim])
        centre_velocity, omega = _rigid_velocity(positions[:, rim], velocities[:, rim], centre)
        origin = rim_reference.mean(0)

        def rigid(base, rotation=rotation, centre=centre, v=centre_velocity, w=omega, o=origin):
            moved = centre[:, None] + np.einsum("tij,kj->tki", rotation, base - o)
            return moved, v[:, None] + np.cross(w[:, None], moved - centre[:, None])

        rim_rigid, rim_rigid_velocity = rigid(rim_reference)
        residual = positions[:, rim] - rim_rigid
        residual_velocity = velocities[:, rim] - rim_rigid_velocity
        ring_nodes = [rim]
        for k in range(1, rings + 1):
            base = rim_reference + (k / rings) * extension.length_m * normal
            moved, moved_velocity = rigid(base)
            weight = 1.0 - k / rings
            ring_nodes.append(next_local + np.arange(len(rim)))
            next_local += len(rim)
            new_reference.append(base)
            new_positions.append(moved + weight * residual)
            new_velocities.append(moved_velocity + weight * residual_velocity)
        interior = np.setdiff1d(np.unique(cap), rim)
        base = reference[interior] + extension.length_m * normal
        moved, moved_velocity = rigid(base)
        interior_nodes = next_local + np.arange(len(interior))
        next_local += len(interior)
        new_reference.append(base)
        new_positions.append(moved)
        new_velocities.append(moved_velocity)
        lookup = {int(n): int(m) for n, m in zip(rim, ring_nodes[-1], strict=True)}
        lookup.update({int(n): int(m) for n, m in zip(interior, interior_nodes, strict=True)})
        distal = np.vectorize(lookup.__getitem__)(cap)
        wall = []
        for k in range(rings):
            a, b = ring_nodes[k], np.roll(ring_nodes[k], -1)
            a2, b2 = ring_nodes[k + 1], np.roll(ring_nodes[k + 1], -1)
            wall.append(np.stack((a, b, b2), axis=1))
            wall.append(np.stack((a, b2, a2), axis=1))
        wall = np.concatenate(wall)
        keep &= ~selection
        new_faces += [wall, distal]
        new_groups += [np.zeros(len(wall), dtype=np.int64), np.full(len(distal), group)]
        new_regions += [np.full(len(wall) + len(distal), region[0], dtype=np.int64)]
        cap_keys = set(_face_keys(cap))
        chamber = chambers[int(region[0])]
        retained = chamber[[key not in cap_keys for key in _face_keys(chamber)]]
        chambers[int(region[0])] = np.concatenate((retained, wall, distal))
        cap_area = float(np.linalg.norm(area_vectors, axis=1).sum())
        summaries[str(group)] = {
            "first_new_node": next_local - len(rim) * rings - len(interior),
            "new_node_count": len(rim) * rings + len(interior),
            "axis_source": "explicit" if extension.axis is not None else "cap_normal",
            "length_m": extension.length_m,
            "rings": rings,
            "rim_vertices": len(rim),
            "cap_area_m2": cap_area,
            "reference_axis": normal.tolist(),
            "rim_centre": rim_reference.mean(0).tolist(),
            "cap_normal": (area_vectors.sum(0) / np.linalg.norm(area_vectors.sum(0))).tolist(),
            "mean_rim_edge_m": float(edge),
            "tube_volume_m3": cap_area * extension.length_m,
        }
    count = sum(len(block) for block in new_reference)
    first_id = int(replay.source_node_ids.max()) + 1
    n_wall = [len(w) for w in new_faces]
    extended = replace(
        replay,
        source_node_ids=np.r_[replay.source_node_ids, first_id + np.arange(count)],
        reference_nodes_m=np.concatenate((reference, *new_reference)),
        boundary_triangles=np.concatenate((faces[keep], *new_faces)),
        boundary_group_ids=np.concatenate((replay.boundary_group_ids[keep], *new_groups)),
        boundary_region_ids=np.concatenate((replay.boundary_region_ids[keep], *new_regions)),
        boundary_source_triangle_ids=np.r_[
            replay.boundary_source_triangle_ids[keep], np.full(sum(n_wall), -1)
        ],
        boundary_source_tetrahedron_ids=np.r_[
            replay.boundary_source_tetrahedron_ids[keep], np.full(sum(n_wall), -1)
        ],
        original_chamber_triangles=tuple(chambers),
        source_positions_m=np.concatenate((positions, *new_positions), axis=1),
        source_velocities_m_s=np.concatenate((velocities, *new_velocities), axis=1),
        provenance={
            **replay.provenance,
            "identity": f"{replay.provenance.get('identity', 'connected')}+port-extensions-v1",
            "port_extensions": {
                "assumption": (
                    "Straight tubes along each cap's reference outward normal; NEW assumed fluid "
                    "geometry that is not in the source mechanics; volume counted as storage of "
                    "the cap's chamber; motion rigid with the cap, rim deformation fading out"
                ),
                "ports": summaries,
            },
        },
    )
    return extended


def extension_clearance(before, after, *, frames=None):
    """Tube nodes that fall inside the pre-extension fluid domain (should be none).

    Returns ``{frame: count}`` for the sampled frames. A nonzero count means a tube enters the
    cavity or another structure it should clear and its length or direction needs attention.
    """
    from cardioforger.flow.vortical_audit import SurfaceLocator

    added = np.arange(len(before.source_node_ids), len(after.source_node_ids))
    own = set(np.unique(after.boundary_triangles).tolist())
    probe = [index for index in added if index in own]
    if frames is None:
        frames = range(0, len(after.times_s), max(1, len(after.times_s) // 8))
    result = {}
    for frame in frames:
        locator = SurfaceLocator(
            after.source_positions_m[frame][: len(before.source_node_ids)],
            before.boundary_triangles,
            before.boundary_group_ids,
        )
        points = after.source_positions_m[frame][probe]
        result[int(frame)] = int(locator.contains(points).sum())
    return result


def resolve_port_extensions(replay, *, length_mm=0.0, overrides=None):
    """``({group: PortExtension}, explicit_groups)`` for the extendable external ports.

    ``length_mm`` applies to every bare cap (the left heart's aortic outlet, group 2, already sits
    at the end of the assumed-fluid aortic root, so it is only extended if named). ``overrides``
    maps a group id to millimetres or to ``{"length_mm": .., "axis": [x, y, z]}`` and wins; 0 means
    no tube. Overridden ports are *explicit*: automatic fitting never changes them.
    """
    root_included = bool(replay.provenance.get("aortic_root", {}).get("included", False))
    trunk_included = bool(replay.provenance.get("pulmonary_trunk", {}).get("included", False))
    side = replay.provenance.get("side", "left")
    vessel = (side == "left" and root_included) or (side == "right" and trunk_included)
    bare = [g for g in replay.external_group_ids if not (vessel and g == 2)]
    wanted = {g: PortExtension(length_mm / 1000.0) for g in bare if length_mm > 0}
    explicit = set()
    for group, value in dict(overrides or {}).items():
        group = int(group)
        if group not in replay.external_group_ids:
            raise ValueError(f"Port {group} is not an external port of this heart")
        spec = value if isinstance(value, dict) else {"length_mm": value}
        explicit.add(group)
        if float(spec["length_mm"]) <= 0:
            wanted.pop(group, None)
        else:
            wanted[group] = PortExtension(float(spec["length_mm"]) / 1000.0, axis=spec.get("axis"))
    return dict(sorted(wanted.items())), explicit


def cross_heart_clearance(left, right, *, frames=None):
    """Nodes of one heart's tubes inside the other heart's fluid domain, per sampled frame."""
    from cardioforger.flow.vortical_audit import SurfaceLocator

    if frames is None:
        frames = range(0, len(left.times_s), max(1, len(left.times_s) // 8))
    result = {}
    for frame in frames:
        total = 0
        for one, other in ((left, right), (right, left)):
            locator = SurfaceLocator(
                other.source_positions_m[frame], other.boundary_triangles, other.boundary_group_ids
            )
            used = np.unique(one.boundary_triangles)
            total += int(locator.contains(one.source_positions_m[frame][used]).sum())
        result[int(frame)] = total
    return result


def _nearest(points, targets):
    from scipy.spatial import cKDTree

    return cKDTree(targets).query(points)[0]


def port_clearance(before, after, group, frames, *, own_skip_m, other=None):
    """Smallest distance (m) from one port's tube nodes to the other heart and to its own heart.

    A negative value means a tube node lies inside the other heart's fluid domain. Tube nodes
    within ``own_skip_m`` of the cap plane (the rings still next to the chamber wall) are not
    compared with this heart's own surface, which they necessarily neighbor.
    """
    from cardioforger.flow.vortical_audit import SurfaceLocator

    info = after.provenance["port_extensions"]["ports"][str(group)]
    ids = info["first_new_node"] + np.arange(info["new_node_count"])
    axial = (after.reference_nodes_m[ids] - np.asarray(info["rim_centre"])) @ np.asarray(
        info["reference_axis"]
    )
    far = axial >= own_skip_m
    own_nodes = np.unique(before.boundary_triangles)
    worst = np.inf
    for frame in frames:
        positions = after.source_positions_m[frame]
        tube = positions[ids]
        if other is not None:
            surface = other.source_positions_m[frame]
            locator = SurfaceLocator(surface, other.boundary_triangles, other.boundary_group_ids)
            distance = _nearest(tube, surface[np.unique(other.boundary_triangles)])
            worst = min(worst, float(np.where(locator.contains(tube), -distance, distance).min()))
        if far.any():
            worst = min(worst, float(_nearest(tube[far], positions[own_nodes]).min()))
    return worst


def cone_axes(normal, *, half_angle_deg=55.0, count=12):
    """Evenly spread unit directions within a cone around ``normal`` (Fibonacci spiral)."""
    normal = np.asarray(normal, dtype=float)
    helper = np.array([1.0, 0, 0]) if abs(normal[0]) < 0.9 else np.array([0, 1.0, 0])
    u = np.cross(normal, helper)
    u /= np.linalg.norm(u)
    v = np.cross(normal, u)
    cosine = np.cos(np.radians(half_angle_deg))
    golden = np.pi * (3 - np.sqrt(5))
    axes = []
    for i in range(count):
        c = 1 - (i + 0.5) / count * (1 - cosine)
        phase = i * golden
        axes.append(c * normal + np.sqrt(1 - c * c) * (np.cos(phase) * u + np.sin(phase) * v))
    return [tuple(axis.tolist()) for axis in axes]


def fit_port_extensions(
    replays,
    requested,
    *,
    clearance_m=0.004,
    min_length_m=0.005,
    step_m=0.0025,
    search_axes=False,
):
    """Shrink every requested tube until it clears the other structures by ``clearance_m``.

    ``replays`` maps side ('left'/'right') to its replay, ``requested`` maps side to
    ``{group: PortExtension}``. Each port is fitted on its own (the others untouched) at about
    nine frames from the requested length downward in ``step_m`` steps. A port that cannot keep the
    clearance at ``min_length_m`` gets no tube. With ``search_axes`` a port that falls short along
    its cap normal also tries directions within 55 deg of it and keeps the longest clear tube
    (the cap normal wins ties). Ports whose ``PortExtension`` already carries an explicit axis are
    never searched. Returns ``(fitted, report)``.
    """
    other_of = {"left": "right", "right": "left"}
    fitted, report = {}, {}

    def descend(replay, other, frames, group, wanted, start, step):
        length, best = start, None
        while length >= min_length_m - 1e-12:
            trial = replace(wanted, length_m=length)
            tube = extend_ports(replay, {group: trial})
            info = tube.provenance["port_extensions"]["ports"][str(group)]
            closest = port_clearance(
                replay, tube, group, frames, own_skip_m=3 * info["mean_rim_edge_m"], other=other
            )
            if closest >= clearance_m:
                return trial, closest, info
            length -= step
        return best

    for side, ports in requested.items():
        replay = replays[side]
        other = replays.get(other_of[side])
        frames = range(0, len(replay.times_s), max(1, len(replay.times_s) // 8))
        fitted[side] = {}
        for group, wanted in sorted(ports.items()):
            result = descend(replay, other, frames, group, wanted, wanted.length_m, step_m)
            searched = False
            if (
                search_axes
                and wanted.axis is None
                and (result is None or result[0].length_m < wanted.length_m - 1e-12)
            ):
                probe = extend_ports(replay, {group: replace(wanted, length_m=min_length_m)})
                normal = probe.provenance["port_extensions"]["ports"][str(group)]["cap_normal"]
                for axis in cone_axes(normal):
                    candidate = descend(
                        replay,
                        other,
                        frames,
                        group,
                        replace(wanted, axis=axis),
                        wanted.length_m,
                        5 * step_m,
                    )
                    if candidate is not None and (
                        result is None or candidate[0].length_m > result[0].length_m + 1e-12
                    ):
                        result, searched = candidate, True
            report[f"{side}:{group}"] = {
                "requested_m": wanted.length_m,
                "fitted_m": result[0].length_m if result else 0.0,
                "clearance_m": result[1] if result else None,
                "required_clearance_m": clearance_m,
                "axis": "searched"
                if searched
                else "cap_normal"
                if wanted.axis is None
                else "explicit",
                "axis_vector": result[2]["reference_axis"] if result else None,
            }
            if result is not None:
                fitted[side][group] = result[0]
    return fitted, report
