"""Opt-in fluid-domain maps that make room for the open shell leaflets (sinuses, valve lumens).

The connected fluid surface follows the exact source nodes; around the aortic valve it is the
solid AV/root block assumed fluid (no sinuses of Valsalva, oval, offset from the generated
valve template) and the open shell cusps lie in tissue. This module builds, per valve, a fixed
radial space map ``Phi`` in the valve's own annular frame (the frame that registers the shell
template to the moving annulus, ``registered_shell_positions``) and applies it to the fluid
surface vertices at every source frame:

* cylindrical coordinates (r, theta, z) about the template axis (local z = pressure normal);
* ``r_w(theta, z)``: innermost lumen-wall radius over the fitted source frames (conservative);
* ``P(theta, z) >= 0``: outward push so that ``r_w + P`` covers the open-leaflet envelope plus a
  margin (and an optional minimum lumen radius, e.g. a sinotubular junction);
* ``h(r) = r (r_w + P) / r_w`` inside the wall (caps and inner surfaces scale with it),
  ``r + P`` in a rigid shell of width ``S`` outside the wall (a neighboring wall closer than
  ``S``, e.g. the left atrium behind the root, moves with it and keeps its tissue gap), then
  ``r + P (1 - (r - r_w - S) / (P + G))`` in a blend shell of width ``P + G``, identity beyond.

``h`` is strictly increasing in r for every (theta, z) and leaves theta and z unchanged, so
``Phi`` is injective: a surface without self-intersections stays without them at every frame,
and every wall point with r >= r_w lands at r >= r_w + P. Tissue nodes, the mechanics case and
the coarse-flow boundary are untouched; only the connected fluid surface (and therefore the
blood mask and wall markers derived from it) changes. Moved vertices become new virtual nodes.
"""

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from cardioforger.core.hashing import file_sha256

FORMAT = "valve-radial-fluid-domain-v1"
VALVES = ("aortic", "mitral")


def annulus_frame(definition, positions_m):
    """(center, frame) with world = local @ frame + center, as the shell registration uses."""
    from cardioforger.valves.shell_frames import registered_shell_positions

    # Valve-definition geometry only (no saved state): the annulus frame of a heart pose.
    basis = registered_shell_positions(
        np.vstack([np.zeros(3), np.eye(3)]), definition, np.asarray(positions_m)
    )
    return basis[0], basis[1:] - basis[0]


def to_local(points, centre, frame):
    return (np.asarray(points) - centre) @ frame.T


def to_world(local, centre, frame):
    return np.asarray(local) @ frame + centre


def sample_triangles(vertices, triangles, spacing_m):
    """Points on every triangle with spacing below ``spacing_m`` (vertices, edges, interior)."""
    vertices, triangles = np.asarray(vertices), np.asarray(triangles)
    corner = vertices[triangles]
    edge = np.linalg.norm(corner[:, [1, 2, 0]] - corner, axis=-1).max(1)
    counts = np.maximum(1, np.ceil(edge / spacing_m).astype(int))
    points = [vertices[np.unique(triangles)]]
    for n in np.unique(counts):
        i, j = np.meshgrid(np.arange(n + 1), np.arange(n + 1), indexing="ij")
        keep = i + j <= n
        u, v = i[keep] / n, j[keep] / n
        weights = np.stack((1 - u - v, u, v), 1)
        block = corner[counts == n]
        points.append(np.einsum("kb,fbc->fkc", weights, block).reshape(-1, 3))
    return np.concatenate(points)


@dataclass(frozen=True)
class RadialDomainMap:
    """Fixed radial map of one valve's local frame; see the module docstring."""

    valve: str
    theta_bins: int
    z_m: np.ndarray
    inner_radius_m: np.ndarray
    push_m: np.ndarray
    blend_m: float
    report: dict = field(default_factory=dict, compare=False)
    shift_m: float = 0.0

    def __post_init__(self):
        z = np.asarray(self.z_m, dtype=np.float64)
        inner = np.asarray(self.inner_radius_m, dtype=np.float64)
        push = np.asarray(self.push_m, dtype=np.float64)
        if (
            self.valve not in VALVES
            or self.theta_bins < 8
            or z.ndim != 1
            or len(z) < 4
            or np.any(np.diff(z) <= 0)
            or not np.allclose(np.diff(z), z[1] - z[0])
            or inner.shape != (self.theta_bins, len(z))
            or push.shape != inner.shape
            or not np.isfinite(inner).all()
            or not np.isfinite(push).all()
            or inner.min() <= 0
            or push.min() < 0
            or np.abs(push[:, [0, -1]]).max() > 0
            or not np.isfinite(self.blend_m)
            or self.blend_m <= 0
            or not np.isfinite(self.shift_m)
            or self.shift_m < 0
        ):
            raise ValueError("Invalid radial fluid-domain map")
        object.__setattr__(self, "z_m", z)
        object.__setattr__(self, "inner_radius_m", inner)
        object.__setattr__(self, "push_m", push)

    def _fields(self, theta, z):
        """Bilinear (periodic theta, clamped z) samples; push is zero outside the z grid."""
        t = np.mod(theta, 2 * np.pi) / (2 * np.pi) * self.theta_bins - 0.5
        i0 = np.floor(t).astype(int)
        a = t - i0
        i0 %= self.theta_bins
        i1 = (i0 + 1) % self.theta_bins
        s = np.clip((z - self.z_m[0]) / (self.z_m[1] - self.z_m[0]), 0, len(self.z_m) - 1)
        j0 = np.minimum(np.floor(s).astype(int), len(self.z_m) - 2)
        b = s - j0
        return [
            (1 - a) * (1 - b) * grid[i0, j0]
            + a * (1 - b) * grid[i1, j0]
            + (1 - a) * b * grid[i0, j0 + 1]
            + a * b * grid[i1, j0 + 1]
            for grid in (self.inner_radius_m, self.push_m)
        ]

    def radial(self, r, theta, z):
        """Mapped radius h(r) (strictly increasing in r)."""
        inner, push = self._fields(theta, z)
        g, shift = self.blend_m, self.shift_m
        outside = r - inner - shift
        decay = np.clip(1 - outside / (push + g), 0, 1)
        return np.where(
            r <= inner,
            r * (inner + push) / inner,
            np.where(outside <= 0, r + push, r + push * decay),
        )

    def apply_local(self, local):
        local = np.asarray(local, dtype=np.float64)
        r = np.hypot(local[..., 0], local[..., 1])
        theta = np.arctan2(local[..., 1], local[..., 0])
        mapped = self.radial(r, theta, local[..., 2])
        scale = np.where(r > 0, mapped / np.where(r > 0, r, 1), 1.0)
        out = local.copy()
        out[..., 0] *= scale
        out[..., 1] *= scale
        return out

    def apply_world(self, points, centre, frame):
        return to_world(self.apply_local(to_local(points, centre, frame)), centre, frame)

    def arrays(self, prefix):
        return {
            f"{prefix}_z_m": self.z_m,
            f"{prefix}_inner_radius_m": self.inner_radius_m,
            f"{prefix}_push_m": self.push_m,
        }


def _bins(local, theta_bins, z_m):
    r = np.hypot(local[:, 0], local[:, 1])
    theta = np.mod(np.arctan2(local[:, 1], local[:, 0]), 2 * np.pi)
    i = np.minimum((theta / (2 * np.pi) * theta_bins).astype(int), theta_bins - 1)
    dz = z_m[1] - z_m[0]
    j = np.rint((local[:, 2] - z_m[0]) / dz).astype(int)
    ok = (j >= 0) & (j < len(z_m))
    return r[ok], i[ok], j[ok]


def fit_radial_map(
    valve,
    wall_local_frames,
    leaflet_local_frames,
    *,
    z_limits_m,
    margin_m=1.5e-3,
    blend_m=6e-3,
    shift_m=0.0,
    minimum_radius_m=None,
    theta_bins=90,
    dz_m=0.5e-3,
    taper_m=4e-3,
    smooth_m=1.5e-3,
    theta_window=5,
    theta_sigma=2.0,
):
    """Fit ``RadialDomainMap`` from wall samples and leaflet samples in the valve frame.

    ``wall_local_frames`` / ``leaflet_local_frames``: iterables of (k, 3) local points (one per
    source frame). ``minimum_radius_m``: optional callable z -> minimum lumen radius (e.g. a
    sinotubular junction); applied only where the wall exists in the fitted frames.
    """
    z_m = np.arange(z_limits_m[0], z_limits_m[1] + 0.5 * dz_m, dz_m)
    wall = np.full((theta_bins, len(z_m)), np.inf)
    for local in wall_local_frames:
        r, i, j = _bins(np.asarray(local), theta_bins, z_m)
        np.minimum.at(wall, (i, j), r)
    envelope = np.zeros_like(wall)
    for local in leaflet_local_frames:
        r, i, j = _bins(np.asarray(local), theta_bins, z_m)
        np.maximum.at(envelope, (i, j), r)
    from scipy.ndimage import gaussian_filter, maximum_filter, minimum_filter

    observed = np.isfinite(wall)
    # Fill unobserved bins along z (then theta) so the field is defined everywhere.
    filled = wall.copy()
    for k in range(theta_bins):
        good = np.isfinite(filled[k])
        if good.any():
            filled[k] = np.interp(z_m, z_m[good], filled[k, good])
    for j in range(len(z_m)):
        good = np.isfinite(filled[:, j])
        if good.any() and not good.all():
            angles = np.arange(theta_bins)
            filled[:, j] = np.interp(angles, angles[good], filled[good, j], period=theta_bins)
    if not np.isfinite(filled).all():
        raise ValueError(f"{valve}: lumen wall not observed in the fitted frames")
    dz = z_m[1] - z_m[0]
    dtheta = 2 * np.pi / theta_bins
    # Conservative (never larger than any observed wall radius nearby), then smooth.
    zr = max(1, int(np.ceil(smooth_m / dz)))
    inner = minimum_filter(filled, size=(5, 2 * zr + 1), mode=("wrap", "nearest"))
    inner = gaussian_filter(inner, sigma=(1.5, zr), mode=("wrap", "nearest"))
    inner = np.minimum(inner, minimum_filter(filled, size=(3, 3), mode=("wrap", "nearest")))
    inner = np.maximum(inner, 1e-3)
    # Leaflet envelope dilated by the margin in theta/z, plus the margin radially.
    has = envelope > 0
    mz = max(1, int(np.ceil(margin_m / dz)))
    mean_r = float(np.median(envelope[has])) if has.any() else 0.01
    mt = max(1, int(np.ceil(margin_m / (mean_r * dtheta))))
    dilated = maximum_filter(envelope, size=(2 * mt + 1, 2 * mz + 1), mode=("wrap", "nearest"))
    required = np.where(dilated > 0, dilated + margin_m, 0.0)
    if minimum_radius_m is not None:
        floor = np.asarray([minimum_radius_m(float(z)) for z in z_m])
        required = np.maximum(required, np.where(observed.any(0), floor, 0.0)[None, :])
    need = np.maximum(required - inner, 0.0)
    # Smooth upper envelope of the needed push: dilate, blur, then top up any deficit.
    push = gaussian_filter(
        maximum_filter(need, size=(theta_window, 2 * zr + 1), mode=("wrap", "nearest")),
        sigma=(theta_sigma, zr),
        mode=("wrap", "nearest"),
    )
    for _ in range(50):
        deficit = need - push
        if deficit.max() <= 1e-6:
            break
        push += gaussian_filter(
            np.maximum(deficit, 0) * 2.5, sigma=(1.0, 1.0), mode=("wrap", "nearest")
        )
    # Taper to zero at both z ends (outside the grid the map is the identity).
    taper = np.clip(np.minimum(z_m - z_m[0], z_m[-1] - z_m) / max(taper_m, dz), 0, 1)
    taper = taper * taper * (3 - 2 * taper)
    tapered_away = float((need * (1 - taper)[None, :]).max())
    push = push * taper[None, :]
    push[:, [0, -1]] = 0.0
    report = {
        "valve": valve,
        "theta_bins": theta_bins,
        "z_range_mm": [float(z_m[0] * 1e3), float(z_m[-1] * 1e3)],
        "dz_mm": float(dz * 1e3),
        "margin_mm": margin_m * 1e3,
        "blend_mm": blend_m * 1e3,
        "shift_mm": shift_m * 1e3,
        "taper_mm": taper_m * 1e3,
        "observed_wall_bin_fraction": float(observed.mean()),
        "max_push_mm": float(push.max() * 1e3),
        "max_needed_push_mm": float(need.max() * 1e3),
        "needed_push_lost_to_taper_mm": tapered_away * 1e3,
        "remaining_deficit_mm": float(np.maximum(need - push, 0).max() * 1e3),
    }
    return RadialDomainMap(valve, theta_bins, z_m, inner, push, blend_m, report, shift_m)


def save_domain_maps(path, maps, provenance):
    """Write the ordered maps; refuse to overwrite."""
    path = Path(path)
    arrays = {}
    record = {"format": FORMAT, "maps": [], "provenance": provenance}
    for index, m in enumerate(maps):
        arrays.update(m.arrays(f"map{index}"))
        record["maps"].append(
            {
                "valve": m.valve,
                "theta_bins": m.theta_bins,
                "blend_m": m.blend_m,
                "shift_m": m.shift_m,
                **m.report,
            }
        )
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("xb") as stream:
        np.savez_compressed(stream, **arrays, metadata=np.asarray(json.dumps(record)))


def load_domain_maps(path):
    with np.load(path, allow_pickle=False) as data:
        record = json.loads(str(data["metadata"]))
        if record.get("format") != FORMAT:
            raise ValueError("Unsupported fluid-domain map format")
        maps = []
        for index, entry in enumerate(record["maps"]):
            key = f"map{index}"
            maps.append(
                RadialDomainMap(
                    entry["valve"],
                    int(entry["theta_bins"]),
                    data[f"{key}_z_m"],
                    data[f"{key}_inner_radius_m"],
                    data[f"{key}_push_m"],
                    float(entry["blend_m"]),
                    {
                        k: v
                        for k, v in entry.items()
                        if k not in ("valve", "theta_bins", "blend_m", "shift_m")
                    },
                    float(entry.get("shift_m", 0.0)),
                )
            )
    return maps, record


def map_frames(maps, frames, positions, velocities, times):
    """Apply the valve maps in order to (T, n, 3) positions and their velocities.

    ``frames``: per valve name, (centers (T, 3), frames (T, 3, 3)) of the annular frame.
    Velocities follow the chain rule: frame rates from central differences of the saved
    frames, the map Jacobian by a symmetric finite difference along the local rate.
    """
    positions = np.array(positions, dtype=np.float64)
    velocities = np.array(velocities, dtype=np.float64)
    times = np.asarray(times, dtype=np.float64)
    for m in maps:
        centres, bases = frames[m.valve]
        dcentre = np.gradient(centres, times, axis=0)
        dbasis = np.gradient(bases, times, axis=0)
        for k in range(len(times)):
            c, f, dc, df = centres[k], bases[k], dcentre[k], dbasis[k]
            local = to_local(positions[k], c, f)
            rate = (velocities[k] - dc) @ f.T + (positions[k] - c) @ df.T
            mapped = m.apply_local(local)
            step = 1e-5
            jac_rate = (m.apply_local(local + step * rate) - m.apply_local(local - step * rate)) / (
                2 * step
            )
            positions[k] = mapped @ f + c
            velocities[k] = jac_rate @ f + mapped @ df + dc
    return positions, velocities


def map_points(maps, frame_at, points):
    """Compose the maps on one pose; ``frame_at[valve] = (center, frame)``."""
    points = np.asarray(points, dtype=np.float64)
    for m in maps:
        points = m.apply_world(points, *frame_at[m.valve])
    return points


def _split_face(face, marked, midpoint, rank):
    """Conforming children of one oriented face; orientation is preserved.

    After ``close_marks`` a face's marked edges always include its longest edge (highest
    ``rank``): one mark bisects it, two marks add a second cut from that midpoint (blue),
    three marks give the red 1:4 split.
    """
    a, b, c = (int(x) for x in face)
    key = [tuple(sorted(e)) for e in ((a, b), (b, c), (c, a))]
    flags = [k in marked for k in key]
    count = sum(flags)
    if count == 0:
        return [(a, b, c)]
    if count == 3:
        ab, bc, ca = (midpoint(*k) for k in key)
        return [(a, ab, ca), (ab, b, bc), (ca, bc, c), (ab, bc, ca)]
    k = int(np.argmax([rank[e] for e in key]))
    if not flags[k]:
        raise ValueError("Unclosed edge marks: longest edge of a split face is unmarked")
    a, b, c = (a, b, c)[k:] + (a, b, c)[:k]  # longest edge is now (a, b)
    m = midpoint(a, b)
    if count == 1:
        return [(a, m, c), (m, b, c)]
    if tuple(sorted((b, c))) in marked:
        n = midpoint(b, c)
        return [(a, m, c), (m, b, n), (m, n, c)]
    p = midpoint(c, a)
    return [(m, b, c), (a, m, p), (m, c, p)]


def edge_ranks(face_sets, points):
    """Rank of every edge by length (ties broken by node ids), shared by all sets."""
    faces = np.concatenate([np.asarray(f) for f in face_sets])
    edges = np.unique(np.sort(faces[:, [0, 1, 1, 2, 2, 0]].reshape(-1, 2), axis=1), axis=0)
    length = np.linalg.norm(points[edges[:, 0]] - points[edges[:, 1]], axis=1)
    order = np.lexsort((edges[:, 1], edges[:, 0], length))
    rank = np.empty(len(edges), dtype=np.int64)
    rank[order] = np.arange(len(edges))
    return dict(zip(map(tuple, edges.tolist()), rank.tolist(), strict=True))


def close_marks(face_sets, marked, rank):
    """Longest-edge closure: every face with a marked edge also has its longest edge marked."""
    faces = np.unique(np.sort(np.concatenate([np.asarray(f) for f in face_sets]), axis=1), axis=0)
    edges = np.stack([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [0, 2]]], 1)
    keys = [tuple(e) for e in edges.reshape(-1, 2).tolist()]
    index = {key: i for i, key in enumerate(dict.fromkeys(keys))}
    inverse = np.array([index[key] for key in keys]).reshape(-1, 3)
    edge_rank = np.array([rank[key] for key in index])
    longest = inverse[np.arange(len(faces)), np.argmax(edge_rank[inverse], axis=1)]
    flag = np.zeros(len(index), bool)
    flag[[index[e] for e in marked if e in index]] = True
    while True:
        need = flag[inverse].any(1) & ~flag[longest]
        if not need.any():
            names = list(index)
            return {names[i] for i in np.flatnonzero(flag)}
        flag[longest[need]] = True


def refine_face_sets(face_sets, marked, node_count, rank):
    """Split every face of every set that has a marked edge, identically in all sets.

    Returns new face sets, per-set parent indices and the midpoint definitions (pairs of
    node indices, in creation order, numbered from ``node_count``).
    """
    lookup, pairs = {}, []

    def midpoint(i, j):
        key = (min(i, j), max(i, j))
        if key not in lookup:
            lookup[key] = node_count + len(pairs)
            pairs.append(key)
        return lookup[key]

    # Create midpoints in a set-independent order so that ids do not depend on the sets.
    for key in sorted(marked):
        midpoint(*key)
    new_sets, parents = [], []
    for faces in face_sets:
        out, owner = [], []
        for index, face in enumerate(np.asarray(faces)):
            children = _split_face(face, marked, midpoint, rank)
            out.extend(children)
            owner.extend([index] * len(children))
        new_sets.append(np.asarray(out, dtype=np.int64).reshape(-1, 3))
        parents.append(np.asarray(owner, dtype=np.int64))
    return new_sets, parents, np.asarray(pairs, dtype=np.int64).reshape(-1, 2)


def _universe_edges(face_sets):
    edges = np.concatenate([np.asarray(f)[:, [0, 1, 1, 2, 2, 0]].reshape(-1, 2) for f in face_sets])
    return np.unique(np.sort(edges, axis=1), axis=0)


def apply_fluid_domain(
    replay,
    maps,
    frames,
    reference_frame,
    *,
    tolerance_m=0.3e-3,
    max_edge_m=4e-3,
    levels=2,
    min_edge_m=0.0,
    sample_stride=10,
    repair_passes=0,
    repair_stride=5,
    provenance=None,
):
    """Return a new ``ConnectedReplay`` whose fluid surface is mapped by ``maps``.

    Faces whose edges the map bends by more than ``tolerance_m`` (mapped midpoint against
    the chord) or stretches beyond ``max_edge_m`` (and at least 1.5x) are split (red/green,
    identically in the boundary, chamber, connector and MV-section sets, so every oriented
    chain identity is kept). Midpoints are linear combinations of their parents before
    mapping. Every node the map moves becomes a new virtual node id; tissue node ids are
    only kept for nodes that stay exactly in place. Then up to ``repair_passes`` times, the
    faces of any mapped self-crossing found on every ``repair_stride``-th frame are split
    (the continuous map is injective; crossings are flat-facet errors in thin creases).
    """
    from dataclasses import replace

    from cardioforger.diagnostics.mesh_quality import surface_self_intersections

    sets = [
        replay.boundary_triangles,
        *replay.original_chamber_triangles,
        replay.connector_boundary_triangles,
        *replay.original_mv_triangles,
    ]
    positions = np.asarray(replay.source_positions_m, dtype=np.float64)
    velocities = np.asarray(replay.source_velocities_m_s, dtype=np.float64)
    reference = np.asarray(replay.reference_nodes_m, dtype=np.float64)
    times = np.asarray(replay.times_s)
    samples = np.unique(np.r_[np.arange(0, len(times), sample_stride), len(times) - 1])
    parent_maps = [np.arange(len(s)) for s in sets]
    created = 0
    level_report = []

    def split(mark_edges):
        nonlocal sets, parent_maps, positions, velocities, reference, created
        middle = samples[len(samples) // 2]
        frame_at = {m.valve: (frames[m.valve][0][middle], frames[m.valve][1][middle]) for m in maps}
        rank = edge_ranks(sets, map_points(maps, frame_at, positions[middle]))
        marked = close_marks(sets, mark_edges, rank)
        sets, parents, pairs = refine_face_sets(sets, marked, positions.shape[1], rank)
        parent_maps = [old[new] for old, new in zip(parent_maps, parents, strict=True)]
        positions = np.concatenate((positions, positions[:, pairs].mean(2)), axis=1)
        velocities = np.concatenate((velocities, velocities[:, pairs].mean(2)), axis=1)
        reference = np.concatenate((reference, reference[pairs].mean(1)), axis=0)
        created += len(pairs)

    for _ in range(levels):
        edges = _universe_edges(sets)
        bend = np.zeros(len(edges))
        stretch = np.zeros(len(edges), bool)
        short = np.zeros(len(edges), bool)
        for k in samples:
            frame_at = {m.valve: (frames[m.valve][0][k], frames[m.valve][1][k]) for m in maps}
            p, q = positions[k][edges[:, 0]], positions[k][edges[:, 1]]
            mp, mq = map_points(maps, frame_at, p), map_points(maps, frame_at, q)
            mid = map_points(maps, frame_at, 0.5 * (p + q))
            bend = np.maximum(bend, np.linalg.norm(mid - 0.5 * (mp + mq), axis=1))
            length, original = np.linalg.norm(mq - mp, axis=1), np.linalg.norm(q - p, axis=1)
            stretch |= (length > max_edge_m) & (length > 1.5 * original)
            short |= length < 2 * min_edge_m
        mark = ((bend > tolerance_m) | stretch) & ~short
        level_report.append({"edges": len(edges), "split": int(mark.sum())})
        if not mark.any():
            break
        split({tuple(e) for e in edges[mark].tolist()})
    checks = np.unique(np.r_[np.arange(0, len(times), repair_stride), len(times) - 1])
    for _ in range(repair_passes):
        faces = set()
        for k in checks:
            frame_at = {m.valve: (frames[m.valve][0][k], frames[m.valve][1][k]) for m in maps}
            crossing, _ = surface_self_intersections(
                map_points(maps, frame_at, positions[k]), sets[0]
            )
            faces.update(np.unique(crossing).tolist())
        level_report.append({"repair_faces": len(faces)})
        if not faces:
            break
        corner = sets[0][sorted(faces)]
        split({tuple(sorted(e)) for e in corner[:, [0, 1, 1, 2, 2, 0]].reshape(-1, 2).tolist()})
    original_count = len(replay.source_node_ids)
    mapped, mapped_velocity = map_frames(maps, frames, positions, velocities, times)
    mapped_reference = map_points(maps, reference_frame, reference)
    moved = np.r_[
        np.abs(mapped[:, :original_count] - positions[:, :original_count]).max(axis=(0, 2)) > 1e-12,
        np.ones(created, bool),
    ]
    ids = np.r_[replay.source_node_ids, np.zeros(created, dtype=np.int64)]
    first = int(replay.source_node_ids.max()) + 1
    ids[moved] = first + np.arange(moved.sum())
    boundary_parent = parent_maps[0]
    record = {
        "format": FORMAT,
        "maps": [{"valve": m.valve, **m.report} for m in maps],
        "refinement": {
            "tolerance_m": tolerance_m,
            "max_edge_m": max_edge_m,
            "levels": level_report,
            "midpoint_nodes": created,
        },
        "virtual_node_ids": [first, first + int(moved.sum()) - 1] if moved.any() else [],
        "moved_original_nodes": int(moved[:original_count].sum()),
        "boundary_triangles": [len(replay.boundary_triangles), len(sets[0])],
        "law": (
            "Injective radial map per valve in its annular shell frame; moved and midpoint "
            "nodes are virtual (not tissue nodes); mechanics, coarse flow and leaflets unchanged"
        ),
        **(provenance or {}),
    }
    return replace(
        replay,
        source_node_ids=ids,
        reference_nodes_m=mapped_reference,
        boundary_triangles=sets[0],
        boundary_group_ids=replay.boundary_group_ids[boundary_parent],
        boundary_region_ids=replay.boundary_region_ids[boundary_parent],
        boundary_source_triangle_ids=replay.boundary_source_triangle_ids[boundary_parent],
        boundary_source_tetrahedron_ids=replay.boundary_source_tetrahedron_ids[boundary_parent],
        original_chamber_triangles=(sets[1], sets[2]),
        connector_boundary_triangles=sets[3],
        original_mv_triangles=(sets[4], sets[5]),
        source_positions_m=mapped,
        source_velocities_m_s=mapped_velocity,
        provenance={**replay.provenance, "fluid_domain": record},
    )


DEFAULT_Z_LIMITS_MM = {"aortic": (-8.0, 26.0), "mitral": (-22.0, 22.0)}
DEFAULT_BLEND_MM = {"aortic": 6.0, "mitral": 4.0}


def valve_definitions(valve_directory):
    from cardioforger.valves.valve_geometry import load_valve_geometry

    directory = Path(valve_directory)
    return {
        name: (
            load_valve_geometry(directory / f"{name}.npz"),
            file_sha256(directory / f"{name}.npz"),
        )
        for name in VALVES
    }


def source_frames(definitions, frame_positions):
    """Annular frames of every valve for an iterable of full source position arrays."""
    centres = {name: [] for name in definitions}
    bases = {name: [] for name in definitions}
    for positions in frame_positions:
        for name, (definition, _) in definitions.items():
            centre, frame = annulus_frame(definition, positions)
            centres[name].append(centre)
            bases[name].append(frame)
    return {name: (np.asarray(centres[name]), np.asarray(bases[name])) for name in definitions}


def fit_fluid_domain(
    replay,
    frames,
    record,
    *,
    order=("aortic", "mitral", "aortic", "mitral"),
    margin_m=1.5e-3,
    blend_m=None,
    shift_m=None,
    z_limits_mm=None,
    minimum_lumen=None,
    leaflet_spacing_m=0.5e-3,
    wall_spacing_m=0.5e-3,
    frame_stride=1,
    **fit_options,
):
    """Fit the ordered valve maps; each one sees the wall already moved by the previous ones.

    ``record``: the source ``BeatRecord``; its world shells are expressed in each frame's
    annular frame (``frames``) to sample the leaflets.
    ``minimum_lumen``: optional {valve: (z0_mm, z1_mm, diameter_mm)} minimum lumen diameter
    about the valve axis over a local z range (e.g. a sinotubular junction).
    """
    blend_m = {k: v / 1e3 for k, v in DEFAULT_BLEND_MM.items()} | (blend_m or {})
    shift_m = {name: 0.0 for name in VALVES} | (shift_m or {})
    z_limits_mm = DEFAULT_Z_LIMITS_MM | (z_limits_mm or {})
    minimum_lumen = minimum_lumen or {}
    from cardioforger.core.beat_record import shell_histories

    clock = {round(float(t) * 1e9): i for i, t in enumerate(record.times)}
    leaflets = {}
    for name, history in shell_histories(record, names=tuple(sorted(set(order)))).items():
        centres, bases = frames[name]
        leaflets[name] = [
            sample_triangles(
                to_local(
                    world,
                    centres[clock[round(float(t) * 1e9)]],
                    bases[clock[round(float(t) * 1e9)]],
                ),
                history["triangles"],
                leaflet_spacing_m,
            )
            for t, world in zip(history["times_s"], history["positions_m"], strict=True)
        ]
    walls = replay.boundary_triangles[replay.boundary_group_ids == 0]
    positions = np.array(replay.source_positions_m[::frame_stride], dtype=np.float64)
    picked = np.arange(len(replay.times_s))[::frame_stride]
    maps = []
    for name in order:
        centres, bases = frames[name]
        z0, z1 = (z / 1e3 for z in z_limits_mm[name])
        samples = []
        for k, index in enumerate(picked):
            local = to_local(positions[k], centres[index], bases[index])
            corner = local[walls]
            radius = np.hypot(corner[..., 0], corner[..., 1])
            keep = (
                (corner[..., 2].max(1) > z0 - 2e-3)
                & (corner[..., 2].min(1) < z1 + 2e-3)
                & (radius.min(1) < 0.05)
            )
            samples.append(sample_triangles(local, walls[keep], wall_spacing_m))
        floor = None
        if name in minimum_lumen:
            a, b, diameter = minimum_lumen[name]

            def floor(z, a=a / 1e3, b=b / 1e3, r=diameter / 2e3):
                return r if a <= z <= b else 0.0

        m = fit_radial_map(
            name,
            samples,
            leaflets[name],
            z_limits_m=(z0, z1),
            margin_m=margin_m[name] if isinstance(margin_m, dict) else margin_m,
            blend_m=blend_m[name],
            shift_m=shift_m[name],
            minimum_radius_m=floor,
            **fit_options,
        )
        m.report["round"] = sum(1 for previous in maps if previous.valve == name) + 1
        for k, index in enumerate(picked):
            positions[k] = m.apply_world(positions[k], centres[index], bases[index])
        maps.append(m)
    return maps


def _full_positions(record):
    for frame in record.iter_arrays(("position",)):
        yield np.asarray(frame["position"], dtype=np.float64)


def load_for_replay(path, record, reference_positions):
    """Maps, per-frame annular frames and the reference frame for ``prepare_connected_replay``."""
    path = Path(path)
    # ``metadata`` (the map file's record) must not shadow the source ``record`` read below.
    maps, metadata = load_domain_maps(path)
    definitions = valve_definitions(path.parent / "valves")
    expected = metadata["provenance"].get("valve_definition_sha256", {})
    for name, (_, digest) in definitions.items():
        if name in expected and expected[name] != digest:
            raise ValueError(f"Fluid-domain map was fitted to a different {name} definition")
    frames = source_frames(definitions, _full_positions(record))
    reference_frame = {
        name: annulus_frame(definition, reference_positions)
        for name, (definition, _) in definitions.items()
    }
    return maps, metadata, frames, reference_frame


def audit_fluid_domain(replay, source, valve_directory, *, intersection_stride=5, leaflets=True):
    """Leaflet containment at every native clock, self-intersections, quality and volumes."""
    from cardioforger.core.beat_record import open_source_run, shell_histories
    from cardioforger.diagnostics.mesh_quality import (
        surface_quality,
        surface_self_intersections,
    )
    from cardioforger.flow.leaflet_domain import leaflet_domain_report

    histories = shell_histories(open_source_run(source)) if leaflets else {}
    times = np.asarray(replay.times_s)
    faces = replay.boundary_triangles
    clocks = []
    for name, record in histories.items():
        if name not in VALVES:
            continue
        for k, stamp in enumerate(np.asarray(record["times_s"])):
            index = int(np.argmin(abs(times - stamp)))
            if abs(times[index] - stamp) > 1e-9:
                continue
            audit = leaflet_domain_report(
                replay.source_positions_m[index],
                faces,
                np.asarray(record["positions_m"][k]),
                np.asarray(record["triangles"]),
                fixed_vertex_ids=record.get("fixed_vertex_ids", ()),
                triangle_thickness_m=record.get("triangle_thickness_m"),
            )
            clocks.append({"time_s": float(stamp), "valve": name, **audit})
    crossings = []
    for index in range(0, len(times), intersection_stride):
        _, report = surface_self_intersections(replay.source_positions_m[index], faces)
        crossings.append({"time_s": float(times[index]), **report})
    quality = surface_quality(replay.reference_nodes_m, faces, np.zeros(len(faces), dtype=np.int64))
    outside = {
        name: max(
            (c["triangles"] - c["inside_centroids"] for c in clocks if c["valve"] == name),
            default=None,
        )
        for name in VALVES
    }
    return {
        "leaflet_outside_max_per_clock": outside,
        "leaflet_outside_max_distance_mm": max(
            (c["outside_max_distance_mm"] for c in clocks), default=0.0
        ),
        "self_intersection_max_crossing_pairs": max(c["crossing_pairs"] for c in crossings),
        "self_intersections": crossings,
        "reference_surface_quality": quality,
        "volume_ledger_first_last": [
            replay.volume_ledger(float(times[0])),
            replay.volume_ledger(float(times[-1])),
        ],
        "clocks": clocks,
    }


def prepare_fluid_domain(prepared, source, output, *, audit=True, refinement=None, **options):
    """Fit and save the valve maps of a prepared case against one saved shell source run.

    ``prepared``: prepared directory (mechanics/case.npz, coarse-flow.npz, valves/); it is
    read only. ``output``: new map file, normally ``<variant>/prepared/fluid-domain.npz``
    next to a copy of ``valves/``. Returns the saved record (plus an audit when requested).
    """
    from cardioforger.core.beat_record import open_source_run, source_digests
    from cardioforger.flow.connected_flow_geometry import (
        load_coarse_flow_geometry,
        prepare_connected_replay,
    )

    prepared, source, output = Path(prepared), Path(source), Path(output)
    case, boundary = prepared / "mechanics/case.npz", prepared / "coarse-flow.npz"
    record = open_source_run(source)
    replay = prepare_connected_replay(source, case_path=case, boundary_path=boundary, record=record)
    definitions = valve_definitions(prepared / "valves")
    frames = source_frames(definitions, _full_positions(record))
    maps = fit_fluid_domain(replay, frames, record, **options)
    provenance = {
        "prepared": str(prepared),
        "source_run": str(source),
        "source_case_sha256": file_sha256(case),
        "coarse_flow_sha256": file_sha256(boundary),
        "valve_definition_sha256": {name: digest for name, (_, digest) in definitions.items()},
        "source_record_sha256": source_digests(record, source),
        "fitted_frames": [float(replay.times_s[0]), float(replay.times_s[-1]), len(record)],
        "options": json.loads(json.dumps(options, default=list)),
        "refinement": dict(refinement or {}),
        "scope": (
            "Fluid surface only; containment is fitted to this source's shell motion and "
            "audited on its native clocks, not guaranteed for other beats"
        ),
    }
    save_domain_maps(output, maps, provenance)
    result = {"maps": [m.report for m in maps], "provenance": provenance}
    if audit:
        reference = load_coarse_flow_geometry(boundary).reference_source_nodes_m
        reference_frame = {
            name: annulus_frame(definition, reference)
            for name, (definition, _) in definitions.items()
        }
        mapped = apply_fluid_domain(replay, maps, frames, reference_frame, **(refinement or {}))
        result["apply"] = mapped.provenance["fluid_domain"]
        result["audit"] = audit_fluid_domain(mapped, source, prepared / "valves")
        result["audit_original"] = {
            k: v
            for k, v in audit_fluid_domain(
                replay, source, prepared / "valves", leaflets=False
            ).items()
            if k != "clocks"
        }
        output.with_suffix(".json").write_text(json.dumps(result, indent=1, default=float))
    return result


def add_arguments(parser):
    parser.add_argument("--prepared", type=Path, required=True, help="prepared/ directory (read)")
    parser.add_argument(
        "--source", type=Path, required=True, help="saved run with heart and shell frames"
    )
    parser.add_argument(
        "--output",
        type=Path,
        required=True,
        help="new map file, normally <variant>/prepared/fluid-domain.npz next to valves/",
    )
    parser.add_argument("--margin-mm", type=float, default=1.5)
    parser.add_argument(
        "--mitral-margin-mm",
        type=float,
        default=None,
        help="Mitral margin if different (the AV and MV envelopes are only ~3.9 mm apart)",
    )
    parser.add_argument("--aortic-blend-mm", type=float, default=DEFAULT_BLEND_MM["aortic"])
    parser.add_argument("--mitral-blend-mm", type=float, default=DEFAULT_BLEND_MM["mitral"])
    parser.add_argument(
        "--shift-mm",
        type=float,
        default=0.0,
        help="Rigid shell outside the wall that moves with it (keeps nearby tissue gaps)",
    )
    parser.add_argument(
        "--stj",
        default=None,
        help="Minimum aortic lumen 'z0,z1,diameter' in mm (valve frame), e.g. 17,22,31",
    )
    parser.add_argument("--rounds", type=int, default=2, help="fitting rounds over both valves")
    parser.add_argument(
        "--order",
        default="mitral,aortic",
        help="valve order within a round; each map sees the wall moved by the previous ones",
    )
    parser.add_argument("--refine-levels", type=int, default=2)
    parser.add_argument("--refine-tolerance-mm", type=float, default=0.3)
    parser.add_argument(
        "--refine-min-edge-mm",
        type=float,
        default=1.0,
        help="Never create edges shorter than this (tiny wall facets slow the wall solve)",
    )
    parser.add_argument("--no-audit", action="store_true")


def run(args):
    options = {
        "margin_m": {
            "aortic": args.margin_mm / 1e3,
            "mitral": (args.margin_mm if args.mitral_margin_mm is None else args.mitral_margin_mm)
            / 1e3,
        },
        "blend_m": {"aortic": args.aortic_blend_mm / 1e3, "mitral": args.mitral_blend_mm / 1e3},
        "order": tuple(args.order.split(",")) * args.rounds,
        "shift_m": {"aortic": args.shift_mm / 1e3, "mitral": args.shift_mm / 1e3},
    }
    if args.stj:
        options["minimum_lumen"] = {"aortic": tuple(float(x) for x in args.stj.split(","))}
    refinement = {
        "levels": args.refine_levels,
        "tolerance_m": args.refine_tolerance_mm / 1e3,
        "min_edge_m": args.refine_min_edge_mm / 1e3,
    }
    result = prepare_fluid_domain(
        args.prepared,
        args.source,
        args.output,
        audit=not args.no_audit,
        refinement=refinement,
        **options,
    )
    summary = {"output": str(args.output), "maps": result["maps"]}
    if "audit" in result:
        summary["audit"] = {
            k: v for k, v in result["audit"].items() if k not in ("clocks", "self_intersections")
        }
    return summary
