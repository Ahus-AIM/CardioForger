"""Opt-in parametric aortic root (sinuses of Valsalva, STJ, ascending stub) for the connected flow.

The source fluid root is solid AV/vessel block space (no sinuses; a ~1.9 cm2 neck above the
cusp tips). This module replaces it by a surface built on the aortic shell template's own axis
and center (its annular frame, the frame that registers the shell to the moving annulus):

* annulus diameter ``D_a`` at z = 0, three sinus lobes reaching ``D_s`` at half the cusp
  height ``H`` (lobe centers midway between the template commissures), STJ ``D_stj`` at z = H,
  then a straight ascending stub of ``ascending_diameters * D_stj`` closed by the outlet port;
* below the annulus the LV wall is removed down to ``z_cut`` (about 5 mm into the LVOT) and
  the new surface blends from that exact tissue loop into the parametric annulus;
* a tissue-gap rule: where the root would come closer than ``gap`` to the LA, the MV block
  or another LV wall at any fitted source frame, the radius is reduced (the sinus is
  flattened locally); the other walls are never moved;
* structured rings at about ``edge`` spacing; new nodes are virtual (rigid in the annular
  frame, or blended with the tissue loop), tissue nodes and the mechanics case are unchanged.
"""

import json
from dataclasses import dataclass, field, replace
from pathlib import Path

import numpy as np

from cardioforger.core.hashing import file_sha256

FORMAT = "parametric-aortic-root-v1"


@dataclass(frozen=True)
class RootParameters:
    annulus_mm: float = 23.0
    sinus_mm: float = 32.0
    stj_mm: float = 28.0
    scale: float = 1.11
    ascending_diameters: float = 2.0
    z_cut_mm: float = -2.0
    blend_top_mm: float = 3.0
    ear_depth_mm: float = 3.0
    ear_passes: int = 2
    stub_top_mm: float = 0.0  # > 0: end the ascending stub at this height instead
    cut_radius_mm: float = 24.0
    edge_mm: float = 1.75
    gap_mm: float = 3.0
    commissure_deg: tuple = (30.0, 150.0, 270.0)
    cusp_height_mm: float = 18.6
    reduction: np.ndarray = field(default=None, compare=False)  # (rings, n_theta) m

    def radii(self):
        s = self.scale / 2e3
        return self.annulus_mm * s, self.sinus_mm * s, self.stj_mm * s


def template_crown(record):
    """Commissure angles (deg, local frame) and cusp height from the record's aortic shell."""
    shell = record.static.shells["aortic"]
    reference, fixed = shell.reference_vertices_m, shell.fixed
    crown = reference[fixed]
    height = float(crown[:, 2].max() - crown[:, 2].min())
    top = crown[crown[:, 2] > crown[:, 2].max() - 1e-4]
    angles = np.sort(np.mod(np.degrees(np.arctan2(top[:, 1], top[:, 0])), 360))
    groups = [angles[0]]
    for a in angles[1:]:
        if a - groups[-1] > 20:
            groups.append(a)
    groups = [g for g in groups if not (g > 340 and groups[0] < 20)]
    commissures = []
    for g in groups:
        near = angles[np.abs(np.angle(np.exp(1j * np.radians(angles - g)))) < np.radians(20)]
        commissures.append(float(np.degrees(np.angle(np.exp(1j * np.radians(near)).mean()))))
    return tuple(sorted(np.mod(commissures, 360))), height


def profile_radius(p, theta, z):
    """Parametric root radius (m) at local angle theta (rad) and height z (m)."""
    ra, rs, rstj = p.radii()
    h = p.cusp_height_mm / 1e3
    theta, z = np.broadcast_arrays(np.asarray(theta, float), np.asarray(z, float))
    base = np.where(z <= 0, ra, np.where(z >= h, rstj, ra + (rstj - ra) * z / h))
    commissures = np.radians(np.asarray(p.commissure_deg))
    # lobe(theta): 1 at the cusp centers (midway between commissures), 0 at commissures.
    gaps = np.sort(np.mod(commissures, 2 * np.pi))
    nxt = np.r_[gaps[1:], gaps[0] + 2 * np.pi]
    t = np.mod(theta, 2 * np.pi)
    lobe = np.zeros_like(t)
    for a, b in zip(gaps, nxt, strict=True):
        u = np.mod(t - a, 2 * np.pi) / (b - a)
        lobe = np.where((u >= 0) & (u <= 1), np.sin(np.pi * np.clip(u, 0, 1)) ** 2, lobe)
    bump = np.where((z > 0) & (z < h), np.sin(np.pi * np.clip(z / h, 0, 1)) ** 2, 0.0)
    return base + (rs - (ra + rstj) / 2) * bump * lobe


def _ring_zip(a, b, ta, tb):
    """Triangles between two closed rings ordered by increasing angle (ta, tb in [0, 2pi))."""
    faces, i, j, na, nb = [], 0, 0, len(a), len(b)
    ua, ub = np.r_[ta, ta[0] + 2 * np.pi], np.r_[tb, tb[0] + 2 * np.pi]
    while i < na or j < nb:
        if j >= nb or (i < na and ua[i + 1] <= ub[j + 1]):
            faces.append((a[i % na], a[(i + 1) % na], b[j % nb]))
            i += 1
        else:
            faces.append((a[i % na], b[(j + 1) % nb], b[j % nb]))
            j += 1
    return faces


def build_root(replay, frames, p, *, case_path, reference_index=0):
    """Return (new replay, report). ``frames`` = (centers (T,3), bases (T,3,3)) of the AV."""
    from cardioforger.flow.coarse_flow_geometry import _rim
    from cardioforger.flow.connected_flow_geometry import _face_keys

    centres, bases = frames
    times = np.asarray(replay.times_s)
    positions = np.asarray(replay.source_positions_m, dtype=np.float64)
    velocities = np.asarray(replay.source_velocities_m_s, dtype=np.float64)
    faces = np.asarray(replay.boundary_triangles)
    with np.load(case_path, allow_pickle=False) as case:
        tags = case["parameters"][:, 10].astype(int)
    owner = replay.boundary_source_tetrahedron_ids
    material = np.where(owner >= 0, tags[np.maximum(owner, 0)], -1)
    root = np.isin(material, (35, 39)) | (replay.boundary_group_ids == 2)
    k0 = reference_index
    local0 = (positions[k0] - centres[k0]) @ bases[k0].T
    centroid = local0[faces].mean(1)
    radius = np.hypot(centroid[:, 0], centroid[:, 1])
    band = (
        ~root
        & (replay.boundary_region_ids == 0)
        & (replay.boundary_group_ids == 0)
        & (centroid[:, 2] > p.z_cut_mm / 1e3)
        & (radius < p.cut_radius_mm / 1e3)
    )
    # Keep only band faces edge-connected to the root.
    removed = root.copy()
    edge_faces = {}
    for index, face in enumerate(faces):
        for a, b in ((0, 1), (1, 2), (2, 0)):
            edge_faces.setdefault(tuple(sorted((face[a], face[b]))), []).append(index)
    frontier = list(np.flatnonzero(root))
    while frontier:
        index = frontier.pop()
        face = faces[index]
        for a, b in ((0, 1), (1, 2), (2, 0)):
            for other in edge_faces[tuple(sorted((face[a], face[b])))]:
                if band[other] and not removed[other]:
                    removed[other] = True
                    frontier.append(other)
    # Peel "ears" (kept LVOT faces with two edges on the cut) so the stitch loop has no notches.
    lvot = (
        ~root
        & (replay.boundary_region_ids == 0)
        & (replay.boundary_group_ids == 0)
        & (radius < p.cut_radius_mm / 1e3)
        & (centroid[:, 2] > (p.z_cut_mm - p.ear_depth_mm) / 1e3)
    )
    peeled = 0
    for _ in range(p.ear_passes):
        on_cut = {}
        for index in np.flatnonzero(removed):
            for a, b in ((0, 1), (1, 2), (2, 0)):
                key = tuple(sorted((faces[index][a], faces[index][b])))
                on_cut[key] = on_cut.get(key, 0) + 1
        ears = [
            index
            for index in np.flatnonzero(lvot & ~removed)
            if sum(
                on_cut.get(tuple(sorted((faces[index][a], faces[index][b]))), 0) == 1
                for a, b in ((0, 1), (1, 2), (2, 0))
            )
            >= 2
        ]
        if not ears:
            break
        removed[ears] = True
        peeled += len(ears)
    loop = _rim(faces[removed])  # oriented as the removed patch traverses it
    loop_local = local0[loop]
    loop_theta = np.mod(np.arctan2(loop_local[:, 1], loop_local[:, 0]), 2 * np.pi)
    steps = np.angle(np.exp(1j * np.diff(np.r_[loop_theta, loop_theta[0]])))
    winding = steps.sum()
    if abs(abs(winding) - 2 * np.pi) > 1e-6 or np.any(np.sign(steps) != np.sign(winding)):
        raise ValueError("Root stitch loop is not star-shaped about the valve axis")
    if winding < 0:
        loop, loop_theta = loop[::-1], loop_theta[::-1]
        patch_reversed = True
    else:
        patch_reversed = False
    start = int(np.argmin(loop_theta))
    loop, loop_theta = np.roll(loop, -start), np.roll(loop_theta, -start)
    _ra, rs, rstj = p.radii()
    n = int(np.ceil(2 * np.pi * rs / (p.edge_mm / 1e3)))
    theta = np.arange(n) * 2 * np.pi / n
    ext = np.r_[loop_theta, loop_theta[0] + 2 * np.pi]

    def loop_weights(at):
        """Two neighboring loop nodes and the interpolation fraction at each angle."""
        tt = np.where(at < ext[0], at + 2 * np.pi, at)
        j = np.clip(np.searchsorted(ext, tt, side="right") - 1, 0, len(loop) - 1)
        frac = (tt - ext[j]) / (ext[j + 1] - ext[j])
        return loop[j], loop[(j + 1) % len(loop)], frac

    h = p.cusp_height_mm / 1e3
    edge = p.edge_mm / 1e3
    z_loop = local0[loop][:, 2]
    blend_top = p.blend_top_mm / 1e3
    nb = max(2, int(np.floor(float(blend_top - z_loop.mean()) / edge)))
    z_top = p.stub_top_mm / 1e3 if p.stub_top_mm > 0 else h + p.ascending_diameters * 2 * rstj
    nz = max(1, int(np.ceil((z_top - blend_top) / edge)))
    rings = [("blend", k / nb) for k in range(1, nb + 1)] + [
        ("param", z) for z in np.linspace(blend_top, z_top, nz + 1)[1:]
    ]
    reduction = np.zeros((len(rings), n)) if p.reduction is None else np.asarray(p.reduction, float)
    if reduction.shape != (len(rings), n):
        raise ValueError("Stored root reduction does not match the ring layout")
    # Blend rings move from the loop's own angles and node count to the uniform grid one
    # ring at a time, so no single strip has to absorb the change of node count.
    count = len(loop)
    # The first blend ring keeps the loop's nodes (a quad strip) plus a midpoint on each
    # long loop edge, so no strip triangle spans a long tissue edge.
    loop_edges = np.linalg.norm(positions[k0][np.roll(loop, -1)] - positions[k0][loop], axis=1)
    first_u = np.sort(np.r_[np.arange(count), np.flatnonzero(loop_edges > 1.6 * edge) + 0.5])
    thetas, uniform = [], []
    for kind, v in rings:
        if kind == "param" or v >= 1:
            thetas.append(theta)
            uniform.append(True)
            continue
        first = 1 / nb
        m = round(len(first_u) + (n - len(first_u)) * (v - first) / (1 - first))
        u = first_u if v <= first + 1e-9 else np.arange(m) * count / m
        along = np.interp(u, np.arange(count + 1), ext)
        thetas.append(np.mod((1 - v) * along + v * (2 * np.pi * np.arange(m) / m), 2 * np.pi))
        uniform.append(False)

    count0 = positions.shape[1]
    starts = count0 + np.r_[0, np.cumsum([len(t) for t in thetas])]
    ring_ids = [starts[k] + np.arange(len(thetas[k])) for k in range(len(rings))]
    # Cap: concentric rings toward the axis, then a center node.
    cap_rings, rr = [], 1.0
    while True:
        rr -= edge / rstj
        m = int(np.ceil(2 * np.pi * rstj * rr / edge))
        if rr <= 0 or m < 6:
            break
        cap_rings.append((rr, m))
    next_id = int(starts[-1])
    cap_ids = []
    for _, m in cap_rings:
        cap_ids.append(next_id + np.arange(m))
        next_id += m
    centre_id = next_id
    total = centre_id + 1
    # Faces (counter-clockwise in theta, z up = outward for a tube); orient later.
    new_faces = _ring_zip(loop, ring_ids[0], loop_theta, thetas[0])
    for k in range(len(rings) - 1):
        new_faces += _ring_zip(ring_ids[k], ring_ids[k + 1], thetas[k], thetas[k + 1])
    cap_faces = []
    previous, previous_theta = ring_ids[-1], theta
    for ids, (_, m) in zip(cap_ids, cap_rings, strict=True):
        cap_theta = np.arange(m) * 2 * np.pi / m + np.pi / m
        cap_faces += _ring_zip(previous, ids, previous_theta, cap_theta)
        previous, previous_theta = ids, cap_theta
    cap_faces += [
        (previous[i], previous[(i + 1) % len(previous)], centre_id) for i in range(len(previous))
    ]
    wall = np.asarray(new_faces, dtype=np.int64)
    cap = np.asarray(cap_faces, dtype=np.int64)
    # Orientation: the new patch must traverse each loop edge like the removed patch did.
    removed_dir = {(int(f[c]), int(f[(c + 1) % 3])) for f in faces[removed] for c in range(3)}
    wall_dir = {(int(f[c]), int(f[(c + 1) % 3])) for f in wall for c in range(3)}
    loop_edge = (int(loop[0]), int(loop[1]))
    same = (loop_edge in removed_dir) == (loop_edge in wall_dir)
    if not same:
        wall, cap = wall[:, ::-1], cap[:, ::-1]
    del patch_reversed
    # Node trajectories.
    dcentre = np.gradient(centres, times, axis=0)
    dbasis = np.gradient(bases, times, axis=0)
    # Loop height in the moving frame, smoothed along the loop: the blend rings fade the
    # tissue loop's height steps out so the strips above it stay well shaped.
    loop_rel = positions[:, loop] - centres[:, None]
    loop_z = np.einsum("tnd,td->tn", loop_rel, bases[:, 2])
    loop_dz = np.einsum("tnd,td->tn", velocities[:, loop] - dcentre[:, None], bases[:, 2]) + (
        np.einsum("tnd,td->tn", loop_rel, dbasis[:, 2])
    )
    for _ in range(4):
        loop_z = (np.roll(loop_z, 1, 1) + 2 * loop_z + np.roll(loop_z, -1, 1)) / 4
        loop_dz = (np.roll(loop_dz, 1, 1) + 2 * loop_dz + np.roll(loop_dz, -1, 1)) / 4
    index = {int(node): position for position, node in enumerate(loop)}
    new_pos = np.zeros((len(times), total - count0, 3))
    new_vel = np.zeros_like(new_pos)
    for k, (kind, v) in enumerate(rings):
        th = thetas[k]
        red = reduction[k] if uniform[k] else _interp_ring(reduction[k], theta, th)
        sl = slice(ring_ids[k][0] - count0, ring_ids[k][-1] - count0 + 1)
        if kind == "param":
            r = profile_radius(p, th, v) - red
            target = np.stack((r * np.cos(th), r * np.sin(th), np.full(len(th), v)), 1)
            new_pos[:, sl] = np.einsum("nc,tcd->tnd", target, bases) + centres[:, None]
            new_vel[:, sl] = np.einsum("nc,tcd->tnd", target, dbasis) + dcentre[:, None]
            continue
        # Blend in the moving annular frame: radius and angle with a smoothstep weight,
        # height linear in v (evenly spaced rings) from the tissue loop to ``blend_top``.
        w = v * v * (3 - 2 * v)
        i, j, f = loop_weights(th)
        tissue = positions[:, i] * (1 - f)[None, :, None] + positions[:, j] * f[None, :, None]
        tissue_v = velocities[:, i] * (1 - f)[None, :, None] + velocities[:, j] * f[None, :, None]
        rel = tissue - centres[:, None]
        local = np.einsum("tnd,tcd->tnc", rel, bases)
        dlocal = np.einsum("tnd,tcd->tnc", tissue_v - dcentre[:, None], bases) + np.einsum(
            "tnd,tcd->tnc", rel, dbasis
        )
        rt = np.hypot(local[..., 0], local[..., 1])
        drt = (local[..., 0] * dlocal[..., 0] + local[..., 1] * dlocal[..., 1]) / rt
        phi = th[None] + np.angle(np.exp(1j * (np.arctan2(local[..., 1], local[..., 0]) - th)))
        dphi = (local[..., 0] * dlocal[..., 1] - local[..., 1] * dlocal[..., 0]) / rt**2
        z_ref = (1 - v) * local[k0, :, 2] + v * blend_top
        r_target = profile_radius(p, th, np.maximum(z_ref, 0)) - red
        # The reduction enters linearly in v (zero at the tissue loop) so the gap rule can act
        # right above the annulus, where the LA lies closest.
        r = (1 - w) * rt + w * (r_target + red)[None] - v * red[None]
        dr = (1 - w) * drt
        ang = (1 - w) * phi + w * th[None]
        dang = (1 - w) * dphi
        a = np.array([index[int(x)] for x in i])
        b = np.array([index[int(x)] for x in j])
        zs = loop_z[:, a] * (1 - f) + loop_z[:, b] * f
        dzs = loop_dz[:, a] * (1 - f) + loop_dz[:, b] * f
        # Only lift low steps toward their neighbors (never pull a node toward the loop).
        lift = zs > local[..., 2]
        zs, dzs = np.where(lift, zs, local[..., 2]), np.where(lift, dzs, dlocal[..., 2])
        z = (1 - v) * ((1 - v) * local[..., 2] + v * zs) + v * blend_top
        dz = (1 - v) * ((1 - v) * dlocal[..., 2] + v * dzs)
        loc = np.stack((r * np.cos(ang), r * np.sin(ang), z), -1)
        dloc = np.stack(
            (
                dr * np.cos(ang) - r * np.sin(ang) * dang,
                dr * np.sin(ang) + r * np.cos(ang) * dang,
                dz,
            ),
            -1,
        )
        new_pos[:, sl] = np.einsum("tnc,tcd->tnd", loc, bases) + centres[:, None]
        new_vel[:, sl] = (
            np.einsum("tnc,tcd->tnd", dloc, bases)
            + np.einsum("tnc,tcd->tnd", loc, dbasis)
            + dcentre[:, None]
        )
    for ids, (rr_, m) in zip(cap_ids, cap_rings, strict=True):
        cap_theta = np.arange(m) * 2 * np.pi / m + np.pi / m
        r = (
            profile_radius(p, cap_theta, z_top) - _interp_ring(reduction[-1], theta, cap_theta)
        ) * rr_
        target = np.stack((r * np.cos(cap_theta), r * np.sin(cap_theta), np.full(m, z_top)), 1)
        sl = slice(ids[0] - count0, ids[-1] - count0 + 1)
        new_pos[:, sl] = np.einsum("nc,tcd->tnd", target, bases) + centres[:, None]
        new_vel[:, sl] = np.einsum("nc,tcd->tnd", target, dbasis) + dcentre[:, None]
    tip = np.array([[0.0, 0.0, z_top]])
    new_pos[:, -1] = (np.einsum("nc,tcd->tnd", tip, bases) + centres[:, None])[:, 0]
    new_vel[:, -1] = (np.einsum("nc,tcd->tnd", tip, dbasis) + dcentre[:, None])[:, 0]
    all_pos = np.concatenate((positions, new_pos), axis=1)
    kept_edges = {
        tuple(sorted((int(f[c]), int(f[(c + 1) % 3])))) for f in faces[~removed] for c in range(3)
    }
    wall, flips = _flip_for_angle(wall, all_pos[:: max(1, len(times) // 12)], kept_edges)
    keep = ~removed
    boundary = np.concatenate((faces[keep], wall, cap))
    groups = np.r_[replay.boundary_group_ids[keep], np.zeros(len(wall), int), np.full(len(cap), 2)]
    regions = np.r_[replay.boundary_region_ids[keep], np.zeros(len(wall) + len(cap), int)]
    removed_keys = set(_face_keys(faces[removed]))
    lv = replay.original_chamber_triangles[0]
    lv = np.concatenate((lv[[key not in removed_keys for key in _face_keys(lv)]], wall, cap))
    reference_frame_pos = new_pos[k0]
    new_ref = np.concatenate((replay.reference_nodes_m, np.zeros((total - count0, 3))))
    # Reference nodes of virtual nodes: the reference-index pose (no separate rest pose).
    new_ref[count0:] = reference_frame_pos
    first = int(replay.source_node_ids.max()) + 1
    out = replace(
        replay,
        source_node_ids=np.r_[replay.source_node_ids, first + np.arange(total - count0)],
        reference_nodes_m=new_ref,
        boundary_triangles=boundary,
        boundary_group_ids=groups,
        boundary_region_ids=regions,
        boundary_source_triangle_ids=np.r_[
            replay.boundary_source_triangle_ids[keep], np.full(len(wall) + len(cap), -1)
        ],
        boundary_source_tetrahedron_ids=np.r_[
            replay.boundary_source_tetrahedron_ids[keep], np.full(len(wall) + len(cap), -1)
        ],
        original_chamber_triangles=(lv, replay.original_chamber_triangles[1]),
        source_positions_m=np.concatenate((positions, new_pos), axis=1),
        source_velocities_m_s=np.concatenate((velocities, new_vel), axis=1),
    )
    report = {
        "removed_root_faces": int(root.sum()),
        "removed_lvot_faces": int((removed & ~root).sum()),
        "peeled_ear_faces": peeled,
        "stitch_loop_nodes": len(loop),
        "stitch_loop_z_mm": [float(z_loop.min() * 1e3), float(z_loop.max() * 1e3)],
        "blend_mm": [float(z_loop.min() * 1e3), p.blend_top_mm],
        "theta_nodes": n,
        "blend_rings": nb,
        "ascending_top_mm": z_top * 1e3,
        "new_faces": len(wall) + len(cap),
        "cap_faces": len(cap),
        "edge_flips": flips,
        "ring_layout": [[kind, float(value)] for kind, value in rings],
    }
    return (
        out,
        report,
        {
            "rings": rings,
            "theta": theta,
            "thetas": thetas,
            "uniform": uniform,
            "ring_ids": ring_ids,
            "count0": count0,
        },
    )


def _min_angles(points, faces):
    """Smallest corner angle (deg) of each face for each pose in ``points`` (K, N, 3)."""
    q = points[:, faces]
    worst = np.full(len(faces), 180.0)
    for corner in range(3):
        u = q[:, :, (corner + 1) % 3] - q[:, :, corner]
        w = q[:, :, (corner + 2) % 3] - q[:, :, corner]
        cos = (u * w).sum(-1) / np.linalg.norm(u, axis=-1) / np.linalg.norm(w, axis=-1)
        worst = np.minimum(worst, np.degrees(np.arccos(np.clip(cos, -1, 1))).min(0))
    return worst


def _flip_for_angle(faces, poses, forbidden=frozenset(), passes=8):
    """Flip interior edges of an oriented patch while that raises the worst corner angle."""
    faces = np.array(faces)
    flips = 0
    for _ in range(passes):
        changed = False
        owner = {}
        for index, face in enumerate(faces):
            for corner in range(3):
                owner[(int(face[corner]), int(face[(corner + 1) % 3]))] = (index, corner)
        edges = {tuple(sorted(edge)) for edge in owner}
        done = set()
        for a, b in edges:
            if (a, b) not in owner or (b, a) not in owner:
                continue
            (f1, c1), (f2, c2) = owner[(a, b)], owner[(b, a)]
            if f1 in done or f2 in done:
                continue
            c = int(faces[f1][(c1 + 2) % 3])
            d = int(faces[f2][(c2 + 2) % 3])
            if c == d or (c, d) in owner or (d, c) in owner or tuple(sorted((c, d))) in forbidden:
                continue
            old = _min_angles(poses, faces[[f1, f2]]).min()
            new = np.array([[a, d, c], [d, b, c]])
            if _min_angles(poses, new).min() > old + 0.2:
                faces[f1], faces[f2] = new
                done.update((f1, f2))
                flips += 1
                changed = True
        if not changed:
            break
    return faces, flips


def _periodic_max(values, at, theta):
    """Per theta-grid node, the largest value of an irregular ring within one grid step."""
    step = 2 * np.pi / len(theta)
    gap = np.abs(np.angle(np.exp(1j * (theta[:, None] - at[None, :]))))
    return np.where(gap <= step, values[None, :], -np.inf).max(1)


def _interp_ring(values, theta, at):
    return np.interp(
        at, np.r_[theta, theta[0] + 2 * np.pi], np.r_[values, values[0]], period=2 * np.pi
    )


def fit_gap_reduction(
    replay,
    frames,
    p,
    *,
    case_path,
    hinge=None,
    hinge_margin_m=0.5e-3,
    stride=5,
    iterations=12,
    smooth=2.0,
    slack_m=0.3e-3,
    tissue=None,
    wall_gap_m=1.5e-3,
):
    """Reduce the root radius where it comes closer than ``gap`` to other walls.

    ``tissue``: (TissueClearance, {frame index: full mechanics positions}). The gap is then
    measured to the myocardium (signed: inside counts negative), ramped in from zero at the
    LVOT loop over the blend rings; the other fluid walls keep ``wall_gap_m`` (one cell).

    ``hinge``: local (annular-frame) positions of the shell's attached rows. The flattening
    never brings the wall inside them (plus ``hinge_margin_m``); where that limit binds the
    gap rule stays unmet and the residual is reported.
    """
    from scipy.ndimage import gaussian_filter
    from scipy.spatial import cKDTree

    from cardioforger.flow.valve_domain import sample_triangles

    p = replace(p, reduction=None)
    built, _report, layout = build_root(replay, frames, p, case_path=case_path)
    rings, n = layout["rings"], len(layout["theta"])
    reduction = np.zeros((len(rings), n))
    count0 = layout["count0"]
    # "Other" walls: LA, MV block, and kept LV faces away from the stitch loop.
    with np.load(case_path, allow_pickle=False) as case:
        del case
    faces = built.boundary_triangles
    new_face = np.any(faces >= count0, axis=1)
    loop_nodes = np.unique(faces[new_face][faces[new_face] < count0])
    k0 = 0
    loop_tree = cKDTree(built.source_positions_m[k0][loop_nodes])
    centroid0 = built.source_positions_m[k0][faces].mean(1)
    near_loop = loop_tree.query(centroid0)[0] < 6e-3
    other = (
        (~new_face)
        & (built.boundary_group_ids == 0)
        & ~((built.boundary_region_ids == 0) & near_loop)
    )
    nodes = np.concatenate(layout["ring_ids"])
    sizes = np.cumsum([len(t) for t in layout["thetas"]])[:-1]

    def to_grid(values, reduce):
        pieces = np.split(values, sizes)
        return np.stack(
            [
                piece if flag else reduce(piece, th, layout["theta"])
                for piece, th, flag in zip(pieces, layout["thetas"], layout["uniform"], strict=True)
            ]
        )

    weight = np.array([v if kind == "blend" else 1.0 for kind, v in rings])[:, None]
    node_gap = np.concatenate(
        [
            np.full(len(t), p.gap_mm / 1e3 * w)
            for t, w in zip(layout["thetas"], weight[:, 0], strict=True)
        ]
    )
    cap = np.full((len(rings), n), np.inf)
    if hinge is not None:
        centres, bases = frames
        local = (built.source_positions_m[k0][nodes] - centres[k0]) @ bases[k0].T
        r0, t0 = np.hypot(local[:, 0], local[:, 1]), np.arctan2(local[:, 1], local[:, 0])
        hr, ht = np.hypot(hinge[:, 0], hinge[:, 1]), np.arctan2(hinge[:, 1], hinge[:, 0])
        near = (np.abs(np.angle(np.exp(1j * (t0[:, None] - ht[None])))) < np.radians(6)) & (
            np.abs(local[:, 2:3] - hinge[None, :, 2]) < 1.5e-3
        )
        floor = np.where(near, hr[None] + hinge_margin_m, 0.0).max(1)
        room = np.where(floor > 0, np.maximum(r0 - floor, 0), np.inf)
        cap = to_grid(room, lambda v, a, t: -_periodic_max(-v, a, t)) / weight
    history = []
    for iteration in range(iterations + 1):
        p_now = replace(p, reduction=reduction)
        built, _, _ = build_root(replay, frames, p_now, case_path=case_path)
        flat = np.full(len(nodes), -np.inf)
        for k in range(0, len(built.times_s), stride):
            pos = built.source_positions_m[k]
            tree = cKDTree(sample_triangles(pos, built.boundary_triangles[other], 0.3e-3))
            distance = tree.query(pos[nodes])[0]
            if tissue is None:
                # ``slack_m`` covers clocks between the sampled ones and the later mitral map.
                flat = np.maximum(flat, p.gap_mm / 1e3 + slack_m - distance)
                continue
            clearance, poses = tissue
            flat = np.maximum(flat, wall_gap_m + slack_m - distance)
            signed = clearance.at(poses[k]).signed(pos[nodes])
            flat = np.maximum(flat, node_gap + slack_m - signed)
        deficit = to_grid(flat, _periodic_max)
        # A blend ring moves by v * reduction (zero at the tissue loop).
        step = np.maximum(deficit, 0) / weight
        history.append(float(np.maximum(deficit, 0).max() * 1e3))
        free = (deficit > 0.05e-3) & (reduction < cap - 1e-6)
        if iteration == iterations or not free.any():
            break
        # Smooth to keep the rings regular, but never lose the step at a violating node.
        reduction = np.maximum(
            gaussian_filter(reduction + step, sigma=(smooth, smooth), mode=("nearest", "wrap")),
            reduction + step,
        )
        reduction = np.minimum(reduction, cap)
    residual = np.argwhere(deficit > 0.05e-3)
    p_final = replace(p, reduction=reduction)
    where = np.argwhere(reduction > 0.1e-3)
    zs = (
        [rings[i][1] * 1e3 if rings[i][0] == "param" else -1.0 for i in np.unique(where[:, 0])]
        if len(where)
        else []
    )
    profile = []
    for i, (kind, v) in enumerate(rings):
        if kind == "param" and reduction[i].max() > 0.1e-3 and (i % 3 == 0):
            j = int(np.argmax(reduction[i]))
            profile.append(
                {
                    "z_mm": round(v * 1e3, 1),
                    "max_reduction_mm": round(float(reduction[i, j] * 1e3), 2),
                    "theta_deg": round(float(np.degrees(layout["theta"][j])), 0),
                    "theta_span_deg": [
                        round(float(np.degrees(layout["theta"][reduction[i] > 0.1e-3].min())), 0),
                        round(float(np.degrees(layout["theta"][reduction[i] > 0.1e-3].max())), 0),
                    ],
                    "radius_after_mm": round(
                        float(profile_radius(p, layout["theta"][j], v) - reduction[i, j]) * 1e3, 2
                    ),
                }
            )
    return p_final, {
        "profile": profile,
        "hinge_limited": hinge is not None,
        "residual_gap_violation": None
        if not len(residual)
        else {
            "nodes": len(residual),
            "max_deficit_mm": round(float(deficit.max() * 1e3), 2),
            "min_gap_mm": round(float(p.gap_mm + slack_m * 1e3 - deficit.max() * 1e3), 2),
            "z_mm": [
                round(
                    min(
                        rings[i][1] * 1e3 if rings[i][0] == "param" else -1 for i in residual[:, 0]
                    ),
                    1,
                ),
                round(
                    max(
                        rings[i][1] * 1e3 if rings[i][0] == "param" else -1 for i in residual[:, 0]
                    ),
                    1,
                ),
            ],
            "theta_deg": sorted(
                {int(round(np.degrees(layout["theta"][j]) / 10) * 10) for j in residual[:, 1]}
            ),
        },
        "iterations_max_deficit_mm": history,
        "max_reduction_mm": float(reduction.max() * 1e3),
        "reduced_z_mm": [min(zs), max(zs)] if zs else None,
        "reduced_theta_deg": sorted(
            {int(round(np.degrees(layout["theta"][j]) / 10) * 10) for j in where[:, 1]}
        ),
    }


def save_root(path, p, report, provenance, mitral_map=None):
    record = {
        "format": FORMAT,
        "mitral_map": None
        if mitral_map is None
        else {
            "blend_m": mitral_map.blend_m,
            "theta_bins": mitral_map.theta_bins,
            "shift_m": mitral_map.shift_m,
            **mitral_map.report,
        },
        "parameters": {
            k: (list(v) if isinstance(v, tuple) else v)
            for k, v in p.__dict__.items()
            if k != "reduction"
        },
        "report": report,
        "provenance": provenance,
    }
    path = Path(path)
    with path.open("xb") as stream:
        np.savez_compressed(
            stream,
            reduction=np.zeros(0) if p.reduction is None else p.reduction,
            **({} if mitral_map is None else mitral_map.arrays("mitral")),
            metadata=np.asarray(json.dumps(record, default=float)),
        )


def load_root(path):
    with np.load(path, allow_pickle=False) as data:
        record = json.loads(str(data["metadata"]))
        if record.get("format") != FORMAT:
            raise ValueError("Not a parametric root file")
        values = dict(record["parameters"])
        values["commissure_deg"] = tuple(values["commissure_deg"])
        reduction = data["reduction"]
        mitral = None
        if record.get("mitral_map"):
            from cardioforger.flow.valve_domain import RadialDomainMap

            entry = record["mitral_map"]
            mitral = RadialDomainMap(
                "mitral",
                int(entry["theta_bins"]),
                data["mitral_z_m"],
                data["mitral_inner_radius_m"],
                data["mitral_push_m"],
                float(entry["blend_m"]),
                {},
                float(entry.get("shift_m", 0.0)),
            )
    p = RootParameters(**values, reduction=reduction if reduction.size else None)
    return p, record, mitral


def valves_directory(path):
    """Valve definitions next to the root file, else those of the prepared case it was fit on."""
    local = Path(path).parent / "valves"
    if local.is_dir():
        return local
    with np.load(path, allow_pickle=False) as data:
        return Path(json.loads(str(data["metadata"]))["provenance"]["prepared"]) / "valves"


def is_root_file(path):
    with np.load(path, allow_pickle=False) as data:
        return json.loads(str(data["metadata"])).get("format") == FORMAT


def apply_root_file(replay, path, frames, reference_frame, case_path):
    """Replay-time application: parametric root, then the optional mitral lumen map."""
    from cardioforger.flow.valve_domain import apply_fluid_domain

    p, record, mitral = load_root(path)
    out, report, _ = build_root(replay, frames["aortic"], p, case_path=case_path)
    if mitral is not None:
        out = apply_fluid_domain(out, [mitral], frames, reference_frame, levels=0)
    return replace(
        out,
        provenance={
            **out.provenance,
            "fluid_root": {
                "file": str(Path(path).resolve()),
                "build": report,
                "parameters": record["parameters"],
                "fitted": record["provenance"],
            },
        },
    )


def prepare_fluid_root(
    prepared,
    source,
    output,
    *,
    mitral_margin_m=0.75e-3,
    mitral_blend_m=15e-3,
    mitral=True,
    audit=True,
    hinge_floor=False,
    tissue_gap=True,
    **parameters,
):
    """Fit the gap rule (and the mitral lumen map) on one saved run; save and audit."""
    from cardioforger.core.beat_record import open_source_run, source_digests
    from cardioforger.flow.connected_flow_geometry import (
        load_coarse_flow_geometry,
        prepare_connected_replay,
    )
    from cardioforger.flow.valve_domain import (
        _full_positions,
        annulus_frame,
        apply_fluid_domain,
        audit_fluid_domain,
        fit_fluid_domain,
        source_frames,
        valve_definitions,
    )

    prepared, source, output = Path(prepared), Path(source), Path(output)
    case, boundary = prepared / "mechanics/case.npz", prepared / "coarse-flow.npz"
    record = open_source_run(source)
    replay = prepare_connected_replay(source, case_path=case, boundary_path=boundary, record=record)
    definitions = valve_definitions(prepared / "valves")
    frames = source_frames(definitions, _full_positions(record))
    reference = load_coarse_flow_geometry(boundary).reference_source_nodes_m
    reference_frame = {n: annulus_frame(d, reference) for n, (d, _) in definitions.items()}
    commissures, height = template_crown(record)
    p = RootParameters(commissure_deg=commissures, cusp_height_mm=height * 1e3, **parameters)
    aortic = record.static.shells["aortic"]
    hinge = aortic.reference_vertices_m[aortic.fixed]
    tissue = None
    if tissue_gap:
        stride = 5
        poses = {
            k: record.frame(k).position.astype(np.float64) for k in range(0, len(record), stride)
        }
        clearance = TissueClearance(case, frames["aortic"][0][0])
        tissue = (clearance, poses)
    p, gap = fit_gap_reduction(
        replay,
        frames["aortic"],
        p,
        case_path=case,
        hinge=hinge if hinge_floor else None,
        tissue=tissue,
    )
    built, build_report, _ = build_root(replay, frames["aortic"], p, case_path=case)
    mitral_map = None
    if mitral:
        (mitral_map,) = fit_fluid_domain(
            built,
            frames,
            record,
            order=("mitral",),
            margin_m=mitral_margin_m,
            blend_m={"mitral": mitral_blend_m},
        )
    provenance = {
        "prepared": str(prepared),
        "source_run": str(source),
        "source_case_sha256": file_sha256(case),
        "coarse_flow_sha256": file_sha256(boundary),
        "valve_definition_sha256": {n: dig for n, (_, dig) in definitions.items()},
        "source_record_sha256": source_digests(record, source),
        "gap_rule": gap,
        "mitral_margin_m": mitral_margin_m,
        "mitral_blend_m": mitral_blend_m,
        "scope": "Root shape is parametric (template axis); gap reduction and the mitral map "
        "are fitted to this source and audited on its native clocks",
    }
    save_root(output, p, build_report, provenance, mitral_map)
    result = {
        "build": build_report,
        "gap_rule": gap,
        "mitral_map": None if mitral_map is None else mitral_map.report,
    }
    if audit:
        final = (
            built
            if mitral_map is None
            else apply_fluid_domain(built, [mitral_map], frames, reference_frame, levels=0)
        )
        result["audit"] = audit_fluid_domain(final, source, prepared / "valves")
        result["audit"]["changed_face_quality"] = changed_face_quality(replay, final)
        output.with_suffix(".json").write_text(json.dumps(result, indent=1, default=float))
    return result


def changed_face_quality(original, final, stride=10):
    """Worst corner angle and edge lengths, over sampled clocks, of every new or moved face."""
    count0 = original.source_positions_m.shape[1]
    faces = final.boundary_triangles
    moved = np.zeros(final.source_positions_m.shape[1], bool)
    moved[count0:] = True
    moved[:count0] = (
        np.abs(final.source_positions_m[:, :count0] - original.source_positions_m).max((0, 2))
        > 1e-7
    )
    changed = moved[faces].any(1)
    poses = final.source_positions_m[::stride]
    angles = _min_angles(poses, faces[changed])
    q = poses[:, faces[changed]]
    edges = np.linalg.norm(q - np.roll(q, 1, axis=2), axis=-1)
    root = (faces[changed] >= count0).any(1)
    return {
        "faces": int(changed.sum()),
        "root_faces": int(root.sum()),
        "min_angle_deg": float(angles.min()),
        "faces_lt_15deg": int((angles < 15).sum()),
        "root_min_angle_deg": float(angles[root].min()),
        "root_faces_lt_15deg": int((angles[root] < 15).sum()),
        "mitral_moved_min_angle_deg": float(angles[~root].min()) if (~root).any() else None,
        "mitral_moved_faces_lt_15deg": int((angles[~root] < 15).sum()),
        "mitral_moved_faces_lt_15deg_before": int(
            (_min_angles(original.source_positions_m[::stride], faces[changed][~root]) < 15).sum()
        ),
        "edge_mm_p0_p50_p100": [float(np.percentile(edges, x) * 1e3) for x in (0, 50, 100)],
        "root_edge_mm_p5_p50_p95": [
            float(np.percentile(edges[:, root], x) * 1e3) for x in (5, 50, 95)
        ],
    }


def add_arguments(parser):
    parser.add_argument("--prepared", type=Path, required=True)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    for name, default in (
        ("annulus-mm", 23.0),
        ("sinus-mm", 32.0),
        ("stj-mm", 28.0),
        ("scale", 1.11),
        ("ascending-diameters", 2.0),
        ("z-cut-mm", -2.0),
        ("blend-top-mm", 3.0),
        ("edge-mm", 1.75),
        ("gap-mm", 3.0),
        ("mitral-margin-mm", 0.75),
        ("mitral-blend-mm", 15.0),
    ):
        parser.add_argument("--" + name, type=float, default=default)
    parser.add_argument("--no-mitral", action="store_true")
    parser.add_argument(
        "--wall-gap-only",
        action="store_true",
        help="measure the gap to the other fluid walls instead of the myocardium (labels 30-33)",
    )
    parser.add_argument(
        "--hinge-floor",
        action="store_true",
        help="never flatten inside the AV attachment rows (may leave the gap rule unmet)",
    )
    parser.add_argument("--no-audit", action="store_true")


def run(args):
    result = prepare_fluid_root(
        args.prepared,
        args.source,
        args.output,
        mitral_margin_m=args.mitral_margin_mm / 1e3,
        mitral_blend_m=args.mitral_blend_mm / 1e3,
        mitral=not args.no_mitral,
        audit=not args.no_audit,
        hinge_floor=args.hinge_floor,
        tissue_gap=not args.wall_gap_only,
        annulus_mm=args.annulus_mm,
        sinus_mm=args.sinus_mm,
        stj_mm=args.stj_mm,
        scale=args.scale,
        ascending_diameters=args.ascending_diameters,
        z_cut_mm=args.z_cut_mm,
        stub_top_mm=args.stub_top_mm,
        blend_top_mm=args.blend_top_mm,
        edge_mm=args.edge_mm,
        gap_mm=args.gap_mm,
    )
    if "audit" in result:
        result["audit"] = {
            k: v for k, v in result["audit"].items() if k not in ("clocks", "self_intersections")
        }
    return result


MYOCARDIUM_LABELS = (30, 31, 32, 33)


class TissueClearance:
    """Signed distance (m) to the myocardium (labels 30-33) of the mechanics mesh at one pose:
    positive outside the tissue, negative inside. Built from the myocardium's outer faces
    (faces of exactly one myocardial element) sampled at ``spacing_m`` and a containment test
    against the myocardial tetrahedra near ``centre`` (within ``radius_m``)."""

    def __init__(
        self, case_path, centre_reference, radius_m=0.07, spacing_m=0.4e-3, labels=MYOCARDIUM_LABELS
    ):
        with np.load(case_path, allow_pickle=False) as case:
            cells = case["cells"].astype(np.int64)
            tags = case["parameters"][:, 10].astype(int)
            nodes = case["nodes"].astype(np.float64)
        myo = cells[np.isin(tags, labels)]
        near = np.linalg.norm(nodes[myo].mean(1) - centre_reference, axis=1) < radius_m
        faces = np.sort(
            np.concatenate(
                [myo[:, [1, 2, 3]], myo[:, [0, 2, 3]], myo[:, [0, 1, 3]], myo[:, [0, 1, 2]]]
            ),
            axis=1,
        )
        unique, counts = np.unique(faces, axis=0, return_counts=True)
        outer = unique[counts == 1]
        keep = np.linalg.norm(nodes[outer].mean(1) - centre_reference, axis=1) < radius_m
        self.faces, self.cells, self.spacing = outer[keep], myo[near], spacing_m

    def at(self, positions):
        from scipy.spatial import cKDTree

        from cardioforger.flow.valve_domain import sample_triangles

        self._tree = cKDTree(sample_triangles(positions, self.faces, self.spacing))
        corners = positions[self.cells]
        self._corners = corners
        self._cells_tree = cKDTree(corners.mean(1))
        return self

    def inside(self, points, k=16):
        _, index = self._cells_tree.query(points, k=k)
        result = np.zeros(len(points), bool)
        for column in range(k):
            c = self._corners[index[:, column]]
            matrix = np.stack((c[:, 1] - c[:, 0], c[:, 2] - c[:, 0], c[:, 3] - c[:, 0]), -1)
            ok = np.abs(np.linalg.det(matrix)) > 1e-18
            lam = np.zeros((len(points), 3))
            lam[ok] = np.linalg.solve(matrix[ok], (points - c[:, 0])[ok][..., None])[..., 0]
            result |= ok & (lam >= -1e-9).all(1) & (lam.sum(1) <= 1 + 1e-9)
        return result

    def signed(self, points):
        distance = self._tree.query(points)[0]
        return np.where(self.inside(points), -distance, distance)
