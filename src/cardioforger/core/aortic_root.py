"""Remodel the aortic root of the mechanics mesh into a lumen with sinuses (opt-in).

The source anatomy has no aortic root space: the AV block (label 35) and the aortic part of
the truncated-vessel block (label 39) are solid lumen proxies about 18-20 mm wide, and the
atrial myocardium (the LA wall) sits 8-9 mm from the valve axis where the sinuses should be.
This module moves the mesh so that a parametric root lumen fits:

* frame: axis = mean normal of the AV cap (the LV / AV-block interface of the coarse-flow
  surface) and the distal aortic outlet (surface 159), center = AV-cap centroid, x axis = the
  aorto-mitral curtain direction (toward the MV annulus center, in the annulus plane);
* lumen radius R(theta, z): annulus radius from the AV-cap area at z = 0, three sinuses
  (lobes centered at the curtain = non-coronary, and +-120 deg) reaching ``sinus_mm`` at half the
  cusp height H, STJ ``stj_mm`` at z = H, then a straight tube;
* a monotone radial map about the axis, per (theta, z) bin, with control points
  (lumen proxy boundary r_w -> max(r_w, R)), (first myocardium r_m -> max(r_m, R + gap)),
  a rigid shift of the whole wall (thickness T, measured along the ray) and a linear return
  to the identity inside the cavity behind it (or over ``decay_mm`` in tissue). The map is
  strictly increasing in r and keeps theta and z, so it is injective; it fades out below the
  annulus and above the outlet. All mesh nodes move with it (no element is added or removed).

The other node states follow ``core.septum.transfer_state`` (each cell keeps its own
original -> state gradient), as in ``prepare-septum``.
"""

import json
from dataclasses import asdict, dataclass

import numpy as np
from scipy import ndimage
from scipy.spatial import cKDTree

MYOCARDIUM = (30, 31, 32, 33)
AORTIC_PROXY = (35, 39)
LA_CAVITY = 133
OUTLET_SURFACE = 159


@dataclass(frozen=True)
class RootDesign:
    sinus_mm: float = 34.0
    stj_mm: float = 30.0
    cusp_height_mm: float = 18.55  # aortic template (aortic-coaptable-commissural-roots-v3)
    annulus_mm: float = 0.0  # 0: from the AV-cap area
    gap_mm: float = 3.0
    decay_mm: float = 15.0  # return to identity when no cavity lies behind the wall
    z_below_mm: float = 5.0  # fade-in above the AV-cap rim
    z_above_mm: float = 10.0  # fade-out above the top of the lumen design
    top_mm: float = 0.0  # 0: the highest outlet node
    theta_bins: int = 72
    dz_mm: float = 1.0
    ray_step_mm: float = 0.25
    ray_max_mm: float = 45.0
    smooth_bins: float = 4.0  # theta (bins)
    smooth_z_bins: float = 4.0  # z (bins)
    rounds: int = 3
    envelope_margin_mm: float = 1.5  # open-cusp envelope clearance target (free cusp vertices)
    hinge_band_mm: float = 2.0  # cusp vertices this close to the attachment are not envelope
    fade_below_rim: bool = False  # True: full design at the AV-cap rim (widens the annulus)


# Template cusp centers (deg, template local frame): cusp k at 90 + 120 k
# (``valve_templates.aortic_template``); index order is LEAFLET_NAMES["aortic"]
# (left_coronary, right_coronary, noncoronary), so the non-coronary cusp is at 330 deg.
TEMPLATE_CUSP_CENTRES_DEG = (90.0, 210.0, 330.0)
NONCORONARY_INDEX = 2


def shell_envelope(frames_local, reference, fixed, theta, z_values, design):
    """Open-cusp envelope of a shell template in the root frame.

    ``frames_local``: (frames, vertices, 3) template-local positions (any number of frames,
    e.g. a recorded trajectory), with the non-coronary cusp center at 330 deg; the root frame
    puts it at theta = 0 (the curtain). Returns per (theta, z) bin the largest radius of free
    cusp vertices farther than ``hinge_band_mm`` from the attachment (reference geometry) and
    of the attachment (fixed) vertices, each dilated by one theta bin.
    """
    frames_local = np.asarray(frames_local, float)
    fixed = np.asarray(fixed, bool)
    band = cKDTree(reference[fixed]).query(reference)[0] > design.hinge_band_mm / 1e3
    roll = np.radians(TEMPLATE_CUSP_CENTRES_DEG[NONCORONARY_INDEX])
    nt, dz = len(theta), z_values[1] - z_values[0]
    out = {}
    for name, select in (("free", band & ~fixed), ("fixed", fixed)):
        p = frames_local[:, select].reshape(-1, 3)
        phi = np.mod(np.arctan2(p[:, 1], p[:, 0]) - roll, 2 * np.pi)
        it = np.round(phi / (2 * np.pi) * nt).astype(int) % nt
        iz = np.round((p[:, 2] - z_values[0]) / dz).astype(int)
        keep = (iz >= 0) & (iz < len(z_values))
        grid = np.zeros((nt, len(z_values)))
        np.maximum.at(grid, (it[keep], iz[keep]), np.hypot(p[keep, 0], p[keep, 1]))
        out[name] = ndimage.grey_dilation(grid, size=(3, 1), mode=("wrap", "nearest"))
    return out


def basis(axis, x_hint):
    z = axis / np.linalg.norm(axis)
    x = x_hint - np.dot(x_hint, z) * z
    x /= np.linalg.norm(x)
    return np.stack((x, np.cross(z, x), z))


def area_centroid_normal(x, faces):
    q = x[faces]
    cross = np.cross(q[:, 1] - q[:, 0], q[:, 2] - q[:, 0])
    area = 0.5 * np.linalg.norm(cross, axis=1)
    normal = cross.sum(0)
    return (
        (q.mean(1) * area[:, None]).sum(0) / area.sum(),
        normal / np.linalg.norm(normal),
        area.sum(),
    )


def root_frame(x, av_cap_faces, outlet_faces, mitral_centre):
    """(center, rows [x=curtain, y, z=axis], annulus area, outlet height) in the state ``x``."""
    c0, n0, area = area_centroid_normal(x, av_cap_faces)
    c1, n1, _ = area_centroid_normal(x, outlet_faces)
    if np.dot(n0, c1 - c0) < 0:
        n0 = -n0
    if np.dot(n1, c1 - c0) < 0:
        n1 = -n1
    axis = n0 + n1
    frame = basis(axis, mitral_centre - c0)
    top = float(((x[np.unique(outlet_faces)] - c0) @ frame[2]).max())
    return c0, frame, float(area), top


def lumen_radius(design, annulus_m, theta, z):
    """Design lumen radius (m); sinus lobes centered at theta = 0, 120, 240 deg."""
    ra = annulus_m
    rs, rstj = design.sinus_mm / 2e3, design.stj_mm / 2e3
    h = design.cusp_height_mm / 1e3
    theta, z = np.broadcast_arrays(np.asarray(theta, float), np.asarray(z, float))
    base = np.where(z <= 0, ra, np.where(z >= h, rstj, ra + (rstj - ra) * z / h))
    u = np.mod(theta + np.pi / 3, 2 * np.pi / 3) / (2 * np.pi / 3)  # 0..1 between commissures
    lobe = np.sin(np.pi * u) ** 2
    bump = np.where((z > 0) & (z < h), np.sin(np.pi * np.clip(z / h, 0, 1)) ** 2, 0.0)
    return base + (rs - (ra + rstj) / 2) * bump * lobe


class CellLocator:
    def __init__(self, x, cells):
        self.x, self.cells = x, cells
        self.tree = cKDTree(x[cells].mean(1))

    def __call__(self, points, k=24):
        result = np.full(len(points), -1)
        _, near = self.tree.query(points, k=k)
        for column in range(k):
            cell = near[:, column]
            v = self.x[self.cells[cell]]
            edges = np.stack([v[:, 1] - v[:, 0], v[:, 2] - v[:, 0], v[:, 3] - v[:, 0]], 2)
            flat = np.abs(np.linalg.det(edges)) < 1e-24
            edges[flat] = np.eye(3)
            b = np.linalg.solve(edges, (points - v[:, 0])[..., None])[..., 0]
            hit = (b >= -1e-9).all(1) & (b.sum(1) <= 1 + 1e-9) & (result < 0) & ~flat
            result[hit] = cell[hit]
        return result


def cap_height_function(x, cap_faces, centre, frame):
    """Local height of the AV-cap rim as a periodic function of theta."""
    local = (x[np.unique(cap_faces)] - centre) @ frame.T
    radius = np.hypot(local[:, 0], local[:, 1])
    rim = radius > 0.7 * radius.max()
    angle = np.arctan2(local[rim, 1], local[rim, 0])
    order = np.argsort(angle, kind="stable")
    a, h = angle[order], local[rim, 2][order]

    def height(theta):
        t = np.mod(np.asarray(theta) + np.pi, 2 * np.pi) - np.pi
        return np.interp(t, np.r_[a - 2 * np.pi, a, a + 2 * np.pi], np.r_[h, h, h])

    return height


def ray_classes(x, cells, labels, centre, frame, design, z_values):
    """Label along rays: (theta, z, r) -> material label, 0 = no element (cavity / outside)."""
    theta = np.arange(design.theta_bins) * 2 * np.pi / design.theta_bins
    r = np.arange(0, design.ray_max_mm + 1e-9, design.ray_step_mm) / 1e3
    T, Z, R = np.meshgrid(theta, z_values, r, indexing="ij")
    local = np.stack((R * np.cos(T), R * np.sin(T), Z), -1).reshape(-1, 3)
    cell = CellLocator(x, cells)(local @ frame + centre)
    label = np.where(cell >= 0, labels[np.maximum(cell, 0)], 0)
    return theta, r, label.reshape(T.shape)


def _first_index(mask, default):
    hit = mask.any(-1)
    return np.where(hit, mask.argmax(-1), default)


def design_map(labels_ray, theta, z_values, r, annulus_m, design, top_m, cap_height, envelope=None):
    """Control radii per (theta, z) bin.

    r_w: lumen boundary = end of the last aortic-proxy run before the first other tissue
         (or that tissue itself when the ray starts in the LV cavity);
    r_m: first myocardium; touch: the proxy abuts the myocardium (the lumen wall is muscle);
    thickness: contiguous myocardium after r_m; cavity: empty run behind the wall.
    ``cap_height(theta)``: local height of the AV cap rim; the design fades in below it
    (``fade_below_rim``) or above it. ``envelope`` (``shell_envelope``): the lumen also
    clears the open cusps by ``envelope_margin_mm`` and reaches their attachment line.
    """
    n = len(r)
    step = r[1] - r[0]
    myo = np.isin(labels_ray, MYOCARDIUM)
    proxy = np.isin(labels_ray, AORTIC_PROXY)
    tissue = (labels_ray != 0) & ~proxy
    i_t = _first_index(tissue, n - 1)
    ii = np.arange(n)[None, None, :]
    before = ii < i_t[..., None]
    last_proxy = np.where(
        (proxy & before).any(-1), n - 1 - np.argmax((proxy & before)[..., ::-1], -1), -1
    )
    i_w = np.where(last_proxy >= 0, last_proxy + 1, i_t)
    i_m = _first_index(myo, n - 1)
    i_w = np.minimum(i_w, i_m)
    touch = i_w >= i_m
    r_w, r_m = r[i_w], r[i_m]
    after = ii >= i_m[..., None]
    i_e = _first_index(after & ~myo, n - 1)
    thickness = (i_e - i_m) * step
    behind = ii >= i_e[..., None]
    i_c = _first_index(behind & (labels_ray != 0), n - 1)
    cavity = (i_c - i_e) * step
    T, Z = np.meshgrid(theta, z_values, indexing="ij")
    R = lumen_radius(design, annulus_m, T, Z)
    if envelope is not None:
        free = np.where(envelope["free"] > 0, envelope["free"] + design.envelope_margin_mm / 1e3, 0)
        R = np.maximum(R, np.maximum(free, envelope["fixed"]))
    gap = np.where(touch, 0.0, design.gap_mm / 1e3)
    push = np.maximum(R + gap - r_m, 0)
    zc = cap_height(theta)[:, None]
    start = zc - design.z_below_mm / 1e3 if design.fade_below_rim else zc
    low = np.clip((Z - start) / (design.z_below_mm / 1e3), 0, 1)
    high = np.clip((top_m + design.z_above_mm / 1e3 - Z) / (design.z_above_mm / 1e3), 0, 1)
    fade = low * low * (3 - 2 * low) * high * high * (3 - 2 * high)
    sigma = (design.smooth_bins, design.smooth_z_bins)
    smooth = lambda a: ndimage.gaussian_filter(a, sigma, mode=("wrap", "nearest"))  # noqa: E731
    envelope = lambda a: smooth(ndimage.grey_dilation(a, size=(3, 3), mode=("wrap", "nearest")))  # noqa: E731
    push = envelope(push) * fade
    lumen = smooth(np.maximum(R - r_w, 0)) * fade
    no_cavity = cavity < 2e-3
    decay = smooth(np.where(no_cavity, design.decay_mm / 1e3, np.maximum(0.8 * cavity, 1e-3)))
    return {
        "theta": theta,
        "z": z_values,
        "R": R,
        "r_w": r_w,
        "r_m": r_m,
        "touch": touch,
        "thickness": thickness,
        "cavity": cavity,
        "push": push,
        "grow": lumen,
        "decay": decay,
        "fade": fade,
        "cap_z": zc[:, 0],
        "gapw": smooth(gap),
        "envelope": envelope,
    }


def design_record(design, centre, frame, area, top):
    return {
        "design": asdict(design),
        "centre_m": centre.tolist(),
        "frame_rows_x_curtain_y_z_axis": frame.tolist(),
        "annulus_area_mm2": area * 1e6,
        "top_mm": top * 1e3,
    }


def dumps(record):
    return json.dumps(record, indent=1, default=float)


def sample_fields(fields, theta, z, names):
    th, zz = fields["theta"], fields["z"]
    ti = np.mod(theta, 2 * np.pi) / (2 * np.pi) * len(th)
    zi = np.clip((z - zz[0]) / (zz[1] - zz[0]), 0, len(zz) - 1)
    out = {}
    for name in names:
        f = np.asarray(fields[name], float)
        fw = np.concatenate((f, f[:1]), 0)
        out[name] = ndimage.map_coordinates(fw, [ti, zi], order=1)
    inside = ((z - zz[0]) / (zz[1] - zz[0]) >= 0) & ((z - zz[0]) / (zz[1] - zz[0]) <= len(zz) - 1)
    return out, inside


def remodel_nodes(
    x,
    cells,
    labels,
    centre,
    frame,
    fields,
    design,
    *,
    anchor=None,
    anchor_free_m=2e-3,
    anchor_taper_m=4e-3,
    wall_margin_m=1.5e-3,
    motion_radius_m=15e-3,
    increments=10,
    smooth_passes=6,
):
    """Prescribe the near myocardial wall (rigid radial push per bin) and the lumen-proxy
    boundary (radially out to the design radius), and move the rest by pseudo-elastic
    mesh motion (``core.septum.elastic_motion``). ``anchor`` (node mask, e.g. the AV cap =
    the annulus) stays in place; nodes within ``anchor_free_m`` of it move elastically and the
    prescribed wall push and lumen growth ramp in over the next ``anchor_taper_m``."""
    anchor = np.zeros(len(x), bool) if anchor is None else np.asarray(anchor, bool)
    # smoothstep ramp between anchor_free_m and anchor_free_m + anchor_taper_m
    if anchor.any():
        d = cKDTree(x[anchor]).query(x)[0]
        u = np.clip((d - anchor_free_m) / anchor_taper_m, 0, 1)
        taper = u * u * (3 - 2 * u)
    else:
        taper = np.ones(len(x))
    near_anchor = taper <= 0
    from cardioforger.core.septum import boundary_faces

    local = (x - centre) @ frame.T
    radius = np.hypot(local[:, 0], local[:, 1])
    theta = np.arctan2(local[:, 1], local[:, 0])
    f, inside = sample_fields(
        fields, theta, local[:, 2], ("r_w", "r_m", "thickness", "push", "fade", "gapw", "R")
    )
    radial = np.zeros_like(x)
    radial[:, :2] = local[:, :2] / np.maximum(radius, 1e-12)[:, None]
    radial = radial @ frame
    node_myo = np.zeros(len(x), bool)
    node_myo[np.unique(cells[np.isin(labels, MYOCARDIUM)])] = True
    node_proxy = np.zeros(len(x), bool)
    node_proxy[np.unique(cells[np.isin(labels, AORTIC_PROXY)])] = True
    near_wall = (
        inside
        & node_myo
        & (radius <= f["r_m"] + f["thickness"] + wall_margin_m)
        & (f["fade"] > 0)
        & ~anchor
        & ~near_anchor
    )
    displacement = np.zeros_like(x)
    displacement[near_wall] = (f["push"] * taper)[near_wall, None] * radial[near_wall]
    displacement = _smooth_on_graph(displacement, cells, near_wall, smooth_passes)
    # Stage 1: push the near wall; the lumen proxy and other tissue follow elastically.
    stage1, motion1 = _elastic(
        x,
        cells,
        labels,
        displacement,
        near_wall | anchor,
        motion_radius_m,
        increments,
        centre,
        frame,
    )
    # Stage 2: grow the outward-facing lumen-proxy boundary (faces of proxy cells not shared
    # with another proxy cell, normal pointing away from the axis) to the design radius,
    # keeping the moved myocardium where stage 1 put it.
    local = (stage1 - centre) @ frame.T
    radius = np.hypot(local[:, 0], local[:, 1])
    theta = np.arctan2(local[:, 1], local[:, 0])
    f, inside = sample_fields(fields, theta, local[:, 2], ("R", "fade", "gapw"))
    proxy_cells = cells[np.isin(labels, AORTIC_PROXY)]
    faces, owner, _ = boundary_faces(proxy_cells)
    q = stage1[faces]
    normal = np.cross(q[:, 1] - q[:, 0], q[:, 2] - q[:, 0])
    opposite = stage1[proxy_cells[owner]].mean(1)
    normal *= np.where(((q.mean(1) - opposite) * normal).sum(1) < 0, -1.0, 1.0)[:, None]
    normal /= np.linalg.norm(normal, axis=1)[:, None]
    face_local = (q.mean(1) - centre) @ frame.T
    face_radial = face_local[:, :2] / np.linalg.norm(face_local[:, :2], axis=1)[:, None]
    outward = (normal @ frame.T)[:, :2]
    facing = (outward * face_radial).sum(1) > 0.5
    boundary = np.zeros(len(x), bool)
    boundary[np.unique(faces[facing])] = True
    # distance from each candidate node to the (moved) myocardium bounds the growth
    myo_points = stage1[node_myo]
    clearance = cKDTree(myo_points).query(stage1)[0]
    grow = np.maximum(f["R"] - radius, 0) * f["fade"] * taper
    grow = np.minimum(grow, np.maximum(clearance - f["gapw"], 0))
    lumen = (
        inside & boundary & ~node_myo & ~anchor & ~near_anchor & (f["fade"] > 0.3) & (grow > 1e-5)
    )
    radial = np.zeros_like(x)
    radial[:, :2] = local[:, :2] / np.maximum(radius, 1e-12)[:, None]
    radial = radial @ frame
    second = np.zeros_like(x)
    second[lumen] = grow[lumen, None] * radial[lumen]
    anchored = lumen | anchor | (node_myo & (np.linalg.norm(stage1 - x, axis=1) > 1e-9))
    moved, motion2 = _elastic(
        stage1, cells, labels, second, anchored, motion_radius_m, increments, centre, frame
    )
    motion = {"stage1": motion1, "stage2": motion2}
    return moved, {
        "near_wall_nodes": int(near_wall.sum()),
        "lumen_boundary_nodes": int(lumen.sum()),
        "max_push_mm": float(np.linalg.norm(displacement, axis=1).max() * 1e3),
        "max_lumen_growth_mm": float(grow[lumen].max() * 1e3) if lumen.any() else 0.0,
        **motion,
    }


def _closest_on_faces(xf, faces, points, k=8):
    """Closest point of ``points`` on the triangles ``faces`` of positions ``xf``:
    (distance, face index, barycentric (n, 3), signed gap along the face normal, normal)."""
    q = xf[faces]
    _, near = cKDTree(q.mean(1)).query(points, k=min(k, len(faces)))
    near = near.reshape(len(points), -1)
    best = np.full(len(points), np.inf)
    face = np.zeros(len(points), int)
    bary = np.zeros((len(points), 3))
    for column in range(near.shape[1]):
        f = near[:, column]
        a, b, c = q[f, 0], q[f, 1], q[f, 2]
        e0, e1, p = b - a, c - a, points - a
        d00, d01, d11 = (e0 * e0).sum(1), (e0 * e1).sum(1), (e1 * e1).sum(1)
        d20, d21 = (p * e0).sum(1), (p * e1).sum(1)
        den = np.maximum(d00 * d11 - d01 * d01, 1e-30)
        v = np.clip((d11 * d20 - d01 * d21) / den, 0, 1)
        w = np.clip((d00 * d21 - d01 * d20) / den, 0, 1)
        scale = np.maximum(v + w, 1.0)
        v, w = v / scale, w / scale
        u = 1 - v - w
        point = u[:, None] * a + v[:, None] * b + w[:, None] * c
        dist = np.linalg.norm(points - point, axis=1)
        better = dist < best
        best[better], face[better] = dist[better], f[better]
        bary[better] = np.stack((u, v, w), 1)[better]
    tri = q[face]
    normal = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    normal /= np.linalg.norm(normal, axis=1)[:, None]
    point = (bary[..., None] * tri).sum(1)
    return best, face, bary, ((points - point) * normal).sum(1), normal


def follow_contact(
    x,
    moved,
    cells,
    labels,
    triangles,
    surface_ids,
    *,
    master=160,
    slave=161,
    surround=(60, 61),
    increments=10,
    rounds=3,
    tolerance_m=0.05e-3,
):
    """Carry the separate surround body across the sliding contact interface.

    The heart and the surround (labels 60/61) share no node; their contact surfaces (160 on
    the heart, 161 on the surround) touch in the source. Each slave node first moves with
    the remodel displacement of its closest master-face point (original state); then, for
    ``rounds``, any slave node whose signed gap to the moved heart surface fell below its
    original gap is pushed out along the face normal by the difference. The rest of the
    surround follows by pseudo-elastic motion, the heart stays. Without this, pushed
    epicardium penetrates the surround and the contact penalty at startup diverges.
    Returns (positions, report)."""
    displacement = moved - x
    faces = triangles[surface_ids == master]
    nodes = np.unique(triangles[surface_ids == slave])
    distance, face, bary, gap0, _ = _closest_on_faces(x, faces, x[nodes])
    target = (bary[..., None] * displacement[faces[face]]).sum(1)
    body = np.zeros(len(x), bool)
    body[np.unique(cells[np.isin(labels, surround)])] = True
    prescribed = ~body
    prescribed[nodes] = True
    y = moved.copy()
    history = []
    for _ in range(rounds + 1):
        full = np.zeros_like(x)
        full[nodes] = target - (y[nodes] - x[nodes])
        y, motion = _elastic(
            y, cells, labels, full, prescribed, 1.0, increments, x.mean(0), np.eye(3)
        )
        _, _, _, gap, normal = _closest_on_faces(y, faces, y[nodes])
        excess = np.maximum(gap0 - gap, 0)
        history.append(
            {
                "gap_loss_max_mm": float(excess.max() * 1e3),
                "surround_min_volume_ratio": motion["min_volume_ratio"],
            }
        )
        if excess.max() < tolerance_m:
            break
        target = (y[nodes] - x[nodes]) + excess[:, None] * normal
    return y, {
        "slave_nodes": len(nodes),
        "slave_max_displacement_mm": float(np.linalg.norm(y[nodes] - x[nodes], axis=1).max() * 1e3),
        "slave_projection_distance_mm_p99": float(np.percentile(distance, 99) * 1e3),
        "rounds": history,
    }


def _smooth_on_graph(values, cells, mask, passes):
    """Jacobi averaging of ``values`` over mesh-edge neighbors, among ``mask`` nodes only
    (the prescribed wall): removes per-bin steps that would shear a fully prescribed cell."""
    if passes <= 0 or not mask.any():
        return values
    from scipy import sparse

    edges = cells[:, [0, 0, 0, 1, 1, 2, 1, 2, 3, 2, 3, 3]].reshape(-1, 2, 6)
    i = np.concatenate((edges[:, 0].ravel(), edges[:, 1].ravel()))
    j = np.concatenate((edges[:, 1].ravel(), edges[:, 0].ravel()))
    keep = mask[i] & mask[j]
    n = len(values)
    adjacency = sparse.csr_matrix((np.ones(keep.sum()), (i[keep], j[keep])), shape=(n, n))
    adjacency.sum_duplicates()
    adjacency.data[:] = 1.0
    degree = np.asarray(adjacency.sum(1)).ravel()
    out = values.copy()
    for _ in range(passes):
        mean = adjacency @ out / np.maximum(degree, 1)[:, None]
        out = np.where((mask & (degree > 0))[:, None], 0.5 * out + 0.5 * mean, out)
    return out


def _elastic(x, cells, labels, target, prescribed, radius, increments, centre, frame):
    from cardioforger.core.septum import _elastic_increment, signed_volumes

    free = (cKDTree(x[prescribed]).query(x)[0] < radius) & ~prescribed
    y = x.copy()
    reference = signed_volumes(x, cells)
    worst = []
    for step in range(increments):
        y = y + _elastic_increment(
            y, cells, free, np.where(prescribed[:, None], target / increments, 0)
        )
        ratio = signed_volumes(y, cells) / reference
        worst.append(float(ratio.min()))
        if worst[-1] <= 0:
            bad = np.flatnonzero(ratio <= 0)
            local = (y[cells[bad]].mean(1) - centre) @ frame.T
            detail = [
                (
                    int(labels[b]),
                    int(prescribed[cells[b]].sum()),
                    [round(float(np.linalg.norm(target[n]) * 1e3), 2) for n in cells[b]],
                    [bool(free[n]) for n in cells[b]],
                    [
                        round(float(v * 1e3), 2)
                        for v in np.sort(
                            np.linalg.norm(
                                x[cells[b]][:, None] - x[cells[b]][None], axis=-1
                            ).ravel()
                        )[4::2]
                    ],
                    round(float(np.degrees(np.arctan2(c[1], c[0])) % 360)),
                    round(float(c[2] * 1e3), 1),
                    round(float(np.hypot(c[0], c[1]) * 1e3), 1),
                )
                for b, c in zip(bad[:10], local[:10], strict=True)
            ]
            raise RuntimeError(
                f"Root mesh motion inverted {len(bad)} cells at increment {step}: "
                f"(label, prescribed corners, theta, z, r) {detail}"
            )
    return y, {
        "free_nodes": int(free.sum()),
        "prescribed_nodes": int(prescribed.sum()),
        "min_volume_ratio": worst[-1],
        "min_volume_ratio_per_increment": worst,
    }


def fit_remodel(
    x,
    cells,
    labels,
    centre,
    frame,
    annulus_m,
    top_m,
    capz,
    design,
    z_values,
    rounds=3,
    envelope=None,
    anchor=None,
    log=print,
):
    """Design on ``x``, remodel, re-measure along the same rays and add the remaining wall
    deficit to the push and the remaining lumen deficit to the target radius, ``rounds``
    times. Where the lumen wall is myocardium (touch) the wall target is R itself.
    Returns (moved nodes, fields, report)."""
    theta, r, lab = ray_classes(x, cells, labels, centre, frame, design, z_values)
    fields = design_map(lab, theta, z_values, r, annulus_m, design, top_m, capz, envelope)
    history = []
    extra_push = np.zeros_like(fields["push"])
    extra_r = np.zeros_like(fields["R"])
    for round_ in range(rounds + 1):
        fields_now = dict(fields)
        fields_now["push"] = fields["push"] + extra_push
        fields_now["R"] = fields["R"] + extra_r
        moved, motion = remodel_nodes(
            x, cells, labels, centre, frame, fields_now, design, anchor=anchor
        )
        _, _, lab2 = ray_classes(moved, cells, labels, centre, frame, design, z_values)
        after = design_map(lab2, theta, z_values, r, annulus_m, design, top_m, capz, envelope)
        Z = np.broadcast_to(z_values[None], after["R"].shape)
        active = (after["fade"] > 0.5) & (top_m >= Z)
        gap = np.where(after["touch"], 0.0, design.gap_mm / 1e3)
        wall = np.where(active, np.maximum(after["R"] + gap - after["r_m"], 0), 0)
        lumen = np.where(active, np.maximum(after["R"] - after["r_w"], 0), 0)
        history.append(
            {
                "round": round_,
                "wall_deficit_max_mm": float(wall.max() * 1e3),
                "wall_bins_lt_gap_pct": float(
                    100 * (wall[active & ~after["touch"]] > 0.05e-3).mean()
                ),
                "touch_bins_short_pct": float(
                    100 * (wall[active & after["touch"]] > 0.25e-3).mean()
                )
                if (active & after["touch"]).any()
                else 0.0,
                "lumen_deficit_p90_mm": float(np.percentile(lumen[active], 90) * 1e3),
                "lumen_deficit_max_mm": float(lumen.max() * 1e3),
                "min_volume_ratio": motion["stage2"]["min_volume_ratio"],
            }
        )
        log(history[-1])
        if round_ == rounds or (wall.max() < 0.2e-3 and lumen.max() < 0.2e-3):
            break
        extra_push = extra_push + fields["envelope"](wall) * fields["fade"]
        extra_r = extra_r + fields["envelope"](lumen) * fields["fade"]
    fields_now["after"] = after
    fields_now["top_m"] = top_m
    return moved, fields_now, {"rounds": history, "motion": motion}
