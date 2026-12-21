"""Analytic end tubes for the vessel stubs of the tissue model.

The stubs of the pulmonary veins, venae cavae and arteries are cut by planes at a geodesic
length from the atrium or valve. The cut vessel blood follows the label map, so its end is as
irregular as the label (and the wall built from it, and the surface sampled from that). This
module replaces the last ``length_mm`` of the lumen before each cut by an analytic elliptical
tube whose section follows the labeled lumen at its two ends (center, semi-axes, orientation
interpolated linearly), and ends in the exact plane perpendicular to the tube axis: the wall
offset, the signed-distance field and the mesher then produce a regular tube with a planar
perpendicular end. ``cuts`` is updated in place (center on the new end plane, normal along the
tube axis, ``tube`` record). Nothing is changed where no tube can be fitted (reason recorded).
"""

from __future__ import annotations

import numpy as np

# vessels that get a tube by default (the PVs need their cut moved out of the antrum first)
TUBE_NAMES = (
    "superior_vena_cava",
    "inferior_vena_cava",
    "aorta",
    "pulmonary_artery",
    "pulmonary_vein",
)

LONG_STUB_NAMES = ("superior_vena_cava", "inferior_vena_cava", "aorta", "pulmonary_artery")

CHAMBER_OF = {
    "pulmonary_vein": 3,  # CH_LA
    "superior_vena_cava": 4,  # CH_RA
    "inferior_vena_cava": 4,
    "aorta": 5,  # CH_AO
    "pulmonary_artery": 6,  # CH_PA
}


def _basis(n):
    a = np.array([1.0, 0, 0]) if abs(n[0]) < 0.9 else np.array([0, 1.0, 0])
    e1 = np.cross(n, a)
    e1 /= np.linalg.norm(e1)
    return e1, np.cross(n, e1)


def _section(P, c, n, e1, e2, s0, h, centre2, radius):
    """Ellipse moments of the blood of the slab at distance ``s0`` behind the plane through ``c``
    (normal ``n``): the connected region (2-D, rasterized at 0.8 h, dilated by one pixel) that
    lies nearest to ``centre2`` (lateral coordinates of the previous section, ``radius`` its
    size), so that neighboring blood of another structure is not taken."""
    from scipy import ndimage as ndi

    rel = P - c
    s = -(rel @ n)
    sel = np.abs(s - s0) < 0.5 * h + 1e-6
    if sel.sum() < 12:
        return None
    q = np.stack([rel[sel] @ e1, rel[sel] @ e2], 1)
    pix = 0.8 * h
    lo = q.min(0) - 2 * pix
    ij = np.round((q - lo) / pix).astype(int)
    img = np.zeros(tuple(ij.max(0) + 3), bool)
    img[ij[:, 0], ij[:, 1]] = True
    lab, nl = ndi.label(ndi.binary_dilation(img, iterations=1))
    if nl == 0:
        return None
    pc = np.round((centre2 - lo) / pix).astype(int)
    comp = lab[ij[:, 0], ij[:, 1]]
    d = np.array(
        [
            np.linalg.norm(q[comp == k] - centre2, axis=1).min() if (comp == k).any() else np.inf
            for k in range(1, nl + 1)
        ]
    )
    k = int(np.argmin(d)) + 1
    if d[k - 1] > 1.2 * radius + 3.0:
        return None
    q = q[comp == k]
    if len(q) < 12:
        return None
    ctr = q.mean(0)
    cov = np.cov((q - ctr).T)
    w, v = np.linalg.eigh(cov)
    area = len(q) * h * h  # voxels of a slab of thickness h: area * h / h**3
    ab = 2.0 * np.sqrt(np.maximum(w, 1e-9))
    scale = np.sqrt(area / (np.pi * ab[0] * ab[1]))
    a, b = ab[1] * scale, ab[0] * scale
    phi = float(np.arctan2(v[1, 1], v[0, 1]))
    _ = pc
    return {"s": s0, "c2": ctr, "a": float(a), "b": float(b), "phi": phi, "area": float(area)}


NO_GEODESIC = ("pulmonary_vein",)


def _geodesic_line(blood, ch, c, n, h, r_cut, length_mm, tol_mm=1.2):
    """Center line of a long vessel stub from the centroids of 1 mm geodesic shells counted from
    the cut plane (robust against the irregular section of a lumen that a marching section fit
    follows). Returns (point of shell 1, unit direction pointing out of the vessel, deviation of
    the shell centroids from their straight fit) or ``None`` when the vessel is not straight."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import dijkstra
    from scipy.spatial import cKDTree

    reach = 1.6 * r_cut + 3.0
    lo = np.maximum(np.floor((c - reach - length_mm - 6) / h).astype(int), 0)
    hi = np.minimum(np.ceil((c + reach + length_mm + 6) / h).astype(int) + 1, blood.shape)
    sl = tuple(slice(a, b) for a, b in zip(lo, hi, strict=True))
    idx = np.argwhere(blood[sl] == ch)
    pos = (idx + lo) * h
    rel = pos - c
    pl = rel @ n
    lat = np.linalg.norm(rel - pl[:, None] * n, axis=1)
    keep = (pl <= 1.0) & (pl >= -(length_mm + 4.0)) & (lat <= reach)
    pos, pl = pos[keep], pl[keep]
    if len(pos) < 200:
        return None
    pairs = cKDTree(pos).query_pairs(1.75 * h, output_type="ndarray")
    w = np.linalg.norm(pos[pairs[:, 0]] - pos[pairs[:, 1]], axis=1)
    graph = coo_matrix((w, (pairs[:, 0], pairs[:, 1])), shape=(len(pos),) * 2).tocsr()
    src = np.flatnonzero(pl > -1.0)
    if len(src) == 0:
        return None
    g = dijkstra(graph, directed=False, indices=src, min_only=True)
    cents = []
    for k in range(1, int(length_mm) + 3):
        sel = np.isfinite(g) & (np.abs(g - k) <= 0.5)
        if sel.sum() < 8:
            break
        cents.append(pos[sel].mean(0))
    if len(cents) < length_mm:
        return None
    cents = np.array(cents)
    ctr = cents.mean(0)
    _u, _s, vt = np.linalg.svd(cents - ctr)
    ax = vt[0] if (cents[0] - cents[-1]) @ vt[0] > 0 else -vt[0]
    dev = np.linalg.norm((cents - ctr) - np.outer((cents - ctr) @ ax, ax), axis=1).max()
    if dev > tol_mm:
        return None
    p0 = ctr + ((cents[0] - ctr) @ ax) * ax
    return p0, ax, float(dev)


def _spec_line(spec):
    """A vein trunk given by its shell centroids (``walls.truncate_veins``): the line of its
    last shell (one millimetre inside the end plane), the outward direction, the deviation."""
    d = np.asarray(spec["direction"], float)
    d /= np.linalg.norm(d)
    p_end = np.asarray(spec["p_end_mm"], float)
    return p_end - 1.0 * d, d, float(spec["centroid_deviation_mm"])


def apply(
    blood,
    cuts,
    h,
    length_mm=14.0,
    names=None,
    min_len_mm=6.0,
    over_mm=0.0,
    area_scale=0.97,
    area_override_mm2=None,
):
    """Replace the end of every listed cut vessel by an analytic tube (see module doc)."""
    report = []
    names = names or tuple(CHAMBER_OF)
    for cut in cuts:
        name = cut.get("name")
        if name not in names or name not in CHAMBER_OF:
            continue
        ch = CHAMBER_OF[name]
        entry = {"name": name, "centre_mm": list(cut["centre_mm"])}
        report.append(entry)
        c = np.asarray(cut["centre_mm"], float)
        n = np.asarray(cut["normal"], float)
        n /= np.linalg.norm(n)
        r_cut = float(cut.get("lumen_radius_mm", 5.0))
        reach = 3.0 * r_cut + length_mm + 20.0
        lo = np.maximum(np.floor((c - reach) / h).astype(int), 0)
        hi = np.minimum(np.ceil((c + reach) / h).astype(int) + 1, blood.shape)
        sl = tuple(slice(a, b) for a, b in zip(lo, hi, strict=True))
        sub = blood[sl] == ch
        idx = np.argwhere(sub)
        if len(idx) < 50:
            entry["skipped"] = "no blood of the vessel near the cut"
            continue
        P = (idx + lo) * h
        secs = []
        p_cur, d = c - 1.0 * n, n.copy()
        gline = None
        spec = cut.get("tube_spec")
        if spec is not None and name == "pulmonary_vein":
            gline = _spec_line(spec)
        elif name not in NO_GEODESIC:
            gline = _geodesic_line(blood, ch, c, n, h, r_cut, length_mm)
        if gline is not None:
            p_line0, d_line, _dev_line = gline
            p_cur, d = p_line0.copy(), d_line.copy()
        entry["geodesic_line"] = gline is not None
        radius = r_cut
        mouth_reason = f"length {length_mm:.0f} mm"
        s_arc = 1.0
        spec_mode = spec is not None and name == "pulmonary_vein" and gline is not None
        if spec_mode:
            e1_, _e2 = _basis(d)
            for k_ in range(int(min(length_mm, spec["length_mm"]) + 1.0)):
                r_ = float(spec["radius_mm"])
                secs.append(
                    {
                        "s": 1.0 + k_,
                        "a": r_,
                        "b": r_,
                        "area": np.pi * r_**2,
                        "phi": 0.0,
                        "c2": np.zeros(2),
                        "p3": p_line0 - float(k_) * d,
                        "major": e1_,
                    }
                )
        for _k in range(0 if spec_mode else int(length_mm + 6.0)):
            e1, e2 = _basis(d)
            sec = _section(P, p_cur, d, e1, e2, 0.0, h, np.zeros(2), radius)
            if sec is None:
                mouth_reason = "no section"
                break
            if len(secs) >= 3:
                med = float(np.median([q["area"] for q in secs]))
                if sec["area"] > 1.35 * med or sec["area"] < 0.5 * med:
                    mouth_reason = "section jump (mouth)"
                    break
            sec["p3"] = p_cur + sec["c2"][0] * e1 + sec["c2"][1] * e2
            sec["major"] = np.cos(sec["phi"]) * e1 + np.sin(sec["phi"]) * e2
            sec["s"] = s_arc
            secs.append(sec)
            radius = np.sqrt(sec["a"] * sec["b"])
            if gline is not None:
                p_cur = p_line0 - (s_arc) * d  # fixed axis: the sections follow the shell line
            else:
                if (
                    len(secs) >= 2
                ):  # follow the vessel: the next section is perpendicular to its run
                    d_new = secs[-2]["p3"] - secs[-1]["p3"]
                    d_new /= np.linalg.norm(d_new)
                    d = 0.5 * d + 0.5 * d_new
                    d /= np.linalg.norm(d)
                p_cur = sec["p3"] - 1.0 * d
            s_arc += 1.0
        if not secs:
            entry["skipped"] = f"no section found ({mouth_reason})"
            continue
        # the tube covers the last length_mm (1 mm margin inside the mouth)
        s_far = min(length_mm, secs[-1]["s"] - 0.5)
        if s_far < min_len_mm:
            entry["skipped"] = f"vessel shorter than {min_len_mm} mm before its mouth/jump"
            continue
        near = secs[0]
        far = min(secs, key=lambda q: abs(q["s"] - s_far))
        used = [q for q in secs if q["s"] <= far["s"] + 1e-9][::-1]  # far -> near
        pts = np.array([q["p3"] for q in used])
        p_far, p_near = pts[0], pts[-1]
        chord = p_near - p_far
        chord /= np.linalg.norm(chord)
        dev = max(np.linalg.norm((m_ - p_far) - ((m_ - p_far) @ chord) * chord) for m_ in pts)
        straight = dev <= max(1.3, 0.12 * np.sqrt(near["a"] * near["b"]))
        if gline is not None:  # the shell centroids are straight: the tube lies on that line
            p_near = p_line0 - (near["s"] - 1.0) * d
            p_far = p_line0 - (far["s"] - 1.0) * d
            straight = True
        line = np.array([p_far, p_near]) if straight else _fit_line(pts, [q["s"] for q in used])
        # direction of the run at the cut end (last 4 mm): the end plane is perpendicular to it
        arc = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(line, axis=0), axis=1))]
        k0 = int(np.searchsorted(arc, arc[-1] - 4.0))
        k0 = min(k0, len(line) - 2)
        d_end = line[-1] - line[k0]
        d_end /= np.linalg.norm(d_end)
        straight_end = False
        if not straight:
            # a bent vessel: a straight tube along its end direction over the whole length
            # (its far end must still lie in the old lumen, else the bent line is kept)
            far_pt = line[-1] - arc[-1] * d_end
            e1, e2 = _basis(d_end)
            r_probe = 0.6 * np.sqrt(near["a"] * near["b"])
            ring = [
                far_pt + r_probe * (np.cos(t) * e1 + np.sin(t) * e2)
                for t in np.linspace(0, 2 * np.pi, 8, endpoint=False)
            ] + [far_pt]
            at = np.clip(np.rint(np.array(ring) / h).astype(int), 0, np.array(blood.shape) - 1)
            if (blood[tuple(at.T)] == ch).mean() >= 0.7:
                line = np.array([far_pt, line[-1]])
                arc = np.r_[0.0, arc[-1]]
                straight_end = True
        d_far = line[min(len(line) - 1, 1 + int(np.searchsorted(arc, 4.0)))] - line[0]
        d_far /= np.linalg.norm(d_far)
        turn = float(np.degrees(np.arccos(np.clip(d_far @ d_end, -1, 1))))
        if turn > 70.0:
            entry["skipped"] = f"vessel centre line turns {turn:.0f} degrees within the tube"
            continue
        end_c = line[-1] + 1.0 * d_end
        line_ext = np.vstack([line, end_c, end_c + 9.0 * d_end])
        # dense center line (0.25 mm) with tangent, arc coordinate
        seg = np.diff(line_ext, axis=0)
        seg_len = np.linalg.norm(seg, axis=1)
        arc_e = np.r_[0.0, np.cumsum(seg_len)]
        dense_u = np.arange(0.0, arc_e[-1], 0.25)
        dense_p = np.stack([np.interp(dense_u, arc_e, line_ext[:, k]) for k in range(3)], 1)
        tang = np.gradient(dense_p, axis=0)
        tang /= np.linalg.norm(tang, axis=1, keepdims=True)
        u_end = float(arc_e[-2])  # arc coordinate of the end plane
        u_near = float(arc_e[-3])

        def major_of(sec, t0):
            m = sec["major"] - (sec["major"] @ t0) * t0
            return m / np.linalg.norm(m)

        m_far = major_of(far, tang[0])
        m_near = major_of(near, tang[min(len(tang) - 1, int(u_near / 0.25))])
        if m_far @ m_near < 0:
            m_near = -m_near
        # a cylinder: the section is the median of the tracked ones (a lumen that tapers along
        # the stub would otherwise leave an outlet that differs from its upstream section)
        a_far = a_near = float(np.median([q["a"] for q in used]))
        b_far = b_near = float(np.median([q["b"] for q in used]))
        # the reference area is that of the sections 5-15 mm from the end (what a survey of the
        # outlet compares with), not only of the tube
        ref = [q["a"] * q["b"] for q in secs if 5.0 <= q["s"] <= 15.0]
        ref = ref if len(ref) >= 5 else [q["a"] * q["b"] for q in used]
        rescale = np.sqrt(np.median(ref) / (a_far * b_far))
        rescale *= np.sqrt(area_scale)  # the outlet comes out a few per cent wider than the tube
        a_far = a_near = a_far * rescale  # the median section area, not the product of medians
        b_far = b_near = b_far * rescale
        override = (area_override_mm2 or {}).get(name)
        if override:  # calibre of the tube-like part of the label elsewhere (flagged in the entry)
            k_ov = np.sqrt(override / (np.pi * a_far * b_far))
            a_far = a_near = a_far * k_ov
            b_far = b_near = b_far * k_ov
            entry["calibre_from_label_elsewhere_mm2"] = float(override)
            cut["lumen_radius_mm"] = float(np.sqrt(override / np.pi))
        m_far = m_near = (m_far + m_near) / np.linalg.norm(m_far + m_near)
        reach_lat = 1.5 * max(a_far, a_near) + 2.5
        box_lo = np.maximum(np.floor((dense_p.min(0) - reach_lat - 4.0) / h).astype(int), 0)
        box_hi = np.minimum(
            np.ceil((dense_p.max(0) + reach_lat + 4.0) / h).astype(int) + 1, blood.shape
        )
        ii = np.stack(
            np.meshgrid(
                *[np.arange(a, b) for a, b in zip(box_lo, box_hi, strict=True)], indexing="ij"
            ),
            -1,
        ).reshape(-1, 3)
        Q = ii * h
        from scipy.spatial import cKDTree

        dist, kk = cKDTree(dense_p).query(Q, distance_upper_bound=reach_lat + 3.0)
        near_ok = np.isfinite(dist)
        ii, Q, kk = ii[near_ok], Q[near_ok], kk[near_ok]
        tq_far = (Q - dense_p[0]) @ d_far
        tq_end = (Q - end_c) @ d_end
        tk = tang[kk]
        latq = Q - dense_p[kk]
        latq -= np.einsum("ij,ij->i", latq, tk)[:, None] * tk
        w = np.clip(dense_u[kk] / max(u_near, 1e-6), 0.0, 1.0)
        a_t = (1 - w) * a_far + w * a_near
        b_t = (1 - w) * b_far + w * b_near
        mj = (1 - w)[:, None] * m_far + w[:, None] * m_near
        mj -= np.einsum("ij,ij->i", mj, tk)[:, None] * tk
        mj /= np.linalg.norm(mj, axis=1, keepdims=True)
        mn = np.cross(tk, mj)
        x1 = np.einsum("ij,ij->i", latq, mj)
        x2 = np.einsum("ij,ij->i", latq, mn)
        inside = ((x1 / a_t) ** 2 + (x2 / b_t) ** 2 <= 1.0) & (tq_far >= 0.0) & (tq_end <= over_mm)
        zone = (tq_far >= -0.4) & (tq_end <= 8.0)  # beyond the end plane the old blood goes too
        old = blood[tuple(ii[zone].T)] == ch
        blood[tuple(ii[zone][old].T)] = 0
        keep = inside  # (already limited to the zone)
        free = blood[tuple(ii[keep].T)] == 0
        blood[tuple(ii[keep][free].T)] = ch
        entry.update(
            length_mm=float(u_end),
            curved=not (straight or straight_end),
            bent_straight_end=straight_end,
            turn_deg=turn,
            old_normal=n.tolist(),
            axis_vs_old_normal_deg=float(np.degrees(np.arccos(np.clip(d_end @ n, -1, 1)))),
            semi_axes_far_near=[a_far, b_far, a_near, b_near],
            major=m_near.tolist(),
            tube_area_mm2=float(np.pi * a_near * b_near),
            label_area_ref_5_15_mm2=float(np.pi * np.median(ref)),
            label_area_near_far_mm2=[
                float(np.pi * near["a"] * near["b"]),
                float(np.pi * far["a"] * far["b"]),
            ],
            mouth=mouth_reason,
            sections=len(secs),
        )
        cut["centre_mm"] = end_c.tolist()
        cut["normal"] = d_end.tolist()
        cut["tube"] = entry
    return report


def _fit_line(pts, s_vals, step_mm=1.0):
    """Center line through the section centers: a quadratic in the arc position ``s`` per
    coordinate (the section centers of a wide irregular lumen wander by a millimetre or more)."""
    s_vals = np.asarray(s_vals, float)
    deg = 2 if len(pts) >= 6 else 1
    s_new = np.arange(s_vals.min(), s_vals.max() + 1e-9, step_mm)[::-1]
    if s_vals[0] < s_vals[-1]:
        s_new = s_new[::-1]
    cols = [np.polyval(np.polyfit(s_vals, pts[:, k], deg), s_new) for k in range(3)]
    return np.stack(cols, 1)
