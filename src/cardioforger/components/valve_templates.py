"""Published-ratio leaflet templates for the shell valve bench (experimental).

Aortic: closed configuration after Labrosse et al. 2006 (J Biomech 39:2665), as
transcribed in Lobo 2009 (MASc thesis, Univ. Ottawa): each cusp is a flat
load-bearing belly inclined at alpha from its U-shaped attachment line, then a
vertical coaptation band of height Xs, then a straight free edge from each
commissure to the valve center. Commissure height, free-edge length and leaflet
height follow Swanson & Clark 1974 ratios of the annulus radius (Circ Res 35:871),
and Rb/Rc = 1.12 (human casts). Equations (6) of Labrosse are solved for Xs and
alpha. Coordinates: valve axis +z (forward flow), annulus center at the origin.

The construction is a reference shape for the screening model, not a measured
patient valve; every input ratio is recorded with the mesh.
"""

import math

import numpy as np
from scipy.optimize import brentq

from cardioforger.components.leaflet_shell import ShellMesh

SWANSON_CLARK = {"commissure_height": 1.42, "free_edge": 2.48, "leaflet_height": 1.4}
BASE_TO_COMMISSURE = 1.12


def labrosse_closed(rb, rc, h, free_edge, leaflet_height):
    """Solve Labrosse eq. (6) for coaptation height Xs and belly angle alpha."""

    def residual(alpha):
        xs = leaflet_height - rb / math.cos(alpha)
        return 4 * (rc**2 + (h - xs - rb * math.tan(alpha)) ** 2) - free_edge**2

    alpha = brentq(residual, math.radians(-50), math.radians(60))
    xs = leaflet_height - rb / math.cos(alpha)
    if xs <= 0:
        raise ValueError("Inputs give no coaptation band")
    return xs, alpha


def compact(vertices, triangles, leaflet_ids, fixed):
    """Remove vertices no triangle uses and renumber."""
    used = np.zeros(len(vertices), bool)
    used[triangles.ravel()] = True
    index = -np.ones(len(vertices), np.int64)
    index[used] = np.arange(used.sum())
    return vertices[used], index[triangles], leaflet_ids, fixed[used]


def aortic_template(
    annulus_radius_m,
    *,
    free_edge_extra_m=0.0,
    radial=10,
    across=16,
    attachment_exponent=2.0,
    ratios=None,
    thickness_m=0.65e-3,
    post_fraction=0.15,
    nodule_scale=2.0,
    band_scale=1.25,
    nodule_width=0.2,
    free_edge_bow_m=0.0,
    pocket_depth_m=0.0,
    free_edge_centre_exponent=1.0,
    free_edge_centre_lift_m=0.0,
    centre_reach_m=0.0,
    centre_reach_width=0.35,
    split_posts=False,
    axial_height_scale=1.0,
):
    """Three cusps (separate vertex sets) of the closed aortic valve.

    Each cusp is a grid over s in [-1, 1] (commissure to commissure) and t in
    [0, 1] (attachment line to free edge). The belly runs from the attachment
    line to the bottom of the coaptation band (rows 0..radial), the band from
    there to the free edge (``band_rows`` more rows). Attachment-line vertices
    are fixed. Triangle normals point downstream (+z), so positive pressure
    (ventricle minus aorta) opens the valve.

    ``pocket_depth_m`` > 0 replaces the flat Labrosse belly by a curved pocket that
    opens toward the aorta: each column leaves the sinus wall downward and inward,
    reaches a floor ``pocket_depth_m`` below the straight belly, and rises to meet the
    coaptation band vertically (cubic Bezier). The depth tapers to zero at the
    commissures. Ends, free edge and band are those of the flat construction.

    ``free_edge_centre_exponent`` p > 1 replaces the straight commissure-to-center
    free edge (height and bow linear in |s|, a V tip at the center) by height and bow
    following u = |s|**p, so each cusp's edge reaches the center horizontally;
    ``free_edge_centre_lift_m`` raises the central coaptation point. Both keep the
    plan-view (radial) edge line and the commissures.

    ``centre_reach_m`` > 0 makes each cusp's stress-free shape reach past the valve
    center: the band and belly near the cusp middle (Gaussian in s of width
    ``centre_reach_width``, fading linearly down the belly) move this far in plan view
    toward and across the axis. The start positions (``mesh.start_vertices``) stay the
    non-overlapping construction, so closing cusps press into the center and contact
    holds them there instead of leaving a triple-point gap.

    ``axial_height_scale`` in (0, 1] compresses every axial coordinate of the
    construction, including the coaptation band and fixed support outline, before
    remeshing and any native annular-height refit. It changes the physical reference
    and initial shape together; XY and tissue thickness are unchanged. A zero
    pocket depth gives straight ruled belly columns before the native refit.

    ``split_posts`` keeps the sector offset of the band all the way into the commissure:
    each cusp gets its own post one tissue thickness from its neighbor's, instead of
    the offset dropping to zero over the last grid column (a kink at the post).
    """
    if not math.isfinite(axial_height_scale) or not 0 < axial_height_scale <= 1:
        raise ValueError("Aortic axial height scale must be finite and in (0, 1]")
    ratios = dict(SWANSON_CLARK, **(ratios or {}))
    rb = annulus_radius_m
    rc = rb / BASE_TO_COMMISSURE
    h = ratios["commissure_height"] * rb
    lf = ratios["free_edge"] * rb + free_edge_extra_m
    lh = ratios["leaflet_height"] * rb
    xs, alpha = labrosse_closed(rb, rc, h, lf, lh)
    centre_belly_z = rb * math.tan(alpha)  # bottom of the band at the center
    band_rows = max(2, round(radial * xs / lh))
    vertices, triangles, leaflet_ids, fixed, scales = [], [], [], [], []
    references = []
    for cusp in range(3):
        phi_c = math.radians(90 + 120 * cusp)  # cusp center direction
        rows = radial + band_rows
        grid = np.zeros((rows + 1, across + 1, 3))
        for j in range(across + 1):
            s = -1 + 2 * j / across
            # Attachment: U-shaped on the root from the base (s=0) up to a short vertical
            # commissure post of height post_fraction*H shared by neighboring cusps, so
            # the cusp corner is not a collapsed grid column (needle triangles limit the
            # explicit step) and neighbors meet at the post without a gap.
            z_a = h * (1 - post_fraction) * abs(s) ** attachment_exponent
            r_a = rb + (rc - rb) * z_a / (h * (1 - post_fraction))
            phi = phi_c + s * math.radians(60)
            attach = np.array([r_a * math.cos(phi), r_a * math.sin(phi), z_a])
            # Free edge: straight from the commissure (|s|=1) to the center (s=0).
            phi_edge = phi_c + math.copysign(math.radians(60), s if s else 1)
            commissure = np.array([rc * math.cos(phi_edge), rc * math.sin(phi_edge), h])
            centre_top = np.array([0.0, 0.0, centre_belly_z + xs + free_edge_centre_lift_m])
            free = centre_top + abs(s) * (commissure - centre_top)
            free[2] = centre_top[2] + abs(s) ** free_edge_centre_exponent * (h - centre_top[2])
            # Slack: the free edge bows toward the aorta between center and commissure,
            # adding length without moving either end (real closed free edges are not taut).
            u = abs(s) ** free_edge_centre_exponent
            free = free + np.array([0.0, 0.0, free_edge_bow_m * math.sin(math.pi * u)])
            band_bottom = free - np.array([0.0, 0.0, xs])
            band_bottom[2] = max(band_bottom[2], z_a)
            # Neighboring bands share a radial plane: shift each cusp's band and free
            # edge into its own sector so closed cusps start just touching, not overlapping.
            if s == 0:
                shift = (
                    0.6
                    * thickness_m
                    / math.sin(math.radians(60))
                    * np.array([math.cos(phi_c), math.sin(phi_c), 0.0])
                )
            else:
                sign = 1.0 if s < 0 else -1.0
                shift = (
                    0.6
                    * thickness_m
                    * sign
                    * np.array([-math.sin(phi_edge), math.cos(phi_edge), 0.0])
                )
            if abs(s) == 1 and not split_posts:
                shift *= 0  # the commissure post itself stays on the root
            shift *= 0.5 / 0.6  # start with mid-surfaces 1.0 thickness apart: touching
            # ... at the local band/nodule thickness.
            shift *= band_scale + (nodule_scale - band_scale) * math.exp(-((s / nodule_width) ** 2))
            free = free + shift
            band_bottom = band_bottom + shift
            if abs(s) == 1 and split_posts:
                attach = attach + shift  # each cusp keeps its own post, one thickness apart
            depth = pocket_depth_m * (1 - abs(s) ** 2)
            inward = band_bottom - attach
            inward[2] = 0.0
            c1 = attach + 0.35 * inward - np.array([0.0, 0.0, depth])
            c2 = band_bottom - np.array([0.0, 0.0, depth])
            for i in range(radial + 1):
                t = i / radial
                if pocket_depth_m > 0:
                    grid[i, j] = (
                        (1 - t) ** 3 * attach
                        + 3 * (1 - t) ** 2 * t * c1
                        + 3 * (1 - t) * t**2 * c2
                        + t**3 * band_bottom
                    )
                else:
                    grid[i, j] = attach + t * (band_bottom - attach)
            for i in range(1, band_rows + 1):
                t = i / band_rows
                grid[radial + i, j] = band_bottom + t * (free - band_bottom)
        # Explicit reference-shape fork: compress both the initial and stress-free
        # construction, including its support outline, before any remeshing/refit.
        # XY, closure reach, thickness and the nominal hinge diameter stay unchanged.
        if axial_height_scale != 1.0:
            grid[:, :, 2] *= axial_height_scale
        offset = len(vertices)
        reach = np.zeros_like(grid)
        across_axis = -np.array([math.cos(phi_c), math.sin(phi_c), 0.0])
        for i in range(1, rows + 1):
            row = min(i / radial, 1.0)
            for j in range(1, across):
                s_j = -1 + 2 * j / across
                reach[i, j] = (
                    centre_reach_m * row * math.exp(-((s_j / centre_reach_width) ** 2))
                ) * across_axis
        references.extend((grid + reach).reshape(-1, 3))
        flat = grid.reshape(-1, 3)
        # Thickness (Sahasakul 1988): closing-edge band about 1.25x the belly, nodule of
        # Arantius at the free-edge center about 2x, tapering across the band.
        for i in range(rows + 1):
            band = min(max((i - radial) / band_rows, 0.0), 1.0)
            for j in range(across + 1):
                s_j = -1 + 2 * j / across
                nodule = math.exp(-((s_j / nodule_width) ** 2)) * band
                scales.append(1 + (band_scale - 1) * band + (nodule_scale - band_scale) * nodule)
        vertices.extend(flat)
        fixed.extend(
            [i == 0 or j in (0, across) for i in range(rows + 1) for j in range(across + 1)]
        )
        for i in range(rows):
            for j in range(across):
                a = offset + i * (across + 1) + j
                b, c, d = a + 1, a + across + 1, a + across + 2
                triangles += [(a, b, d), (a, d, c)]
                leaflet_ids += [cusp, cusp]
    vertices, triangles = np.array(vertices), np.array(triangles)
    # Orient every triangle so its normal has a +z (downstream) component on average
    # per cusp; flip all of a cusp if needed (consistent winding within a cusp).
    leaflet_ids = np.array(leaflet_ids)
    for cusp in range(3):
        sel = leaflet_ids == cusp
        tri = triangles[sel]
        n = np.cross(
            vertices[tri[:, 1]] - vertices[tri[:, 0]], vertices[tri[:, 2]] - vertices[tri[:, 0]]
        )
        if n[:, 2].sum() < 0:
            triangles[sel] = tri[:, [0, 2, 1]]
    # Drop degenerate triangles at the collapsed commissure columns.
    a, b, c = (vertices[triangles[:, k]] for k in range(3))
    area = 0.5 * np.linalg.norm(np.cross(b - a, c - a), axis=1)
    keep = area > 1e-12
    used = np.zeros(len(vertices), bool)
    used[triangles[keep].ravel()] = True
    mesh = ShellMesh(*compact(vertices, triangles[keep], leaflet_ids[keep], np.array(fixed)))
    mesh.thickness_scale = np.array(scales)[used]
    if centre_reach_m:
        mesh.start_vertices = mesh.vertices
        mesh.vertices = np.array(references)[used]
    info = {
        "rb_m": rb,
        "rc_m": rc,
        "commissure_height_m": h,
        "free_edge_m": lf,
        "leaflet_height_m": lh,
        "coaptation_height_m": xs,
        "belly_angle_deg": math.degrees(alpha),
        "ratios": ratios,
        "free_edge_extra_m": free_edge_extra_m,
        "free_edge_centre_exponent": free_edge_centre_exponent,
        "free_edge_centre_lift_m": free_edge_centre_lift_m,
        "centre_reach_m": centre_reach_m,
        "centre_reach_width": centre_reach_width,
        "split_posts": split_posts,
        "source": "Labrosse 2006 eq. (6) closed construction; Swanson & Clark 1974 ratios",
    }
    if axial_height_scale != 1.0:
        info["axial_height_scale"] = axial_height_scale
        info["unscaled_labrosse_construction"] = {
            key: info[key]
            for key in ("commissure_height_m", "coaptation_height_m", "belly_angle_deg")
        }
        info["commissure_height_m"] *= axial_height_scale
        info["coaptation_height_m"] *= axial_height_scale
        info["belly_angle_deg"] = math.degrees(math.atan(axial_height_scale * math.tan(alpha)))
        info["reference_shape_fork"] = (
            "Axially compressed template before remeshing/native refit; "
            "leaflet_height_m remains the nominal unscaled Labrosse input"
        )
    return mesh, info


def mitral_template(
    annulus_area_m2,
    *,
    saddle_ratio=0.12,
    scale=0.85,
    coaptation_m=5.0e-3,
    papillary_depth_m=17.0e-3,
    thickness_m=0.6e-3,
    anterior_span_deg=120.0,
    rows=12,
    band_rows=4,
    anterior_across=18,
    posterior_across=28,
    post_inset_m=2.0e-3,
    chord_slack=0.0,
    billow=0.25,
    scallop_m=0.0,
    scallops=3,
    commissure_taper=0.0,
    regularized_chart=False,
    coaptation_depth_m=0.0,
    papillary_x_ratio=0.55,
    papillary_y_ratio=-0.1,
    strut_chords_per_side=0,
    strut_row_fraction=0.7,
    strut_u=(0.3, 0.7),
    posterior_strut_chords_per_side=0,
    stress_free="closed",
    funnel_angle_deg=28.0,
    funnel_heights_m=None,
    annulus_polar=None,
    annulus_centre_m=(0.0, 0.0),
):
    """Closed (systolic) mitral valve: anterior and posterior leaflets with chordae.

    Annulus: ellipse with intercommissural:anteroposterior = 4:3 (manufacturers'
    convention), saddle height ``saddle_ratio`` x the intercommissural width (Salgo
    2002: 10-15%), high points (toward the atrium) anterior and posterior. Leaflet
    lengths: Sakai 1999 anterior 23.4 mm and posterior 13.8 mm, times ``scale`` for
    this smaller annulus. The closed leaflets bellow toward the atrium to a smile-
    shaped coaptation line, then hang a band of height ``coaptation_m`` into the
    ventricle; free-edge nodes are tethered to two papillary tips (tension only).
    Axis +z points into the ventricle (forward flow); positive pressure (atrium minus
    ventricle) opens the valve. Not measured anatomy.

    ``commissure_taper`` > 0 blends the hanging band, scallop wave and billow smoothly
    to zero over that fraction of each leaflet's span at both commissures (smoothstep),
    instead of dropping them in the last grid column, which leaves folded slivers there.

    ``regularized_chart`` is a separate, unmeasured closure prior: diametric
    commissures and straight coaptation margins replace the bowed inset boundary,
    sinusoidal scallops and vertical band. The surface is a smooth height graph
    over a convex half-annulus chart. This removes reference-chart folds but
    changes leaflet area and does not itself establish a pressure-tight seal.

    chordal options (defaults reproduce the original template):
    ``coaptation_depth_m`` lowers the coaptation line (and the hanging band) that far
    into the ventricle below its original height, so the closed valve coapts below the
    annulus plane; ``papillary_x_ratio`` places the two papillary tips at that fraction
    of the intercommissural half-width; ``strut_chords_per_side`` > 0 adds strut
    (secondary) chords from the anterior leaflet body (grid row ``strut_row_fraction``
    of the belly, columns around ``strut_u``) to the nearer tip. Every chord's rest
    length is its closed-template distance, so all chords are just taut in the
    reference. ``mesh.chord_strut`` labels the strut chords.

    ``stress_free="funnel"`` keeps this closed construction for the chord rest
    lengths (taut at closure) but makes the stress-free mesh a relaxed funnel: every
    column hangs straight from its annulus point into the ventricle at
    ``funnel_angle_deg`` (one value, or anterior / posterior) from the annulus normal,
    tilted in plan view toward the column's closed free-edge point, and blended into
    the closed commissure columns by ``commissure_taper``. Each column keeps its closed
    hinge-to-node distances (anterior ~23 mm, posterior ~14 mm at scale 1) unless
    ``funnel_heights_m`` gives the anterior / posterior heights. Bodies are flat, so
    bending does not curl an open leaflet; the shell starts from the funnel.

    ``annulus_polar`` (ring refit, default stack): a callable ``theta -> (radius, height)``
    of a measured hinge curve in this frame replaces the ellipse and saddle (the polar
    angle parametrizes the columns), so the template is built on the ring itself and a
    later hinge mapping is the identity. ``annulus_centre_m`` (x, y) is the center of the
    ellipse fitted to that curve; the coaptation line and the papillary tips are placed
    about it (the half-widths stay those of ``annulus_area_m2``). Defaults: the original.
    """
    if stress_free not in ("closed", "funnel"):
        raise ValueError("stress_free must be closed or funnel")
    funnel_vertices = []
    a = math.sqrt(annulus_area_m2 / math.pi * 4 / 3)  # intercommissural half-width
    b = 0.75 * a
    saddle = saddle_ratio * 2 * a
    anterior_len, posterior_len = 23.4e-3 * scale, 13.8e-3 * scale

    centre = np.array([annulus_centre_m[0], annulus_centre_m[1], 0.0])
    if annulus_polar is None:

        def annulus(theta):
            return np.array(
                [a * math.cos(theta), b * math.sin(theta), 0.5 * saddle * math.cos(2 * theta)]
            )

    else:
        sample = np.linspace(-np.pi, np.pi, 720, endpoint=False)
        saddle = float(np.ptp(np.asarray(annulus_polar(sample)[1], float)))

        def annulus(theta):
            radius, height = annulus_polar(np.array([theta]))
            return np.array([radius[0] * math.cos(theta), radius[0] * math.sin(theta), height[0]])

    half = math.radians(anterior_span_deg) / 2
    c1, c2 = math.pi / 2 - half, math.pi / 2 + half  # commissures (anterior at +y)
    # Coaptation line: from inset commissure to inset commissure, bowing posteriorly.
    inset = np.array([1 - post_inset_m / a, 1 - post_inset_m / a, 1])
    p1 = centre + (annulus(c1) - centre) * inset
    p2 = centre + (annulus(c2) - centre) * inset
    depth_y = centre[1] - 0.35 * b

    def coapt(u):  # u in [0, 1] from commissure c1 to c2
        x = p1[0] + (p2[0] - p1[0]) * u
        y = p1[1] + (p2[1] - p1[1]) * u + (depth_y - p1[1]) * math.sin(math.pi * u)
        return np.array([x, y, 0.15 * saddle + coaptation_depth_m])

    tips = [
        centre + np.array([papillary_x_ratio * a, papillary_y_ratio * b, papillary_depth_m]),
        centre + np.array([-papillary_x_ratio * a, papillary_y_ratio * b, papillary_depth_m]),
    ]
    struts = []
    vertices, triangles, leaflet_ids, fixed, scales, chords, anchors = [], [], [], [], [], [], []
    leaflets = (
        ("anterior", c1, c2, anterior_across, anterior_len, -1.0),
        ("posterior", c2, c1 + 2 * math.pi, posterior_across, posterior_len, 1.0),
    )
    for leaflet, (_name, t0, t1, across, length, side) in enumerate(leaflets):
        grid = np.zeros((rows + band_rows + 1, across + 1, 3))
        for j in range(across + 1):
            u = j / across
            theta = t0 + (t1 - t0) * u
            attach = annulus(theta)
            # Posterior runs c2 -> c1 around the back: its coaptation parameter reverses.
            line = coapt(u if leaflet == 0 else 1 - u)
            end = j in (0, across)
            if commissure_taper > 0:
                q = min(min(u, 1 - u) / commissure_taper, 1.0)
                taper = q * q * (3 - 2 * q)
            else:
                taper = 0.0 if end else 1.0
            # Offset each leaflet's band half a band thickness (1.5x belly) off the shared
            # line, along the line's in-plane normal toward its own side (anterior +y,
            # posterior -y), so the bands start just touching, not overlapping.
            uu = u if leaflet == 0 else 1 - u
            tangent = coapt(min(uu + 1e-3, 1)) - coapt(max(uu - 1e-3, 0))
            normal = np.array([-tangent[1], tangent[0], 0.0])
            normal /= np.linalg.norm(normal)
            if normal[1] * -side < 0:
                normal = -normal
            shift = normal * 0.5 * 1.5 * 1.02 * thickness_m * (0 if end else 1)
            # Free-edge slack: the shared band undulates along the coaptation line (the
            # same for both leaflets, so they still meet), lengthening the free edges
            # the way scallops do; closed free edges are much longer than the line.
            wave = scallop_m * math.sin(scallops * math.pi * uu) * taper
            top = line + shift + np.array([0.0, 0.0, wave])
            bottom = top + np.array([0.0, 0.0, coaptation_m]) * taper
            # Belly bellows toward the atrium (-z) between annulus and coaptation line.
            for i in range(rows + 1):
                t = i / rows
                p = attach + t * (top - attach)
                p[2] -= (
                    billow * length * math.sin(math.pi * t) * taper * math.sin(math.pi * u) ** 0.5
                )
                grid[i, j] = p
            for i in range(1, band_rows + 1):
                grid[rows + i, j] = top + i / band_rows * (bottom - top)
            if regularized_chart:
                if anterior_span_deg != 180.0 or post_inset_m != 0.0 or scallop_m != 0.0:
                    raise ValueError(
                        "Regularized chart requires diametric commissures, no inset/scallops"
                    )
                # A convex half-ellipse is foliated by nonintersecting segments
                # to its diameter. Unlike the bowed/inset coaptation chart, this
                # planar map has positive interior Jacobian. Smooth height is a
                # graph over that chart, so cannot introduce a chart inversion.
                fade = math.sin(math.pi * u) ** 2
                margin = np.array(
                    [
                        a * (1 - 2 * u) if leaflet == 0 else a * (2 * u - 1),
                        -side * 0.5 * 1.5 * 1.02 * thickness_m * fade,
                        0.5 * saddle * (1 - fade) + (0.15 * saddle + coaptation_m) * fade,
                    ]
                )
                for i in range(rows + band_rows + 1):
                    t = i / (rows + band_rows)
                    grid[i, j] = (1 - t) * attach + t * margin
                    grid[i, j, 2] -= billow * length * math.sin(math.pi * t) * fade
        offset = len(vertices)
        vertices.extend(grid.reshape(-1, 3))
        if stress_free == "funnel":
            relaxed = grid.copy()
            angle = funnel_angle_deg
            if not isinstance(angle, (int, float)):
                angle = angle[leaflet]
            alpha = math.radians(angle)
            # Each column tilts toward its own closed free-edge point (in plan view),
            # so the free edge keeps roughly its closed span (a radial cone would
            # shorten it and the valve could not close).
            for j in range(1, across):
                u = j / across
                if commissure_taper > 0:
                    q = min(min(u, 1 - u) / commissure_taper, 1.0)
                    blend = q * q * (3 - 2 * q)
                else:
                    blend = 1.0
                attach = grid[0, j].copy()
                inward = grid[-1, j] - attach
                inward[2] = 0.0
                inward /= max(np.linalg.norm(inward), 1e-12)
                direction = math.cos(alpha) * np.array([0.0, 0.0, 1.0]) + math.sin(alpha) * inward
                # Straight distance from the hinge (resolution independent, so the finer
                # sampling used by --regularize-edge-m holds the coarse chord vertices).
                arc = np.maximum.accumulate(np.linalg.norm(grid[:, j] - attach, axis=1))
                if funnel_heights_m is not None:
                    arc *= funnel_heights_m[leaflet] / math.cos(alpha) / max(arc[-1], 1e-12)
                for i in range(1, rows + band_rows + 1):
                    hanging = attach + arc[i] * direction
                    relaxed[i, j] = (1 - blend) * grid[i, j] + blend * hanging
            funnel_vertices.extend(relaxed.reshape(-1, 3))
        for i in range(rows + band_rows + 1):
            band = min(max((i - rows) / band_rows, 0.0), 1.0)
            for j in range(across + 1):
                fixed.append(i == 0 or j in (0, across))
                scales.append(1 + 0.5 * band)  # rough zone thicker than the clear zone
        for i in range(rows + band_rows):
            for j in range(across):
                v00 = offset + i * (across + 1) + j
                v01, v10, v11 = v00 + 1, v00 + across + 1, v00 + across + 2
                triangles += [(v00, v01, v11), (v00, v11, v10)]
                leaflet_ids += [leaflet, leaflet]
        # Chordae: every interior free-edge node to the nearer papillary tip.
        for j in range(1, across):
            node = offset + (rows + band_rows) * (across + 1) + j
            tip = min(tips, key=lambda q: np.linalg.norm(q - vertices[node]))
            chords.append((node, 0))
            anchors.append(tip)
            struts.append(False)
        per_side = strut_chords_per_side if leaflet == 0 else posterior_strut_chords_per_side
        if per_side > 0:
            row = round(strut_row_fraction * rows)
            for centre in strut_u:
                for k in range(per_side):
                    du = (k - (per_side - 1) / 2) * 0.05
                    j = round((centre + du) * across)
                    node = offset + row * (across + 1) + j
                    tip = min(tips, key=lambda q: np.linalg.norm(q - vertices[node]))
                    chords.append((node, 0))
                    anchors.append(tip)
                    struts.append(True)
    vertices, triangles = np.array(vertices), np.array(triangles)
    leaflet_ids = np.array(leaflet_ids)
    for leaflet in range(2):
        sel = leaflet_ids == leaflet
        tri = triangles[sel]
        n = np.cross(
            vertices[tri[:, 1]] - vertices[tri[:, 0]], vertices[tri[:, 2]] - vertices[tri[:, 0]]
        )
        if n[:, 2].sum() < 0:
            triangles[sel] = tri[:, [0, 2, 1]]
    va, vb, vc = (vertices[triangles[:, k]] for k in range(3))
    keep = 0.5 * np.linalg.norm(np.cross(vb - va, vc - va), axis=1) > 1e-12
    used = np.zeros(len(vertices), bool)
    used[triangles[keep].ravel()] = True
    index = -np.ones(len(vertices), np.int64)
    index[used] = np.arange(used.sum())
    chords = np.array([(index[n], 0) for n, _ in chords])
    anchors = np.array(anchors)
    # Rest length: the closed (systolic) distance (Khalighi 2017), plus optional slack.
    rest = np.linalg.norm(vertices[used][chords[:, 0]] - anchors, axis=1) * (1 + chord_slack)
    reference = vertices if stress_free == "closed" else np.array(funnel_vertices)
    mesh = ShellMesh(
        reference[used],
        index[triangles[keep]],
        leaflet_ids[keep],
        np.array(fixed)[used],
        chords=chords,
        chord_anchors=anchors,
        chord_rest_m=rest,
        chord_strut=np.array(struts, bool)
        if strut_chords_per_side > 0 or posterior_strut_chords_per_side > 0
        else None,
    )
    mesh.thickness_scale = np.array(scales)[used]
    info = {
        "intercommissural_m": 2 * a,
        "anteroposterior_m": 2 * b,
        "saddle_height_m": saddle,
        "anterior_length_m": anterior_len,
        "posterior_length_m": posterior_len,
        "coaptation_m": coaptation_m,
        "commissure_taper": commissure_taper,
        "regularized_chart": regularized_chart,
        "chords": len(chords),
        "papillary_tips_m": [t.tolist() for t in tips],
        "source": "Salgo 2002 saddle ratio; Sakai 1999 leaflet lengths x scale; "
        "Khalighi 2017/2019 tension-only chordae; geometry not measured",
    }
    if regularized_chart:
        info["closure_geometry"] = (
            "experimental convex half-annulus chart; diametric commissures; "
            "straight finite-thickness margins; smooth height graph; no reference "
            "vertical coaptation band or scallop corrugations; geometry not measured"
        )
        info["anterior_span_deg"] = anterior_span_deg
        info["scallop_m"] = scallop_m
        info["post_inset_m"] = post_inset_m
    return mesh, info
