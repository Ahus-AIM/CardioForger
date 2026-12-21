"""Original experimental rounded-root/cusp geometry, never a solved trajectory.

The root and scalloped cusp attachment share exact coordinates. Closed/open
poses are prescribed design constructions; nominal thickness is not a seal or
finite-thickness collision certificate. Existing simulation defaults are untouched.
"""

import json
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from cardioforger.core.hashing import file_sha256


@dataclass(frozen=True)
class RoundedAorticSpec:
    annulus_radius_m: float = 0.0124
    commissure_height_m: float = 0.017608
    stj_radius_m: float = 0.013
    sinus_radius_m: float = 0.016
    sinus_lobe_amplitude_m: float = 0.0014
    free_edge_centre_height_m: float = 0.015
    coaptation_band_height_m: float = 0.004772257386868793
    thickness_m: float = 0.00045
    band_thickness_scale: float = 1.25
    nodule_thickness_scale: float = 4.0
    nodule_width: float = 0.3
    root_tangent_collar_m: float = 0.0005
    open_side_rounding_m: float = 0.0015
    across: int = 24
    radial: int = 12
    band_rows: int = 4
    root_half_rows: int = 6

    def __post_init__(self):
        if not np.isfinite(list(asdict(self).values())).all():
            raise ValueError("Geometry parameters must be finite")
        if not 0 < self.annulus_radius_m <= self.sinus_radius_m <= 0.016:
            raise ValueError("Root radii require positive annulus and maximum16mm")
        if not 0 < self.stj_radius_m < self.sinus_radius_m:
            raise ValueError("STJ must be narrower than sinuses")
        if not 0 < self.free_edge_centre_height_m < self.commissure_height_m:
            raise ValueError("Free edge centre must lie below commissures")
        if not 0 < self.coaptation_band_height_m < self.free_edge_centre_height_m:
            raise ValueError("Invalid nominal coaptation band")
        if (
            not 0
            <= self.sinus_lobe_amplitude_m
            <= self.sinus_radius_m - max(self.annulus_radius_m, self.stj_radius_m)
        ):
            raise ValueError("Invalid sinus lobe amplitude")
        if self.thickness_m <= 0 or self.nodule_width <= 0 or self.root_tangent_collar_m < 0:
            raise ValueError("Invalid thickness or collar")
        if not 1 <= self.band_thickness_scale <= self.nodule_thickness_scale:
            raise ValueError("Band/nodule thickness scales must increase from1")
        if not 0 <= self.open_side_rounding_m < self.stj_radius_m / 2:
            raise ValueError("Invalid open triangle rounding")
        for value in (self.across, self.radial, self.band_rows, self.root_half_rows):
            if type(value) is not int or value < 2:
                raise ValueError("Sampling counts must be integers >=2")
        if self.across % 2:
            raise ValueError("Across sampling must include each cusp centre")


def root_radius(theta, z, spec=None):
    """Smooth three-lobed broad rounded sector; derivatives in physical SI units."""
    spec = spec or RoundedAorticSpec()
    theta, z = np.broadcast_arrays(np.asarray(theta, float), np.asarray(z, float))
    u = np.clip(z / spec.commissure_height_m, 0, 1)
    base = spec.annulus_radius_m + u * (spec.stj_radius_m - spec.annulus_radius_m)
    f = np.sin(np.pi * u) ** 2
    g = (1 + np.cos(3 * (theta - np.pi / 2))) / 2
    target = spec.sinus_radius_m - spec.sinus_lobe_amplitude_m * (1 - g)
    radius = (1 - f) * base + f * target
    angular = -1.5 * spec.sinus_lobe_amplitude_m * f * np.sin(3 * (theta - np.pi / 2))
    axial = (
        (1 - f) * (spec.stj_radius_m - spec.annulus_radius_m)
        + np.pi * np.sin(2 * np.pi * u) * (target - base)
    ) / spec.commissure_height_m
    axial = np.where((z < 0) | (z > spec.commissure_height_m), 0, axial)
    return radius, angular, axial


def _surface(theta, z, spec):
    radius = root_radius(theta, z, spec)[0]
    return np.stack(
        (radius * np.cos(theta), radius * np.sin(theta), np.broadcast_to(z, np.shape(radius))),
        axis=-1,
    )


def _triangles(rows, columns, *, periodic=False):
    out = []
    for i in range(rows - 1):
        for j in range(columns if periodic else columns - 1):
            a = i * columns + j
            b = i * columns + (j + 1) % columns
            c = a + columns
            d = b + columns
            out.extend(((a, b, d), (a, d, c)))
    return np.asarray(out, dtype=np.int64)


def _nondegenerate(points, triangles):
    corners = points[triangles]
    return (
        np.linalg.norm(
            np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0]), axis=1
        )
        > 1e-15
    )


def generate_rounded_aortic_geometry(spec=None):
    """Return flat array dictionary plus metadata, in unrolled template metres."""
    spec = spec or RoundedAorticSpec()
    if isinstance(spec, dict):
        spec = RoundedAorticSpec(**spec)
    n = 3 * spec.across
    theta = np.pi / 6 + np.arange(n) * (2 * np.pi / n)
    s = -1 + 2 * (np.arange(n) % spec.across) / spec.across
    attach_z = spec.commissure_height_m * s * s
    below = np.linspace(0, 1, spec.root_half_rows + 1)[:, None] * attach_z
    above = attach_z + np.linspace(0, 1, spec.root_half_rows + 1)[1:, None] * (
        spec.commissure_height_m - attach_z
    )
    zz = np.concatenate((below, above))
    root_raw = _surface(np.broadcast_to(theta, zz.shape), zz, spec).reshape(-1, 3)
    root_points, root_inverse = np.unique(root_raw, axis=0, return_inverse=True)
    root_tri = root_inverse[_triangles(len(zz), n, periodic=True)]
    root_tri = root_tri[_nondegenerate(root_points, root_tri)]
    attachment_root = root_inverse.reshape(len(zz), n)[spec.root_half_rows]
    top_root = root_inverse.reshape(len(zz), n)[-1]
    all_closed = []
    all_open = []
    all_tri = []
    all_leaf = []
    all_fixed = []
    all_band = []
    all_thickness = []
    pair_leaf = []
    pair_root = []
    der_closed = []
    der_open = []
    free_ids = []
    free_cusp = []
    free_s = []
    band_layers = []
    actual_band = []
    rows = spec.radial + spec.band_rows + 1
    for cusp in range(3):
        indices = (cusp * spec.across + np.arange(spec.across + 1)) % n
        angles = theta[indices]
        A = root_points[attachment_root[indices]]
        left, right = root_points[top_root[indices[[0, -1]]]]
        centre_angle = np.pi / 2 + 2 * np.pi * cusp / 3
        radial = np.array([np.cos(centre_angle), np.sin(centre_angle), 0.0])
        sv = np.linspace(-1, 1, spec.across + 1)
        cz = (
            spec.free_edge_centre_height_m
            + (spec.commissure_height_m - spec.free_edge_centre_height_m) * sv * sv
        )
        closed = np.empty((rows, spec.across + 1, 3))
        opened = np.empty_like(closed)
        thickness = np.empty((rows, spec.across + 1))
        band = np.zeros((rows, spec.across + 1), bool)
        for design, target in enumerate((closed, opened)):
            departures = []
            skeleton = np.empty((spec.across + 1, 3))
            for j, value in enumerate(sv):
                if design == 0:
                    corner = left if value < 0 else right
                    skeleton[j] = abs(value) * corner
                else:
                    skeleton[j] = (
                        (1 - value) / 2 * left
                        + (1 + value) / 2 * right
                        + spec.open_side_rounding_m * (1 - value * value) * radial
                    )
                skeleton[j, 2] = cz[j]
            # Keep finite nominal sector spacing; it is not a solved contact band.
            for j, value in enumerate(sv):
                thick = spec.thickness_m * (
                    spec.band_thickness_scale
                    + (spec.nodule_thickness_scale - spec.band_thickness_scale)
                    * np.exp(-((value / spec.nodule_width) ** 2))
                )
                if abs(value) < 1e-14:
                    shift = radial * thick / np.sqrt(3)
                else:
                    edge_angle = angles[0] if value < 0 else angles[-1]
                    normal = np.array([-np.sin(edge_angle), np.cos(edge_angle), 0.0]) * (
                        1 if value < 0 else -1
                    )
                    shift = 0.5 * thick * np.sin(np.pi * (1 - abs(value)) / 2) * normal
                C = skeleton[j] + shift
                B = C.copy()
                B[2] = max(C[2] - spec.coaptation_band_height_m, A[j, 2])
                collar = min(spec.root_tangent_collar_m, 0.2 * max(B[2] - A[j, 2], 0))
                dz = float(root_radius(angles[j], A[j, 2], spec)[2])
                tangent = np.array([dz * np.cos(angles[j]), dz * np.sin(angles[j]), 1.0])
                tangent /= np.linalg.norm(tangent)
                p1 = A[j] + collar * tangent
                p2 = B - 0.25 * (B - A[j])
                if j in (0, spec.across):
                    p1 = A[j].copy()
                    p2 = A[j].copy()
                    B = A[j].copy()
                    C = A[j].copy()
                for i in range(spec.radial + 1):
                    t = i / spec.radial
                    target[i, j] = (
                        (1 - t) ** 3 * A[j]
                        + 3 * (1 - t) ** 2 * t * p1
                        + 3 * (1 - t) * t * t * p2
                        + t**3 * B
                    )
                for i in range(1, spec.band_rows + 1):
                    target[spec.radial + i, j] = B + i / spec.band_rows * (C - B)
                departures.append(3 * (p1 - A[j]))
            target[0] = A  # Literal common coordinates, including collapsed posts.
            if design == 0:
                dclose = np.array(departures)
                actual = skeleton[:, 2] - np.maximum(
                    skeleton[:, 2] - spec.coaptation_band_height_m, A[:, 2]
                )
            else:
                dopen = np.array(departures)
        for i in range(rows):
            b = np.clip((i - spec.radial) / spec.band_rows, 0, 1)
            thickness[i] = spec.thickness_m * (
                1
                + (spec.band_thickness_scale - 1) * b
                + (spec.nodule_thickness_scale - spec.band_thickness_scale)
                * np.exp(-((sv / spec.nodule_width) ** 2))
                * b
            )
            band[i] = i >= spec.radial
        # Weld only points coincident in BOTH poses, within this cusp.
        joined = np.concatenate((closed.reshape(-1, 3), opened.reshape(-1, 3)), axis=1)
        _, first, inverse = np.unique(joined, axis=0, return_index=True, return_inverse=True)
        xc = closed.reshape(-1, 3)[first]
        xo = opened.reshape(-1, 3)[first]
        tri = inverse[_triangles(rows, spec.across + 1)]
        keep = _nondegenerate(xc, tri) & _nondegenerate(xo, tri)
        tri = tri[keep]
        normal = np.cross(xc[tri[:, 1]] - xc[tri[:, 0]], xc[tri[:, 2]] - xc[tri[:, 0]])
        if normal[:, 2].sum() < 0:
            tri = tri[:, [0, 2, 1]]
        offset = sum(len(v) for v in all_closed)
        attached = inverse[np.arange(spec.across + 1)]
        fixed = np.zeros(len(xc), bool)
        fixed[attached] = True
        all_closed.append(xc)
        all_open.append(xo)
        all_tri.append(tri + offset)
        all_leaf.extend([cusp] * len(tri))
        all_fixed.append(fixed)
        all_band.append(band.reshape(-1)[first])
        all_thickness.append(thickness.reshape(-1)[first])
        pair_leaf.extend((attached + offset).tolist())
        pair_root.extend(attachment_root[indices].tolist())
        der_closed.extend(dclose)
        der_open.extend(dopen)
        band_layers.extend(
            inverse[(spec.radial + layer) * (spec.across + 1) + np.arange(spec.across + 1)] + offset
            for layer in range(spec.band_rows + 1)
        )
        ids = inverse[(rows - 1) * (spec.across + 1) + np.arange(spec.across + 1)] + offset
        free_ids.extend(ids.tolist())
        free_cusp.extend([cusp] * len(ids))
        free_s.extend(sv.tolist())
        actual_band.extend(actual.tolist())
    # Pair exact material seam stations: right half of cusp k with left half k+1.
    grid = np.array(band_layers).reshape(3, spec.band_rows + 1, spec.across + 1)
    seam_pairs = []
    for k in range(3):
        for layer in range(spec.band_rows + 1):
            seam_pairs.extend(
                (grid[k, layer, j], grid[(k + 1) % 3, layer, spec.across - j])
                for j in range(spec.across // 2, spec.across + 1)
            )
    arrays = {
        "root_vertices_m": root_points,
        "root_triangles": root_tri,
        "root_inlet_vertex_ids": root_inverse.reshape(len(zz), n)[0],
        "root_outlet_vertex_ids": top_root,
        "leaflet_closed_vertices_m": np.concatenate(all_closed),
        "leaflet_open_vertices_m": np.concatenate(all_open),
        "sharedleaflet_triangles": np.concatenate(all_tri),
        "triangle_leaflet_ids": np.array(all_leaf, dtype=np.int64),
        "fixed_mask": np.concatenate(all_fixed),
        "band_mask": np.concatenate(all_band),
        "vertex_thickness_m": np.concatenate(all_thickness),
        "attachment_leaflet_vertex_ids": np.array(pair_leaf, dtype=np.int64),
        "attachment_root_vertex_ids": np.array(pair_root, dtype=np.int64),
        "attachment_derivative_closed_m": np.array(der_closed),
        "attachment_derivative_open_m": np.array(der_open),
        "free_edge_vertex_ids": np.array(free_ids, dtype=np.int64),
        "free_edge_leaflet_ids": np.array(free_cusp, dtype=np.int64),
        "free_edge_span_s": np.array(free_s),
        "nominal_band_height_by_free_edge_m": np.array(actual_band),
        "closed_seam_vertex_pairs": np.array(seam_pairs, dtype=np.int64),
    }
    arrays["metadata"] = {
        "schema": "rounded-aortic-design-1",
        "spec": asdict(spec),
        "units": "metres",
        "axis": "+z forward flow",
        "cusp_centres_deg": [90, 210, 330],
        "noncoronary_cusp_id": 2,
        "registration": (
            "Unrolled template chart; external positive129.557481degree row-vector "
            "registration must be applied jointly to root and cusps"
        ),
        "poses": (
            "Prescribed closed/open design geometry; no pressure solution, physical "
            "time, mechanics or native qualification"
        ),
        "root_shape": (
            "Original smooth broad spherical-sector-like radial bulge plus three "
            "sinus lobes; not a copied mesh or literal sphere union"
        ),
        "fixed_policy": (
            "Only exact shared scalloped attachment curve; collapsed commissure "
            "corners belong to it. No other fixed posts."
        ),
        "continuity": (
            "Exact C0 shared coordinates. Analytic root-meridional tangent at "
            "attachment only where nonzero departure derivative is exported; zero- "
            "room/post columns claim C0 only."
        ),
        "ports": "Open inlet/outlet loops explicitly indexed; not a watertight closed solid",
        "contact": (
            "Nominal thickness/nodule and designed seam spacing only; band height "
            "is not contact area and does not certify a fluid seal. Finite- "
            "thickness clearance and crossings require independent audit."
        ),
        "provenance": (
            "Original experimental construction inspired by anatomical root/three- "
            "cusp concepts; no external mesh/code copied; previous production "
            "presets untouched"
        ),
    }
    arrays["design_band_height_by_free_edge_m"] = arrays.pop("nominal_band_height_by_free_edge_m")
    arrays["metadata"]["numeric_summary"] = summarize_geometry(arrays)
    return arrays


def prescribed_pose(geometry, opening):
    """Same-topology design interpolation, with exact shared fixed coordinates."""
    if not np.isfinite(opening) or not 0 <= opening <= 1:
        raise ValueError("Opening fraction must lie in [0,1]")
    points = (1 - opening) * geometry["leaflet_closed_vertices_m"] + opening * geometry[
        "leaflet_open_vertices_m"
    ]
    points[geometry["fixed_mask"]] = geometry["leaflet_closed_vertices_m"][geometry["fixed_mask"]]
    return points


def summarize_geometry(geometry):
    """Bounded design metrics; no pressure/contact/finite-thickness certificate."""
    tri = geometry["sharedleaflet_triangles"]
    fixed = geometry["fixed_mask"]
    attachment = geometry["attachment_leaflet_vertex_ids"]
    root_ids = geometry["attachment_root_vertex_ids"]
    area_min = np.inf
    altitude_min = np.inf
    gap_max = 0.0
    radius_excess_max = -np.inf
    spec = RoundedAorticSpec(**geometry["metadata"]["spec"])
    for fraction in np.linspace(0, 1, 21):
        points = prescribed_pose(geometry, float(fraction))
        p = points[tri]
        twice = np.linalg.norm(np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0]), axis=1)
        edge = np.linalg.norm(p - np.roll(p, 1, axis=1), axis=2).max(1)
        area_min = min(area_min, float(twice.min() / 2))
        altitude_min = min(altitude_min, float((twice / edge).min()))
        gap_max = max(
            gap_max,
            float(
                np.linalg.norm(
                    points[attachment] - geometry["root_vertices_m"][root_ids], axis=1
                ).max()
            ),
        )
        r = np.linalg.norm(points[:, :2], axis=1)
        wall = root_radius(np.arctan2(points[:, 1], points[:, 0]), points[:, 2], spec)[0]
        radius_excess_max = max(radius_excess_max, float((r - wall).max()))
    pairs = geometry["closed_seam_vertex_pairs"]
    points = geometry["leaflet_closed_vertices_m"]
    gap = np.linalg.norm(points[pairs[:, 0]] - points[pairs[:, 1]], axis=1)
    free_pairs = ~fixed[pairs].any(1)
    clearance = gap - geometry["vertex_thickness_m"][pairs].mean(1)
    free = geometry["free_edge_vertex_ids"]
    band = geometry["design_band_height_by_free_edge_m"]
    hole_areas = []
    for key in ("leaflet_closed_vertices_m", "leaflet_open_vertices_m"):
        contour = geometry[key][free, :2]
        following = np.roll(contour, -1, axis=0)
        hole_areas.append(
            float(
                abs((contour[:, 0] * following[:, 1] - contour[:, 1] * following[:, 0]).sum()) / 2
            )
        )
    return {
        "scope": "21 prescribed design samples, not solved motion; no conditioning benefit claimed",
        "root_max_radius_m": float(
            np.linalg.norm(geometry["root_vertices_m"][:, :2], axis=1).max()
        ),
        "closed_free_edge_z_min_max_m": [
            float(points[free, 2].min()),
            float(points[free, 2].max()),
        ],
        "maximum_attachment_gap_m": gap_max,
        "minimum_triangle_area_m2_across21": area_min,
        "minimum_triangle_altitude_m_across21": altitude_min,
        "maximum_leaflet_root_radial_excess_m_across21": radius_excess_max,
        "nominal_band_height_m": spec.coaptation_band_height_m,
        "actual_design_band_min_max_m": [float(band.min()), float(band.max())],
        "closed_seam_mid_surface_gap_min_max_m_excluding_fixed": [
            float(gap[free_pairs].min()),
            float(gap[free_pairs].max()),
        ],
        "closed_seam_nominal_thickness_clearance_min_m_excluding_fixed": float(
            clearance[free_pairs].min()
        ),
        "closed_seam_nominal_thickness_overlap_pairs_excluding_fixed": int(
            (clearance[free_pairs] < 0).sum()
        ),
        "closed_open_projected_free_boundary_area_m2": hole_areas,
        "contact_limit": (
            "Nominal layer spacing may overlap thickened bands near posts. No "
            "contact area, fluid seal or finite-thickness collision validity is "
            "asserted."
        ),
        "proper_crossing_audit": (
            "Not performed by this CPU generator; independent CUDA endpoint audit required"
        ),
    }


def export_rounded_aortic_geometry(output, spec=None):
    """Write a fresh geometry-only NPZ/JSON pair, never a simulated run bundle."""

    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    data = generate_rounded_aortic_geometry(spec)
    metadata = data.pop("metadata")
    fractions = np.linspace(0, 1, 21)
    data["opening_fractions"] = fractions
    data["prescribed_poses_m"] = np.stack([prescribed_pose(data, float(f)) for f in fractions])
    archive = output / "geometry.npz"
    np.savez(archive, **data)
    metadata.update(
        archive=archive.name,
        archive_sha256=file_sha256(archive),
        provider_source_sha256=file_sha256(__file__),
    )
    manifest = output / "geometry.json"
    manifest.write_text(json.dumps(metadata, indent=2, allow_nan=False) + "\n")
    return manifest
