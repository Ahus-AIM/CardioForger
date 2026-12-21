"""Experimental reference-only leaflet embedding into a native fluid passage."""

import hashlib
from dataclasses import replace

import numpy as np
from scipy.spatial import ConvexHull


def periodic(theta, angles, values):
    order = np.argsort(angles)
    angles, values = np.asarray(angles)[order], np.asarray(values)[order]
    unique, inverse = np.unique(angles, return_inverse=True)
    averaged = np.bincount(inverse, weights=values) / np.bincount(inverse)
    return np.interp(theta, unique, averaged, period=2 * np.pi)


def native_frame(definition):
    """Same normal/sign convention as rigid placement, at reference pose."""
    ids, weights = definition.annulus.source_node_ids, definition.annulus.weights
    target = (definition.reference_source_nodes_m[ids] * weights[..., None]).sum(1)
    center = target.mean(0)
    normal = definition.pressure_normal / np.linalg.norm(definition.pressure_normal)
    annulus = definition.vertices_m[definition.annulus.vertex_ids]
    x = np.linalg.svd(annulus - annulus.mean(0), full_matrices=False)[2][0]
    x -= x.dot(normal) * normal
    x /= np.linalg.norm(x)
    x *= 1 if x[np.argmax(abs(x))] >= 0 else -1
    frame = np.stack((x, np.cross(normal, x), normal))
    return center, frame, (target - center) @ frame.T


def commissure_frame(definition, perimeter, center, frame):
    """Register the template diameter to prepared commissures on the source rim."""
    local = (perimeter - center) @ frame.T
    angles = np.arctan2(local[:, 1], local[:, 0])
    polygon = perimeter[np.argsort(angles)]
    following = np.roll(polygon, -1, axis=0)
    points = definition.vertices_m[definition.commissure_ids]
    if len(points) != 2:
        raise ValueError("Mitral registration requires two prepared commissure landmarks")
    hits = []
    for point in points:
        a, b = (polygon - point) @ frame.T, (following - point) @ frame.T
        edge = b - a
        fraction = np.clip(-(a[:, :2] * edge[:, :2]).sum(1) / (edge[:, :2] ** 2).sum(1), 0, 1)
        distance = np.linalg.norm(a[:, :2] + fraction[:, None] * edge[:, :2], axis=1)
        index = distance.argmin()
        hits.append(polygon[index] + fraction[index] * (following[index] - polygon[index]))
    hits = np.asarray(hits)
    hits = hits[np.argsort((hits - center) @ frame[0])]
    normal = frame[2]
    x = hits[1] - hits[0]
    x -= x.dot(normal) * normal
    x /= np.linalg.norm(x)
    shift = hits.mean(0) - center
    new_center = center + shift - shift.dot(normal) * normal
    new_frame = np.stack((x, np.cross(normal, x), normal))
    return (
        new_center,
        new_frame,
        {
            "rule": "template diameter to prepared commissures projected onto exact source rim",
            "prepared_commissure_ids": definition.commissure_ids.tolist(),
            "target_commissure_wall_points_m": hits.tolist(),
            "native_annular_plane_center_preserved_along_normal": True,
        },
    )


def section_segments(triangles, level):
    intersections = []
    for i, j in ((0, 1), (1, 2), (2, 0)):
        a, b = triangles[:, i], triangles[:, j]
        selected = (a[:, 2] - level) * (b[:, 2] - level) < 0
        owner = np.flatnonzero(selected)
        t = (level - a[selected, 2]) / (b[selected, 2] - a[selected, 2])
        intersections.extend(
            zip(
                owner,
                a[selected, :2] + t[:, None] * (b[selected, :2] - a[selected, :2]),
                strict=True,
            )
        )
    owners = {}
    for owner, point in intersections:
        owners.setdefault(owner, []).append(point)
    return np.asarray([pair for pair in owners.values() if len(pair) == 2])


def section_center(segments):
    points = segments.reshape(-1, 2)
    polygon = points[ConvexHull(points).vertices]
    following = np.roll(polygon, -1, axis=0)
    cross = polygon[:, 0] * following[:, 1] - following[:, 0] * polygon[:, 1]
    return ((polygon + following) * cross[:, None]).sum(0) / (3 * cross.sum())


def ray_radius(segments, center, direction):
    a, edge = segments[:, 0] - center, segments[:, 1] - segments[:, 0]

    def cross(x, y):
        return x[..., 0] * y[..., 1] - x[..., 1] * y[..., 0]

    denominator = cross(direction, edge)
    valid = abs(denominator) > 1e-14
    radius = np.full(len(edge), np.inf)
    t = np.zeros(len(edge))
    radius[valid] = cross(a[valid], edge[valid]) / denominator[valid]
    t[valid] = cross(a[valid], direction) / denominator[valid]
    valid &= (radius > 0) & (t >= -1e-10) & (t <= 1 + 1e-10)
    if not valid.any():
        raise ValueError("No native wall intersection for reference attachment ray")
    return radius[valid].min()


def embed_reference(
    mesh,
    definition,
    *,
    root_vertices_m=None,
    root_triangles=None,
    root_source_node_ids=None,
    proximal_cap_source_triangles=None,
    commissure_height_m=None,
    annulus_points_m=None,
    annulus_source_node_ids=None,
    attachment_mid_surface_inset_m=0.0,
    extend_profile_below_attachment=False,
    register_mitral_commissures=False,
):
    """Map reference and anchors together; recompute slack-preserving chord rests.

    Mitral uses the native polar annular perimeter and its saddle. Aortic uses
    actual axial root-wall ray intersections and section centroid centerline,
    with an explicit geometry-bounded, assumed axial extent. No coordinate clipping occurs.
    Returned mesh remains in its native local frame; metadata supplies world pose.
    """
    if not np.isfinite(attachment_mid_surface_inset_m) or attachment_mid_surface_inset_m < 0:
        raise ValueError("Physical midsurface inset must be finite and nonnegative")
    center, frame, target = native_frame(definition)
    if annulus_source_node_ids is not None:
        exact_annulus = definition.reference_source_nodes_m[np.asarray(annulus_source_node_ids)]
        if annulus_points_m is not None and not np.array_equal(annulus_points_m, exact_annulus):
            raise ValueError("Annulus perimeter/source reference pose differs")
        annulus_points_m = exact_annulus
    elif annulus_points_m is not None:
        raise ValueError("Explicit perimeter points require global native source-node identities")
    registration = None
    if register_mitral_commissures:
        if annulus_points_m is None:
            raise ValueError("Commissure chart registration requires exact source perimeter ids")
        center, frame, registration = commissure_frame(definition, annulus_points_m, center, frame)
    if annulus_points_m is not None:
        target = (np.asarray(annulus_points_m) - center) @ frame.T
    angle = np.arctan2(target[:, 1], target[:, 0])
    target_order = np.argsort(angle)
    polygon = target[target_order]
    polygon_next = np.roll(polygon, -1, axis=0)
    target_segments = np.stack((polygon[:, :2], polygon_next[:, :2]), axis=1)
    fixed = mesh.vertices[mesh.fixed]
    source_angle = np.arctan2(fixed[:, 1], fixed[:, 0])
    source_radius = np.linalg.norm(fixed[:, :2], axis=1)
    attachment_angles, attachment_inverse = np.unique(source_angle, return_inverse=True)
    attachment_min_z = np.full(len(attachment_angles), np.inf)
    np.minimum.at(attachment_min_z, attachment_inverse, fixed[:, 2])
    root = root_vertices_m is not None
    if root and (
        root_source_node_ids is None
        or not np.array_equal(
            root_vertices_m, definition.reference_source_nodes_m[np.asarray(root_source_node_ids)]
        )
    ):
        raise ValueError(
            "Root wall/source reference pose differs; exact source-node identity required"
        )
    wall = None if not root else ((np.asarray(root_vertices_m) - center) @ frame.T)[root_triangles]
    axial_scale = 1.0
    if root:
        if commissure_height_m is None or commissure_height_m <= 0:
            raise ValueError("A measured positive available root commissure height is required")
        axial_scale = commissure_height_m / fixed[:, 2].max()

    closed_section_start = None
    entry_spine = None
    if root and proximal_cap_source_triangles is not None:
        entry = (
            definition.reference_source_nodes_m[np.asarray(proximal_cap_source_triangles)] - center
        ) @ frame.T
        closed_section_start = float(entry[..., 2].max() + 1e-9)
        if closed_section_start <= 0:
            raise ValueError("Declared annular origin must precede a positive closed root section")
        entry_spine = section_center(section_segments(wall, closed_section_start))

    if extend_profile_below_attachment and closed_section_start is None:
        raise ValueError("Reference profile extension requires the exact proximal cap identity")

    def spine_at(level):
        if closed_section_start is not None and level < closed_section_start:
            return entry_spine * max(level / closed_section_start, 0.0)
        return section_center(section_segments(wall, level))

    jacobian_samples = []

    def mapping(points):
        mapped = np.zeros_like(points)
        for index, point in enumerate(points):
            theta = np.arctan2(point[1], point[0])
            direction = np.array([np.cos(theta), np.sin(theta)])
            source_r = periodic(theta, source_angle, source_radius)
            fraction = np.linalg.norm(point[:2]) / source_r
            target_z = periodic(theta, angle, target[:, 2])
            if root:
                z = point[2] * axial_scale + fraction**2 * target_z
                profile_level = z
                if extend_profile_below_attachment:
                    basal_level = (
                        axial_scale * periodic(theta, attachment_angles, attachment_min_z)
                        + target_z
                    )
                    profile_level = max(z, basal_level)
                segments = section_segments(wall, profile_level)
                if len(segments) < 3:
                    raise ValueError(
                        "Native root section does not support requested leaflet height"
                    )
                spine = spine_at(z)
                profile_spine = spine_at(profile_level)
                try:
                    target_r = (
                        ray_radius(segments, profile_spine, direction)
                        - attachment_mid_surface_inset_m
                    )
                except ValueError as error:
                    raise ValueError(
                        f"Unsupported native root reference point {index}: "
                        f"local={point.tolist()}, mapped_z={z}, theta={theta}"
                    ) from error
                if target_r <= 0:
                    raise ValueError("Physical attachment inset consumes native lumen radius")
                mapped[index] = [*(spine + fraction * target_r * direction), z]
                jacobian_samples.append(axial_scale * (target_r / source_r) ** 2)
            else:
                source_z = periodic(theta, source_angle, fixed[:, 2])
                perimeter_r = ray_radius(target_segments, np.zeros(2), direction)
                target_r = perimeter_r - attachment_mid_surface_inset_m
                if target_r <= 0:
                    raise ValueError("Physical attachment inset consumes native annulus radius")
                # Recover z on the same physical perimeter segment, not an arc.
                xy = perimeter_r * direction
                edges = polygon_next[:, :2] - polygon[:, :2]
                fraction_edge = np.clip(
                    ((xy - polygon[:, :2]) * edges).sum(1) / (edges * edges).sum(1), 0, 1
                )
                nearest = np.linalg.norm(
                    polygon[:, :2] + fraction_edge[:, None] * edges - xy, axis=1
                ).argmin()
                target_z = polygon[nearest, 2] + fraction_edge[nearest] * (
                    polygon_next[nearest, 2] - polygon[nearest, 2]
                )
                jacobian_samples.append((target_r / source_r) ** 2)
                mapped[index] = [
                    *(fraction * target_r * direction),
                    point[2] + fraction**2 * (target_z - source_z),
                ]
        return mapped

    vertices = mapping(mesh.vertices)
    anchors = mapping(mesh.chord_anchors) if len(mesh.chord_anchors) else mesh.chord_anchors.copy()
    rest = mesh.chord_rest_m.copy()
    if len(mesh.chords):
        old_length = np.linalg.norm(mesh.vertices[mesh.chords[:, 0]] - mesh.chord_anchors, axis=1)
        rest = np.linalg.norm(vertices[mesh.chords[:, 0]] - anchors, axis=1) * rest / old_length
    mapped = replace(
        mesh,
        vertices=vertices,
        chord_anchors=anchors,
        chord_rest_m=rest,
        start_vertices=None if mesh.start_vertices is None else mapping(mesh.start_vertices),
    )

    def digest(arrays):
        value = hashlib.sha256()
        for array in arrays:
            array = np.asarray(array)
            value.update(str((array.shape, array.dtype.str)).encode())
            value.update(array.tobytes())
        return value.hexdigest()

    identity_arrays = [
        mesh.vertices,
        mesh.triangles,
        mesh.chord_anchors,
        mesh.chord_rest_m,
        mesh.chords,
        mesh.fixed,
        mesh.leaflet_of_triangle,
        mesh.axis,
        mesh.center,
        target,
        center,
        frame,
        np.asarray(
            [axial_scale, attachment_mid_surface_inset_m, float(extend_profile_below_attachment)]
        ),
    ]
    if mesh.start_vertices is not None:
        identity_arrays.append(mesh.start_vertices)
    if mesh.thickness_scale is not None:
        identity_arrays.append(mesh.thickness_scale)
    if root:
        identity_arrays.extend((root_vertices_m, root_triangles, root_source_node_ids))
    if proximal_cap_source_triangles is not None:
        identity_arrays.append(proximal_cap_source_triangles)
    if annulus_source_node_ids is not None:
        identity_arrays.append(annulus_source_node_ids)
    return mapped, {
        "reference_source_sha256": digest([definition.reference_source_nodes_m]),
        "commissure_registration": registration,
        "embedding_source_parameters_sha256": digest(identity_arrays),
        "mapped_material_mesh_sha256": digest(
            [
                mapped.vertices,
                mapped.triangles,
                mapped.chord_anchors,
                mapped.chord_rest_m,
                mapped.fixed,
                mapped.chords,
                mapped.leaflet_of_triangle,
                [] if mapped.start_vertices is None else mapped.start_vertices,
                [] if mapped.thickness_scale is None else mapped.thickness_scale,
            ]
        ),
        "identity": "native-reference-leaflet-embedding-experimental-v1",
        "world_center_m": center.tolist(),
        "world_frame_rows": frame.tolist(),
        "axial_scale": axial_scale,
        "material_jacobian_determinant_min_max": [
            float(min(jacobian_samples)),
            float(max(jacobian_samples)),
        ],
        "jacobian_scope": (
            "Analytic det=a*(target radius/source radius)^2 at reference/start "
            "vertices and anchors; positive one-sided at polygon/section knots"
        ),
        "commissure_height_m": commissure_height_m,
        "closed_root_section_start_m": closed_section_start,
        "profile_below_attachment": (
            "radial profile extended from angular basal support; vertex z unchanged"
        )
        if extend_profile_below_attachment
        else "none",
        "entrance_centerline": "native annular axis joined to first complete root section"
        if closed_section_start is not None
        else "all section centroids",
        "attachment_mid_surface_inset_m": attachment_mid_surface_inset_m,
        "annulus_source": "explicit source-cap rim"
        if annulus_points_m is not None
        else "prepared weighted annulus",
        "law": "native polar annulus" if not root else "native root section centroid and wall rays",
        "limits": (
            "New material reference; mechanics/contact/kinematics unqualified; walls unchanged"
        ),
    }


def reference_chart_quality(mesh, vertices=None, *, require_forward_graph=False):
    """Audit straight-triangle immersion separately from continuous map Jacobians."""
    points = mesh.vertices if vertices is None else vertices
    triangle = np.asarray(points)[mesh.triangles]
    vector = np.cross(triangle[:, 1] - triangle[:, 0], triangle[:, 2] - triangle[:, 0])
    area2 = np.linalg.norm(vector, axis=1)
    normals = vector / np.maximum(area2[:, None], 1e-300)
    edges = {}
    for index, face in enumerate(mesh.triangles):
        for i, j in ((0, 1), (1, 2), (2, 0)):
            edges.setdefault(tuple(sorted((int(face[i]), int(face[j])))), []).append(index)
    pairs = np.asarray([pair for pair in edges.values() if len(pair) == 2], dtype=np.int64).reshape(
        -1, 2
    )
    cosine = (normals[pairs[:, 0]] * normals[pairs[:, 1]]).sum(1)
    angles = np.rad2deg(np.arccos(np.clip(cosine, -1, 1)))
    projected = vector @ np.asarray(mesh.axis)
    steep = int((angles > 90).sum())
    inverted = int((projected <= 0).sum()) if require_forward_graph else 0
    return {
        "nonpositive_area_triangles": int((area2 <= 1e-16).sum()),
        "adjacent_dihedral_over_90_degrees": steep,
        "adjacent_dihedral_max_degrees": float(angles.max(initial=0)),
        "nonpositive_projected_graph_triangles": inverted,
        "projected_double_area_min_m2": float(projected.min(initial=np.inf)),
        "reference_area_m2": float(area2.sum() / 2),
        "quality_passed": bool((area2 > 1e-16).all() and steep == 0 and inverted == 0),
        "limits": "Immersion screen only; self-intersection/contact/dynamics remain separate",
    }
