"""Portable exact shell closeups and native attachment display neighborhoods."""

from pathlib import Path

import numpy as np

from cardioforger.core.beat_record import BeatRecord, display_arrays, rigid_basis
from cardioforger.core.hashing import file_sha256

VALVES = ("aortic", "mitral")
RADIUS_MM = 6.0
ROOT_FRAME_POLICY = "same-registration-as-aortic-shell-in-the-beat-record"
ROOT_TOPOLOGY_KEYS = (
    "root_triangles",
    "root_inlet_vertex_ids",
    "root_outlet_vertex_ids",
    "attachment_leaflet_vertex_ids",
    "attachment_root_vertex_ids",
    "basal_leaflet_vertex_ids",
    "basal_root_vertex_ids",
)
# Saved float32 leaflet poses incur sub-nanometre seam roundoff against the root.
ROOT_SEAM_TOLERANCE_MM = 1e-6


def _validate_root_geometry(root, topology, fixed, shell, *, seam_tolerance):
    """Validate archive-owned open root ports and complete shared material support."""
    triangles = topology["root_triangles"]
    if (
        root.ndim != 2
        or root.shape[1] != 3
        or not len(root)
        or not np.isfinite(root).all()
        or not _index_array(triangles, 3)
        or not len(triangles)
        or triangles.max() >= len(root)
        or np.any(np.diff(np.sort(triangles, axis=1), axis=1) == 0)
    ):
        raise ValueError("Invalid saved aortic contact-root geometry")
    points = root[triangles]
    area = np.linalg.norm(
        np.cross(points[:, 1] - points[:, 0], points[:, 2] - points[:, 0]), axis=1
    )
    if np.any(area <= 0):
        raise ValueError("Degenerate saved aortic contact-root triangle")
    edges = np.concatenate([triangles[:, [0, 1]], triangles[:, [1, 2]], triangles[:, [2, 0]]])
    unique, counts = np.unique(np.sort(edges, axis=1), axis=0, return_counts=True)
    if counts.max() > 2:
        raise ValueError("Nonmanifold saved aortic contact root")
    boundary = {tuple(edge) for edge in unique[counts == 1]}
    ports = set()
    for name in ("root_inlet_vertex_ids", "root_outlet_vertex_ids"):
        ids = topology[name]
        if (
            not _index_array(ids)
            or len(ids) < 3
            or len(np.unique(ids)) != len(ids)
            or ids.max() >= len(root)
        ):
            raise ValueError("Invalid indexed contact-root port")
        ports.update(
            tuple(sorted((int(a), int(b)))) for a, b in zip(ids, np.roll(ids, -1), strict=True)
        )
    if ports != boundary:
        raise ValueError("Contact-root inlet/outlet loops differ from actual boundary edges")
    li, ri = topology["attachment_leaflet_vertex_ids"], topology["attachment_root_vertex_ids"]
    if (
        not _index_array(li)
        or not _index_array(ri)
        or not len(li)
        or li.shape != ri.shape
        or li.max() >= len(shell)
        or ri.max() >= len(root)
        or not np.array_equal(np.unique(li), fixed)
    ):
        raise ValueError("Contact root must index every fixed shell support")
    gap = np.linalg.norm(root[ri] - shell[li], axis=1)
    if np.any(gap > seam_tolerance):
        raise ValueError("Saved aortic root and fixed leaflet attachment seam differ")
    bl, br = topology["basal_leaflet_vertex_ids"], topology["basal_root_vertex_ids"]
    if (
        not _index_array(bl)
        or not _index_array(br)
        or bl.shape != (3,)
        or br.shape != (3,)
        or len(np.unique(bl)) != 3
        or len(np.unique(br)) != 3
        or not np.isin(br, topology["root_inlet_vertex_ids"]).all()
        or not all(np.any((li == left) & (ri == right)) for left, right in zip(bl, br, strict=True))
    ):
        raise ValueError("Three basal leaflet supports must sit on the indexed annular ring")
    return float(gap.max())


def material_faces(cells, labels):
    """Exact exterior faces of each native material 30..39 and owning tetrahedra."""
    faces_out, owners_out = [], []
    for label in sorted(set(labels[(labels >= 30) & (labels < 40)])):
        owners = np.flatnonzero(labels == label)
        faces = cells[owners][:, ((1, 2, 3), (0, 3, 2), (0, 1, 3), (0, 2, 1))].reshape(-1, 3)
        _, inverse, counts = np.unique(
            np.sort(faces, axis=1), axis=0, return_inverse=True, return_counts=True
        )
        keep = counts[inverse] == 1
        faces_out.append(faces[keep])
        owners_out.append(np.repeat(owners, 4)[keep])
    if not faces_out:
        raise ValueError("Native attachment context has no material surfaces")
    return np.concatenate(faces_out), np.concatenate(owners_out)


def _index_array(value, columns=None):
    return (
        value.dtype.kind in "iu"
        and (value.ndim == 1 if columns is None else value.ndim == 2 and value.shape[1] == columns)
        and not np.any(value < 0)
    )


def validate_valve_context(arrays, metadata):
    """Validate portable topology, ownership, clocks, camera and attachment semantics."""
    info = metadata.get("valve_context")
    if info is None:
        return
    if info.get("schema") != "native-valve-display-context-1" or info.get("radius_mm") != RADIUS_MM:
        raise ValueError("Unsupported valve attachment context")
    if not np.array_equal(arrays["valve_context_times_s"], arrays["frame_times_s"]):
        raise ValueError("Valve context clocks differ")
    if len(info["source_hashes"]) < 5 or set(info["geometry_identities"]) != set(VALVES):
        raise ValueError("Incomplete valve context provenance")
    for value in info["source_hashes"].values():
        if (
            not isinstance(value, str)
            or len(value) != 64
            or any(c not in "0123456789abcdef" for c in value)
        ):
            raise ValueError("Invalid valve context source hash")
    root_info = info.get("rounded_aortic_root")
    root_keys = [
        key
        for key in arrays
        if key in {f"valve_context/aortic/{name}" for name in ROOT_TOPOLOGY_KEYS}
        or (key.startswith("frame/") and key.endswith("/valve_context_aortic_root_position_mm"))
    ]
    if root_info is None and root_keys:
        raise ValueError("Saved contact-root arrays require explicit context metadata")
    if root_info is not None:
        if (
            root_info.get("schema") != "saved-aortic-contact-root-display-1"
            or root_info.get("frame_policy") != ROOT_FRAME_POLICY
            or root_info.get("seam_tolerance_mm") != ROOT_SEAM_TOLERANCE_MM
        ):
            raise ValueError("Unsupported saved contact-root display policy")
        topology = {key: arrays[f"valve_context/aortic/{key}"] for key in ROOT_TOPOLOGY_KEYS}
        fixed = arrays["valve_context/aortic/fixed_indices"]
        for i in range(len(arrays["frame_times_s"])):
            _validate_root_geometry(
                arrays[f"frame/{i}/valve_context_aortic_root_position_mm"],
                topology,
                fixed,
                arrays[f"frame/{i}/valve_aortic_position_m"] * 1000,
                seam_tolerance=ROOT_SEAM_TOLERANCE_MM,
            )
    if info.get("native_wall_policy"):
        from cardioforger.diagnostics.inspection_bundle import validate_native_walls

        validate_native_walls(arrays, metadata)
    for name in VALVES:
        key = f"valve_context/{name}"
        if info.get("native_wall_policy"):
            tri = arrays[f"frame/0/native_wall_{name}_boundary_triangles"]
            mask = arrays[f"frame/0/native_wall_{name}_physical_face_mask"]
            cropped = arrays[f"{key}/native_wall_triangles"]
            physical = {tuple(t) for t in tri[mask]}
            if (
                info["native_wall_policy"] != "accepted-heart-node-gather; physical-mask-only"
                or not _index_array(cropped, 3)
                or any(tuple(t) not in physical for t in cropped)
            ):
                raise ValueError("Closeup native-wall faces must be physical source facets")
        elif f"{key}/native_wall_triangles" in arrays:
            raise ValueError("Native-wall closeup requires explicit source policy")
        fixed, leaf = arrays[f"{key}/fixed_indices"], arrays[f"{key}/leaflet_ids"]
        triangles, labels = arrays[f"{key}/context_triangles"], arrays[f"{key}/context_labels"]
        owners, cells = (
            arrays[f"{key}/context_owner_tetrahedra"],
            arrays[f"{key}/context_owner_cells"],
        )
        if not _index_array(fixed) or not len(fixed) or np.any(fixed[1:] <= fixed[:-1]):
            raise ValueError("Invalid fixed shell support indices")
        if not _index_array(leaf) or not len(leaf) or leaf.max() >= (3 if name == "aortic" else 2):
            raise ValueError("Invalid shell leaflet IDs")
        if (
            not _index_array(triangles, 3)
            or not len(triangles)
            or not _index_array(labels)
            or labels.shape != (len(triangles),)
            or np.any((labels < 30) | (labels >= 40))
            or not _index_array(owners)
            or owners.shape != (len(triangles),)
            or not _index_array(cells, 4)
            or cells.shape != (len(triangles), 4)
            or np.any(np.diff(np.sort(triangles, axis=1), axis=1) == 0)
            or np.any(np.diff(np.sort(cells, axis=1), axis=1) == 0)
            or not np.all(np.any(triangles[:, :, None] == cells[:, None, :], axis=-1))
        ):
            raise ValueError("Context must retain exact native owner-tetrahedron faces")
        camera = info["cameras"][name]
        position, focus, up = (
            np.asarray(camera[field], dtype=float) for field in ("position", "focal_point", "up")
        )
        if (
            any(x.shape != (3,) or not np.isfinite(x).all() for x in (position, focus, up))
            or np.linalg.norm(np.cross(focus - position, up)) <= 1e-12
            or not np.isfinite(camera["parallel_scale"])
            or camera["parallel_scale"] <= 0
            or camera.get("parallel_projection") is not True
        ):
            raise ValueError("Invalid fixed valve closeup camera")
        for i in range(len(arrays["frame_times_s"])):
            prefix = f"frame/{i}"
            points = arrays[f"{prefix}/valve_{name}_position_m"]
            shell_tri = arrays[f"{prefix}/valve_{name}_triangles"]
            native = arrays[f"{prefix}/position_mm"]
            if (
                fixed[-1] >= len(points)
                or len(leaf) != len(shell_tri)
                or cells.max() >= len(native)
            ):
                raise ValueError("Valve context indices differ from saved geometry")
            chord_key = f"{prefix}/valve_context_{name}_chord_points_mm"
            if f"{key}/chord_edges" in arrays:
                chords, endpoints = arrays[f"{key}/chord_edges"], arrays[chord_key]
                if (
                    not _index_array(chords, 2)
                    or endpoints.ndim != 2
                    or endpoints.shape[1] != 3
                    or not np.isfinite(endpoints).all()
                    or (len(chords) and chords.max() >= len(endpoints))
                    or not np.array_equal(endpoints[: len(points)], points * 1000)
                ):
                    raise ValueError("Chord display differs from true saved shell endpoints")


def _camera(arrays, name, context, basis, offset_mm):
    """Earlier oblique intent, actual registration, fixed whole-history bounds."""
    if name == "aortic":
        eye, focus, up = np.array([48, -58, 26]), np.array([0, 0, 9]), np.array([0, 0, 1])
    else:
        eye, focus, up = np.array([55, -60, -30]), np.array([0, 0, 4]), np.array([0, 0, -1])
    eye, focus, up = eye @ basis + offset_mm, focus @ basis + offset_mm, up @ basis
    direction = focus - eye
    direction /= np.linalg.norm(direction)
    right = np.cross(direction, up)
    right /= np.linalg.norm(right)
    up = np.cross(right, direction)
    axes = np.stack([right, up, direction])
    low, high = np.full(3, np.inf), np.full(3, -np.inf)
    node_ids = np.unique(context)
    for i in range(len(arrays["frame_times_s"])):
        shell = arrays[f"frame/{i}/valve_{name}_position_m"] * 1000
        native = arrays[f"frame/{i}/position_mm"][node_ids]
        chords = arrays.get(f"frame/{i}/valve_context_{name}_chord_points_mm", np.empty((0, 3)))
        root = arrays.get(f"frame/{i}/valve_context_{name}_root_position_mm", np.empty((0, 3)))
        projected = np.concatenate([shell, native, chords, root]) @ axes.T
        low = np.minimum(low, projected.min(0))
        high = np.maximum(high, projected.max(0))
    target = (low + high) / 2 @ axes
    span = high - low
    scale = max(span[1] / 2, span[0] / (2 * 0.75), 1) * 1.12
    return {
        "position": (target - direction * max(float(span.max()) * 3, 50)).tolist(),
        "focal_point": target.tolist(),
        "up": up.tolist(),
        "parallel_scale": float(scale),
        "parallel_projection": True,
    }


def augment_valve_context(bundle, source, prepared, output):
    """Add raw-source annotations/context without replacing any existing array."""
    from scipy.spatial import cKDTree

    from cardioforger.diagnostics.inspection_bundle import (
        native_wall_display_arrays,
        native_wall_metadata,
        read_inspection_bundle,
        write_inspection_bundle,
    )
    from cardioforger.diagnostics.inspection_physiology import prepared_run_identity

    source, prepared = Path(source).resolve(), Path(prepared).resolve()
    metadata, arrays = read_inspection_bundle(bundle)
    if "valve_context" in metadata:
        raise ValueError("Bundle already contains valve context")
    identity = prepared_run_identity(source, prepared)
    record = BeatRecord.open(
        source, valve_directory=prepared / "valves", case_directory=prepared / "mechanics"
    )
    shells = record.static.shells
    world = bool(record.static.world_shell_protocol)
    required = {"aortic", "mitral", "tricuspid", "pulmonary"} if world else set(VALVES)
    if set(shells) != required:
        raise ValueError("Valve context requires exported actual shell geometry")
    recorded = record.files()
    source_hashes = {
        str(path): file_sha256(path)
        for path in [*recorded["shell"], *recorded["static"], prepared / "mechanics/case.npz"]
    }
    for name in VALVES:
        key = f"valve_context/{name}"
        arrays[f"{key}/fixed_indices"] = np.flatnonzero(shells[name].fixed)
        arrays[f"{key}/leaflet_ids"] = shells[name].leaflet.copy()
    root_topology = shells["aortic"].root or None
    if root_topology is not None:
        missing = set(ROOT_TOPOLOGY_KEYS) - set(root_topology)
        if missing:
            raise ValueError("Rounded root requires a complete record")
        root_topology = {key: root_topology[key].copy() for key in ROOT_TOPOLOGY_KEYS}
        for key, value in root_topology.items():
            arrays[f"valve_context/aortic/{key}"] = value
    maximum_root_gap_mm = 0.0
    cells, labels = record.static.mesh["cells"], record.static.mesh["cell_labels"].astype(np.int64)
    faces, owners = material_faces(cells, labels)
    near = {name: np.zeros(len(arrays["frame/0/position_mm"]), bool) for name in VALVES}
    maximum_error = {name: 0.0 for name in VALVES}
    anchors_recorded = True
    frames = {}
    for i, stamp in enumerate(arrays["frame_times_s"]):
        frame = record.at_time(float(stamp), tolerance_s=1e-9)
        actual = frame.position
        if not np.array_equal(actual * 1000, arrays[f"frame/{i}/position_mm"]):
            raise ValueError("Native context source differs from bundle positions")
        if any(getattr(frame, f"shell_{name}_position_m") is None for name in VALVES):
            raise ValueError("No accepted shell sample at a bundle clock")
        surfaces = display_arrays(frame, record.static)
        for key, value in native_wall_display_arrays(frame, record.static).items():
            saved_key = f"frame/{i}/{key}"
            if saved_key in arrays and not np.array_equal(arrays[saved_key], value):
                raise ValueError("Native-wall source differs from portable accepted geometry")
            arrays[saved_key] = value
        frames[i] = frame
        if root_topology is not None:
            if frame.shell_aortic_root_position_m is None:
                raise ValueError("Rounded root is missing at a bundle clock")
            world_root = frame.shell_aortic_root_position_m * 1000
            saved_shell = arrays[f"frame/{i}/valve_aortic_position_m"] * 1000
            gap = _validate_root_geometry(
                world_root,
                root_topology,
                arrays["valve_context/aortic/fixed_indices"],
                saved_shell,
                seam_tolerance=ROOT_SEAM_TOLERANCE_MM,
            )
            maximum_root_gap_mm = max(maximum_root_gap_mm, gap)
            arrays[f"frame/{i}/valve_context_aortic_root_position_mm"] = world_root
        for name in VALVES:
            key = f"valve_context/{name}"
            saved = arrays[f"frame/{i}/valve_{name}_position_m"]
            vertices = getattr(frame, f"shell_{name}_position_m")
            if not np.array_equal(
                shells[name].triangles, arrays[f"frame/{i}/valve_{name}_triangles"]
            ):
                raise ValueError("Raw shell topology differs from portable geometry")
            # A bundle may carry the chord anchors after the shell vertices.
            anchors = surfaces[f"valve_{name}_position_m"][len(vertices) :]
            expected = (
                np.concatenate((vertices, anchors)) if len(saved) > len(vertices) else vertices
            )
            if expected.shape != saved.shape or not np.allclose(
                expected, saved, atol=1e-12, rtol=0
            ):
                raise ValueError("Raw shell world pose differs from portable geometry")
            maximum_error[name] = max(maximum_error[name], float(np.max(abs(expected - saved))))
            fixed = arrays[f"{key}/fixed_indices"]
            distances = cKDTree(saved[fixed] * 1000).query(actual * 1000)[0]
            near[name] |= distances <= RADIUS_MM
            edges = surfaces[f"valve_{name}_chord_edges"]
            if len(edges):
                arrays[f"{key}/chord_edges"] = edges.copy()
                arrays[f"frame/{i}/valve_context_{name}_chord_points_mm"] = (
                    np.concatenate([saved, anchors if len(saved) == len(vertices) else saved[:0]])
                    * 1000
                )
            elif len(shells[name].chords):
                anchors_recorded = False  # moving anchors were not recorded
    cameras = {}
    reference_index = min(273, len(arrays["frame_times_s"]) - 1)
    for name in VALVES:
        key = f"valve_context/{name}"
        keep = near[name][faces].any(1)
        context, context_owners = faces[keep], owners[keep]
        arrays[f"{key}/context_triangles"] = context
        arrays[f"{key}/context_labels"] = labels[context_owners]
        arrays[f"{key}/context_owner_tetrahedra"] = context_owners
        arrays[f"{key}/context_owner_cells"] = cells[context_owners]
        if world:
            wall = shells[name].native_wall
            tri, ids = wall["boundary_triangles"], wall["source_node_ids"]
            physical_near = wall["physical_face_mask"] & near[name][ids][tri].any(1)
            arrays[f"{key}/native_wall_triangles"] = tri[physical_near].copy()
        definition_path = prepared / "valves" / f"{name}.npz"
        source_hashes[str(definition_path)] = file_sha256(definition_path)
        fixed = np.flatnonzero(shells[name].fixed)
        basis, offset = rigid_basis(
            shells[name].reference_vertices_m[fixed],
            getattr(frames[reference_index], f"shell_{name}_position_m")[fixed],
        )
        cameras[name] = _camera(arrays, name, context, basis, offset * 1000)
    arrays["valve_context_times_s"] = arrays["frame_times_s"].copy()
    metadata["valve_context"] = {
        "schema": "native-valve-display-context-1",
        "radius_mm": RADIUS_MM,
        "source": str(source),
        "source_hashes": source_hashes,
        "prepared_identity": identity,
        "geometry_identities": {name: shells[name].geometry_identity() for name in VALVES},
        "cameras": cameras,
        "camera_reference_frame": reference_index,
        "camera_reference_time_s": float(arrays["frame_times_s"][reference_index]),
        "camera_fit_minimum_aspect": 0.75,
        "camera_units": "mm",
        "maximum_world_pose_difference_m": maximum_error,
        "selection": (
            "Immutable union across all saved frames of exact native material30..39 "
            "boundary faces with any vertex within6mm of fixed shell supports"
        ),
        "fixed_support_label": "Cyan fixed shell supports; not a measured native annulus",
        "proxy_material_ids": [34, 35, 36, 37, 39],
        "chord_anchor_policy": (
            "Accepted world anchor frames or fixed recorded local anchors only; "
            "omit local papillary-follow chords when moving anchors were not recorded"
        ),
        "chord_anchors_available": anchors_recorded,
        "qualification": (
            "Display-only neighborhood crop and camera; no geometry deformation or "
            "new anatomical qualification. Native labels35/37/39 are solid lumen proxies, "
            "not myocardium. Chords are saved spring lines without a defined radius, "
            "not volumetric tissue. Existing mitral containment/crossing and flow limits remain."
        ),
    }
    if world:
        metadata.update(native_wall_metadata(record.static.world_shell_protocol))
        metadata["valve_context"]["native_wall_policy"] = (
            "accepted-heart-node-gather; physical-mask-only"
        )
    if root_topology is not None:
        metadata["valve_context"]["rounded_aortic_root"] = {
            "schema": "saved-aortic-contact-root-display-1",
            "frame_policy": ROOT_FRAME_POLICY,
            "source": (
                "Archive-owned root vertices and indexed shared attachment; no regenerated template"
            ),
            "label": "Aortic contact root",
            "boundary_scope": (
                "Prescribed mechanical contact wall; detailed flow retains "
                "the native main-root5 fluid wall"
            ),
            "seam_tolerance_mm": ROOT_SEAM_TOLERANCE_MM,
            "maximum_world_attachment_gap_mm": maximum_root_gap_mm,
            "basal_policy": (
                "Three indexed basal leaflet supports coincide with the root inlet annular ring"
            ),
        }
    for path, expected in source_hashes.items():
        if file_sha256(path) != expected:
            raise ValueError("Valve context input changed during preparation")
    validate_valve_context(arrays, metadata)
    Path(output).mkdir(parents=True, exist_ok=False)
    return write_inspection_bundle(output, arrays, metadata)
