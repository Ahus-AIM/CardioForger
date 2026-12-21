"""LV material endocardial contour-length strain, not clinical GLS or fiber stretch.

Reference plane intersections are material points with fixed mesh-edge weights.
Their true 3D lengths follow saved native poses; moving anatomy is never re-sliced.
"""

import hashlib
import json
from itertools import pairwise
from pathlib import Path

import numpy as np

from cardioforger.flow.coarse_flow_geometry import _owners

VIEWS = ("A2C", "A3C", "A4C")
SCHEMA = "lv-material-contour-strain-v1"
PLANE_TOL_MM = 1e-9
DEFINITION = "100*(L(t)/Lref-1), sum of advected 3D LV endocardial material segment lengths"
REFERENCE_LABEL = "Maximum-volume saved frame (earliest maximum); not clinically validated ED"


def _plane(value):
    vectors = {key: np.asarray(value[key], dtype=float) for key in ("origin", "u", "v", "normal")}
    if any(a.shape != (3,) or not np.isfinite(a).all() for a in vectors.values()):
        raise ValueError("Strain requires finite physical viewing planes")
    basis = np.array([vectors[key] for key in ("u", "v", "normal")])
    if not np.allclose(basis @ basis.T, np.eye(3), rtol=0, atol=1e-8):
        raise ValueError("Strain viewing plane must be orthonormal")
    return vectors


def _contour(reference, wall, face_ids, cap_edges, plane):
    """A simple apical wall chain with immutable source-edge interpolation."""
    d = (reference - plane["origin"]) @ plane["normal"]
    if np.any(np.abs(d[np.unique(wall)]) <= PLANE_TOL_MM):
        raise ValueError("Degenerate strain plane hits a wall vertex; no contour guessing")
    points, graph, faces, segment_keys = {}, {}, {}, set()
    for triangle, face_id in zip(wall, face_ids, strict=True):
        crossing = []
        for first, last in ((0, 1), (1, 2), (2, 0)):
            a, b = sorted((int(triangle[first]), int(triangle[last])))
            if d[a] * d[b] < 0:
                key = (a, b)
                weight = d[a] / (d[a] - d[b])
                points[key] = ((1 - weight) * reference[a] + weight * reference[b], weight)
                crossing.append(key)
        if len(crossing) == 2:
            a, b = crossing
            key = tuple(sorted((a, b)))
            if key in segment_keys:
                raise ValueError("Duplicate material contour segments")
            segment_keys.add(key)
            faces[key] = int(face_id)
            graph.setdefault(a, []).append(b)
            graph.setdefault(b, []).append(a)
    if not graph:
        raise ValueError("Viewing plane misses the LV endocardial wall")
    remaining, components = set(graph), []
    while remaining:
        pending, component = [min(remaining)], set()
        while pending:
            key = pending.pop()
            if key in component:
                continue
            component.add(key)
            remaining.discard(key)
            pending.extend(graph[key])
        ends = sorted(key for key in component if len(graph[key]) == 1)
        if len(ends) != 2 or any(len(graph[key]) not in (1, 2) for key in component):
            raise ValueError("LV contour component must be one simple open chain")
        order, previous, current = [], None, ends[0]
        while current is not None:
            order.append(current)
            following = [key for key in graph[current] if key != previous]
            previous, current = current, following[0] if following else None
        if len(order) != len(component):
            raise ValueError("Disconnected or cyclic LV material chain")
        xyz = np.array([points[key][0] for key in order])
        components.append(
            {
                "order": order,
                "xyz": xyz,
                "apical_depth_mm": float(((xyz - plane["origin"]) @ plane["v"]).min()),
                "length_mm": float(np.linalg.norm(np.diff(xyz, axis=0), axis=1).sum()),
            }
        )
    components.sort(key=lambda item: item["apical_depth_mm"])
    if (
        len(components) > 1
        and components[1]["apical_depth_mm"] - components[0]["apical_depth_mm"] <= PLANE_TOL_MM
    ):
        raise ValueError("Ambiguous equally apical LV contour components")
    selected = components[0]
    order = selected["order"]
    labels = []
    for endpoint in (order[0], order[-1]):
        caps = cap_edges.get(endpoint, set())
        if len(caps) != 1 or not caps.issubset({35, 37}):
            raise ValueError("LV contour endpoints must lie on explicit AV/MV cap rims")
        labels.append(next(iter(caps)))
    weights = np.array([[1 - points[key][1], points[key][1]] for key in order])
    segments = np.column_stack((np.arange(len(order) - 1), np.arange(1, len(order))))
    source_faces = np.array([faces[tuple(sorted((a, b)))] for a, b in pairwise(order)])
    return {
        "edge_node_ids": np.array(order, dtype=np.int64),
        "edge_weights": weights,
        "segments": segments,
        "source_face_ids": source_faces,
        "endpoint_cap_labels": np.array(labels, dtype=np.int64),
        "reference_points_mm": selected["xyz"],
        "reference_edge_positions_mm": reference[np.asarray(order, dtype=np.int64)].copy(),
    }, {
        "excluded_components": [
            {key: value for key, value in c.items() if key not in ("order", "xyz")}
            for c in components[1:]
        ],
        "endpoint_cap_labels": labels,
        "endpoint_names": ["AV" if label == 35 else "MV" for label in labels],
    }


def _clock_and_volumes(arrays):
    times = np.asarray(arrays["frame_times_s"])
    history = np.asarray(arrays["history_times_s"])
    volumes = np.asarray(arrays["chambers_volume_ml"])
    for clock in (times, history):
        if (
            clock.ndim != 1
            or not len(clock)
            or not np.isfinite(clock).all()
            or np.any(np.diff(clock) <= 0)
        ):
            raise ValueError("Strain requires strictly increasing finite native clocks")
    if volumes.shape != (len(history), 4) or not np.isfinite(volumes).all() or np.any(volumes <= 0):
        raise ValueError("Strain requires positive LV/RA/RV/LA volume history")
    insertion = np.searchsorted(history, times)
    right, left = np.minimum(insertion, len(history) - 1), np.maximum(insertion - 1, 0)
    chosen = np.where(abs(history[left] - times) <= abs(history[right] - times), left, right)
    if np.any(abs(history[chosen] - times) > 1e-10):
        raise ValueError("Strain frame and volume clocks must match without interpolation")
    return times, volumes[chosen, 0]


def build_longitudinal_strain(metadata, arrays, case_path, *, case_identity=None):
    """Build a small material sidecar using only saved native positions and topology.

    Optional case_identity is caller-bound provenance, never a claimed fresh file
    checksum. The builder deliberately does not rehash a large prepared case.
    """
    if metadata.get("physiology", {}).get("chamber_order", ["LV", "RA", "RV", "LA"]) != [
        "LV",
        "RA",
        "RV",
        "LA",
    ]:
        raise ValueError("Strain needs the declared LV/RA/RV/LA chamber order")
    times, volumes = _clock_and_volumes(arrays)
    reference_index = int(np.argmax(volumes))
    reference = np.asarray(arrays[f"frame/{reference_index}/position_mm"])
    if reference.ndim != 2 or reference.shape[1] != 3 or not np.isfinite(reference).all():
        raise ValueError("Finite native reference node positions required")
    with np.load(case_path, allow_pickle=False) as case:
        cells, labels = case["cells"], case["parameters"][:, 10]
        triangles, surface_ids = case["triangles"], case["surface_ids"]
    if (
        cells.dtype.kind not in "iu"
        or cells.ndim != 2
        or cells.shape[1] != 4
        or not len(cells)
        or cells.min() < 0
        or cells.max() >= len(reference)
        or labels.shape != (len(cells),)
        or not np.isfinite(labels).all()
        or np.any(labels != labels.astype(int))
    ):
        raise ValueError("Invalid native tetrahedral identities or material labels")
    source_ids = np.flatnonzero(surface_ids == 131)
    source = triangles[source_ids]
    if (
        source.dtype.kind not in "iu"
        or source.ndim != 2
        or source.shape[1] != 3
        or not len(source)
        or source.min() < 0
        or source.max() >= len(reference)
    ):
        raise ValueError("Invalid LV source boundary topology")
    if len(np.unique(np.sort(source, axis=1), axis=0)) != len(source):
        raise ValueError("Duplicate LV cavity source faces")
    owners = _owners(cells, labels.astype(int), source, len(reference))
    if not set(owners).issubset({31, 35, 37}) or not np.any(owners == 31):
        raise ValueError("LV source owners must distinguish wall31 and AV35/MV37 caps")
    wall, wall_ids = source[owners == 31], source_ids[owners == 31]
    cap_edges = {}
    for face, label in zip(source[owners != 31], owners[owners != 31], strict=True):
        for i, j in ((0, 1), (1, 2), (2, 0)):
            cap_edges.setdefault(tuple(sorted((int(face[i]), int(face[j])))), set()).add(int(label))
    result = {
        "time_s": times.copy(),
        "lv_volume_ml": volumes.copy(),
        "node_count": np.array(len(reference), dtype=np.int64),
    }
    view_info, lengths = {}, np.empty((len(times), len(VIEWS)))
    contours = []
    for name in VIEWS:
        plane = _plane(metadata["planes"][name])
        selected, info = _contour(reference, wall, wall_ids, cap_edges, plane)
        result.update({f"{name}_{key}": value for key, value in selected.items()})
        contours.append(selected)
        view_info[name] = {
            **info,
            "plane": {key: value.tolist() for key, value in plane.items()},
            "material_points": len(selected["edge_node_ids"]),
            "segments": len(selected["segments"]),
        }
    for index in range(len(times)):
        # Read each native pose once, including when arrays is a lazy cache mapping.
        position = np.asarray(arrays[f"frame/{index}/position_mm"])
        if position.shape != reference.shape:
            raise ValueError("Strain histories must preserve native node identity")
        for column, selected in enumerate(contours):
            edges, weights, segments = (
                selected[key] for key in ("edge_node_ids", "edge_weights", "segments")
            )
            points = (position[edges] * weights[..., None]).sum(1)
            if not np.isfinite(points).all():
                raise ValueError("Nonfinite tracked LV material points")
            lengths[index, column] = np.linalg.norm(
                points[segments[:, 1]] - points[segments[:, 0]], axis=1
            ).sum()
    reference_lengths = lengths[reference_index].copy()
    if np.any(reference_lengths <= 0):
        raise ValueError("Positive reference contour lengths required")
    result.update(
        length_mm=lengths,
        reference_length_mm=reference_lengths,
        strain_percent=100 * (lengths / reference_lengths - 1),
    )
    info = {
        "schema": SCHEMA,
        "views": list(VIEWS),
        "strain_units": "%",
        "length_units": "mm",
        "definition": DEFINITION,
        "reference_index": reference_index,
        "reference_time_s": float(times[reference_index]),
        "reference_lv_volume_ml": float(volumes[reference_index]),
        "reference_label": REFERENCE_LABEL,
        "sign_convention": "Negative means shortening; no clipping or forced physiological sign",
        "case_path": str(Path(case_path).resolve()),
        "case_identity": case_identity,
        "case_identity_scope": "Caller-provided identity; no large case rehash by this builder",
        "source_bundle_archive_sha256": metadata.get("archive_sha256"),
        "view_details": view_info,
        "surface_id": 131,
        "wall_owner_label": 31,
        "excluded_cap_owner_labels": [35, 37],
        "limitations": (
            "Material contour-length approximation, not clinical GLS or fibre strain. "
            "A3C may end at AV and MV rims. Fixed reference intersections advect "
            "in 3D; no Eulerian re-slicing or temporal interpolation."
        ),
    }
    validate_longitudinal_strain(info, result, frame_times_s=times)
    for value in result.values():
        value.setflags(write=False)
    return info, result


def validate_longitudinal_strain(info, arrays, *, frame_times_s=None):
    """Validate a numeric sidecar, its fixed reference and exact native clock binding."""
    if (
        info.get("schema") != SCHEMA
        or info.get("views") != list(VIEWS)
        or info.get("strain_units") != "%"
        or info.get("length_units") != "mm"
        or info.get("definition") != DEFINITION
        or info.get("reference_label") != REFERENCE_LABEL
        or info.get("surface_id") != 131
        or info.get("wall_owner_label") != 31
        or info.get("excluded_cap_owner_labels") != [35, 37]
    ):
        raise ValueError("Unsupported longitudinal strain definition or units")
    for value in arrays.values():
        if (
            not isinstance(value, np.ndarray)
            or value.dtype.kind not in "fiu"
            or not np.isfinite(value).all()
        ):
            raise ValueError("Strain sidecar arrays must be finite real numeric arrays")
    details = info.get("view_details")
    if not isinstance(details, dict) or any(name not in details for name in VIEWS):
        raise ValueError("All reference view definitions are required")
    times = np.asarray(arrays["time_s"])
    if (
        times.ndim != 1
        or not len(times)
        or not np.isfinite(times).all()
        or np.any(np.diff(times) <= 0)
    ):
        raise ValueError("Strain sidecar clock must be finite and strictly increasing")
    if frame_times_s is not None and not np.array_equal(times, frame_times_s):
        raise ValueError("Strain sidecar does not match native frame clocks")
    length, strain, volume = (
        arrays[key] for key in ("length_mm", "strain_percent", "lv_volume_ml")
    )
    if (
        length.shape != (len(times), 3)
        or strain.shape != length.shape
        or volume.shape != times.shape
        or not np.isfinite(length).all()
        or not np.isfinite(strain).all()
        or not np.isfinite(volume).all()
        or np.any(length <= 0)
        or np.any(volume <= 0)
    ):
        raise ValueError("Invalid strain/length/volume history")
    index = info.get("reference_index")
    if (
        type(index) is not int
        or index != int(np.argmax(volume))
        or info.get("reference_time_s") != float(times[index])
        or info.get("reference_lv_volume_ml") != float(volume[index])
    ):
        raise ValueError("Strain maximum-volume reference changed")
    reference = arrays["reference_length_mm"]
    if (
        reference.shape != (3,)
        or not np.array_equal(reference, length[index])
        or not np.allclose(strain, 100 * (length / reference - 1), rtol=0, atol=1e-10)
        or np.any(strain[index] != 0)
    ):
        raise ValueError("Strain does not retain its immutable reference/formula")
    count = np.asarray(arrays["node_count"])
    if count.shape != () or count.dtype.kind not in "iu" or count < 1:
        raise ValueError("Invalid source node count")
    for column, name in enumerate(VIEWS):
        edges, weights, segments, points, labels, faces = (
            arrays[f"{name}_{key}"]
            for key in (
                "edge_node_ids",
                "edge_weights",
                "segments",
                "reference_points_mm",
                "endpoint_cap_labels",
                "source_face_ids",
            )
        )
        n = len(edges)
        if (
            edges.shape != (n, 2)
            or n < 2
            or edges.dtype.kind not in "iu"
            or np.any(edges < 0)
            or np.any(edges >= count)
            or np.any(edges[:, 0] >= edges[:, 1])
            or len(np.unique(edges, axis=0)) != n
        ):
            raise ValueError("Invalid immutable material edge identities")
        if (
            weights.shape != edges.shape
            or not np.isfinite(weights).all()
            or np.any(weights <= 0)
            or np.any(weights >= 1)
            or not np.allclose(weights.sum(1), 1, rtol=0, atol=1e-12)
        ):
            raise ValueError("Invalid material edge interpolation weights")
        expected = np.column_stack((np.arange(n - 1), np.arange(1, n)))
        if (
            segments.dtype.kind not in "iu"
            or not np.array_equal(segments, expected)
            or faces.shape != (n - 1,)
            or faces.dtype.kind not in "iu"
            or np.any(faces < 0)
            or len(np.unique(faces)) != len(faces)
        ):
            raise ValueError("Material contour is not a simple immutable chain")
        if (
            points.shape != (n, 3)
            or not np.isfinite(points).all()
            or labels.shape != (2,)
            or labels.dtype.kind not in "iu"
            or not np.isin(labels, [35, 37]).all()
        ):
            raise ValueError("Invalid reference material points or basal endpoints")
        if not np.isclose(
            np.linalg.norm(np.diff(points, axis=0), axis=1).sum(),
            reference[column],
            rtol=1e-12,
            atol=1e-10,
        ):
            raise ValueError("Reference material geometry and contour length differ")
        detail = details[name]
        if detail["endpoint_cap_labels"] != labels.tolist() or detail.get("endpoint_names") != [
            "AV" if label == 35 else "MV" for label in labels
        ]:
            raise ValueError("Endpoint convention changed")
        edge_reference = arrays[f"{name}_reference_edge_positions_mm"]
        if edge_reference.shape != (n, 2, 3) or not np.allclose(
            (edge_reference * weights[..., None]).sum(1), points, rtol=0, atol=1e-10
        ):
            raise ValueError("Material interpolation no longer matches reference points")
        if detail.get("material_points") != n or detail.get("segments") != n - 1:
            raise ValueError("Recorded material chain counts changed")
        plane = _plane(detail["plane"])
        if np.any(np.abs((points - plane["origin"]) @ plane["normal"]) > 1e-8):
            raise ValueError("Material reference points left the recorded reference plane")


def save_longitudinal_strain(path, info, arrays):
    """Save a small immutable JSON/NPZ sidecar; never overwrite earlier evidence."""
    path = Path(path)
    archive = path.with_suffix(".npz")
    if path.suffix != ".json" or path.exists() or archive.exists():
        raise ValueError("Fresh .json/.npz strain sidecar paths required")
    validate_longitudinal_strain(info, arrays)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(archive, **arrays)
    record = {
        **info,
        "archive": archive.name,
        "archive_sha256": hashlib.sha256(archive.read_bytes()).hexdigest(),
    }
    path.write_text(json.dumps(record, indent=2, allow_nan=False) + "\n")
    return path


def load_longitudinal_strain(path, *, frame_times_s=None, source_bundle_archive_sha256=None):
    """Load verified small numeric sidecars without pickle or history interpolation."""
    path = Path(path)
    info = json.loads(path.read_text())
    name = Path(info["archive"])
    if name.is_absolute() or len(name.parts) != 1:
        raise ValueError("Strain archive must be a local filename")
    archive = path.parent / name
    if hashlib.sha256(archive.read_bytes()).hexdigest() != info["archive_sha256"]:
        raise ValueError("Strain sidecar archive changed")
    if (
        source_bundle_archive_sha256 is not None
        and info.get("source_bundle_archive_sha256") != source_bundle_archive_sha256
    ):
        raise ValueError("Strain sidecar source bundle differs")
    with np.load(archive, allow_pickle=False) as saved:
        arrays = {key: saved[key] for key in saved.files}
    validate_longitudinal_strain(info, arrays, frame_times_s=frame_times_s)
    for value in arrays.values():
        value.setflags(write=False)
    return info, arrays
