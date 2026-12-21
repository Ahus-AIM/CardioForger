"""Temporally regularize point identities under exact current-section constraints."""

import json
from pathlib import Path

import numpy as np


def acceleration_penalty(times, span_s):
    times = np.asarray(times, float)
    dt = np.diff(times)
    if np.any(dt <= 0):
        raise ValueError("Tracking clocks must increase strictly")
    derivative = np.zeros((max(len(times) - 2, 0), len(times)))
    for i in range(len(times) - 2):
        derivative[i, i : i + 3] = (
            2
            * np.array([1 / dt[i], -1 / dt[i] - 1 / dt[i + 1], 1 / dt[i + 1]])
            / (dt[i] + dt[i + 1])
        )
    return span_s**4 * (derivative.T @ derivative)


def regularize_trajectory(points, times, confidence, *, span_s=0.015, huber_m=0.0007):
    """Robust nonperiodic acceleration fit; preserve affine motion and missing runs."""
    shape = points.shape
    values = np.asarray(points).reshape(len(times), -1, 3)
    weights = np.asarray(confidence, float).reshape(len(times), -1)
    output = np.full_like(values, np.nan)
    for point in range(values.shape[1]):
        finite = np.isfinite(values[:, point]).all(-1)
        changes = np.diff(np.r_[False, finite, False].astype(int))
        for start, end in zip(
            np.flatnonzero(changes == 1), np.flatnonzero(changes == -1), strict=True
        ):
            y = values[start:end, point]
            if end - start < 3:
                output[start:end, point] = y
                continue
            penalty = acceleration_penalty(times[start:end], span_s)
            base = np.maximum(weights[start:end, point], 0.02)
            weight = base.copy()
            for _ in range(6):
                fit = np.linalg.solve(penalty + np.diag(weight), weight[:, None] * y)
                residual = np.linalg.norm(fit - y, axis=-1)
                weight = base * np.minimum(1, huber_m / np.maximum(residual, 1e-12))
            output[start:end, point] = fit
    return output.reshape(shape)


def constrain_trajectory(
    raw, times, confidence, project, *, valve=False, span_s=0.015, assignment_span_s=0.025
):
    """Every accepted output comes from the current frame's actual tissue support."""
    fitted = regularize_trajectory(raw, times, confidence, span_s=span_s)
    output = np.full_like(raw, np.nan)
    residual = np.full(raw.shape[:-1], np.nan)
    for i in range(len(times)):
        if np.isfinite(fitted[i]).all():
            output[i] = project(i, fitted[i])
            residual[i] = np.linalg.norm(output[i] - fitted[i], axis=-1)
    if valve:
        # Coordinate minimization on the same constrained objective. World-space
        # nearest projection alone can hop between folds of a moving leaflet.
        # Neighboring times participate in each assignment, keeping point IDs.
        finite = np.isfinite(output).all(tuple(range(1, output.ndim)))
        changes = np.diff(np.r_[False, finite, False].astype(int))
        for start, end in zip(
            np.flatnonzero(changes == 1), np.flatnonzero(changes == -1), strict=True
        ):
            penalty = acceleration_penalty(times[start:end], assignment_span_s)
            weight = np.maximum(np.asarray(confidence[start:end], float), 0.02)
            for sweep in range(30):
                order = range(end - start) if sweep % 2 == 0 else range(end - start - 1, -1, -1)
                for j in order:
                    i = start + j
                    diagonal = penalty[j, j]
                    neighbours = np.einsum("j,jpi->pi", penalty[j], output[start:end])
                    target = (weight[j, :, None] * raw[i] - neighbours + diagonal * output[i]) / (
                        weight[j, :, None] + diagonal
                    )
                    output[i] = project(i, target)
                    residual[i] = np.linalg.norm(output[i] - target, axis=-1)
    else:
        fitted = regularize_trajectory(output, times, np.ones(output.shape[:-1]), span_s=span_s)
        for i in range(len(times)):
            if np.isfinite(fitted[i]).all():
                output[i] = project(i, fitted[i])
                residual[i] = np.linalg.norm(output[i] - fitted[i], axis=-1)
    return output, residual


def smooth_inplane(request_path, references):
    """Revise existing 2D references, preserving their unsmoothed arrays verbatim."""
    from cardioforger.components.echo_inplane_trackers import _project
    from cardioforger.core.beat_record import BeatRecord
    from cardioforger.core.hashing import file_sha256
    from cardioforger.imaging.publication import require_scanner_result
    from cardioforger.imaging.us.ground_truth import cartesian_geometry
    from cardioforger.imaging.us.protocol import USProbe, USProtocol

    references = Path(references)
    path = references / "contours.json"
    document = json.loads(path.read_text())
    request = json.loads(Path(request_path).read_text())
    if file_sha256(request_path) != document["request_sha256"]:
        raise ValueError("Temporal correction belongs to another scanner request")
    case_path = Path(request["source"]["case"]) / "case.npz"
    if file_sha256(case_path) != document["case_sha256"]:
        raise ValueError("Temporal correction requires the original native case")
    folder = require_scanner_result(request["output"]["directory"], request["jobs"][0]["id"])
    if folder.resolve() != Path(document["scanner"]).resolve():
        raise ValueError("Temporal correction and references have different scanner receipts")
    if document.get("inplane", {}).get("temporal_regularization", {}).get("version") == 3:
        with np.load(references / "material-contours.npz") as data:
            return {k: data[k] for k in data.files}, document["inplane"]
    metadata = json.loads((folder / "metadata.json").read_text())
    probe = USProbe(**metadata["probe"]["pose"])
    protocol = USProtocol.from_dict(metadata["protocol"])
    x, z, _, sector = cartesian_geometry(protocol, probe)
    pixel_m = max(abs(x[1] - x[0]), abs(z[1] - z[0]))
    with np.load(references / "material-contours.npz") as data:
        arrays = {k: data[k] for k in data.files}
    record = BeatRecord.open(request["source"]["run"])
    with np.load(Path(request["source"]["case"]) / "case.npz") as data:
        case = {k: data[k] for k in ("cells", "parameters", "triangles", "surface_ids")}
    arrays, report = smooth_sections(
        record,
        case,
        probe,
        arrays,
        document["inplane"],
        lambda xyz, components: _project(xyz, components, probe, protocol, x, z, sector),
        pixel_m,
    )
    temp = references / "material-contours.smooth.npz"
    np.savez_compressed(temp, **arrays)
    temp.replace(references / "material-contours.npz")
    path.write_text(json.dumps(document, indent=2) + "\n")
    return arrays, report


def smooth_sections(record, case, probe, arrays, report, projector, pixel_m):
    """Shared temporal regularization with scanner-specific pixel projection."""
    from cardioforger.components.echo_inplane_trackers import (
        TetraLocator,
        _topology,
        apparent_strains,
        closest_on_segments,
        locate_tetrahedra,
        plane_segments,
    )
    from cardioforger.components.echo_strain_dataset import CHAMBERS
    from cardioforger.components.echo_tracker_geometry import (
        LocalMotionBlend,
        curve_connectivity,
        leaflet_coverage,
    )

    for key in list(arrays):
        if key.startswith("inplane_"):
            raw_key = "unregularized_" + key
            if raw_key in arrays:
                arrays[key] = arrays[raw_key].copy()
            else:
                arrays[raw_key] = arrays[key].copy()
    myo, boundary, chamber_faces = _topology(case)
    times = arrays["geometry_time_s"]
    geometry = []
    for time in times:
        index = int(np.argmin(abs(record.times - time)))
        if abs(record.times[index] - time) > 1e-9:
            raise ValueError("Temporal constraints require exact accepted states")
        frame = record.frame(index)
        position = np.asarray(frame.position, float)
        geometry.append(
            {
                "frame": frame,
                "position": position,
                "locator": TetraLocator(position, myo),
                "motion": LocalMotionBlend(position, myo),
            }
        )
    reference = int(np.argmin(abs(times - arrays["reference_time_s"])))
    for entity, summary in report["entities"].items():
        chamber = entity in CHAMBERS
        prefix = "inplane_" + entity + "_"
        raw = arrays[prefix + "points_world_m"].copy()
        curves, tissues = [], []
        coverage_support = [{} for _ in times]
        valve_context = None
        if not chamber:
            name = entity.removeprefix("valve_").rsplit("_leaflet_", 1)[0]
            leaflet = int(entity.rsplit("_", 1)[1])
            shell = record.static.shells[name]
            faces = shell.triangles[shell.leaflet == leaflet]
            valve_context = (name, shell, leaflet)
        for row in geometry:
            if chamber:
                curves.append(plane_segments(row["position"], chamber_faces[entity], probe))
                tissues.append(plane_segments(row["position"], boundary, probe))
            else:
                vertices = getattr(row["frame"], f"shell_{name}_position_m")
                curves.append(plane_segments(vertices, faces, probe))

        def project_frame(
            i,
            predicted,
            *,
            curves=curves,
            tissues=tissues,
            chamber=chamber,
            valve_context=valve_context,
            prefix=prefix,
            coverage_support=coverage_support,
        ):
            if not len(curves[i]["xyz"]):
                return np.full_like(predicted, np.nan)
            if not chamber:
                name, shell, leaflet = valve_context
                return leaflet_coverage(
                    predicted,
                    getattr(geometry[i]["frame"], f"shell_{name}_position_m"),
                    shell.triangles,
                    np.flatnonzero(shell.leaflet == leaflet),
                    probe,
                    arrays[prefix + "component_id"][i],
                    support=coverage_support[i],
                )
            result = predicted.copy()
            result[:, 0] = closest_on_segments(predicted[:, 0], curves[i])[0]
            result[:, -1] = closest_on_segments(predicted[:, -1], tissues[i])[0]
            row = geometry[i]
            flat = result.reshape(-1, 3)
            nodes, _ = locate_tetrahedra(
                flat, row["position"], myo, allow_missing=True, locator=row["locator"]
            )
            missing = nodes[:, 0] < 0
            if missing.any():
                flat[missing] = closest_on_segments(flat[missing], tissues[i])[0]
            return result

        output, residual = constrain_trajectory(
            raw,
            times,
            arrays[prefix + "tracking_reliable"],
            project_frame,
            valve=not chamber,
            span_s=0.015,
        )
        if chamber:
            # Boundary features need the same bidirectional assignment as valve
            # curves: a final nearest projection can otherwise switch wall folds.
            def project_boundary(i, predicted, *, curves=curves, tissues=tissues):
                if not len(curves[i]["xyz"]):
                    return np.full_like(predicted, np.nan)
                result = predicted.reshape(30, 2, 3).copy()
                result[:, 0] = closest_on_segments(result[:, 0], curves[i])[0]
                result[:, 1] = closest_on_segments(result[:, 1], tissues[i])[0]
                return result.reshape(-1, 3)

            boundary_raw = raw[:, :, [0, -1]].reshape(len(times), -1, 3)
            boundary_confidence = arrays[prefix + "tracking_reliable"][:, :, [0, -1]]
            boundary_output, boundary_residual = constrain_trajectory(
                boundary_raw,
                times,
                boundary_confidence.reshape(len(times), -1),
                project_boundary,
                valve=True,
                span_s=0.015,
                assignment_span_s=0.025,
            )
            output[:, :, [0, -1]] = boundary_output.reshape(len(times), 30, 2, 3)
            residual[:, :, [0, -1]] = boundary_residual.reshape(len(times), 30, 2)
        node_count = 4 if chamber else 3
        nodes = np.full((*raw.shape[:-1], node_count), -1, int)
        weights = np.full(nodes.shape, np.nan)
        if chamber:
            motion_nodes = np.full((*raw.shape[:-1], geometry[0]["motion"].count), -1, int)
            motion_weights = np.full(motion_nodes.shape, np.nan)
        finite = np.isfinite(output).all(-1)
        for i, row in enumerate(geometry):
            if not finite[i].all():
                continue
            if chamber:
                n, w = locate_tetrahedra(
                    output[i].reshape(-1, 3),
                    row["position"],
                    myo,
                    allow_missing=True,
                    locator=row["locator"],
                )
                nodes[i], weights[i] = n.reshape(30, 5, 4), w.reshape(30, 5, 4)
                reconstructed = np.einsum("ijk,ijkl->ijl", weights[i], row["position"][nodes[i]])
                mn, mw = row["motion"].attach(output[i].reshape(-1, 3))
                motion_nodes[i], motion_weights[i] = mn.reshape(30, 5, -1), mw.reshape(30, 5, -1)
            else:
                output[i], chosen, alpha = closest_on_segments(output[i], curves[i])
                nodes[i] = faces[curves[i]["faces"][chosen]]
                weights[i] = (1 - alpha[:, None]) * curves[i]["weights"][chosen, 0] + alpha[
                    :, None
                ] * curves[i]["weights"][chosen, 1]
                vertices = getattr(row["frame"], f"shell_{name}_position_m")
                reconstructed = np.einsum("ij,ijk->ik", weights[i], vertices[nodes[i]])
            error = np.linalg.norm(reconstructed - output[i], axis=-1)
            finite[i] &= np.isfinite(error) & (error < 1e-8)
        components = arrays[prefix + "component_id"]
        if not chamber:
            # Point IDs remain persistent, but entering slice components can
            # interleave IDs. Drawing ID-adjacent edges then loses whole pieces
            # or cuts across folds. Keep explicit per-frame geometric ordering.
            order, connected = curve_connectivity(components)
            arrays[prefix + "curve_order"] = order
            arrays[prefix + "curve_connected_rows"] = connected
        for i in range(len(times)):
            if np.isfinite(output[i]).all():
                projected = projector(output[i], components[i])
                for field in ("points_world_m", "points_xy_pixel", "points_xz_m", "in_sector"):
                    arrays[prefix + field][i] = projected[field]
        arrays[prefix + "tracking_node_ids"] = nodes
        arrays[prefix + "tracking_barycentric_weights"] = weights
        if chamber:
            arrays[prefix + "motion_node_ids"] = motion_nodes
            arrays[prefix + "motion_node_weights"] = motion_weights
        arrays[prefix + "plane_constraint_correction_m"] = residual
        arrays[prefix + "temporal_regularization_displacement_m"] = np.linalg.norm(
            output - raw, axis=-1
        )
        reliable = finite & (residual <= pixel_m)
        for axis in [1, 2] if chamber else [1]:
            duplicate = np.linalg.norm(np.diff(output, axis=axis), axis=-1) < 1e-6
            following = [slice(None)] * reliable.ndim
            following[axis] = slice(1, None)
            reliable[tuple(following)] &= ~duplicate
        arrays[prefix + "tracking_reliable"] = reliable
        # The displayed landmark is a supported tissue location even when its temporal identity is
        # ambiguous. Reliability masks flag strain; they do not make a colored on-tissue marker
        # blink or turn gray.
        arrays[prefix + "points_xy_pixel"][~finite] = np.nan
        arrays[prefix + "points_xz_m"][~finite] = np.nan
        if chamber:
            arrays.update(
                {
                    prefix + k: v
                    for k, v in apparent_strains(
                        output, reliable, arrays[prefix + "connected_rows"], reference
                    ).items()
                }
            )

        def maximum_acceleration(value):
            acceleration = np.linalg.norm(np.diff(value, n=2, axis=0), axis=-1)
            return (
                float(np.nanmax(acceleration) * 1000) if np.isfinite(acceleration).any() else None
            )

        summary.update(
            raw_maximum_second_difference_mm=maximum_acceleration(raw),
            maximum_second_difference_mm=maximum_acceleration(output),
            reliable_point_fraction=float(reliable.mean()),
            geometric_support_fraction=float(finite.mean()),
            maximum_regularization_displacement_mm=float(
                np.nanmax(np.linalg.norm(output - raw, axis=-1)) * 1000
            ),
        )
    report["temporal_regularization"] = {
        "version": 3,
        "method": (
            "robust nonperiodic acceleration fit and exact current-section constrained minimization"
        ),
        "initial_span_s": 0.015,
        "leaflet_span_s": 0.025,
        "myocardial_initial_span_s": 0.015,
        "myocardial_boundary_span_s": 0.025,
        "valve_curve_order": "explicit geometry order, separate from persistent point IDs",
        "raw_arrays_prefix": "unregularized_inplane_",
        "geometry": (
            "accepted native myocardium tetrahedra and same-leaflet triangle-plane intersections"
        ),
        "visibility": (
            "supported current-section markers remain coloured; "
            "identity reliability qualifies strain"
        ),
        "missing_sections": "never bridged; no extrapolation and no forced cycle closure",
    }
    report["tracking"] = (
        "persistent IDs with temporally regularized current-plane native-tissue attachments"
    )
    report["tracking_support"] = (
        "Exact current-section geometric support determines marker visibility. "
        "Temporal residual and "
        "coalescence masks qualify identity and matched strain; raw trajectories remain separate."
    )
    return arrays, report
