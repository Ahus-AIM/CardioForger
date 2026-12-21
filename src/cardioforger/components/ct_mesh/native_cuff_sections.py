"""Propose named cuff planes from chamber-connected source-native lumen labels.

The proposal uses the stock cut identity but samples the original native affine.
It audits local lumen support before downstream attachment and pressure-cap checks.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from itertools import pairwise
from pathlib import Path

import numpy as np
from scipy import ndimage as ndi

from cardioforger.components.ct_mesh.labels import Canon, read_nifti
from cardioforger.core.hashing import file_sha256

STRUCTURES = {
    "aorta": (Canon.AORTA, (Canon.LV,)),
    "pulmonary_artery": (Canon.PA, (Canon.RV,)),
    "pulmonary_vein": (Canon.PV, (Canon.LA,)),
    "superior_vena_cava": (Canon.SVC, (Canon.RA,)),
    "inferior_vena_cava": (Canon.IVC, (Canon.RA,)),
}
SCHEMA = "native-cuff-sections-v2"
STEP_MM = 0.5
PIXEL_MM = 0.25
HALF_WINDOW_MM = 2.0
MIN_MARGIN_MM = 5.0


@dataclass
class Section:
    mask: np.ndarray
    centre_ras_mm: np.ndarray
    area_mm2: float
    margin_mm: float
    competing_area_mm2: float
    clipped: bool


def _chamber_connected(labels, lumen, chambers):
    mask = labels == lumen
    bounds = []
    for axis in range(3):
        occupied = np.flatnonzero(mask.any(axis=tuple(i for i in range(3) if i != axis)))
        if not len(occupied):
            return None
        bounds.append(slice(max(0, occupied[0] - 1), min(mask.shape[axis], occupied[-1] + 2)))
    roi = tuple(bounds)
    structure = ndi.generate_binary_structure(3, 1)
    nearby = ndi.binary_dilation(np.isin(labels[roi], chambers), structure=structure)
    components, _ = ndi.label(mask[roi], structure=structure)
    ids = np.unique(components[nearby & mask[roi]])
    return np.isin(components, ids), np.asarray([s.start for s in roi])


def _tangent_basis(normal):
    axis = np.eye(3)[np.argmin(np.abs(normal))]
    u = np.cross(normal, axis)
    u /= np.linalg.norm(u)
    return u, np.cross(normal, u)


def _iou(first, second):
    return float(np.count_nonzero(first & second) / np.count_nonzero(first | second))


def _profile(labels, lumen, connected, inverse, centre, normal, radius, offsets):
    mask, start = connected
    u, v = _tangent_basis(normal)
    grid = PIXEL_MM * np.arange(-np.ceil(radius / PIXEL_MM), np.ceil(radius / PIXEL_MM) + 1)
    xyz = grid[:, None, None] * u + grid[None, :, None] * v
    to_index = inverse[:3, :3]
    zero_index = centre @ to_index.T + inverse[:3, 3]
    xy_index = xyz @ to_index.T + zero_index
    normal_index = normal @ to_index.T
    # An affine may rotate or shear the scan; row norms convert each index-face distance to mm.
    index_per_mm = np.linalg.norm(to_index, axis=1)
    face = np.asarray(labels.shape) - 0.5
    sections = []
    distance_sq = np.sum(xyz**2, axis=-1)
    # Both masks share the same in-scan crop, including disconnected competitors.
    region = labels[tuple(map(slice, start, start + mask.shape))]
    connectivity = ndi.generate_binary_structure(2, 2)
    for offset in offsets:
        ijk = xy_index + offset * normal_index
        local = np.floor(ijk + 0.5).astype(np.intp) - start
        i, j, k = np.moveaxis(local, -1, 0)
        inside = (
            (i >= 0)
            & (i < mask.shape[0])
            & (j >= 0)
            & (j < mask.shape[1])
            & (k >= 0)
            & (k < mask.shape[2])
        )
        indices = tuple(local[inside].T)
        plane = np.zeros_like(inside)
        plane[inside] = mask[indices]
        if not plane.any():
            sections.append(None)
            continue
        source_plane = np.zeros_like(inside)
        source_plane[inside] = region[indices] == lumen
        components, count = ndi.label(source_plane, structure=connectivity)
        hist = np.bincount(components.ravel())
        nearest = np.argmin(np.where(plane, distance_sq, np.inf))
        loc = np.unravel_index(nearest, plane.shape)
        # Refuse a nearby disjoint lumen if the named axis misses its expected section by >2 mm.
        if np.linalg.norm(xyz[loc]) > 2.0:
            sections.append(None)
            continue
        index = components[loc]
        selected = components == index
        distances = np.minimum(ijk[selected] + 0.5, face - ijk[selected]) / index_per_mm
        # Record sections close enough to interact with the cut wall. Count the entire
        # competing component once, even if only its near edge enters the local corridor.
        competing_area = 0.0
        if count > 1:
            corridor = ndi.binary_dilation(selected, iterations=round(3.0 / PIXEL_MM))
            competitors = np.unique(components[corridor & source_plane & ~selected])
            competing_area = np.max(hist[competitors], initial=0) * PIXEL_MM**2
        sections.append(
            Section(
                selected,
                centre + offset * normal + xyz[selected].mean(axis=0),
                float(hist[index] * PIXEL_MM**2),
                float(distances.min()),
                float(competing_area),
                bool(selected[[0, -1], :].any() or selected[:, [0, -1]].any()),
            )
        )
    return sections


def _candidates(labels, lumen, connected, inverse, centre, normal, radius, offsets, frame):
    sections = _profile(labels, lumen, connected, inverse, centre, normal, radius, offsets)
    window_half = round(HALF_WINDOW_MM / STEP_MM)
    # Adjacent windows overlap by all but one slice.
    overlaps = [
        _iou(a.mask, b.mask) if a is not None and b is not None else 0.0
        for a, b in pairwise(sections)
    ]
    candidates = []
    for idx in range(window_half, len(sections) - window_half):
        window = sections[idx - window_half : idx + window_half + 1]
        if any(section is None or section.clipped for section in window):
            continue
        chosen = sections[idx]
        areas = [section.area_mm2 for section in window]
        margin = min(section.margin_mm for section in window)
        iou = min(overlaps[idx - window_half : idx + window_half])
        competitor = max(section.competing_area_mm2 for section in window)
        if margin < MIN_MARGIN_MM or iou < 0.7 or min(areas) / max(areas) < 0.72:
            continue
        if competitor > max(4.0, 0.20 * min(areas)) or min(areas) < 4.0:
            continue
        candidates.append(
            {
                "frame": frame,
                "offset_mm": float(offsets[idx]),
                "centre_ras_mm": chosen.centre_ras_mm.tolist(),
                "normal_ras": normal.tolist(),
                "area_mm2": chosen.area_mm2,
                "area_range_mm2": [min(areas), max(areas)],
                "scan_margin_mm": margin,
                "adjacent_section_iou_min": iou,
                "competing_lumen_area_max_mm2": competitor,
            }
        )
    return candidates


def propose_cuffs(labels: np.ndarray, affine: np.ndarray, target: dict) -> dict:
    """Return one proposal or explicit refusal per named stock cut."""
    inverse = np.linalg.inv(affine)
    origin = np.asarray(target["origin_ras_mm"])
    output = []
    for name, (lumen, chambers) in STRUCTURES.items():
        cuts = [(i, cut) for i, cut in enumerate(target["cuts"]) if cut["name"] == name]
        if not cuts:
            output.append({"structure": name, "cut_index": None, "status": "missing_stock_cut"})
            continue
        connected = _chamber_connected(labels, lumen, chambers)
        for i, cut in cuts:
            result = {"structure": name, "cut_index": i}
            output.append(result)
            if connected is None or not connected[0].any():
                result["status"] = "no_chamber_connected_native_lumen"
                continue
            normal = np.array(cut["normal"], dtype=float)
            normal /= np.linalg.norm(normal)
            centre = origin + cut["centre_mm"]
            radius = np.clip(1.8 * cut["lumen_radius_mm"] + 4, 12.0, 45.0)
            # The default cut can be too close to the border. Search upstream while retaining
            # the original direction and never crossing the vascular origin of a thin PV stub.
            upstream_mm = min(float(cut.get("cut_distance_mm", 22)), 22.0)
            outward_mm = 8.0 if lumen == Canon.PV else 0.0
            candidates = _candidates(
                labels,
                lumen,
                connected,
                inverse,
                centre,
                normal,
                radius,
                np.arange(-upstream_mm, outward_mm + HALF_WINDOW_MM + STEP_MM, STEP_MM),
                "stock_cut",
            )
            if candidates:
                candidate = min(
                    candidates, key=lambda item: (abs(item["offset_mm"]), item["offset_mm"])
                )
            elif name == "pulmonary_artery" and (valve := target["orifices"].get("pulmonary")):
                normal = np.array(valve["normal"], dtype=float)
                normal /= np.linalg.norm(normal)
                candidates = _candidates(
                    labels,
                    lumen,
                    connected,
                    inverse,
                    origin + valve["centre"],
                    normal,
                    radius,
                    np.arange(0, upstream_mm + STEP_MM, STEP_MM),
                    "pulmonary_valve",
                )
                # Use the first proximal interval. A long line from the valve can
                # enter a branch after departing the curved main pulmonary trunk.
                candidate = next(iter(candidates), None)
            else:
                candidate = None
            result.update(
                status="source_supported" if candidate else "no_complete_isolated_window",
                candidate=candidate,
            )
    output.sort(key=lambda result: (result["cut_index"] is None, result["cut_index"] or 0))
    return {
        "schema": SCHEMA,
        "in_plane_spacing_mm": PIXEL_MM,
        "section_spacing_mm": STEP_MM,
        "window_half_length_mm": HALF_WINDOW_MM,
        "required_source_margin_mm": MIN_MARGIN_MM,
        "competing_lumen_corridor_mm": 3.0,
        "cuffs": output,
    }


def _junction_plane(points, cap_centre):
    """Estimate a section from unordered extension-root nodes, never from cap triangles."""
    points = np.asarray(points, dtype=float)
    if points.ndim != 2 or points.shape[1] != 3 or len(points) < 3 or not np.isfinite(points).all():
        return None
    centre = points.mean(0)
    _, singular, basis = np.linalg.svd(points - centre, full_matrices=False)
    if singular[1] <= 1e-8:
        return None
    normal = basis[-1]
    delta = cap_centre - centre
    if normal @ delta < 0:
        normal = -normal
    radius = np.linalg.norm((points - centre) @ basis[:2].T, axis=1).mean()
    return {
        "centre_lps_mm": centre.tolist(),
        "normal_lps": normal.tolist(),
        "estimated_radius_mm": float(radius),
        "plane_rms_mm": float(singular[-1] / np.sqrt(len(points))),
        "distance_to_pressure_cap_mm": float(np.linalg.norm(delta)),
    }


def fitted_outlet_windows(
    labels: np.ndarray, affine: np.ndarray, vessels: dict, *, junctions_lps_mm=None
) -> dict:
    """Only actual pressure caps populate outlets. Junctions diagnose extension placement."""
    inverse = np.linalg.inv(affine)
    offsets = np.arange(-HALF_WINDOW_MM, HALF_WINDOW_MM + STEP_MM, STEP_MM)
    lps_to_ras = np.array([-1.0, -1.0, 1.0])
    connected_by_structure = {}

    def measure(structure, centre, normal, radius, frame):
        lumen, chambers = STRUCTURES[structure]
        if structure not in connected_by_structure:
            connected_by_structure[structure] = _chamber_connected(labels, lumen, chambers)
        connected = connected_by_structure[structure]
        if connected is None or not connected[0].any():
            return {"status": "no_chamber_connected_native_lumen", "window": None}
        windows = _candidates(
            labels,
            lumen,
            connected,
            inverse,
            centre * lps_to_ras,
            normal * lps_to_ras,
            np.clip(1.8 * radius + 4, 12.0, 45.0),
            offsets,
            frame,
        )
        # The same nine sections for each plane. No search or fallback to a nearby section.
        assert len(windows) <= 1
        return {
            "status": "source_supported" if windows else f"no_complete_isolated_window_at_{frame}",
            "window": windows[0] if windows else None,
        }

    outlets = {}
    junctions = {}
    for name, port in vessels.items():
        structure = port.get("target_cut_name")
        report = {"cut_index": port["target_cut_index"], "structure": structure, "window": None}
        outlets[name] = report
        if port["source_support"] != "matched_named_target_cut" or structure not in STRUCTURES:
            report["status"] = "missing_named_target_cut"
            continue
        centre = np.asarray(port["centre_lps_mm"], dtype=float)
        normal = np.asarray(port["normal_lps"], dtype=float)
        area = float(port["area_mm2"])
        if (
            centre.shape != (3,)
            or not np.isfinite(centre).all()
            or normal.shape != (3,)
            or not np.isclose(np.linalg.norm(normal), 1.0)
            or not np.isfinite(area)
            or area <= 0
        ):
            report["status"] = "invalid_fitted_cap_plane"
            continue
        report.update(measure(structure, centre, normal, np.sqrt(area / np.pi), "fitted_cap"))
        if junctions_lps_mm is not None and name in junctions_lps_mm:
            plane = _junction_plane(junctions_lps_mm[name], centre)
            if plane is None:
                junctions[name] = {"status": "invalid_junction_plane", "window": None}
                continue
            junctions[name] = {
                **plane,
                **measure(
                    structure,
                    np.asarray(plane["centre_lps_mm"]),
                    np.asarray(plane["normal_lps"]),
                    plane["estimated_radius_mm"],
                    "extension_root",
                ),
            }
    result = {
        "schema": "fitted-pressure-outlet-native-lumen-v2",
        "window_half_length_mm": HALF_WINDOW_MM,
        "required_source_margin_mm": MIN_MARGIN_MM,
        "outlets": outlets,
    }
    if junctions_lps_mm is not None:
        result["extension_root_diagnostics"] = junctions
    return result


def disk_attenuation(ct, triangles_lps_mm):
    """Area-weighted native CT on the actual triangles, including warped caps.

    A lumen window at the cap center does not establish support at its edges.
    Report HU descriptively for independent review. Never infer acceptance from HU.
    """
    from .morph_target import LPS

    faces = np.asarray(triangles_lps_mm, float)
    if not len(faces):
        return {"status": "missing_disk"}
    u, v = faces[:, 1] - faces[:, 0], faces[:, 2] - faces[:, 0]
    area = 0.5 * np.linalg.norm(np.cross(u, v), axis=1)
    if not np.isfinite(area).all() or (area <= 0).any():
        return {"status": "invalid_disk"}
    if ct.affine_source not in ("sform", "qform"):
        return {"status": "unknown_orientation"}
    slope, intercept = ct.header["scl_slope"], ct.header["scl_inter"]
    if not slope or not np.isfinite(slope):
        slope, intercept = 1.0, 0.0
    if not np.isfinite(intercept):
        return {"status": "unknown_calibration"}

    # Centroids of n squared equal-area subtriangles per facet, in both orientations.
    n = 32
    i, j = np.indices((n, n)).reshape(2, -1)
    xy = np.stack((i, j), axis=1)
    a, b = np.vstack((xy[i + j < n] + 1 / 3, xy[i + j < n - 1] + 2 / 3)).T / n
    points = faces[:, :1] + a[:, None] * u[:, None] + b[:, None] * v[:, None]
    inverse = np.linalg.inv(ct.affine)
    ijk = (points * LPS) @ inverse[:3, :3].T + inverse[:3, 3]
    values = ndi.map_coordinates(
        ct.data, np.moveaxis(ijk, -1, 0), output=float, order=1, mode="constant", cval=np.nan
    )
    hu = values * slope + intercept
    weights = area / area.sum()
    valid = np.isfinite(hu)
    result = {
        "status": "measured" if valid.all() else "incomplete_coverage",
        "area_mm2": float(area.sum()),
        "sampled_fraction": float(weights @ valid.mean(axis=1)),
    }
    if valid.all():
        for threshold in (-300, 0):
            result[f"fraction_below_{threshold}_hu"] = float(
                weights @ (hu < threshold).mean(axis=1)
            )
    return result


def verify_fitted_outlets(
    native_labels: Path, vessels: dict, output: Path, *, junctions_lps_mm=None
) -> dict:
    """Save the source support report for the actual fitted pressure outlets."""
    image = read_nifti(native_labels)
    result = fitted_outlet_windows(
        image.data, image.affine, vessels, junctions_lps_mm=junctions_lps_mm
    )
    result["native_labels_sha256"] = file_sha256(native_labels)
    output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    return result


def _check_segmentation(target, digest):
    # A refined target must never silently fall back to its baseline prediction.
    segmentation = target.get("files", {}).get("segmentation")
    if segmentation is not None and segmentation.get("sha256") != digest:
        raise ValueError("native labels differ from the segmentation used to build the target")


def run(
    native_labels: Path, target_path: Path, output: Path, *, target_arrays: Path | None = None
) -> dict:
    target = json.loads(target_path.read_text())
    digest = file_sha256(native_labels)
    _check_segmentation(target, digest)
    image = read_nifti(native_labels)
    result = propose_cuffs(image.data, image.affine, target)
    result.update(
        native_labels=str(native_labels.resolve()),
        native_labels_sha256=digest,
        target=str(target_path.resolve()),
        target_sha256=file_sha256(target_path),
        target_arrays_sha256=file_sha256(target_arrays or target_path.with_name("target.npz")),
    )
    with output.open("x") as stream:
        json.dump(result, stream, indent=2)
        stream.write("\n")
    return result


def load_cuff_plan(target_dir: Path, plan_path: Path, native_labels: Path, target: dict) -> dict:
    return load_cuff_plan_files(
        target_dir / "target.json", target_dir / "target.npz", plan_path, native_labels, target
    )


def load_cuff_plan_files(
    target_path: Path, target_arrays: Path, plan_path: Path, native_labels: Path, target: dict
) -> dict:
    """Validate an explicit cuff plan before it can provide fitting anchors."""
    plan = json.loads(plan_path.read_text())
    if plan.get("schema") != SCHEMA:
        raise ValueError("unsupported native cuff plan schema")
    inputs = {
        "target_sha256": target_path,
        "target_arrays_sha256": target_arrays,
        "native_labels_sha256": native_labels,
    }
    for key, path in inputs.items():
        if plan.get(key) != file_sha256(path):
            raise ValueError(f"native cuff plan identity mismatch: {key}")
    _check_segmentation(target, plan["native_labels_sha256"])
    named = {
        idx: cut["name"] for idx, cut in enumerate(target["cuts"]) if cut["name"] in STRUCTURES
    }
    expected = {name: 4 if name == "pulmonary_vein" else 1 for name in STRUCTURES}
    if any(list(named.values()).count(name) != count for name, count in expected.items()):
        raise ValueError("native cuff fitting requires eight indexed named cuts")
    anchors = {}
    for item in plan["cuffs"]:
        idx = item["cut_index"]
        if idx in anchors or named.get(idx) != item["structure"]:
            raise ValueError(f"invalid named native cuff index: {idx}")
        if item["status"] != "source_supported":
            raise ValueError(f"native cuff fitting refused at {idx}: {item['status']}")
        candidate = item["candidate"]
        centre = np.asarray(candidate["centre_ras_mm"], dtype=float)
        normal = np.asarray(candidate["normal_ras"], dtype=float)
        area = float(candidate["area_mm2"])
        if (
            centre.shape != (3,)
            or not np.isfinite(centre).all()
            or normal.shape != (3,)
            or not np.isclose(np.linalg.norm(normal), 1.0)
            or not np.isfinite(area)
            or area <= 0.0
        ):
            raise ValueError(f"invalid native cuff plane at {idx}")
        anchors[idx] = candidate
    if anchors.keys() != named.keys():
        raise ValueError("native cuff plan does not cover the indexed named cuts")
    return anchors


def preflight(
    native_labels: Path, target_path: Path, output: Path, *, target_arrays: Path | None = None
) -> dict:
    """Check all eight source windows before fitting. Keep the plan even on refusal."""
    if output.exists():
        raise FileExistsError(f"Use a fresh outlet plan path: {output}")
    target = json.loads(target_path.read_text())
    if target["coverage"]["rejected"]:
        raise ValueError("CT target failed coverage")
    arrays = target_arrays or target_path.with_name("target.npz")
    run(native_labels, target_path, output, target_arrays=arrays)
    return load_cuff_plan_files(target_path, arrays, output, native_labels, target)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("native_labels", type=Path)
    parser.add_argument("target", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    try:
        anchors = preflight(args.native_labels, args.target, args.output)
    except (ValueError, OSError) as exc:
        parser.exit(1, f"{exc}\n")
    print(f"Verified {len(anchors)} proposed source windows. Fitted caps still require review.")


if __name__ == "__main__":
    main()
