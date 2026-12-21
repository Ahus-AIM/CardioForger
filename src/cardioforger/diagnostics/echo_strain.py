"""Tracked LV material landmarks over acquired echo; not clinical GLS."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont

from cardioforger.core.beat_record import BeatRecord
from cardioforger.diagnostics.imaging_class_video import (
    PALETTE,
    colour_classes,
    compose,
)
from cardioforger.diagnostics.imaging_videos import encode, to_uint8
from cardioforger.diagnostics.inspection_strain import _contour
from cardioforger.flow.coarse_flow_geometry import LOCAL_FACES, _keys, _owners
from cardioforger.imaging.materials import load_role_assignment
from cardioforger.imaging.parts import part_ids
from cardioforger.imaging.publication import require_scanner_result
from cardioforger.imaging.us.elevation import create_profile
from cardioforger.imaging.us.ground_truth import cartesian_geometry
from cardioforger.imaging.us.motion import saved_state_plan
from cardioforger.imaging.us.protocol import USProbe, USProtocol


def sample_material_contour(contour, triangles, count=25):
    """Equal reference arc spacing, then immutable parent-face barycentric attachment."""
    if type(count) is not int or count < 2:
        raise ValueError("At least two material landmarks required")
    xyz = contour["reference_points_mm"]
    cumulative = np.r_[0, np.cumsum(np.linalg.norm(np.diff(xyz, axis=0), axis=1))]
    if not np.isfinite(cumulative).all() or np.any(np.diff(cumulative) <= 0):
        raise ValueError("Reference contour segments must have positive finite lengths")
    target = np.linspace(0, cumulative[-1], count)
    segment = np.clip(np.searchsorted(cumulative, target, side="right") - 1, 0, len(xyz) - 2)
    alpha = (target - cumulative[segment]) / np.diff(cumulative)[segment]
    face_ids = contour["source_face_ids"][segment]
    nodes = triangles[face_ids]
    weights = np.zeros((count, 3))
    for i, (s, a) in enumerate(zip(segment, alpha, strict=True)):
        for endpoint, fraction in ((s, 1 - a), (s + 1, a)):
            for node, w in zip(
                contour["edge_node_ids"][endpoint], contour["edge_weights"][endpoint], strict=True
            ):
                index = np.flatnonzero(nodes[i] == node)
                if len(index) != 1:
                    raise ValueError("Contour segment is not on its declared parent triangle")
                weights[i, index[0]] += fraction * w
    if np.any(weights < -1e-12) or not np.allclose(weights.sum(1), 1, atol=1e-12, rtol=0):
        raise ValueError("Invalid material barycentric weights")
    return nodes, weights, face_ids


def advect(nodes, weights, positions):
    return np.einsum("ij,ijk->ik", weights, np.asarray(positions)[nodes])


def project(points, probe, protocol, x, z, sector):
    """Cartesian pixels and explicit relative elevation support, without contrast claims."""
    local = (points - probe.origin_m) @ probe.rotation().T
    spacing = [(x[-1] - x[0]) / (len(x) - 1), (z[-1] - z[0]) / (len(z) - 1)]
    pixels = (local[:, (0, 2)] - [x[0], z[0]]) / spacing
    ix, iy = np.rint(pixels).astype(int).T
    inside = (ix >= 0) & (ix < len(x)) & (iy >= 0) & (iy < len(z))
    in_sector = inside.copy()
    in_sector[inside] &= sector[iy[inside], ix[inside]]
    y, depth = torch.from_numpy(local[:, 1]), torch.from_numpy(local[:, 2])
    fundamental = create_profile(protocol)
    receive = create_profile(protocol, harmonic=protocol.harmonic)
    zero = torch.zeros_like(y)
    # Compare with the in-plane amplitude at the same depth; no arbitrary fixed slab width.
    tx = fundamental.response(y, depth) / fundamental.response(zero, depth)
    rx = receive.response(y, depth) / receive.response(zero, depth)
    relative = (tx ** (2 if protocol.harmonic > 1 else 1) * rx).numpy()
    return pixels, local[:, 1], relative, in_sector


def _reference_contour(case, positions, probe):
    source_ids = np.flatnonzero(case["surface_ids"] == 131)
    source = case["triangles"][source_ids]
    # Hollow native valve openings are named topological disks without a tissue owner.
    # They close the volume for occupancy; their rims bound the open material wall curve.
    node_count = len(positions)
    tissue_keys = np.sort(_keys(case["cells"][:, LOCAL_FACES].reshape(-1, 3), node_count))
    source_keys = _keys(source, node_count)
    multiplicity = np.searchsorted(tissue_keys, source_keys, side="right") - np.searchsorted(
        tissue_keys, source_keys, side="left"
    )
    if np.any(multiplicity > 1):
        raise ValueError("LV boundary face has multiple tissue owners")
    owned = multiplicity == 1
    owners = np.zeros(len(source), dtype=int)
    owners[owned] = _owners(
        case["cells"], case["parameters"][:, 10].astype(int), source[owned], node_count
    )
    for surface_id, label in ((171, 37), (173, 35)):
        disk = case["triangles"][case["surface_ids"] == surface_id]
        match = ~owned & np.isin(source_keys, _keys(disk, node_count))
        owners[match] = label
    if np.any(owners == 0):
        raise ValueError("Unowned LV closure face lacks an explicit native AV/MV disk identity")
    if not set(owners).issubset({31, 35, 37, 42}) or not np.any(owners == 31):
        raise ValueError("LV wall and AV/MV cap ownership required; no guessed closure curve")
    wall = np.isin(owners, (31, 42))
    cap_edges = {}
    for face, label in zip(source[~wall], owners[~wall], strict=True):
        for i, j in ((0, 1), (1, 2), (2, 0)):
            cap_edges.setdefault(tuple(sorted((int(face[i]), int(face[j])))), set()).add(int(label))
    plane = dict(
        origin=np.asarray(probe.origin_m) * 1000,
        u=np.asarray(probe.lateral_axis),
        v=np.asarray(probe.axis),
        normal=np.asarray(probe.elevation_axis),
    )
    return _contour(positions * 1000, source[wall], source_ids[wall], cap_edges, plane)


def render(run_directory, job_id, classes, output, *, count=25):
    implementation_sha256 = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    root, classes, output = Path(run_directory), Path(classes), Path(output)
    folder = require_scanner_result(root, job_id)
    metadata = json.loads((folder / "metadata.json").read_text())
    source = json.loads((root / "imaging-run.json").read_text())["source"]
    if not classes.name.endswith(".classes.npz"):
        raise ValueError("Replay the paired class archive with its provenance sidecar")
    class_report = classes.with_name(classes.name.removesuffix(".classes.npz") + ".reference.json")
    origin = json.loads(class_report.read_text())
    if Path(origin["source_run"]).resolve() != root.resolve() or origin["job_id"] != job_id:
        raise ValueError("Cached classes come from a different scanner run or view")
    case_file = Path(source["case"]) / "case.npz"
    case_sha256 = hashlib.sha256(case_file.read_bytes()).hexdigest()
    pins = json.loads((root / "settings.resolved.json").read_text())["pins"]
    if pins.get(str(case_file.resolve())) != case_sha256:
        raise ValueError("Source case changed since the scanner acquisition")
    protocol = USProtocol.from_dict(metadata["protocol"])
    probe = USProbe(**metadata["probe"]["pose"])
    x, z, _, sector = cartesian_geometry(protocol, probe)
    roles = load_role_assignment(
        root / "components" / (metadata["config_hashes"]["role_assignment_sha256"] + ".json")
    )
    with np.load(folder / "bmode.npz") as data:
        echoes, times = to_uint8(data["frames"], 0, 1), data["frame_times_s"]
    # Use the acquired affine bounds, independent of a caller's Torch default dtype.
    left, right, bottom, top = metadata["engine"]["cartesian_extent_m_left_right_bottom_top"]
    x = np.linspace(left, right, echoes.shape[2])
    z = np.linspace(top, bottom, echoes.shape[1])
    with np.load(classes) as data:
        labels, geometry_times = data["part_id"], data["geometry_times_s"]
        if not np.array_equal(data["frame_times_s"], times) or not np.array_equal(
            data["sector"], sector
        ):
            raise ValueError("Cached classes must match the scanner clock and Cartesian sector")
    source_geometry = np.asarray(metadata["frames"]["source_geometry_times_s"])
    if (
        source_geometry.shape[0] != len(times)
        or np.max(np.ptp(source_geometry, axis=1)) > 1e-10
        or not np.allclose(source_geometry[:, 0], geometry_times, rtol=0, atol=1e-10)
        or labels.shape != echoes.shape
    ):
        raise ValueError("Landmarks require the scanner's single frame-snapshot geometry clock")
    record = BeatRecord.open(source["run"])
    circulation = record.series("circulation")
    if circulation is None or not np.isfinite(circulation[:, 0]).all():
        raise ValueError("Recorded LV volume history required to select the strain reference")
    reference_index = int(np.argmax(circulation[:, 0]))
    reference = np.asarray(record.frame(reference_index).position, dtype=float)
    with np.load(case_file) as case:
        contour, info = _reference_contour(case, reference, probe)
        nodes, weights, face_ids = sample_material_contour(contour, case["triangles"], count)
        point_material = _owners(
            case["cells"],
            case["parameters"][:, 10].astype(int),
            case["triangles"][face_ids],
            len(reference),
        )
    reference_points = advect(nodes, weights, reference)
    reference_lengths = np.linalg.norm(np.diff(reference_points, axis=0), axis=1)
    full_reference_length = (
        np.linalg.norm(np.diff(contour["reference_points_mm"], axis=0), axis=1).sum() / 1000
    )
    if np.any(reference_lengths <= 0):
        raise ValueError("Degenerate landmark segment lengths")
    lower, upper, fractions = saved_state_plan(geometry_times, record.times, 0)
    point_rows, pixel_rows, elevation_rows, support_rows, sector_rows, strains, global_strains = (
        [] for _ in range(7)
    )
    cache = {}
    for left, right, fraction in zip(lower, upper, fractions, strict=True):
        cache = {i: p for i, p in cache.items() if i in (left, right)}
        for i in (left, right):
            if i not in cache:
                cache[i] = np.asarray(record.frame(int(i)).position, dtype=float)
        positions = (1 - fraction) * cache[left] + fraction * cache[right]
        points = advect(nodes, weights, positions)
        full = advect(contour["edge_node_ids"], contour["edge_weights"], positions)
        length = np.linalg.norm(np.diff(full, axis=0), axis=1).sum()
        pixels, elevation, support, in_sector = project(points, probe, protocol, x, z, sector)
        point_rows.append(points)
        pixel_rows.append(pixels)
        elevation_rows.append(elevation)
        support_rows.append(support)
        sector_rows.append(in_sector)
        strains.append(
            100 * (np.linalg.norm(np.diff(points, axis=0), axis=1) / reference_lengths - 1)
        )
        global_strains.append(100 * (length / full_reference_length - 1))
    points, pixels = np.stack(point_rows), np.stack(pixel_rows)
    support, in_sector, strain = np.stack(support_rows), np.stack(sector_rows), np.stack(strains)
    training_mask = in_sector & (support >= 0.1)
    coloured, seen = [], set()
    for ids in labels:
        rgb, names = colour_classes(ids, roles, sector)
        coloured.append(rgb)
        seen.update(names)
    legend = [name for name in PALETTE if name in seen and name != "background"]
    frames = compose(echoes, times, np.stack(coloured), times, view=job_id.upper(), legend=legend)
    width = echoes.shape[2]
    font = ImageFont.load_default(size=11)
    rendered = []
    for i, frame in enumerate(frames):
        image = Image.fromarray(frame)
        draw = ImageDraw.Draw(image)
        for offset in (0, width):
            xy = pixels[i] + [offset, 38]
            for j in range(count - 1):
                if not (in_sector[i, j] and in_sector[i, j + 1]):
                    continue
                a, b = xy[j], xy[j + 1]
                if training_mask[i, j] and training_mask[i, j + 1]:
                    draw.line([tuple(a), tuple(b)], fill="#031c24", width=4)
                    draw.line([tuple(a), tuple(b)], fill="#52e5f4", width=2)
                else:
                    for t in np.arange(0, 1, 0.2):
                        draw.line(
                            [tuple(a + t * (b - a)), tuple(a + min(t + 0.1, 1) * (b - a))],
                            fill="#8797a3",
                            width=1,
                        )
            for j, (px, py) in enumerate(xy):
                if in_sector[i, j]:
                    draw.ellipse(
                        (px - 3, py - 3, px + 3, py + 3),
                        fill="#06141c",
                        outline="#52e5f4" if training_mask[i, j] else "#8797a3",
                        width=1,
                    )
                    if training_mask[i, j]:
                        draw.ellipse((px - 1.5, py - 1.5, px + 1.5, py + 1.5), fill="#52e5f4")
        draw.text(
            (8, 24),
            f"{count} LV material points | contour strain {global_strains[i]:+.1f}%",
            font=font,
            fill="#52e5f4",
        )
        draw.text(
            (width + 8, 24), "Cyan: beam support | gray: weak support", font=font, fill="#a5c7cf"
        )
        rendered.append(np.asarray(image))
    output.parent.mkdir(parents=True, exist_ok=True)
    encode(np.stack(rendered), 1 / protocol.frame_interval_s, output, scale=1)
    point_strain = np.column_stack(
        (strain[:, 0], (strain[:, :-1] + strain[:, 1:]) / 2, strain[:, -1])
    )
    np.savez_compressed(
        output.with_suffix(".supervision.npz"),
        mesh_identity=np.asarray(metadata["mesh_identity"]),
        source_case_sha256=np.asarray(case_sha256),
        echo_uint8=echoes,
        tissue_class_ids=labels,
        image_size_hw=np.asarray(echoes.shape[1:]),
        echo_crop_xywh=np.asarray([0, 38, echoes.shape[2], echoes.shape[1]]),
        class_crop_xywh=np.asarray([echoes.shape[2], 38, echoes.shape[2], echoes.shape[1]]),
        video_times_s=times - times[0],
        point_id=np.arange(count),
        point_owner_material=point_material,
        myocardium_mask=point_material == 31,
        triangle_node_ids=nodes,
        barycentric_weights=weights,
        source_face_ids=face_ids,
        reference_points_m=reference_points,
        reference_time_s=record.times[reference_index],
        frame_times_s=times,
        geometry_times_s=geometry_times,
        points_m=points,
        pixels_xy=pixels,
        elevation_m=np.stack(elevation_rows),
        relative_elevation_amplitude=support,
        in_sector=in_sector,
        training_mask=training_mask,
        segment_strain_pct=strain,
        point_strain_pct=point_strain,
        segment_green_lagrange_strain_pct=50 * ((1 + strain / 100) ** 2 - 1),
        global_contour_strain_pct=np.asarray(global_strains),
    )
    names_by_id = {value: key for key, value in part_ids().items()}
    class_parts = {}
    for value in np.unique(labels):
        name = names_by_id.get(int(value), "background" if value == 0 else "unknown")
        assignment = roles.parts.get(name)
        class_parts[str(int(value))] = {
            "part": name,
            "role": assignment.role if assignment is not None else name,
        }
    report = dict(
        kind="scanner_with_material_supervision_diagnostic",
        implementation_sha256=implementation_sha256,
        source_case_sha256=case_sha256,
        class_reference=origin,
        class_parts=class_parts,
        clean_input=(
            "echo_uint8 is the original scanner B-mode display before points/lines, "
            "clipped0..1 and quantized0..255; no overlay pixels"
        ),
        mesh_identity=metadata["mesh_identity"],
        scanner_bmode_sha256=hashlib.sha256((folder / "bmode.npz").read_bytes()).hexdigest(),
        scanner_run=str(root.resolve()),
        job_id=job_id,
        units={
            "points_m": "world metres in mechanics frame",
            "pixels_xy": "zero-based Cartesian pixel centres (column,row)",
            "time": "seconds",
            "strain": "percent",
        },
        points=count,
        frames=len(times),
        source=source,
        image_space=(
            "pixels_xy aligns directly with clean echo_uint8 Cartesian frames. "
            "Crop rectangles describe the annotated visualization layout."
        ),
        reference_time_s=float(record.times[reference_index]),
        reference="Earliest maximum recorded LV volume; not clinically validated ED",
        attachment=(
            "Reference LV wall-plane intersections, equal arc sampling; fixed parent- "
            "triangle barycentric coordinates; never re-sliced while moving"
        ),
        contour=info,
        point_owner_material=point_material.tolist(),
        fibrous_curtain="Real label42 wall is retained and tagged separately from myocardium31",
        closure="Open chain; no line across valve/closure caps",
        strain=(
            "Engineering 3D segment length change relative to reference; point values "
            "average adjacent segments; full native material chain defines global "
            "contour strain"
        ),
        support=(
            "In Cartesian sector and >=0.1 relative two-way elevation amplitude (-20 dB) "
            "versus same-depth in-plane point; harmonic TX squared and harmonic RX "
            "profile retained"
        ),
        limits=[
            "Model-derived candidate supervision, not clinical GLS or independent annotation.",
            (
                "Beam support does not guarantee echo visibility; occlusion and "
                "detectability are not labels."
            ),
            (
                "Projected material points can leave the section; gray points have weak "
                "support and are excluded from training_mask."
            ),
            (
                "Twenty-five chords approximate the contour; local strains are not "
                "myocardial strain tensors."
            ),
        ],
        class_source_sha256=hashlib.sha256(classes.read_bytes()).hexdigest(),
        movie_sha256=hashlib.sha256(output.read_bytes()).hexdigest(),
    )
    output.with_suffix(".reference.json").write_text(json.dumps(report, indent=2) + "\n")
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--job", required=True)
    parser.add_argument("--classes", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--points", type=int, default=25)
    a = parser.parse_args(argv)
    render(a.run, a.job, a.classes, a.output, count=a.points)


if __name__ == "__main__":
    main()
