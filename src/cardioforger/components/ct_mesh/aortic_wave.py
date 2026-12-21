"""Segment geometry of the aortic lumen for the wave coupling (experimental, mesh only).

Cuts the closed lumen (wall 175, reversed valve disk 173, distal disk 176, optional ostia 188) into
equal arc-length segments along its centerline, for ``cardioforger.coupling.aortic_wave``:

* the lumen is voxelised (1 mm, ray-crossing parity, ``aorta.voxelize_closed_surface``), the
  centerline is the cheapest path on the inverse squared distance
  map from the centroid of 173 to the centroid of 176 (``aorta.centreline_from_mask``);
* every lumen voxel takes the arc length of its geodesically nearest centerline sample (multi-source
  Dijkstra through the lumen), so a blind branch belongs to the segment of its junction;
* every lumen face takes the arc length of the voxel nearest its centroid; N = round(L / 20 mm);
  disk
  173 belongs to the first segment, disk 176 to the last;
* the closed volume of a segment is its face group plus a fan to the centroid of every interface
  edge loop (cap triangles are the same on both sides with opposite orientation), so the segment
  volumes sum to the closed lumen volume exactly;
* the flow area of a segment is the median planar section area perpendicular to the centerline.

    python -m cardioforger.components.ct_mesh.aortic_wave STIFFENED_DIR [--segment-mm 20]

For a case that is already stiffened, one tangent solve on CUDA gives the segment compliances (a
new case gets them from ``aortic_wall prepare``). Writes ``aortic-wave.npz`` and
``aortic-wave.json`` into the stiffened case directory (or --output).
"""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components, dijkstra
from scipy.spatial import cKDTree

from cardioforger.components.ct_mesh import aorta as A
from cardioforger.core.hashing import file_sha256
from cardioforger.coupling.aortic_wave import faces_sha256

WALL, VALVE_DISK, OUTLET_DISK, OSTIA = 175, 173, 176, 188
GEOMETRY_FILE = "aortic-wave.npz"
DENSITY_KG_M3 = 1059.9099  # CoarseFlowOptions default; the run uses its own option
SEGMENT_MM = 20.0
VOXEL_MM = 1.0


def lumen_faces(surfaces):
    """Faces in the order of ``AorticLumen``: wall, reversed valve disk, outlet disk, ostia."""
    wall, inlet, outlet = (np.asarray(surfaces[k]) for k in (WALL, VALVE_DISK, OUTLET_DISK))
    parts = [wall, inlet[:, ::-1], outlet]
    ostia = surfaces.get(OSTIA)
    if ostia is not None and len(ostia):
        parts.append(np.asarray(ostia))
    return np.concatenate(parts), (len(wall), len(inlet), len(outlet))


def closed_volume(x, faces):
    origin = x[faces[0, 0]]
    a, b, c = (x[faces[:, i]] - origin for i in range(3))
    return float(np.einsum("ij,ij->i", a, np.cross(b, c)).sum() / 6)


class Segments:
    """NumPy reference of the closed per-segment volumes (the runtime uses the Torch twin)."""

    def __init__(self, faces, group, n):
        self.faces, self.group, self.n = np.asarray(faces), np.asarray(group), n
        count = len(self.faces)
        a = self.faces
        start = np.concatenate([a[:, 0], a[:, 1], a[:, 2]])
        end = np.concatenate([a[:, 1], a[:, 2], a[:, 0]])
        owner = np.tile(np.arange(count), 3)
        width = int(a.max()) + 1
        key = start.astype(np.int64) * width + end
        twin_key = end.astype(np.int64) * width + start
        order = np.argsort(key)
        position = np.clip(np.searchsorted(key[order], twin_key), 0, len(key) - 1)
        if not (key[order][position] == twin_key).all():
            raise ValueError("The lumen is not a closed oriented surface")
        twin_owner = owner[order[position]]
        boundary = self.group[owner] != self.group[twin_owner]
        self.cap_a, self.cap_b = start[boundary], end[boundary]
        self.cap_group, other = self.group[owner[boundary]], self.group[twin_owner[boundary]]
        pair = np.minimum(self.cap_group, other) * n + np.maximum(self.cap_group, other)
        component = -np.ones(len(self.cap_a), np.int64)
        total = 0
        for value in np.unique(pair):
            edges = np.flatnonzero(pair == value)
            vertices, inverse = np.unique(
                np.concatenate([self.cap_a[edges], self.cap_b[edges]]), return_inverse=True
            )
            graph = coo_matrix(
                (np.ones(len(edges)), (inverse[: len(edges)], inverse[len(edges) :])),
                shape=(len(vertices),) * 2,
            )
            found, label = connected_components(graph, directed=False)
            component[edges] = total + label[inverse[: len(edges)]]
            total += found
        self.cap_component, self.components = component, total
        pairs = np.unique(
            np.stack(
                [np.concatenate([component, component]), np.concatenate([self.cap_a, self.cap_b])],
                1,
            ),
            axis=0,
        )
        self.cv_component, self.cv_vertex = pairs[:, 0], pairs[:, 1]
        self.cv_count = np.bincount(self.cv_component, minlength=total).astype(float)

    def volumes_ml(self, x):
        origin = x[self.faces[0, 0]]
        a, b, c = (x[self.faces[:, i]] - origin for i in range(3))
        out = np.bincount(
            self.group, np.einsum("ij,ij->i", a, np.cross(b, c)) / 6, minlength=self.n
        )
        centre = np.stack(
            [
                np.bincount(self.cv_component, x[self.cv_vertex, k], minlength=self.components)
                for k in range(3)
            ],
            1,
        )
        centre = centre / self.cv_count[:, None] - origin
        pb, pa, pc = x[self.cap_b] - origin, x[self.cap_a] - origin, centre[self.cap_component]
        out = out + np.bincount(
            self.cap_group, np.einsum("ij,ij->i", pb, np.cross(pa, pc)) / 6, minlength=self.n
        )
        return out * 1e6


def segment_geometry(surfaces, position_m, segment_mm=SEGMENT_MM, voxel_mm=VOXEL_MM):
    """Everything ``AorticWave`` needs from the mesh (arrays for the npz) plus a report."""
    faces, (n_wall, n_inlet, n_outlet) = lumen_faces(surfaces)
    points = np.asarray(position_m, float) * 1e3
    used = np.unique(faces)
    mask, origin = A.voxelize_closed_surface(points[used], np.searchsorted(used, faces), voxel_mm)
    c_in = points[np.unique(faces[n_wall : n_wall + n_inlet])].mean(0)
    c_out = points[np.unique(faces[n_wall + n_inlet : n_wall + n_inlet + n_outlet])].mean(0)
    line, _radius = A.centreline_from_mask(
        mask, voxel_mm, origin, c_in, c_out, step=1.0, smooth_mm=4.0
    )
    voxels = np.argwhere(mask)
    index = -np.ones(mask.shape, np.int64)
    index[tuple(voxels.T)] = np.arange(len(voxels))
    rows, cols, weights = [], [], []
    for offset in A._OFFS:
        neighbour = voxels + np.array(offset)
        inside = np.all((neighbour >= 0) & (neighbour < mask.shape), axis=1)
        other = -np.ones(len(voxels), np.int64)
        other[inside] = index[tuple(neighbour[inside].T)]
        good = np.flatnonzero(other >= 0)
        rows.append(good)
        cols.append(other[good])
        weights.append(np.full(len(good), np.linalg.norm(offset) * voxel_mm))
    graph = coo_matrix(
        (np.concatenate(weights), (np.concatenate(rows), np.concatenate(cols))),
        shape=(len(voxels),) * 2,
    ).tocsr()
    centres = origin + voxels * voxel_mm
    tree = cKDTree(centres)
    sample_voxel = tree.query(line.points)[1]
    arc_of = {}
    for voxel, arc in zip(sample_voxel, line.s, strict=True):
        arc_of.setdefault(int(voxel), []).append(arc)
    sources = np.array(sorted(arc_of))
    _d, _p, nearest_source = dijkstra(
        graph, directed=False, indices=sources, min_only=True, return_predecessors=True
    )
    voxel_arc = np.array([np.mean(arc_of.get(int(v), [np.nan])) for v in nearest_source])
    if np.isnan(voxel_arc).any():
        raise ValueError("Some lumen voxels are not connected to the centreline")
    length = float(line.s[-1])
    n = max(2, round(length / segment_mm))
    centroid = points[faces].mean(1)
    face_arc = voxel_arc[tree.query(centroid)[1]]
    group = np.minimum((face_arc / length * n).astype(np.int64), n - 1)
    group[n_wall : n_wall + n_inlet] = 0
    group[n_wall + n_inlet : n_wall + n_inlet + n_outlet] = n - 1
    segments = Segments(faces, group, n)
    reference = segments.volumes_ml(position_m)
    closed = closed_volume(np.asarray(position_m, float), faces) * 1e6
    step = length / n
    # the smoothed centerline stops short of the two disks: their segments carry the remainder
    lengths = np.full(n, step)
    lengths[0] += float(np.linalg.norm(c_in - line.points[0]))
    lengths[-1] += float(np.linalg.norm(c_out - line.points[-1]))
    sections = np.full(n, np.nan)
    wall_tris = faces[:n_wall]
    for i in range(n):
        values = []
        for fraction in (0.2, 0.35, 0.5, 0.65, 0.8):
            k = min(round((i + fraction) * step / line.step), len(line.points) - 1)
            loop = A.section_polygon(points, wall_tris, line.points[k], line.tangents[k], 45.0)
            if loop is not None:
                values.append(A.polygon_metrics(loop, line.tangents[k])["area_mm2"])
        if values:
            sections[i] = np.median(values)
    fallback = reference * 1e3 / lengths  # mm^2: V (mL = 1e3 mm^3) / ds (mm)
    area = np.where(np.isfinite(sections), sections, fallback)
    wall_area = np.bincount(
        group[:n_wall],
        0.5
        * np.linalg.norm(
            np.cross(
                points[wall_tris[:, 1]] - points[wall_tris[:, 0]],
                points[wall_tris[:, 2]] - points[wall_tris[:, 0]],
            ),
            axis=1,
        ),
        minlength=n,
    )
    arrays = {
        "group": group,
        "n_wall": np.int64(n_wall),
        "faces_sha256": np.asarray(faces_sha256(faces)),
        "segment_length_m": lengths * 1e-3,
        "area_m2": area * 1e-6,
        "cap_a": segments.cap_a,
        "cap_b": segments.cap_b,
        "cap_group": segments.cap_group,
        "cap_component": segments.cap_component,
        "component_vertex_component": segments.cv_component,
        "component_vertex": segments.cv_vertex,
        "centreline_mm": line.points,
        "segment_reference_volume_ml": reference,
        "segment_wall_area_mm2": wall_area,
    }
    report = {
        "rule": "equal arc-length segments of the lumen centreline; faces by geodesically nearest "
        "centreline voxel; section areas by planar cuts",
        "segments": n,
        "centreline_length_mm": length,
        "segment_length_mm": step,
        "end_segment_lengths_mm": [float(lengths[0]), float(lengths[-1])],
        "reference_volume_ml": float(reference.sum()),
        "closed_volume_ml": closed,
        "closure_difference_ml": float(reference.sum() - closed),
        "interface_loops": int(segments.components),
        "sections_missing": int(np.isnan(sections).sum()),
        "maximum_face_to_voxel_mm": float(
            np.linalg.norm(centres[tree.query(centroid)[1]] - centroid, axis=1).max()
        ),
    }
    return arrays, report


def compute(case, segment_mm=SEGMENT_MM):
    """``(arrays, report)`` of a loaded case (any device)."""
    surfaces = {k: v.cpu().numpy() for k, v in case.surfaces.items() if k in (175, 173, 176, 188)}
    position = case.initial_position.cpu().numpy().astype(float)
    return segment_geometry(surfaces, position, segment_mm)


def segment_volume_function(case, arrays):
    """``position tensor -> per-segment closed volumes (mL)`` of the prepared segmentation."""
    surfaces = {k: v.cpu().numpy() for k, v in case.surfaces.items() if k in (175, 173, 176, 188)}
    faces, _ = lumen_faces(surfaces)
    segments = Segments(faces, arrays["group"], len(arrays["segment_length_m"]))
    return lambda position: segments.volumes_ml(position.detach().cpu().numpy().astype(float))


def add_compliance(arrays, report, compliance_ml_per_mmhg, total_ml_per_mmhg):
    """Per-segment compliance of the 3D wall (they must sum to the measured total)."""
    compliance = np.asarray(compliance_ml_per_mmhg, float)
    if not (compliance > 0).all() or abs(compliance.sum() - total_ml_per_mmhg) > (
        1e-6 * total_ml_per_mmhg
    ):
        raise ValueError("Segment compliances must be positive and sum to the total compliance")
    arrays["segment_compliance_ml_per_mmhg"] = compliance
    area, length = arrays["area_m2"], arrays["segment_length_m"]
    speed = np.sqrt(area * length / (DENSITY_KG_M3 * compliance * 1e-6 / 133.322))
    return {
        **report,
        "segment_compliance_ml_per_mmhg": compliance.tolist(),
        "total_compliance_ml_per_mmhg": float(compliance.sum()),
        "wave_speed_m_s": speed.tolist(),
        "predicted_transit_time_ms": float(1e3 * (length / speed).sum()),
        "characteristic_impedance_mmhg_s_ml": float(
            DENSITY_KG_M3 * speed[-1] / area[-1] * 1e-6 / 133.322
        ),
        "density_kg_m3": DENSITY_KG_M3,
    }


def save(arrays, report, output_dir):
    output_dir = Path(output_dir)
    np.savez(output_dir / GEOMETRY_FILE, **arrays)
    report = {**report, "sha256": file_sha256(output_dir / GEOMETRY_FILE)}
    (output_dir / "aortic-wave.json").write_text(json.dumps(report, indent=1) + "\n")
    return report


def write(case, output_dir, segment_mm=SEGMENT_MM):
    return save(*compute(case, segment_mm), output_dir)


def prepare_existing(stiffened_dir, output_dir, device, segment_mm=SEGMENT_MM, log=print):
    """Geometry and segment compliances for an already stiffened case (tangent solve on CUDA)."""
    from cardioforger.components import aortic_lumen_calibration as calibration
    from cardioforger.core.case import load_case

    stiffened_dir = Path(stiffened_dir)
    case = load_case(stiffened_dir / "case", device=device)
    arrays, report = compute(case, segment_mm)
    mask = np.load(stiffened_dir / "aortic-wall-mask.npy")
    recorded = json.loads((stiffened_dir / "aortic-wall.json").read_text())
    # The stiffened case at factor 1: its own parameters are already scaled.
    row = calibration.measure(
        case, mask, [1.0], log=log, segment_volumes=segment_volume_function(case, arrays)
    )[0]
    if not row["measured"]:
        raise RuntimeError("The tangent solve did not reach the converged residual")
    report = add_compliance(
        arrays, report, row["segment_compliance_ml_per_mmhg"], row["compliance_ml_per_mmhg"]
    )
    report["recorded_wall_compliance_ml_per_mmhg"] = recorded[
        "measured_wall_compliance_ml_per_mmhg"
    ]
    return save(arrays, report, output_dir)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("stiffened_dir", type=Path)
    parser.add_argument("--segment-mm", type=float, default=SEGMENT_MM)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument(
        "--output", type=Path, default=None, help="default: the stiffened directory"
    )
    args = parser.parse_args(argv)
    report = prepare_existing(
        args.stiffened_dir, args.output or args.stiffened_dir, args.device, args.segment_mm
    )
    print(json.dumps({k: v for k, v in report.items() if not k.startswith("segment_")}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
