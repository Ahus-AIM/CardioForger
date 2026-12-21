"""Material points on valve leaflet slices, including outside the echo fan."""

import argparse
import json
from pathlib import Path

import numpy as np

from cardioforger.core.beat_record import BeatRecord
from cardioforger.diagnostics.echo_strain import project
from cardioforger.imaging.publication import require_scanner_result
from cardioforger.imaging.scene.shell_leaflets import RecordShellSource
from cardioforger.imaging.us.ground_truth import cartesian_geometry
from cardioforger.imaging.us.protocol import USProbe, USProtocol


def leaflet_grid(vertices, triangles, face_ids, probe, count=30):
    """Equal arc bins on all cut components; retain exact triangle barycentrics.

    Endpoints join only through shared mesh edges/vertices. No sector mask, nearest
    image border, closure cap or connection between separate leaflets is involved.
    """
    distance = (vertices - probe.origin_m) @ np.asarray(probe.elevation_axis)
    segments, adjacency = [], {}
    seen = set()
    for face_id in face_ids:
        tri = triangles[face_id]
        d = distance[tri]
        if np.all(abs(d) < 1e-12):
            raise ValueError("Leaflet triangle is coplanar with the reference view")
        hits = {}
        for a, b in ((0, 1), (1, 2), (2, 0)):
            if abs(d[a]) < 1e-12:
                w = np.eye(3)[a]
                hits[(int(tri[a]), int(tri[a]))] = w
            if d[a] * d[b] < 0:
                fraction = d[a] / (d[a] - d[b])
                hits[tuple(sorted((int(tri[a]), int(tri[b]))))] = (1 - fraction) * np.eye(3)[
                    a
                ] + fraction * np.eye(3)[b]
        if len(hits) != 2:
            continue
        keys = tuple(sorted(hits))
        if keys in seen:
            continue  # an entire shared mesh edge lies in the plane
        seen.add(keys)
        weights = np.stack([hits[k] for k in keys])
        xyz = weights @ vertices[tri]
        length = np.linalg.norm(xyz[1] - xyz[0])
        if length < 1e-12:
            continue
        index = len(segments)
        segments.append((int(face_id), keys, weights, length))
        for key in keys:
            adjacency.setdefault(key, []).append(index)
    if not segments:
        return None
    if any(len(v) > 2 for v in adjacency.values()):
        raise ValueError("Nonmanifold leaflet slice")
    remaining, ordered, component = set(range(len(segments))), [], 0
    while remaining:
        pending, members = [min(remaining)], set()
        while pending:
            i = pending.pop()
            if i in members:
                continue
            members.add(i)
            for key in segments[i][1]:
                pending.extend(j for j in adjacency[key] if j not in members)
        ends = [k for i in members for k in segments[i][1] if len(adjacency[k]) == 1]
        current = min(ends) if ends else min(k for i in members for k in segments[i][1])
        unused = members.copy()
        while unused:
            i = min(j for j in adjacency[current] if j in unused)
            face, keys, weights, length = segments[i]
            forward = keys[0] == current
            ordered.append((face, weights if forward else weights[::-1], length, component))
            current = keys[1 if forward else 0]
            unused.remove(i)
        remaining -= members
        component += 1
    lengths = np.array([s[2] for s in ordered])
    cumulative = np.r_[0, lengths.cumsum()]
    # Every intersecting component gets both endpoints, including tiny pieces.
    # Allocate the remaining samples by length without crossing openings.
    component_ids = np.array([s[3] for s in ordered])
    totals = np.bincount(component_ids, weights=lengths)
    if count < 2 * len(totals):
        raise ValueError("Too few leaflet points to cover all slice components")
    share = (count - 2 * len(totals)) * totals / totals.sum()
    counts = 2 + np.floor(share).astype(int)
    counts[np.argsort(-(share - np.floor(share)), kind="stable")[: count - counts.sum()]] += 1
    target = np.concatenate(
        [
            np.linspace(
                cumulative[np.flatnonzero(component_ids == c)[0]],
                cumulative[np.flatnonzero(component_ids == c)[-1] + 1],
                n,
            )
            for c, n in enumerate(counts)
        ]
    )
    indices = np.minimum(np.searchsorted(cumulative, target, side="right") - 1, len(ordered) - 1)
    # At a component end, retain its own final triangle rather than the next piece.
    offset = 0
    for c, n in enumerate(counts):
        indices[offset + n - 1] = np.flatnonzero(component_ids == c)[-1]
        offset += n
    fractions = (target - cumulative[indices]) / lengths[indices]
    faces = np.array([ordered[i][0] for i in indices])
    weights = np.stack(
        [
            (1 - w) * ordered[i][1][0] + w * ordered[i][1][1]
            for i, w in zip(indices, fractions, strict=True)
        ]
    )
    components = np.array([ordered[i][3] for i in indices])
    return {
        "node_ids": triangles[faces],
        "barycentric_weights": weights,
        "triangle_ids": faces,
        "component_id": components,
        "connected_rows": np.diff(components) == 0,
        "reference_arc_length_m": cumulative[-1],
    }


def build_valve_annotations(record, times, reference_time, probe, protocol, x, z, sector):
    """Use exact accepted shells at the scanner geometry clocks; never interpolate."""
    source = RecordShellSource(record)
    sample_times = np.unique(np.r_[times, reference_time])
    surfaces = {}
    for time in sample_times:
        index = int(np.argmin(abs(record.times - time)))
        if abs(record.times[index] - time) > 1e-9:
            raise ValueError(f"Valve trackers require an exact accepted shell state at {time}")
        frame = record.frame(index)
        surfaces[float(time)] = {
            s.name: s
            for s in source.sample(time, frame.position, policy="exact", source_frame=frame)
        }
    arrays, report = {}, {}
    for name in source.valve_names:
        shell = record.static.shells[name]
        for leaflet in np.unique(shell.leaflet):
            key = f"valve_{name}_leaflet_{int(leaflet)}"
            faces = np.flatnonzero(shell.leaflet == leaflet)
            seed_time = float(reference_time)
            surface = surfaces[seed_time][name]
            grid = leaflet_grid(surface.vertices_m, shell.triangles, faces, probe)
            if grid is None:
                # A leaflet outside the reference plane may enter it later. Seed once
                # at its longest complete-plane intersection within this acquisition.
                candidates = []
                for time in times:
                    s = surfaces[float(time)][name]
                    g = leaflet_grid(s.vertices_m, shell.triangles, faces, probe)
                    if g is not None:
                        candidates.append((g["reference_arc_length_m"], float(time), g))
                if candidates:
                    _, seed_time, grid = max(candidates, key=lambda c: (c[0], -c[1]))
            if grid is None:
                report[key] = {"valve": name, "leaflet_id": int(leaflet), "status": "outside_plane"}
                continue
            nodes, weights = grid["node_ids"], grid["barycentric_weights"]
            xyz = np.stack(
                [
                    np.einsum("ij,ijk->ik", weights, surfaces[float(t)][name].vertices_m[nodes])
                    for t in times
                ]
            )
            projections = [project(p, probe, protocol, x, z, sector) for p in xyz]
            pixels, elevation, amplitude, inside = [
                np.stack(p) for p in zip(*projections, strict=True)
            ]
            valid = inside & (amplitude >= 0.1)
            values = {
                "points_world_m": xyz,
                "points_xy_pixel": pixels,
                "points_xz_m": (xyz - probe.origin_m) @ probe.rotation().T,
                "elevation_m": elevation,
                "elevation_relative_amplitude": amplitude,
                "in_sector": inside,
                "geometric_support": valid,
                "segment_support": valid[:, 1:] & valid[:, :-1] & grid["connected_rows"],
                **{k: v for k, v in grid.items() if k != "reference_arc_length_m"},
                "reference_time_s": np.array(seed_time),
            }
            arrays.update({f"{key}_{k}": v for k, v in values.items()})
            report[key] = {
                "valve": name,
                "leaflet_id": int(leaflet),
                "status": "tracked",
                "points": len(nodes),
                "reference_time_s": seed_time,
                "reference_arc_length_m": float(grid["reference_arc_length_m"]),
                "components": int(grid["component_id"].max() + 1),
                "supported_fraction": float(valid.mean()),
                "maximum_displacement_mm": float(
                    np.linalg.norm(xyz - xyz[:1], axis=-1).max() * 1000
                ),
            }
    return arrays, report


def attach_valve_arrays(store, arrays, report, view):
    """Add linked per-leaflet curves, attachments and support to an EchoXFlow store."""
    index = [e for e in store.attrs["arrays"] if not e["name"].startswith("annotations/valve_")]
    manifest = dict(store.attrs["recording_manifest"])
    links = [
        e for e in manifest["annotations"] if e.get("tracking_source") != "accepted_valve_shell"
    ]
    for key, info in report.items():
        if info["status"] != "tracked":
            continue
        entries = {
            "points": (
                arrays[key + "_points_xz_m"][..., [0, 2]],
                ["time", "point", "coordinate"],
                "m",
                "probe_xz",
            ),
            "points_world_m": (
                arrays[key + "_points_world_m"],
                ["time", "point", "xyz"],
                "m",
                "world",
            ),
            "points_xy_pixel": (
                arrays[key + "_points_xy_pixel"],
                ["time", "point", "xy"],
                "pixel",
                "cartesian",
            ),
        }
        for suffix, dims, units in (
            ("node_ids", ["point", "triangle_vertex"], "index"),
            ("barycentric_weights", ["point", "triangle_vertex"], "1"),
            ("triangle_ids", ["point"], "index"),
            ("component_id", ["point"], "index"),
            ("connected_rows", ["segment"], "bool"),
            ("reference_time_s", [], "s"),
            ("elevation_m", ["time", "point"], "m"),
            ("elevation_relative_amplitude", ["time", "point"], "1"),
            ("in_sector", ["time", "point"], "bool"),
            ("geometric_support", ["time", "point"], "bool"),
            ("segment_support", ["time", "segment"], "bool"),
        ):
            entries[suffix] = (arrays[key + "_" + suffix], dims, units, None)
        for suffix, (value, dims, units, coordinate_system) in entries.items():
            path = "annotations/" + key + "_" + suffix
            value = np.asarray(value)
            chunks = value.shape or ()
            store.create_array(path, data=value, chunks=chunks, overwrite=True)
            entry = {
                "name": path,
                "role": "annotation",
                "representation": "model_derived",
                "dimensions": dims,
                "units": units,
                "shape": list(value.shape),
                "dtype": str(value.dtype),
            }
            if coordinate_system:
                entry["coordinate_system"] = coordinate_system
            index.append(entry)
        links.append(
            {
                "kind": "points",
                "label": f"{info['valve']} leaflet {info['leaflet_id']} material trackers",
                "tracking_source": "accepted_valve_shell",
                "target": {
                    "type": "linked_panel",
                    "semantic_id": view.lower(),
                    "field": "landmark_points",
                },
                "target_data": {"zarr_path": "data/2d_brightness_mode", "format": "zarr_array"},
                "time": {"zarr_path": "timestamps/2d_brightness_mode", "format": "zarr_array"},
                "value": {"zarr_path": "annotations/" + key + "_points", "format": "zarr_array"},
                "connected_segments": {
                    "zarr_path": "annotations/" + key + "_connected_rows",
                    "format": "zarr_array",
                },
            }
        )
    manifest["annotations"] = links
    synthetic = dict(store.attrs["synthetic"])
    synthetic.update(
        valve_trackers=report,
        valve_tracking=(
            "immutable triangle barycentrics on exact accepted leaflet midsurfaces; "
            "no wall-depth groups or valve strain label"
        ),
    )
    store.attrs.update(arrays=index, recording_manifest=manifest, synthetic=synthetic)


def upgrade_recording(request_path, references, recording, *, view):
    """Annotate an existing acquisition without re-rendering or changing its images."""
    import zarr

    request = json.loads(Path(request_path).read_text())
    folder = require_scanner_result(request["output"]["directory"], request["jobs"][0]["id"])
    metadata = json.loads((folder / "metadata.json").read_text())
    protocol = USProtocol.from_dict(metadata["protocol"])
    probe = USProbe(**metadata["probe"]["pose"])
    references = Path(references)
    with np.load(references / "material-contours.npz") as data:
        arrays = dict(data)
    with np.load(folder / "bmode.npz") as data:
        if not np.array_equal(arrays["time_s"], data["frame_times_s"]) or not np.array_equal(
            arrays["geometry_time_s"], data["source_geometry_times_s"][:, 0]
        ):
            raise ValueError("Valve references and scanner clocks differ")
    x, z, _, sector = cartesian_geometry(protocol, probe)
    record = BeatRecord.open(request["source"]["run"])
    values, report = build_valve_annotations(
        record,
        arrays["geometry_time_s"],
        float(arrays["reference_time_s"]),
        probe,
        protocol,
        x,
        z,
        sector,
    )
    arrays.update(values)
    temporary = references / "material-contours.partial.npz"
    np.savez_compressed(temporary, **arrays)
    temporary.replace(references / "material-contours.npz")
    path = references / "contours.json"
    document = json.loads(path.read_text())
    document.update(
        valves=report,
        valve_tracking=(
            "exact accepted leaflet shells; 30 material points per intersecting leaflet, "
            "including off-sector; no reseeding"
        ),
    )
    path.write_text(json.dumps(document, indent=2) + "\n")
    store = zarr.open_group(str(recording), mode="a", zarr_format=2, use_consolidated=False)
    if not np.array_equal(store["timestamps/source_geometry"][:], arrays["geometry_time_s"]):
        raise ValueError("Valve and EchoXFlow geometry clocks differ")
    attach_valve_arrays(store, values, report, view)
    zarr.consolidate_metadata(str(recording))
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("request", type=Path)
    parser.add_argument("references", type=Path)
    parser.add_argument("recording", type=Path)
    parser.add_argument("--view", required=True, choices=("A4C", "A2C", "A3C"))
    args = parser.parse_args()
    print(
        json.dumps(
            upgrade_recording(args.request, args.references, args.recording, view=args.view),
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
