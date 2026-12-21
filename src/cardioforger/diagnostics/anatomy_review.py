"""Labeled cross-sections of one pinned fitted anatomy; model diagnostics only.

Run with ``python -m ...diagnostics.anatomy_review --help``. This is a static
diagnostic writer, not a scanner renderer or a new scene/movie encoder.
"""

import argparse
import base64
import datetime as dt
import io
import json
import os
import tempfile
from pathlib import Path

import numpy as np

from cardioforger.anatomy.chest_labels import SUPERSEDED_MESH_PARTS
from cardioforger.anatomy.context import AnatomyContext
from cardioforger.core.beat_record import display_arrays
from cardioforger.core.hashing import file_sha256
from cardioforger.diagnostics.anatomy import leaflet_sections
from cardioforger.diagnostics.anatomy_palette import grouped_palette
from cardioforger.imaging.inputs import open_record
from cardioforger.imaging.parts import (
    CHAMBER_SURFACES,
    LABEL_DESCRIPTIONS,
    MYOCARDIUM_LABELS,
    NATIVE_BLOOD_PASSAGE_LABELS,
    NATIVE_CLOSURE_PROXY_LABEL,
    SURROUND_LABELS,
)

UNKNOWN = 65535
CONSTRUCTION = 9000
SHELLS = ("mitral", "aortic", "tricuspid", "pulmonary")


def native_blood_entry(label):
    """Source 38/39 are passage proxies, never solid biological closure/stub tissue."""
    if label not in NATIVE_BLOOD_PASSAGE_LABELS:
        raise ValueError("Only native closure/vessel passage proxies use this interpretation")
    source = "atrial closure proxy" if label == NATIVE_CLOSURE_PROXY_LABEL else "vessel-stub proxy"
    return {
        "name": f"Blood passage · native {label} ({source})",
        "material_role": "blood",
        "source_mesh_label": label,
        "owner": "blood; source number identifies a meshing proxy",
        "color": "#629acc",
    }


def tissue_table(context):
    """Stable source IDs and readable names; colors are diagnostic, not material properties."""
    table = {}
    for label, name in context.labels.names.items():
        part = context.labels.parts[label]
        if part == "heart":
            continue
        if part == "Air":
            color = "#f4f6f8"
        elif part in ("left_blood", "right_blood"):
            color = "#629acc" if part == "left_blood" else "#ba80b9"
        elif "lung" in name.lower():
            color = "#a7c9c8"
        elif name.startswith(("Rib", "Vertebra")) or name == "Sternum":
            color = "#f1d391"
        elif "muscle" in name.lower():
            color = "#bb9b93"
        elif "wall" in name.lower() or part in SUPERSEDED_MESH_PARTS:
            color = "#8b6e91"
        elif "fat" in name.lower() or "Subcutaneous" in name:
            color = "#eed7ad"
        else:
            color = "#bdc6d0"
        table[label] = {
            "name": "Air" if part == "Air" else name,
            "owner": "CT-derived / constructed chest",
            "color": color,
        }
    for label, description in LABEL_DESCRIPTIONS.items():
        color = (
            "#b5526a"
            if label in MYOCARDIUM_LABELS
            else "#9c7baf"
            if label in (41, 42)
            else "#dfb84b"
            if label in (34, 35, 36, 37)
            else "#b88478"
        )
        table[1000 + label] = {
            "name": f"Native {label}: {description}",
            "owner": "numerical padding" if label in SURROUND_LABELS else "saved native heart",
            "color": "#87939d" if label in SURROUND_LABELS else color,
        }
        if label in NATIVE_BLOOD_PASSAGE_LABELS:
            table[1000 + label].update(native_blood_entry(label))
    for name, sid in CHAMBER_SURFACES.items():
        table[2000 + sid] = {
            "name": f"Native {name} blood cavity",
            "owner": "saved native heart",
            "color": "#629acc" if name in ("LV", "LA") else "#ba80b9",
        }
    for i, name in enumerate(SHELLS):
        table[3000 + i] = {
            "name": f"Accepted {name} leaflet",
            "owner": "saved shell",
            "color": "#ffd44f",
        }
    for name, code, color in (("aortic", 2175, "#629acc"), ("pulmonary", 2178, "#ba80b9")):
        table[code] = {
            "name": f"Native {name} root lumen",
            "owner": "native closed lumen",
            "color": color,
        }
    table[3039] = {
        "name": "Native 39 lateral vessel wall (declared 1 mm)",
        "material_role": "vessel_wall",
        "source_mesh_label": 39,
        "owner": "canonical native-outlet lateral wall; open ends",
        "color": "#8b6e91",
    }
    for code, name, role in (
        (2001, "Epicardial fat (added layer)", "fat"),
        (2002, "Pericardial fluid film (added layer)", "serous_fluid"),
        (2003, "Fibrous pericardial sac (added layer)", "pericardial_surface"),
        (2004, "Pericardial connective surround (added layer)", "connective"),
        (2005, "Attachment connective tissue (inferred gap reconstruction)", "connective"),
    ):
        table[code] = {
            "name": name,
            "material_role": role,
            "owner": "canonical attached pericardial model; illustrative",
            "color": "#c9c6a0",
        }
    table[CONSTRUCTION] = {
        "name": "Unresolved construction space (no assigned anatomical layer)",
        "owner": "unresolved source envelope; not an anatomical tissue",
        "color": "#ffdfd7",
    }
    table[UNKNOWN] = {
        "name": "Outside label-volume coverage",
        "owner": "unknown in this view",
        "color": "#ffffff",
    }
    return grouped_palette(table)


def plane(name, origin, u, v, span, *, group, note):
    u, v = np.asarray(u, float), np.asarray(v, float)
    u /= np.linalg.norm(u)
    v -= u * (u @ v)
    v /= np.linalg.norm(v)
    return {
        "name": name,
        "origin": np.asarray(origin, float),
        "u": u,
        "v": v,
        "normal": np.cross(u, v),
        "span_mm": float(span),
        "group": group,
        "note": note,
    }


def review_planes(context, reference_m):
    """Fixed in the reference chest, never recomputed per run or cardiac phase."""
    p = context.to_ct_mm(reference_m)
    case = context.case
    tri, sid = case["triangles"], case["surface_ids"]
    cells, labels = case["cells"], case["parameters"][:, 10].astype(int)
    wall = p[np.unique(cells[np.isin(labels, MYOCARDIUM_LABELS)])]
    center = (wall.min(0) + wall.max(0)) / 2
    result = []
    for name, u, v, normal in (
        ("Axial", [1, 0, 0], [0, 1, 0], [0, 0, 1]),
        ("Coronal", [1, 0, 0], [0, 0, 1], [0, -1, 0]),
        ("Sagittal", [0, 1, 0], [0, 0, 1], [1, 0, 0]),
    ):
        result.extend(
            plane(
                f"{name} {offset:+d} mm",
                center + np.array(normal) * offset,
                u,
                v,
                300,
                group=name,
                note="Chest RAS axes; fixed offset from reference heart centre.",
            )
            for offset in (-40, -20, 0, 20, 40)
        )
    cavity = {name: p[np.unique(tri[sid == value])] for name, value in CHAMBER_SURFACES.items()}
    block = {label: p[np.unique(cells[labels == label])].mean(0) for label in (34, 35, 36, 37)}
    lv, rv = cavity["LV"], cavity["RV"]
    long = np.linalg.svd(lv - lv.mean(0), full_matrices=False)[2][0]
    if long @ (lv.mean(0) - block[37]) < 0:
        long = -long
    across = lv.mean(0) - rv.mean(0)
    a4c = plane(
        "A4C candidate",
        lv.mean(0),
        across,
        -long,
        210,
        group="Cardiac",
        note="Derived LV long axis / RV-to-LV direction; diagnostic, not a probe pose.",
    )
    result.append(a4c)
    result.append(
        plane(
            "A2C candidate",
            lv.mean(0),
            a4c["normal"],
            -long,
            210,
            group="Cardiac",
            note="Orthogonal long-axis candidate; anatomical review pending.",
        )
    )
    result.append(
        plane(
            "PLAX candidate",
            (block[35] + block[37]) / 2,
            block[35] - block[37],
            long,
            210,
            group="Cardiac",
            note="Contains MV/AV block centres and long-axis direction; review pending.",
        )
    )
    projections = (lv - lv.mean(0)) @ long
    for fraction, name in ((0.2, "basal"), (0.5, "mid"), (0.8, "apical")):
        origin = lv.mean(0) + (projections.min() + fraction * np.ptp(projections)) * long
        result.append(
            plane(
                f"SAX {name}",
                origin,
                across,
                np.cross(long, across),
                210,
                group="Cardiac",
                note="Derived base-to-apex LV extent fraction.",
            )
        )
    for label, name in (
        (35, "Aortic root"),
        (34, "Pulmonary root"),
        (37, "Mitral attachment"),
        (36, "Tricuspid attachment"),
    ):
        result.append(
            plane(
                name,
                block[label],
                a4c["u"],
                a4c["v"],
                90,
                group="Junctions",
                note="Native material-block-centred diagnostic close-up.",
            )
        )
    return result


def _polydata(points, triangles):
    import pyvista as pv

    faces = np.column_stack([np.full(len(triangles), 3), triangles]).ravel()
    return pv.PolyData(points, faces)


def _cavity_polygons(mesh, view):
    cut = mesh.slice(normal=view["normal"], origin=view["origin"]).strip(join=True)
    lines, i, loops, open_count = cut.lines, 0, [], 0
    while i < len(lines):
        n = int(lines[i])
        points = cut.points[lines[i + 1 : i + 1 + n]]
        i += n + 1
        if n > 3 and np.linalg.norm(points[0] - points[-1]) < 1e-5:
            delta = points - view["origin"]
            loops.append(np.column_stack([delta @ view["u"], delta @ view["v"]]))
        else:
            open_count += 1
    return loops, open_count


def _polygon_pixels(polygons, size, span):
    return [(np.asarray(p) * [1, -1] / span * size + size / 2).tolist() for p in polygons]


def _paint_polygons(image, polygons, value, span):
    from PIL import ImageDraw

    draw = ImageDraw.Draw(image)
    for points in _polygon_pixels(polygons, image.width, span):
        draw.polygon([tuple(p) for p in points], fill=int(value))


def _encode(image):
    stream = io.BytesIO()
    image.save(stream, format="PNG")
    return "data:image/png;base64," + base64.b64encode(stream.getvalue()).decode()


def _encode_ids(ids):
    from PIL import Image

    rgb = np.stack([ids % 256, ids // 256, np.zeros_like(ids)], -1).astype(np.uint8)
    return _encode(Image.fromarray(rgb))


def _native_grid(context, positions):
    import pyvista as pv

    cells = context.case["cells"]
    grid = pv.UnstructuredGrid(
        np.column_stack([np.full(len(cells), 4), cells]).ravel(),
        np.full(len(cells), pv.CellType.TETRA),
        positions,
    )
    grid.cell_data["native_label"] = context.case["parameters"][:, 10].astype(np.int32)
    return grid


def render_sections(context, arrays, views, size=480):
    """Sample labels and exact planar native sections at a disclosed pixel spacing."""
    from PIL import Image, ImageDraw

    positions = context.to_ct_mm(arrays["position"])
    case = context.case
    native = _native_grid(context, positions)
    cavities = {
        name: _polydata(positions, case["triangles"][case["surface_ids"] == sid])
        for name, sid in CHAMBER_SURFACES.items()
    }
    import torch

    from cardioforger.imaging.native_arterial_lumens import build_native_arterial_lumens

    surfaces = {
        int(sid): torch.tensor(case["triangles"][case["surface_ids"] == sid])
        for sid in np.unique(case["surface_ids"])
    }
    arterial = build_native_arterial_lumens(
        surfaces, case["initial_position"], context.identity, "cpu"
    )
    cavities.update(
        {
            name: _polydata(positions, lumen.triangles.cpu().numpy())
            for name, lumen in arterial.items()
        }
    )
    cavity_codes = {
        **{name: 2000 + sid for name, sid in CHAMBER_SURFACES.items()},
        "aortic": 2175,
        "pulmonary": 2178,
    }
    older_meshes = [
        _polydata(context.chest.chest_v_ct, context.chest.label_surface(name))
        for name in (
            "Aorta",
            "Pulmonary artery",
            "Inferior vena cava",
            "Pulmonary vein",
            "Heart (fitted)",
        )
        if name in context.chest.names
    ]
    result = []
    for index, view in enumerate(views):
        span = view["span_mm"]
        axis = (np.arange(size) + 0.5 - size / 2) * span / size
        x, y = np.meshgrid(axis, -axis)
        xyz = view["origin"] + x[..., None] * view["u"] + y[..., None] * view["v"]
        ids, inside = context.sample_labels(xyz.reshape(-1, 3))
        ids = ids.reshape(size, size).astype(np.uint16)
        inside = inside.reshape(size, size)
        construction = np.isin(ids, [k for k, v in context.labels.parts.items() if v == "heart"])
        ids[construction] = CONSTRUCTION
        ids[~inside] = UNKNOWN
        background = ids.copy()
        open_counts = {}
        for name, mesh in cavities.items():
            loops, open_counts[name] = _cavity_polygons(mesh, view)
            # Even/odd filling preserves holes rather than painting each closed ring as solid.
            mask = np.zeros((size, size), bool)
            for loop in loops:
                tmp = Image.new("1", (size, size))
                ImageDraw.Draw(tmp).polygon(
                    [tuple(p) for p in _polygon_pixels([loop], size, span)[0]], fill=1
                )
                mask ^= np.asarray(tmp, bool)
            ids[mask] = cavity_codes[name]
        canvas = Image.fromarray(ids)
        cut = native.slice(normal=view["normal"], origin=view["origin"])
        cut_labels = np.asarray(cut["native_label"])
        faces, i = cut.faces, 0
        padding = Image.new("I", (size, size))
        for label in np.unique(cut_labels):
            polygons = []
            i = 0
            cell_index = 0
            while i < len(faces):
                n = int(faces[i])
                if cut_labels[cell_index] == label:
                    delta = cut.points[faces[i + 1 : i + 1 + n]] - view["origin"]
                    polygons.append(np.column_stack([delta @ view["u"], delta @ view["v"]]))
                cell_index += 1
                i += n + 1
            target = padding if label in SURROUND_LABELS else canvas
            _paint_polygons(target, polygons, 1000 + label, span)
        for shell_index, name in enumerate(SHELLS):
            prefix = f"valve_{name}"
            if prefix + "_position_m" not in arrays:
                continue
            polygons = leaflet_sections(
                context.to_ct_mm(arrays[prefix + "_position_m"]),
                arrays[prefix + "_triangles"],
                view,
                thickness_mm=arrays[prefix + "_triangle_thickness_m"] * 1000,
            )
            _paint_polygons(canvas, polygons, 3000 + shell_index, span)
        ids = np.asarray(canvas, dtype=np.uint16)
        native_mask = (ids >= 1000) & (ids < CONSTRUCTION)
        lung_bone = [
            k
            for k, v in context.labels.names.items()
            if "lung" in v.lower() or v.startswith(("Rib", "Vertebra")) or v == "Sternum"
        ]
        conflict = native_mask & np.isin(background, lung_bone)
        residual = ids == CONSTRUCTION
        issues = np.zeros((size, size, 4), np.uint8)
        issues[conflict] = [255, 106, 0, 220]
        issues[residual] = [255, 0, 90, 170]
        outlines = Image.new("RGBA", (size, size))
        # Old mesh boundaries remain visible for a direct representation audit, not scanner input.
        for mesh in older_meshes:
            loops, _ = _cavity_polygons(mesh, view)
            draw = ImageDraw.Draw(outlines)
            for loop in _polygon_pixels(loops, size, span):
                draw.line([tuple(p) for p in loop], fill=(0, 70, 255, 230), width=1)
        entry = {k: v.tolist() if isinstance(v, np.ndarray) else v for k, v in view.items()}
        entry.update(
            {
                "ids": _encode_ids(ids),
                "background": _encode_ids(background),
                "padding": _encode_ids(np.asarray(padding)),
                "mesh": _encode(outlines),
                "issues": _encode(Image.fromarray(issues)),
                "tissues": [int(v) for v in np.unique(ids)],
                "checks": {
                    "potential_lung_bone_conflict_pixels": int(conflict.sum()),
                    "unowned_construction_pixels": int(residual.sum()),
                    "open_cavity_section_lines": open_counts,
                    "pixel_spacing_mm": span / size,
                    "outside_label_pixels": int((~inside).sum()),
                },
            }
        )
        result.append(entry)
        print(f"section {index + 1}/{len(views)}: {view['name']}", flush=True)
    return result


def audit_frame(context, arrays):
    """Localize sampled conflicts; centroid checks are not exact intersection/clearance proofs."""
    case = context.case
    cells = case["cells"]
    labels = case["parameters"][:, 10].astype(int)
    keep = ~np.isin(labels, SURROUND_LABELS)
    cell_ids = np.flatnonzero(keep)
    points = context.to_ct_mm(arrays["position"])[cells[keep]].mean(1)
    source_ids, inside = context.sample_labels(points)
    lung_bone = [
        k
        for k, v in context.labels.names.items()
        if "lung" in v.lower() or v.startswith(("Rib", "Vertebra")) or v == "Sternum"
    ]
    conflict = inside & np.isin(source_ids, lung_bone)
    reference = case["initial_position"][cells[keep]]
    current = arrays["position"][cells[keep]]
    det0 = np.linalg.det(reference[:, 1:] - reference[:, :1])
    det = np.linalg.det(current[:, 1:] - current[:, :1])
    nondegenerate = np.abs(det0) > 1e-20
    inverted = np.flatnonzero(nondegenerate & (det * det0 <= 0))
    samples = [
        {
            "cell": int(cell_ids[i]),
            "native_label": int(labels[cell_ids[i]]),
            "chest_label": int(source_ids[i]),
            "chest_tissue": context.labels.names[int(source_ids[i])],
            "ct_mm": points[i].tolist(),
        }
        for i in np.flatnonzero(conflict)
    ]
    return {
        "time_s": float(arrays["time_s"]),
        "native_cells_tested": len(points),
        "centroids_in_lung_or_bone": int(conflict.sum()),
        "examples": samples,
        "orientation_reversals": len(inverted),
        "degenerate_reference_cells": int((~nondegenerate).sum()),
        "outside_label_centroids": int((~inside).sum()),
        "limits": "Centroid samples and signed tetrahedra only; not exact intersections, "
        "contact, lumen connectivity or continuous-time clearance.",
    }


def build(context_path, run, output, *, time_s, baseline=None, size=480):
    output = Path(output)
    if output.exists():
        raise FileExistsError("Review runs are immutable; use a new output directory")
    context = AnatomyContext.load(context_path)
    record = open_record(run, context.input_path("case").parent)
    if not np.isfinite(time_s) or time_s < record.times[0] or time_s > record.times[-1]:
        raise ValueError("Requested review time lies outside the saved record")
    index = int(np.argmin(np.abs(record.times - time_s)))
    if abs(record.times[index] - time_s) > 1e-8:
        raise ValueError("Review time must identify an actual saved geometry frame")
    frame = record.frame(index)
    source_files = {
        str(p): file_sha256(p)
        for p in (
            Path(__file__),
            Path(__file__).with_suffix(".html"),
            Path(__file__).parents[1] / "anatomy/context.py",
            context.path,
        )
    }
    arrays = display_arrays(frame, record.static)
    views = review_planes(context, context.case["initial_position"])
    reference = None if baseline is None else json.loads(Path(baseline).read_text())
    if reference is not None:
        # A new run cannot quietly change where or how the comparison is sampled.
        for old, new in zip(reference["sections"], views, strict=True):
            for key in ("name", "origin", "u", "v", "span_mm"):
                if np.shape(old[key]) != np.shape(new[key]) or (
                    old[key] != new[key]
                    if isinstance(new[key], str)
                    else not np.allclose(old[key], new[key], atol=1e-9, rtol=0)
                ):
                    raise ValueError("Candidate views differ from the fixed baseline")
        if reference["image_size"] != size:
            raise ValueError("Candidate and baseline pixel sampling must match")
        if abs(reference["time_s"] - frame.time_s) > 1e-8:
            raise ValueError("Candidate and baseline cardiac phases must match")
    sections = render_sections(context, arrays, views, size)
    audit = audit_frame(context, arrays)
    document = {
        "schema": 1,
        "kind": "model-diagnostic",
        "status": "experimental; review pending",
        "created_at": dt.datetime.now(dt.UTC).isoformat(),
        "context": context.metadata(),
        "source_run": str(Path(run).resolve()),
        "source_files": source_files,
        "time_s": float(frame.time_s),
        "frame_index": index,
        "image_size": size,
        "sections": sections,
        "tissues": tissue_table(context),
        "audit": audit,
        "gate": "Baseline and localized defects require review before anatomy modification.",
        "pending": [
            "Reviewed attachment repair",
            "Exact intersection/clearance checks",
            "Smooth US positioning",
            "Full-beat motion review",
            "Scanner migration / validation",
        ],
        "limits": [
            "Anatomical model sections; not CT, MR or ultrasound scanner output.",
            "Reference chest and connected vessel volume are static.",
            "Derived cardiac planes are candidates, not physical probe prescriptions.",
            "Outside volume is shown unknown; mesh fallback is not rasterized here.",
            "Rasterized thin tissue can be missed; measured pixel size is disclosed.",
            "Procedural pericardium/trabeculae/chords are not included in this baseline.",
        ],
    }
    output.mkdir(parents=True)
    (output / "review.json").write_text(json.dumps(document) + "\n")
    (output / "defects.json").write_text(json.dumps(audit, indent=2) + "\n")
    # Embedded data makes the current page portable, atomic to update and usable offline.
    template = Path(__file__).with_suffix(".html").read_text()
    payload = json.dumps({"candidate": document, "baseline": reference}).replace("<", "\\u003c")
    (output / "index.html").write_text(template.replace("__REVIEW_DATA__", payload))
    return output / "index.html"


def _atomic(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary = tempfile.mkstemp(prefix=".anatomy-", dir=path.parent)
    try:
        with os.fdopen(descriptor, "wb") as stream:
            stream.write(data)
        os.replace(temporary, path)
    finally:
        Path(temporary).unlink(missing_ok=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--context", type=Path, required=True)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--time-s", type=float, required=True)
    parser.add_argument("--baseline", type=Path)
    parser.add_argument("--size", type=int, default=480)
    args = parser.parse_args(argv)
    if not 128 <= args.size <= 2048:
        parser.error("--size must be between 128 and 2048")
    result = build(
        args.context,
        args.run,
        args.output,
        time_s=args.time_s,
        baseline=args.baseline,
        size=args.size,
    )
    print(result)


if __name__ == "__main__":
    main()
