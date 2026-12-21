"""Three linked categorical anatomical sections, with reference and US position.

Static model diagnostics only. Native geometry is voxelized once; browser slices
and smooth inverse positioning reuse it without rerunning scanners or mechanics.
"""

import argparse
import base64
import gzip
import json
from pathlib import Path

import numpy as np

from cardioforger.anatomy import labels as vocab
from cardioforger.anatomy.context import AnatomyContext
from cardioforger.core.beat_record import display_arrays
from cardioforger.core.hashing import file_sha256
from cardioforger.diagnostics.anatomy_layers import DISPLAY_SEMANTICS, augment
from cardioforger.diagnostics.anatomy_review import (
    CONSTRUCTION,
    SHELLS,
    UNKNOWN,
    _polydata,
    tissue_table,
)
from cardioforger.imaging.inputs import open_record
from cardioforger.imaging.parts import CHAMBER_SURFACES, SURROUND_LABELS
from cardioforger.imaging.scene.shell_leaflets import DEFAULT_IMAGING_LEAFLET_THICKNESS_M


def export_frame(context_path, run, time_s, output):
    """Cache one exact validated record frame, with its source and geometry identity."""
    output = Path(output)
    provenance = output.with_suffix(".provenance.json")
    if output.exists() or provenance.exists():
        raise FileExistsError("Frame caches are immutable; choose a fresh path")
    context = AnatomyContext.load(context_path)
    record = open_record(run, context.input_path("case").parent)
    index = int(np.argmin(abs(record.times - time_s)))
    if not np.isfinite(time_s) or abs(record.times[index] - time_s) > 1e-8:
        raise ValueError("Positioning review requires an actual saved frame time")
    frame = record.frame(index)
    output.parent.mkdir(parents=True, exist_ok=True)
    np.savez(output, **display_arrays(frame, record.static))
    provenance.write_text(
        json.dumps(
            {
                "context_identity": context.identity,
                "source_run": str(Path(run).resolve()),
                "frame_index": index,
                "time_s": float(frame.time_s),
                "source_frame_sha256": file_sha256(output),
            },
            indent=2,
        )
        + "\n"
    )
    return output


def _sample_tetrahedra(points, cells, values, origin, spacing, shape):
    import pyvista as pv

    grid = pv.UnstructuredGrid(
        np.column_stack([np.full(len(cells), cells.shape[1]), cells]).ravel(),
        np.full(len(cells), pv.CellType.TETRA if cells.shape[1] == 4 else pv.CellType.WEDGE),
        points,
    )
    grid.cell_data["label"] = values.astype(np.int32)
    lo = np.maximum(0, np.floor((points.min(0) - origin) / spacing).astype(int))
    hi = np.minimum(shape, np.ceil((points.max(0) - origin) / spacing).astype(int) + 1)
    if np.any(hi <= lo):
        raise ValueError("Native geometry lies outside diagnostic volume")
    image = pv.ImageData(dimensions=hi - lo, spacing=(spacing,) * 3, origin=origin + lo * spacing)
    sampled = image.sample(grid, pass_cell_data=False, pass_point_data=False)
    ids = np.asarray(sampled["label"]).reshape(tuple(hi - lo), order="F").astype(np.uint16)
    valid = np.asarray(sampled["vtkValidPointMask"]).reshape(tuple(hi - lo), order="F").astype(bool)
    return tuple(slice(int(a), int(b)) for a, b in zip(lo, hi, strict=True)), ids, valid


def _stencil(points, triangles, origin, spacing, shape):
    from vtkmodules.util.numpy_support import vtk_to_numpy
    from vtkmodules.vtkImagingStencil import vtkImageStencilToImage, vtkPolyDataToImageStencil

    mesh = _polydata(points, triangles)
    stencil = vtkPolyDataToImageStencil()
    stencil.SetInputData(mesh)
    stencil.SetOutputOrigin(*origin)
    stencil.SetOutputSpacing(spacing, spacing, spacing)
    stencil.SetOutputWholeExtent(0, shape[0] - 1, 0, shape[1] - 1, 0, shape[2] - 1)
    image = vtkImageStencilToImage()
    image.SetInputConnection(stencil.GetOutputPort())
    image.SetInsideValue(1)
    image.SetOutsideValue(0)
    image.Update()
    return vtk_to_numpy(image.GetOutput().GetPointData().GetScalars()).reshape(
        tuple(shape), order="F"
    )


def compose_volume(context, arrays):
    """Source-centered diagnostic grid; native tissue wins over reference chest labels."""
    import torch

    from cardioforger.imaging.native_arterial_lumens import build_native_arterial_lumens

    case, volume = context.case, context.labels
    origin, spacing = volume.origin_mm, volume.spacing_mm
    shape = np.array(volume.labels.shape)
    field = volume.labels.copy()
    heart_ids = [k for k, part in volume.parts.items() if part == "heart"]
    field[np.isin(field, heart_ids)] = CONSTRUCTION
    points = context.to_ct_mm(arrays["position"])
    tri, sid = case["triangles"], case["surface_ids"]
    topology = {}
    for name, value in CHAMBER_SURFACES.items():
        faces = tri[sid == value]
        topology[name] = {"open_or_nonmanifold_edges": _polydata(points, faces).n_open_edges}
        mask = _stencil(points, faces, origin, spacing, shape)
        field[mask != 0] = 2000 + value
        print(f"cavity {name}", flush=True)
    surfaces = {int(s): torch.tensor(tri[sid == s]) for s in np.unique(sid)}
    roots = build_native_arterial_lumens(
        surfaces, case["initial_position"], context.identity, "cpu"
    )
    for name, code in vocab.NATIVE_ROOT_LUMEN_CODES.items():
        if name in roots:
            mask = _stencil(points, roots[name].triangles.cpu().numpy(), origin, spacing, shape)
            field[mask != 0] = code
    labels = case["parameters"][:, 10].astype(int)
    keep = ~np.isin(labels, SURROUND_LABELS)
    # Compact nodes avoid extending the sampling box to numerical padding.
    nodes, inverse = np.unique(case["cells"][keep], return_inverse=True)
    cells = inverse.reshape(-1, 4)
    region, ids, valid = _sample_tetrahedra(
        points[nodes], cells, labels[keep] + 1000, origin, spacing, shape
    )
    target = field[region]
    target[valid] = ids[valid]
    print("native tissue sampled", flush=True)
    paint_saved_valves(context, arrays, field)
    return field, topology


def paint_saved_valves(
    context, arrays, field, *, pose=None, minimum_thickness_m=DEFAULT_IMAGING_LEAFLET_THICKNESS_M
):
    """Finite leaflet prisms with the shared imaging thickness policy.

    No proxy38/39 membrane is generated. Leaflets may occupy chamber/proxy blood
    and generic surroundings; real myocardium, annuli and vessel walls retain
    their own material at attachments. Inputs and mechanics thickness stay exact.
    """
    from cardioforger.imaging.scene.shell_leaflets import imaging_shell_surface
    from cardioforger.valves.shell_frames import ShellSurface

    origin, spacing = context.labels.origin_mm, context.labels.spacing_mm
    shape = np.array(field.shape)
    report = {}
    for i, name in enumerate(SHELLS):
        prefix = "valve_" + name
        if prefix + "_position_m" not in arrays:
            raise ValueError(f"Default anatomical model requires accepted {name} leaflets")
        surface = imaging_shell_surface(
            ShellSurface(
                name,
                float(arrays["time_s"]),
                arrays[prefix + "_position_m"],
                arrays[prefix + "_triangles"],
                arrays[prefix + "_triangle_thickness_m"],
                np.empty((0, 3)),
                np.empty((0, 2), int),
                {"source": "saved accepted frame"},
            ),
            minimum_thickness_m,
        )
        vertices = context.to_ct_mm(surface.vertices_m)
        if pose is not None:
            vertices = pose.forward(vertices)
        faces = surface.triangles
        xyz = vertices[faces]
        normal = np.cross(xyz[:, 1] - xyz[:, 0], xyz[:, 2] - xyz[:, 0])
        normal /= np.linalg.norm(normal, axis=1)[:, None]
        offset = normal * surface.triangle_thickness_m[:, None] * 500
        prism = np.concatenate([xyz - offset[:, None], xyz + offset[:, None]], axis=1)
        cells = np.arange(len(prism) * 6).reshape(-1, 6)
        region, ids, valid = _sample_tetrahedra(
            prism.reshape(-1, 3), cells, np.full(len(cells), 3000 + i), origin, spacing, shape
        )
        target = field[region]
        protected = np.isin(target, vocab.LEAFLET_PROTECTED)
        owns = valid & ~protected
        target[owns] = ids[owns]
        count = int((target == 3000 + i).sum())
        if not count:
            raise ValueError(f"Finite-thickness {name} leaflets have no anatomical occupancy")
        report[name] = {
            "centre_voxels": count,
            "minimum_imaging_thickness_mm": float(surface.triangle_thickness_m.min() * 1000),
            "protected_attachment_overlap_voxels": int((valid & protected).sum()),
        }
    return report


def sample(field, origin, spacing, points):
    # Same nearest-center tie convention as JavaScript Math.round in the viewer.
    ix = np.floor((np.asarray(points) - origin) / spacing + 0.5).astype(int)
    inside = ((ix >= 0) & (ix < np.array(field.shape))).all(-1)
    clipped = np.clip(ix, 0, np.array(field.shape) - 1)
    result = field[tuple(clipped.T)].astype(np.uint16)
    return np.where(inside, result, UNKNOWN)


def landmarks(context, arrays):
    case = context.case
    p = context.to_ct_mm(arrays["position"])
    cells, labels = case["cells"], case["parameters"][:, 10].astype(int)
    native = p[np.unique(cells[~np.isin(labels, SURROUND_LABELS)])]
    lv = p[np.unique(case["triangles"][case["surface_ids"] == CHAMBER_SURFACES["LV"]])]
    base = p[np.unique(cells[labels == 37])].mean(0)
    axis = np.linalg.svd(lv - lv.mean(0), full_matrices=False)[2][0]
    axis *= np.sign(axis @ (lv.mean(0) - base))
    return {
        "heart centre": native.mean(0),
        "LV apex (derived)": lv[np.argmax((lv - lv.mean(0)) @ axis)],
        "aortic root": p[np.unique(cells[labels == 35])].mean(0),
    }, native


def write_page(document, output):
    template = Path(__file__).with_suffix(".html").read_text()
    text = template.replace("__VOLUME_DATA__", json.dumps(document).replace("<", "\\u003c"))
    (output / "index.html").write_text(text)


def build(context_path, source_frame, output, *, reuse_volume=None, material_only=True):
    output = Path(output)
    if output.exists():
        raise FileExistsError("Use a fresh diagnostic run directory")
    context = AnatomyContext.load(context_path)
    frame_provenance = json.loads(Path(source_frame).with_suffix(".provenance.json").read_text())
    if frame_provenance["context_identity"] != context.identity or frame_provenance[
        "source_frame_sha256"
    ] != file_sha256(source_frame):
        raise ValueError("Saved frame differs from its validated context or source digest")
    with np.load(source_frame, allow_pickle=False) as z:
        arrays = {k: z[k] for k in z.files}
    if abs(float(arrays["time_s"]) - frame_provenance["time_s"]) > 1e-8:
        raise ValueError("Source cache cardiac time differs from provenance")
    reused = None
    material_layers = None
    if reuse_volume is None:
        field, topology = compose_volume(context, arrays)
    else:
        reuse_volume = Path(reuse_volume).resolve()
        previous = json.loads((reuse_volume.parent / "review.json").read_text())
        if previous["context"]["identity"] != context.identity or previous["source_frame"][
            "source_frame_sha256"
        ] != file_sha256(source_frame):
            raise ValueError("Cached volume has different anatomy or source geometry")
        field = np.load(reuse_volume, allow_pickle=False)
        if field.shape != context.labels.labels.shape or field.dtype != np.uint16:
            raise ValueError("Cached volume has an incompatible grid or type")
        topology = previous["topology"]
        material_layers = previous.get("material_layers")
        if material_layers is not None and (
            material_layers.get("version") != DISPLAY_SEMANTICS
            or material_layers.get("owner_code_sha256")
            != file_sha256(Path(__file__).with_name("anatomy_layers.py"))
        ):
            raise ValueError("Cached material policy changed; use the original native-volume cache")
        reused = {
            "path": str(reuse_volume),
            "sha256": file_sha256(reuse_volume),
            "reason": "Native voxelization reused; explicit blood/wall interpretation "
            "and attached pericardial materials are applied below.",
        }
    if material_layers is None:
        field, material_layers = augment(context, arrays, field)
    if not material_only:
        raise ValueError("US fitting is owned by the Gaussian pipeline, not the material builder")
    marks, _ = landmarks(context, arrays)
    position = window = None
    audit = {}
    table = tissue_table(context)
    raw = np.ascontiguousarray(field, dtype="<u2").tobytes()
    sources = {
        str(p): file_sha256(p)
        for p in (
            Path(__file__),
            Path(__file__).with_suffix(".html"),
            Path(__file__).with_name("anatomy_palette.py"),
            Path(__file__).with_name("anatomy_review.py"),
            Path(__file__).with_name("anatomy_layers.py"),
            Path(__file__).with_name("anatomy_completion.py"),
            Path(__file__).parents[1] / "imaging/configs/scene_pericardium_anatomy_review.json",
            Path(__file__).parents[1] / "imaging/configs/roles_karlsruhe_default.json",
            Path(__file__).parents[1] / "imaging/parts.py",
            Path(__file__).parents[1] / "imaging/scene/native_outlets.py",
            Path(__file__).parents[1] / "imaging/scene/pericardium.py",
            Path(__file__).parents[1] / "imaging/scene/paint.py",
            Path(__file__).parents[1] / "imaging/scene/epicardium.py",
            context.path,
            Path(source_frame),
            Path(source_frame).with_suffix(".provenance.json"),
        )
    }
    document = {
        "schema": 1,
        "kind": "model-diagnostic",
        "viewer": "linked-volume-v1",
        "context": context.metadata(),
        "time_s": float(arrays["time_s"]),
        "grid": {
            "shape": list(field.shape),
            "spacing_mm": context.labels.spacing_mm,
            "origin_mm": context.labels.origin_mm.tolist(),
            "order": "C; z fastest",
        },
        "volume_gzip_base64": base64.b64encode(gzip.compress(raw, mtime=0)).decode(),
        "tissues": table,
        "landmarks": {k: v.tolist() for k, v in marks.items()},
        "position": None if position is None else position.metadata(),
        "apical_window": None if window is None else window.metadata(),
        "audit": audit,
        "topology": topology,
        "material_layers": material_layers,
        "source_files": sources,
        "source_frame": frame_provenance,
        "reused_volume": reused,
        "status": "Experimental anatomical diagnostic; no scanner settings changed",
        "limits": [
            "Reference materials only; no US position or browser-generated lung retreat.",
            "38/39 are blood passages; only the canonical native 39 lateral wall is tissue.",
            "Thin valves may be missed by this approximately 1 mm diagnostic grid.",
            "Added pericardial layers fill a thin outward band in construction/generic surround.",
            "Protected CT organs can clip that band; attachment gaps use inferred tissue.",
            "Trabeculae and chords are not included.",
            "Flow, full-beat motion, attachments and scanner migration remain unqualified.",
        ],
    }
    output.mkdir(parents=True)
    np.save(output / "reference-labels.npy", field)
    (output / "review.json").write_text(json.dumps(document) + "\n")
    (output / "position-audit.json").write_text(json.dumps(audit, indent=2) + "\n")
    if not material_only:
        write_page(document, output)
    return output / ("review.json" if material_only else "index.html")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("context", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--source-frame", type=Path)
    source.add_argument("--run", type=Path)
    parser.add_argument("--time-s", type=float)
    parser.add_argument("--reuse-volume", type=Path)
    parser.add_argument("--publish", action="store_true")
    args = parser.parse_args(argv)
    if args.run is not None and args.time_s is None:
        parser.error("--run requires --time-s")
    frame = (
        args.source_frame
        if args.run is None
        else export_frame(
            args.context,
            args.run,
            args.time_s,
            args.output.with_name(args.output.name + "-source.npz"),
        )
    )
    result = build(args.context, frame, args.output, reuse_volume=args.reuse_volume)
    if args.publish:
        parser.error(
            "Publish the consolidated two-position model, not an intermediate material grid"
        )
    print(result)


if __name__ == "__main__":
    main()
