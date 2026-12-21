"""Prepare the canonical continuous pericardium in both fixed anatomical poses.

Restoration is source-conditioned reconstruction in the *removed procedural
region only*. US uses its saved first-position anatomy and exact Gaussian map,
never an untransformed CT organ label. Inferred material remains explicitly
recorded, even though every scanner query has a supported material identity.
"""

import argparse
import json
from dataclasses import replace
from pathlib import Path

import numpy as np
from scipy.ndimage import distance_transform_edt

from cardioforger.anatomy.gaussian_chest import GaussianChest
from cardioforger.anatomy.labels import SAVED_LEAFLETS
from cardioforger.anatomy.material_grid import sample
from cardioforger.anatomy.model import AnatomicalModel, _digest
from cardioforger.anatomy.pericardium import (
    PROCEDURAL_IDS,
    ReferenceSpec,
    build_reference,
)
from cardioforger.anatomy.rigid_contact import fixed_chest_tissue_codes
from cardioforger.core.hashing import file_sha256
from cardioforger.diagnostics.anatomy_layers import geometry_parts
from cardioforger.diagnostics.anatomy_volume_review import paint_saved_valves
from cardioforger.imaging.scene.pericardium import PericardiumSpec, build_pericardium
from cardioforger.imaging.scene.shell_leaflets import DEFAULT_IMAGING_LEAFLET_THICKNESS_M

DEFAULT_CONFIG = Path(__file__).with_name("configs") / "pericardium_envelope_default.json"


class RestorationBoundError(ValueError):
    """Visible inferred restoration farther from its source than the locality check allows."""


def source_soft_layer(source, allowed, spacing):
    """Established nearest source-material continuation, with distances retained."""
    valid = np.isin(source, allowed)
    if not valid.any():
        raise ValueError("No declared source lung/chest material for reconstruction")
    distance, nearest = distance_transform_edt(~valid, sampling=spacing, return_indices=True)
    layer = source[tuple(nearest)]
    return layer, distance.astype(np.float32)


def restore(
    field, source, allowed, *, origin, spacing, movement=None, pinned=None, stationary_ids=()
):
    """Return complete underlying material and an explicit inferred-restoration mask."""
    old = np.isin(field, PROCEDURAL_IDS)
    result = field.copy()
    rows = np.argwhere(old)
    if not len(rows):
        return (
            result,
            old,
            np.zeros(field.shape, np.float32),
            {
                "restored_procedural_voxels": 0,
                "inferred_voxels": 0,
                "unknown_voxels": 0,
                "stationary_source_continuation_voxels": 0,
                "source_continuation_distance_mm": {},
                "policy": "No previous procedural material required restoration.",
            },
        )
    layer, distance = source_soft_layer(source, allowed, spacing)
    world = origin + rows * spacing
    points = world
    if movement is not None:
        points = movement.inverse(points)
    values = sample(layer, origin, spacing, points)
    ix = np.floor((points - origin) / spacing + 0.5).astype(int)
    # a point mapped off the source grid has no distance; its sample is 65535 and the coverage
    # check below refuses it (a bare index would raise IndexError or wrap around from below)
    ix = np.clip(ix, 0, np.array(distance.shape) - 1)
    distances = distance[tuple(ix.T)]
    stationary_count = 0
    if stationary_ids:
        fixed_layer, fixed_distance = source_soft_layer(source, stationary_ids, spacing)
        fixed_ix = np.floor((world - origin) / spacing + 0.5).astype(int)
        ds = fixed_distance[tuple(fixed_ix.T)]
        use_fixed = ds < distances
        fixed_codes = sample(fixed_layer, origin, spacing, world)
        values[use_fixed] = fixed_codes[use_fixed]
        distances[use_fixed] = ds[use_fixed]
        stationary_count = int(use_fixed.sum())
    if np.any(values == 65535) or not np.isin(values, [*allowed, *stationary_ids]).all():
        raise ValueError("Pericardial restoration leaves the pinned source material coverage")
    inferred = old.copy()
    if pinned is not None:
        exact = np.isin(pinned[tuple(rows.T)], allowed)
        values[exact] = pinned[tuple(rows[exact].T)]
        inferred[tuple(rows[exact].T)] = False
        distances[exact] = 0
    result[tuple(rows.T)] = values
    distance_field = np.zeros(field.shape, np.float32)
    distance_field[tuple(rows.T)] = distances
    return (
        result,
        inferred,
        distance_field,
        {
            "restored_procedural_voxels": len(rows),
            "inferred_voxels": int(inferred.sum()),
            "source_continuation_distance_mm": dict(
                zip(
                    ("min", "median", "p95", "max"),
                    map(float, np.quantile(distances, [0, 0.5, 0.95, 1])),
                    strict=True,
                )
            ),
            "unknown_voxels": 0,
            "stationary_source_continuation_voxels": stationary_count,
            "policy": "Source-conditioned continuation in removed procedural cells only; "
            "inferred ownership is not measured patient tissue.",
            "mapped_source": "saved first-position layer through exact Gaussian inverse"
            if movement is not None
            else "pinned CT labels and source surroundings",
        },
    )


def native_prior(context, arrays, config):
    scene = build_pericardium(
        geometry_parts(context),
        context.case["nodes"],
        PericardiumSpec.from_dict(config["fat_prior"]),
    )
    vertex_ids = scene.surface.vertex_ids.numpy()
    points = context.to_ct_mm(arrays["position"][vertex_ids])
    return points, scene.fat_m.numpy()[vertex_ids] * 1000, scene.summary


def export_interfaces(envelope, context, target):
    """Extract continuous source iso-surfaces once; renderers never contour labels."""
    import pyvista as pv

    source = pv.ImageData(
        dimensions=envelope.level_mm.shape,
        spacing=(envelope.spacing,) * 3,
        origin=context.labels.origin_mm + envelope.low * envelope.spacing,
    )
    arrays = {}
    for name, level in (
        ("fat", envelope.level_mm),
        ("fluid", envelope.level_mm - envelope.fluid_weight * envelope.fluid_scale_mm),
        (
            "sac",
            envelope.level_mm
            - envelope.fluid_weight * envelope.fluid_scale_mm
            - envelope.spec.sac_mm,
        ),
    ):
        source.point_data["level"] = level.ravel(order="F")
        mesh = source.contour([0], scalars="level").triangulate()
        arrays[name + "_vertices_m"] = context.to_native_m(np.asarray(mesh.points))
        arrays[name + "_triangles"] = np.asarray(mesh.faces).reshape(-1, 4)[:, 1:]
        if not len(arrays[name + "_triangles"]):
            raise ValueError(f"Continuous {name} interface is empty")
    np.savez_compressed(target, **arrays)


def prepare(model_path, source_frame, us_run, output, *, config_path=DEFAULT_CONFIG):
    """Replace only procedural ownership in an existing source-pinned fitted model."""
    model = AnatomicalModel.load(model_path)
    output = Path(output).resolve()
    output.mkdir(parents=True, exist_ok=False)
    config = json.loads(Path(config_path).read_text())
    doc, context = model.document, model.context
    # This operation replaces pericardial ownership, not the native footprint of the source volume.
    # Keep its declared leaflet policy when repainting; the live scanner shell layer independently
    # uses the current default.
    leaflet_imaging = doc.get(
        "leaflet_imaging",
        {
            "minimum_thickness_m": DEFAULT_IMAGING_LEAFLET_THICKNESS_M,
            "policy": "Recorded per-triangle finite tissue thickness; saved mechanics unchanged",
        },
    )
    if file_sha256(source_frame) != doc["source_frame"]["source_frame_sha256"]:
        raise ValueError("Pericardial reference requires the exact saved native frame")
    with np.load(source_frame) as z:
        arrays = {key: z[key] for key in z.files}
    us_run = Path(us_run)
    us_report = json.loads((us_run / "review.json").read_text())
    if us_report["field"] != doc["us_field"]:
        raise ValueError("US restoration Gaussian field differs from the prepared model")
    if us_report["input_provenance"]["source_frame_sha256"] != file_sha256(source_frame):
        raise ValueError("US restoration source phase differs from native geometry")
    first_position = np.load(us_run / "first-position-labels.npy")
    shape = np.array(context.labels.labels.shape)
    origin, spacing = context.labels.origin_mm, context.labels.spacing_mm
    full_origin = np.array(doc["grid"]["origin_mm"])
    offset = np.rint((origin - full_origin) / spacing).astype(int)
    if not np.allclose(full_origin + offset * spacing, origin, atol=1e-6):
        raise ValueError("Native and scanner material grids are not aligned")
    region = tuple(slice(int(a), int(a + b)) for a, b in zip(offset, shape, strict=True))
    fields = {mode: np.array(model.volume(mode)[region]) for mode in ("ct_mr", "us")}
    generic = [
        k
        for k, v in context.labels.parts.items()
        if v in {"Soft tissue (body)", "Soft tissue (other)", "Mediastinum", "Subcutaneous tissue"}
    ]
    lung = [k for k, v in context.labels.names.items() if "lung" in v.lower()]
    points, fat, prior = native_prior(context, arrays, config)
    report = {
        "policy": config["policy"],
        "source_model": model.identity,
        "source_frame": doc["source_frame"],
        "fat_prior": prior,
        "positions": {},
    }
    new_doc = {key: value for key, value in doc.items() if key != "identity"}
    new_doc["positions"] = {key: dict(value) for key, value in doc["positions"].items()}
    envelope_reference = None
    for mode, field in fields.items():
        print("pericardium prepare", mode, flush=True)
        leaflet_report = paint_saved_valves(
            context,
            arrays,
            field,
            pose=model.pose(mode) if mode == "us" else None,
            minimum_thickness_m=leaflet_imaging["minimum_thickness_m"],
        )
        if mode == "ct_mr":
            background, inferred, restoration_distance, restoration = restore(
                field,
                field,
                [*generic, *lung],
                origin=origin,
                spacing=spacing,
                pinned=context.labels.labels,
            )
            envelope, new, geometry = build_reference(
                field,
                spacing,
                (points - origin) / spacing,
                fat,
                generic,
                background,
                ReferenceSpec(**config["envelope"]),
            )
            envelope_reference = envelope
        else:
            movement = GaussianChest(
                np.array(us_report["field"]["center_mm"]),
                np.array(us_report["field"]["translation_mm"]),
                us_report["field"]["sigma_mm"],
            )
            allowed = [*lung, *fixed_chest_tissue_codes(doc["classes"])]
            background, inferred, restoration_distance, restoration = restore(
                field,
                first_position,
                allowed,
                origin=origin,
                spacing=spacing,
                movement=movement,
                stationary_ids=[k for k in generic if k not in allowed],
            )
            rigid = model.pose("us")
            matrix = np.array(rigid.metadata()["rotation_matrix"])
            transform_offset = (
                (origin - rigid.pivot_mm - rigid.translation_mm) @ matrix + rigid.pivot_mm - origin
            ) / spacing
            # The US ROI encloses the rigidly transported reference ROI; its
            # scalar field is exactly the CT/MR field, not a second fitted sac.
            corners = np.array(list(np.ndindex(2, 2, 2)))
            corners = envelope_reference.low + corners * (
                np.array(envelope_reference.background.shape) - 1
            )
            moved = (rigid.forward(origin + corners * spacing) - origin) / spacing
            low = np.maximum(0, np.floor(moved.min(0) - 3).astype(int))
            high = np.minimum(shape, np.ceil(moved.max(0) + 4).astype(int))
            crop = tuple(slice(a, b) for a, b in zip(low, high, strict=True))
            eligible = np.isin(field[crop], [*PROCEDURAL_IDS, *generic])
            envelope = replace(
                envelope_reference,
                background=background[crop],
                eligible=eligible,
                low=low,
                level_low=envelope_reference.low,
                query_matrix=matrix,
                query_offset=transform_offset,
            )
            new = field.copy()
            indices = np.indices(envelope.background.shape).reshape(3, -1).T + low
            new[crop] = envelope.query(indices).reshape(envelope.background.shape)
            geometry = {
                "occupied_fraction_volume_ml": envelope.integrate(),
                "reference_geometry": "Exact CT/MR level field under inverse rigid pose",
            }
        # Full scanner coverage is retained byte-for-byte outside the native ROI.
        path = output / (mode + ".npy")
        full = np.lib.format.open_memmap(
            path, mode="w+", dtype=np.uint16, shape=tuple(doc["grid"]["shape"])
        )
        full[:] = model.volume(mode)
        full[region] = new
        full.flush()
        reference_low = envelope.low if envelope.level_low is None else envelope.level_low
        global_envelope = replace(
            envelope,
            low=envelope.low + offset,
            level_low=reference_low + offset,
            query_offset=envelope.query_offset + offset - offset @ envelope.query_matrix,
        )
        envelope_path = output / (mode + "-pericardium.npz")
        global_envelope.save(envelope_path)
        visible_inferred = inferred & ~np.isin(new, [*PROCEDURAL_IDS, *SAVED_LEAFLETS])
        visible_distances = restoration_distance[visible_inferred]
        restoration["visible_inferred_voxels"] = int(visible_inferred.sum())
        restoration["visible_inferred_ml"] = float(visible_inferred.sum() * spacing**3 / 1000)
        restoration["visible_continuation_distance_mm"] = (
            dict(
                zip(
                    ["min", "median", "p95", "max"],
                    map(float, np.quantile(visible_distances, [0, 0.5, 0.95, 1])),
                    strict=True,
                )
            )
            if len(visible_distances)
            else {}
        )
        codes, counts = np.unique(new[visible_inferred], return_counts=True)
        restoration["visible_source_material_voxels"] = dict(
            zip(map(str, codes.tolist()), map(int, counts), strict=True)
        )
        restoration["visible_inferred_fraction_of_old_procedural_region"] = float(
            visible_inferred.sum() / max(restoration["restored_procedural_voxels"], 1)
        )
        restoration["maximum_visible_restoration_mm"] = config["maximum_visible_restoration_mm"]
        unsupported = visible_inferred & (
            restoration_distance > config["maximum_visible_restoration_mm"]
        )
        if unsupported.any():
            np.savez_compressed(
                output / (mode + "-unsupported-restoration.npz"),
                indices=np.argwhere(unsupported),
                distance_mm=restoration_distance[unsupported],
            )
            (output / (mode + "-restoration-failure.json")).write_text(
                json.dumps(
                    {
                        "status": "withheld",
                        "restoration": restoration,
                        "unsupported_voxels": int(unsupported.sum()),
                        "reason": "Visible restoration exceeds explicit source-continuation bound; "
                        "this is a modeling locality gate, not anatomical validation.",
                    },
                    indent=2,
                )
                + "\n"
            )
            raise RestorationBoundError(
                f"{mode}: {unsupported.sum()} visible restoration cells exceed "
                f"{config['maximum_visible_restoration_mm']}mm source bound"
            )
        np.savez_compressed(
            output / (mode + "-restoration-mask.npz"),
            inferred=inferred,
            visible_inferred=visible_inferred,
            distance_mm=restoration_distance,
        )
        report["positions"][mode] = {
            "restoration": restoration,
            "leaflets": leaflet_report,
            "geometry": geometry,
            "unknown_restored_material": 0,
        }
        new_doc["positions"][mode].update(volume=str(path), pericardium=str(envelope_path))
    recipe = output / DEFAULT_CONFIG.name
    recipe.write_bytes(Path(config_path).read_bytes())
    surfaces = output / "pericardial-interfaces.npz"
    export_interfaces(envelope_reference, context, surfaces)
    new_doc["pericardium"] = {
        "policy": config["policy"],
        "recipe": str(recipe),
        "source_model": str(model.path),
        "interfaces": str(surfaces),
        "geometry": "One reference level field; exact rigid US pose",
        "restoration": "Source-conditioned inferred continuation, masks retained",
    }
    new_doc["leaflet_imaging"] = dict(leaflet_imaging)
    new_doc["files"] = {
        **doc["files"],
        str(model.path): file_sha256(model.path),
        str(source_frame): file_sha256(source_frame),
        str(us_run / "review.json"): file_sha256(us_run / "review.json"),
        str(us_run / "first-position-labels.npy"): file_sha256(
            us_run / "first-position-labels.npy"
        ),
        **{str(path): file_sha256(path) for path in output.iterdir() if path.is_file()},
    }
    # Earlier model manifests may pin detail configs in a temporary checkout.
    # Copy their exact bytes; the new default must survive worktree removal.
    portable = output / "recipe"
    portable.mkdir()
    for name, expected in list(new_doc["files"].items()):
        source = Path(name)
        if source.name == "scene_coronaries_default.json":
            target = portable / source.name
            target.write_bytes(source.read_bytes())
            if file_sha256(target) != expected:
                raise ValueError("Portable attached detail recipe changed")
            del new_doc["files"][name]
            new_doc["files"][str(target)] = expected
    new_doc["limits"] = [
        *doc["limits"],
        "Pericardial/gap material is a source-conditioned prior, not patient segmentation.",
        "Microscopic serosa are interfaces; true vessel recesses and sliding contact unqualified.",
    ]
    new_doc["identity"] = _digest(new_doc)
    report_path = output / "pericardium-report.json"
    report_path.write_text(json.dumps(report, indent=2) + "\n")
    result = output / "model.json"
    result.write_text(json.dumps(new_doc, indent=2) + "\n")
    return AnatomicalModel.load(result)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("model", "source-frame", "us-run", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    print(prepare(args.model, args.source_frame, args.us_run, args.output).path)


if __name__ == "__main__":
    main()
